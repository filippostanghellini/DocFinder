"""SQLite + VSS vector store."""

from __future__ import annotations

import json
import logging
import re
import sqlite3
from contextlib import contextmanager
from pathlib import Path, PurePosixPath
from typing import Iterator, List, Sequence

import numpy as np

from docfinder.models import ChunkRecord, DocumentMetadata

logger = logging.getLogger(__name__)

_STOPWORDS: frozenset[str] = frozenset(
    {
        "the",
        "and",
        "for",
        "with",
        "that",
        "this",
        "from",
        "have",
        "what",
        "where",
        "when",
        "which",
        "how",
        "about",
        "into",
        "une",
        "des",
        "les",
        "dans",
        "pour",
        "con",
        "del",
        "della",
        "delle",
        "degli",
        "nel",
        "nella",
        "che",
        "non",
        "una",
        "uno",
        "per",
        "come",
        "dove",
    }
)


def compute_lexical_boost(query_text: str, *, text: str, title: str, path: str) -> float:
    """Compute a small additive score boost for exact phrase, token, or filename matches.

    Embeddings capture semantic similarity well, but exact invoice numbers, error
    codes, identifiers, and filenames deserve a deterministic boost when present.
    """
    cleaned = (query_text or "").strip().lower()
    if len(cleaned) < 2:
        return 0.0

    # Strip optional prefix like "code:" used for code-focused queries
    if cleaned.startswith("code:"):
        cleaned = cleaned[5:].strip()
    if len(cleaned) < 2:
        return 0.0

    haystack_text = (text or "").lower()
    haystack_title = f"{title or ''} {Path(path).name if path else ''}".lower()

    boost = 0.0
    if len(cleaned) >= 3 and cleaned in haystack_text:
        boost += 0.12
    if len(cleaned) >= 3 and cleaned in haystack_title:
        boost += 0.08

    tokens = [
        tok
        for tok in re.findall(r"[a-z0-9_.\-]+", cleaned)
        if len(tok) >= 2 and tok not in _STOPWORDS
    ]
    if tokens:
        text_hits = sum(1 for tok in tokens if tok in haystack_text)
        title_hits = sum(1 for tok in tokens if tok in haystack_title)
        boost += 0.10 * (text_hits / len(tokens))
        boost += 0.06 * (title_hits / len(tokens))

    return min(boost, 0.28)


class SQLiteVectorStore:
    """Persistence layer for document and chunk embeddings."""

    def __init__(self, db_path: Path, *, dimension: int) -> None:
        self.db_path = Path(db_path)
        self.dimension = dimension
        # shortcut: <routes run blocking work in worker threads>, <serialize writes first>
        self._conn = sqlite3.connect(self.db_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA journal_mode=WAL;")
        self._conn.execute("PRAGMA synchronous=NORMAL;")
        self._conn.execute("PRAGMA foreign_keys=ON;")
        self._ensure_schema()

    @property
    def connection(self) -> sqlite3.Connection:
        return self._conn

    def close(self) -> None:
        self._conn.close()

    @contextmanager
    def transaction(self) -> Iterator[sqlite3.Connection]:
        try:
            yield self._conn
            self._conn.commit()
        except Exception:
            self._conn.rollback()
            raise

    def _ensure_schema(self) -> None:
        with self.transaction() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS documents (
                    id INTEGER PRIMARY KEY,
                    path TEXT NOT NULL UNIQUE,
                    title TEXT,
                    sha256 TEXT NOT NULL,
                    mtime REAL NOT NULL,
                    size INTEGER NOT NULL,
                    privacy INTEGER NOT NULL DEFAULT 0,
                    favorite INTEGER NOT NULL DEFAULT 0,
                    created_at TEXT DEFAULT CURRENT_TIMESTAMP,
                    updated_at TEXT DEFAULT CURRENT_TIMESTAMP
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS collections (
                    id INTEGER PRIMARY KEY,
                    name TEXT NOT NULL UNIQUE,
                    created_at TEXT DEFAULT CURRENT_TIMESTAMP
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS document_collections (
                    document_id INTEGER NOT NULL,
                    collection_id INTEGER NOT NULL,
                    PRIMARY KEY (document_id, collection_id),
                    FOREIGN KEY(document_id) REFERENCES documents(id) ON DELETE CASCADE,
                    FOREIGN KEY(collection_id) REFERENCES collections(id) ON DELETE CASCADE
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS saved_searches (
                    id INTEGER PRIMARY KEY,
                    name TEXT NOT NULL,
                    query TEXT NOT NULL,
                    folders TEXT,
                    created_at TEXT DEFAULT CURRENT_TIMESTAMP
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS document_notes (
                    id INTEGER PRIMARY KEY,
                    document_id INTEGER NOT NULL,
                    text TEXT NOT NULL,
                    source TEXT NOT NULL DEFAULT 'manual',
                    prompt TEXT,
                    embedding BLOB,
                    created_at TEXT DEFAULT CURRENT_TIMESTAMP,
                    updated_at TEXT DEFAULT CURRENT_TIMESTAMP,
                    FOREIGN KEY(document_id) REFERENCES documents(id) ON DELETE CASCADE
                )
                """
            )
            # Legacy 2.4.0 databases predate the favorite column: add it in place.
            doc_cols = {row[1] for row in conn.execute("PRAGMA table_info(documents)").fetchall()}
            if "favorite" not in doc_cols:
                conn.execute("ALTER TABLE documents ADD COLUMN favorite INTEGER NOT NULL DEFAULT 0")
            conn.execute(
                """
                CREATE TRIGGER IF NOT EXISTS documents_updated
                AFTER UPDATE ON documents
                BEGIN
                    UPDATE documents SET updated_at = CURRENT_TIMESTAMP WHERE id = NEW.id;
                END;
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS chunks (
                    id INTEGER PRIMARY KEY,
                    document_id INTEGER NOT NULL,
                    chunk_index INTEGER NOT NULL,
                    text TEXT NOT NULL,
                    metadata TEXT,
                    embedding BLOB NOT NULL,
                    created_at TEXT DEFAULT CURRENT_TIMESTAMP,
                    FOREIGN KEY(document_id) REFERENCES documents(id) ON DELETE CASCADE
                )
                """
            )
            conn.execute(
                """CREATE INDEX IF NOT EXISTS idx_chunks_document_id
                    ON chunks(document_id)
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS meta (
                    key TEXT PRIMARY KEY,
                    value TEXT NOT NULL
                )
                """
            )
            # Clean up legacy vector tables if present
            conn.execute("DROP TABLE IF EXISTS chunk_index")
            conn.execute("DROP TABLE IF EXISTS chunk_index_data")
            conn.execute("DROP TABLE IF EXISTS chunk_index_index")

            columns = {row["name"] for row in conn.execute("PRAGMA table_info(chunks)")}
            if "embedding" not in columns:
                conn.execute("ALTER TABLE chunks ADD COLUMN embedding BLOB")

            doc_columns = {row["name"] for row in conn.execute("PRAGMA table_info(documents)")}
            if "privacy" not in doc_columns:
                conn.execute("ALTER TABLE documents ADD COLUMN privacy INTEGER NOT NULL DEFAULT 0")

    @staticmethod
    def _normalize_path(path: str | Path) -> str:
        """Return a separator-stable representation for stored paths."""
        return str(path).replace("\\", "/")

    def get_meta(self, key: str) -> str | None:
        row = self._conn.execute("SELECT value FROM meta WHERE key = ?", (key,)).fetchone()
        return row["value"] if row else None

    def set_meta(self, key: str, value: str) -> None:
        with self.transaction() as conn:
            conn.execute(
                """
                INSERT INTO meta(key, value) VALUES (?, ?)
                ON CONFLICT(key) DO UPDATE SET value = excluded.value
                """,
                (key, value),
            )

    def ensure_embedding_model(self, model_name: str) -> bool:
        """Record the embedding model used for this index.

        Vectors produced by different models are not comparable. If the index
        was built with a *different* model, all documents and chunks are dropped
        so that indexing starts fresh. Returns True when a wipe happened.
        """
        stored = self.get_meta("embedding_model")
        if stored == model_name:
            return False

        try:
            identity = json.loads(model_name)
        except json.JSONDecodeError:
            identity = {}
        if stored == identity.get("model_name") and identity.get("backend") in {
            "local",
            "torch",
            "onnx",
            "openvino",
        }:
            # Pre-identity indexes were local-only and stored just the model name.
            self.set_meta("embedding_model", model_name)
            return False

        has_vectors = self._conn.execute("SELECT 1 FROM chunks LIMIT 1").fetchone() is not None
        if stored is None and not has_vectors:
            # Fresh index (or a legacy one that never held vectors): stamp it.
            self.set_meta("embedding_model", model_name)
            return False

        # Either a known different model, or unknown provenance with existing
        # vectors (a pre-meta database) - in both cases the index is not
        # trustworthy for the current model.
        logger.warning(
            "Index was built with '%s' but the current model is '%s' - "
            "clearing the derived vectors so everything is re-embedded",
            stored or "an unknown model",
            model_name,
        )
        with self.transaction() as conn:
            # Keep documents, notes, collections and favorites: only vectors
            # are derived data. Documents are re-chunked on the next index run.
            conn.execute("DELETE FROM chunks")
            conn.execute(
                """
                INSERT INTO meta(key, value) VALUES ('embedding_model', ?)
                ON CONFLICT(key) DO UPDATE SET value = excluded.value
                """,
                (model_name,),
            )
        return True

    @classmethod
    def _normalize_folder(cls, folder: str | Path) -> str:
        """Normalize folder filters while preserving root/drive roots."""
        normalized = cls._normalize_path(folder)
        while normalized.endswith("/") and normalized != "/" and not normalized.endswith(":/"):
            normalized = normalized[:-1]
        return normalized

    def init_document(
        self, document: DocumentMetadata, *, privacy: bool = False, force: bool = False
    ) -> tuple[int, str]:
        """Initialize a document for insertion.

        Returns:
            (doc_id, status) where status is 'inserted', 'updated', or 'skipped'.
            If skipped, doc_id is -1. On content change the existing row is
            updated in place (same id) so notes and collection memberships
            survive a re-index; ``force`` bypasses the unchanged-hash skip.
        """
        # Note: This should be called within a transaction
        conn = self._conn

        existing = conn.execute(
            "SELECT id, sha256, privacy FROM documents WHERE REPLACE(path, '\\', '/') = ?",
            (self._normalize_path(document.path),),
        ).fetchone()

        if existing and existing["sha256"] == document.sha256 and not force:
            if privacy and not existing["privacy"]:
                conn.execute("UPDATE documents SET privacy = 1 WHERE id = ?", (existing["id"],))
            return -1, "skipped"

        if existing:
            # shortcut: <notes/collections are keyed by document_id>, <the id never changes>
            conn.execute(
                "UPDATE documents SET path = ?, title = ?, sha256 = ?, mtime = ?, size = ?,"
                " privacy = CASE WHEN ? THEN 1 ELSE privacy END WHERE id = ?",
                (
                    str(document.path),
                    document.title,
                    document.sha256,
                    document.mtime,
                    document.size,
                    int(privacy),
                    existing["id"],
                ),
            )
            conn.execute("DELETE FROM chunks WHERE document_id = ?", (existing["id"],))
            return existing["id"], "updated"

        doc_id = conn.execute(
            """
            INSERT INTO documents(path, title, sha256, mtime, size, privacy)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (
                str(document.path),
                document.title,
                document.sha256,
                document.mtime,
                document.size,
                int(privacy),
            ),
        ).lastrowid

        return doc_id, "inserted"

    def insert_chunks(
        self, doc_id: int, chunks: Sequence[ChunkRecord], embeddings: np.ndarray
    ) -> None:
        """Insert a batch of chunks for a document."""
        if embeddings.shape[0] != len(chunks):
            raise ValueError("Embeddings and chunks length mismatch")

        data = [
            (
                doc_id,
                chunk.index,
                chunk.text,
                json.dumps(chunk.metadata, ensure_ascii=True),
                sqlite3.Binary(np.asarray(vector, dtype="float32").tobytes()),
            )
            for chunk, vector in zip(chunks, embeddings)
        ]
        sql = (
            "INSERT INTO chunks"
            "(document_id, chunk_index, text, metadata, embedding)"
            " VALUES (?, ?, ?, ?, ?)"
        )
        self._conn.executemany(sql, data)

    # ── Collections, favorites, saved searches ───────────────────────────

    def add_collection(self, name: str) -> int:
        """Create a collection; raises ValueError on a duplicate name."""
        try:
            return self._conn.execute("INSERT INTO collections(name) VALUES (?)", (name,)).lastrowid
        except sqlite3.IntegrityError as exc:
            raise ValueError(f"Collection already exists: {name}") from exc

    def list_collections(self) -> List[dict]:
        """List collections with their document counts, newest last."""
        rows = self._conn.execute(
            """
            SELECT c.id, c.name, c.created_at, COUNT(dc.document_id) AS document_count
            FROM collections c
            LEFT JOIN document_collections dc ON dc.collection_id = c.id
            GROUP BY c.id
            ORDER BY c.name COLLATE NOCASE
            """
        ).fetchall()
        return [dict(r) for r in rows]

    def rename_collection(self, collection_id: int, new_name: str) -> bool:
        cur = self._conn.execute(
            "UPDATE collections SET name = ? WHERE id = ?", (new_name, collection_id)
        )
        return cur.rowcount > 0

    def delete_collection(self, collection_id: int) -> bool:
        cur = self._conn.execute("DELETE FROM collections WHERE id = ?", (collection_id,))
        return cur.rowcount > 0

    def set_document_collections(self, doc_id: int, collection_ids: Sequence[int]) -> None:
        """Replace the collection memberships of a document."""
        with self.transaction() as conn:
            conn.execute("DELETE FROM document_collections WHERE document_id = ?", (doc_id,))
            conn.executemany(
                "INSERT OR IGNORE INTO document_collections(document_id, collection_id)"
                " VALUES (?, ?)",
                [(doc_id, cid) for cid in collection_ids],
            )

    def get_document_collections(self, doc_id: int) -> List[dict]:
        rows = self._conn.execute(
            """
            SELECT c.id, c.name
            FROM document_collections dc
            JOIN collections c ON c.id = dc.collection_id
            WHERE dc.document_id = ?
            ORDER BY c.name COLLATE NOCASE
            """,
            (doc_id,),
        ).fetchall()
        return [dict(r) for r in rows]

    def set_favorite(self, doc_id: int, favorite: bool) -> None:
        self._conn.execute(
            "UPDATE documents SET favorite = ? WHERE id = ?", (int(favorite), doc_id)
        )

    def save_search(self, name: str, query: str, *, folders: Sequence[str] | None = None) -> int:
        return self._conn.execute(
            "INSERT INTO saved_searches(name, query, folders) VALUES (?, ?, ?)",
            (name, query, json.dumps(list(folders)) if folders else None),
        ).lastrowid

    def list_searches(self) -> List[dict]:
        rows = self._conn.execute(
            "SELECT id, name, query, folders, created_at FROM saved_searches"
            " ORDER BY created_at DESC, id DESC"
        ).fetchall()
        searches = []
        for r in rows:
            item = dict(r)
            item["folders"] = json.loads(item["folders"]) if item["folders"] else []
            searches.append(item)
        return searches

    def delete_search(self, search_id: int) -> bool:
        cur = self._conn.execute("DELETE FROM saved_searches WHERE id = ?", (search_id,))
        return cur.rowcount > 0

    def move_document(self, old_path: str, new_path: str) -> bool:
        """Rename a document in place, preserving its id and attachments."""
        with self.transaction() as conn:
            cur = conn.execute(
                "UPDATE documents SET path = ? WHERE REPLACE(path, '\\', '/') = ?",
                (new_path, self._normalize_path(old_path)),
            )
        return cur.rowcount > 0

    # ── Document notes (post-its) ────────────────────────────────────────

    def add_note(
        self,
        doc_id: int,
        text: str,
        *,
        source: str = "manual",
        prompt: str | None = None,
        embedding: bytes | None = None,
    ) -> int:
        return self._conn.execute(
            "INSERT INTO document_notes(document_id, text, source, prompt, embedding)"
            " VALUES (?, ?, ?, ?, ?)",
            (
                doc_id,
                text,
                source,
                prompt,
                sqlite3.Binary(embedding) if embedding is not None else None,
            ),
        ).lastrowid

    def list_notes(self, doc_id: int) -> List[dict]:
        rows = self._conn.execute(
            "SELECT id, text, source, prompt, created_at, updated_at"
            " FROM document_notes WHERE document_id = ?"
            " ORDER BY created_at DESC, id DESC",
            (doc_id,),
        ).fetchall()
        return [dict(r) for r in rows]

    def update_note(self, note_id: int, text: str, *, embedding: bytes | None = None) -> bool:
        cur = self._conn.execute(
            "UPDATE document_notes SET text = ?, embedding = ?,"
            " updated_at = CURRENT_TIMESTAMP WHERE id = ?",
            (
                text,
                sqlite3.Binary(embedding) if embedding is not None else None,
                note_id,
            ),
        )
        return cur.rowcount > 0

    def delete_note(self, note_id: int) -> bool:
        cur = self._conn.execute("DELETE FROM document_notes WHERE id = ?", (note_id,))
        return cur.rowcount > 0

    def list_document_states(self) -> dict[str, dict]:
        """Map normalized document path → {id, mtime, size, privacy}."""
        rows = self._conn.execute("SELECT id, path, mtime, size, privacy FROM documents").fetchall()
        return {
            self._normalize_path(r["path"]): {
                "id": int(r["id"]),
                "mtime": float(r["mtime"]),
                "size": int(r["size"]),
                "privacy": bool(r["privacy"]),
            }
            for r in rows
        }

    def search_notes(
        self,
        embedding: np.ndarray,
        *,
        top_k: int = 5,
        folders: Sequence[str] | None = None,
        collection_ids: Sequence[int] | None = None,
        favorite: bool | None = None,
    ) -> List[dict]:
        """Cosine search over note embeddings, joined to their documents."""
        query = np.asarray(embedding, dtype="float32")
        sql = """
            SELECT n.id AS note_id, n.document_id, n.text,
                   d.path AS path, d.title AS title, d.privacy AS privacy,
                   n.embedding AS embedding
            FROM document_notes n
            JOIN documents d ON d.id = n.document_id
            WHERE n.embedding IS NOT NULL
            """
        conditions, params = self._scope_conditions(
            folders=folders, collection_ids=collection_ids, favorite=favorite
        )
        if conditions is None:
            return []
        if conditions:
            sql += " AND " + " AND ".join(conditions)

        rows = self._conn.execute(sql, params).fetchall()
        if not rows:
            return []

        embeddings = np.vstack([np.frombuffer(r["embedding"], dtype="float32") for r in rows])
        stored_dim = embeddings.shape[1]
        if stored_dim != query.size:
            raise ValueError(
                f"Note vectors have {stored_dim} dimensions but the current "
                f"embedding model produces {query.size}."
            )
        scores = embeddings @ query
        order = np.argsort(scores)[::-1][:top_k]
        return [
            {
                "note_id": int(rows[i]["note_id"]),
                "document_id": int(rows[i]["document_id"]),
                "path": rows[i]["path"],
                "title": rows[i]["title"],
                "privacy": bool(rows[i]["privacy"]),
                "text": rows[i]["text"],
                "score": float(scores[i]),
            }
            for i in order
        ]

    def upsert_document(
        self,
        document: DocumentMetadata,
        chunks: Sequence[ChunkRecord],
        embeddings: np.ndarray,
        *,
        privacy: bool = False,
    ) -> str:
        with self.transaction():
            doc_id, status = self.init_document(document, privacy=privacy)
            if status == "skipped":
                return status

            self.insert_chunks(doc_id, chunks, embeddings)
            return status

    def is_document_privacy(self, document_path: str) -> bool:
        """Return True if the document was indexed with the 100% privacy flag."""
        row = self._conn.execute(
            "SELECT privacy FROM documents WHERE REPLACE(path, '\\', '/') = ?",
            (self._normalize_path(document_path),),
        ).fetchone()
        return bool(row and row["privacy"])

    @classmethod
    def _scope_conditions(
        cls,
        *,
        folders: Sequence[str] | None,
        collection_ids: Sequence[int] | None,
        favorite: bool | None,
    ) -> tuple[list[str] | None, list]:
        """SQL predicates shared by chunk search and note search.

        Returns ``(None, [])`` when a scope is explicitly empty (no rows can
        match), so callers can return early instead of running a query.
        """
        conditions: list[str] = []
        params: list = []

        if folders is not None:
            normalized = sorted(
                {
                    cls._normalize_folder(f.strip())
                    for f in folders
                    if f and f.strip() and cls._normalize_folder(f.strip())
                }
            )
            if not normalized:
                return None, []
            clauses: list[str] = []
            for folder in normalized:
                clauses.append(
                    "(REPLACE(d.path, '\\', '/') = ? OR REPLACE(d.path, '\\', '/') LIKE ?)"
                )
                params.extend([folder, f"{folder}/%"])
            conditions.append("(" + " OR ".join(clauses) + ")")

        if collection_ids is not None:
            ids = [int(cid) for cid in collection_ids]
            if not ids:
                return None, []
            placeholders = ",".join("?" for _ in ids)
            conditions.append(
                "d.id IN (SELECT document_id FROM document_collections"
                f" WHERE collection_id IN ({placeholders}))"
            )
            params.extend(ids)

        if favorite is not None:
            conditions.append("d.favorite = ?")
            params.append(int(favorite))

        return conditions, params

    def search(
        self,
        embedding: np.ndarray,
        *,
        top_k: int = 10,
        folders: Sequence[str] | None = None,
        query_text: str | None = None,
        collection_ids: Sequence[int] | None = None,
        favorite: bool | None = None,
    ) -> List[dict]:
        query = np.asarray(embedding, dtype="float32")
        sql = """
            SELECT
                c.document_id AS document_id,
                d.path AS path,
                d.title AS title,
                c.chunk_index AS chunk_index,
                c.text AS text,
                c.metadata AS metadata,
                c.embedding AS embedding
            FROM chunks c
            JOIN documents d ON d.id = c.document_id
            """
        params: list[str] = []
        conditions, params = self._scope_conditions(
            folders=folders, collection_ids=collection_ids, favorite=favorite
        )
        if conditions is None:
            return []
        if conditions:
            sql += " WHERE " + " AND ".join(conditions)

        rows = self._conn.execute(sql, params).fetchall()

        if not rows:
            return []

        stored_dim = np.frombuffer(rows[0]["embedding"], dtype="float32").size
        if stored_dim != query.size:
            raise ValueError(
                f"Index vectors have {stored_dim} dimensions but the current "
                f"embedding model produces {query.size}. The index was built "
                "with a different embedding model - re-index your documents."
            )

        embeddings = np.vstack([np.frombuffer(row["embedding"], dtype="float32") for row in rows])
        scores = (embeddings @ query).astype("float64")

        if query_text and query_text.strip():
            q_str = query_text.strip()
            boosts = np.fromiter(
                (
                    compute_lexical_boost(
                        q_str,
                        text=row["text"] or "",
                        title=row["title"] or "",
                        path=row["path"] or "",
                    )
                    for row in rows
                ),
                dtype="float64",
                count=len(rows),
            )
            scores = scores + boosts

        if top_k < len(scores):
            top_indices = np.argpartition(scores, -top_k)[-top_k:]
            top_indices = top_indices[np.argsort(scores[top_indices])[::-1]]
        else:
            top_indices = np.argsort(scores)[::-1]

        results: List[dict] = []
        for idx in top_indices:
            row = rows[idx]
            results.append(
                {
                    "document_id": row["document_id"],
                    "path": row["path"],
                    "title": row["title"],
                    "chunk_index": row["chunk_index"],
                    "text": row["text"],
                    "metadata": row["metadata"],
                    "score": float(scores[idx]),
                }
            )
        return results

    def list_indexed_directories(self) -> List[dict]:
        """Return indexed parent directories and document counts."""
        rows = self._conn.execute("SELECT path FROM documents").fetchall()
        counts: dict[str, int] = {}
        for row in rows:
            normalized_path = self._normalize_path(row["path"])
            parent = str(PurePosixPath(normalized_path).parent)
            counts[parent] = counts.get(parent, 0) + 1

        return [{"path": path, "document_count": counts[path]} for path in sorted(counts.keys())]

    def get_document_chunk_count(self, document_id: int) -> int:
        """Return the total number of chunks for a document."""
        row = self._conn.execute(
            "SELECT COUNT(*) FROM chunks WHERE document_id = ?", (document_id,)
        ).fetchone()
        return row[0] if row else 0

    def get_all_chunks(self, document_id: int) -> List[dict]:
        """Return all chunks for a document, ordered by chunk_index."""
        rows = self._conn.execute(
            """
            SELECT chunk_index, text, metadata
            FROM chunks
            WHERE document_id = ?
            ORDER BY chunk_index
            """,
            (document_id,),
        ).fetchall()
        return [
            {"chunk_index": row["chunk_index"], "text": row["text"], "metadata": row["metadata"]}
            for row in rows
        ]

    def get_context_window(
        self, document_id: int, center_index: int, window_size: int = 10
    ) -> List[dict]:
        """Return chunks surrounding *center_index* within the same document.

        Retrieves up to *window_size* chunks before and after (inclusive of center),
        ordered by ``chunk_index``.
        """
        low = max(0, center_index - window_size)
        high = center_index + window_size

        rows = self._conn.execute(
            """
            SELECT
                c.chunk_index AS chunk_index,
                c.text AS text,
                c.metadata AS metadata
            FROM chunks c
            WHERE c.document_id = ? AND c.chunk_index BETWEEN ? AND ?
            ORDER BY c.chunk_index
            """,
            (document_id, low, high),
        ).fetchall()

        return [
            {
                "chunk_index": row["chunk_index"],
                "text": row["text"],
                "metadata": row["metadata"],
            }
            for row in rows
        ]

    def get_context_by_page(
        self, document_id: int, center_page: int, *, max_chars: int = 16000
    ) -> List[dict]:
        """Return chunks belonging to *center_page* and, if needed, adjacent pages.

        Expands symmetrically to neighbouring pages until *max_chars* is reached
        or no more pages are available.
        """
        # First get all chunks for this document with their page metadata
        rows = self._conn.execute(
            """
            SELECT
                c.chunk_index AS chunk_index,
                c.text AS text,
                c.metadata AS metadata
            FROM chunks c
            WHERE c.document_id = ?
            ORDER BY c.chunk_index
            """,
            (document_id,),
        ).fetchall()

        if not rows:
            return []

        # Parse page numbers from metadata
        chunks_with_page = []
        for row in rows:
            meta = json.loads(row["metadata"]) if row["metadata"] else {}
            page = meta.get("page", 0)
            chunks_with_page.append(
                {
                    "chunk_index": row["chunk_index"],
                    "text": row["text"],
                    "metadata": row["metadata"],
                    "page": page,
                }
            )

        # Collect pages: start with center_page, then expand symmetrically
        collected: List[dict] = []
        total_chars = 0

        # Add center page first
        for c in chunks_with_page:
            if c["page"] == center_page:
                collected.append(c)
                total_chars += len(c["text"])

        # Expand to adjacent pages
        expand = 1
        while total_chars < max_chars:
            added = False
            for offset_page in (center_page - expand, center_page + expand):
                if offset_page < 0:
                    continue
                for c in chunks_with_page:
                    if c["page"] == offset_page and total_chars < max_chars:
                        collected.append(c)
                        total_chars += len(c["text"])
                        added = True
            if not added:
                break
            expand += 1

        # Sort by chunk_index for coherent reading order
        collected.sort(key=lambda c: c["chunk_index"])

        # Remove the internal 'page' key before returning
        return [
            {
                "chunk_index": c["chunk_index"],
                "text": c["text"],
                "metadata": c["metadata"],
            }
            for c in collected
        ]

    def remove_missing_files(self) -> int:
        """Remove documents whose files no longer exist."""
        with self.transaction() as conn:
            rows = conn.execute("SELECT id, path FROM documents").fetchall()
            missing = [row for row in rows if not Path(row["path"]).exists()]
            for row in missing:
                conn.execute("DELETE FROM chunks WHERE document_id = ?", (row["id"],))
                conn.execute("DELETE FROM documents WHERE id = ?", (row["id"],))
        return len(missing)

    def clear_all(self) -> int:
        """Remove all documents and chunks. Returns the number of documents removed."""
        with self.transaction() as conn:
            removed = conn.execute("SELECT COUNT(*) FROM documents").fetchone()[0]
            conn.execute("DELETE FROM chunks")
            conn.execute("DELETE FROM documents")
        return removed

    def list_documents(self) -> List[dict]:
        """List all indexed documents with their metadata."""
        rows = self._conn.execute(
            """
            SELECT
                d.id,
                d.path,
                d.title,
                d.sha256,
                d.mtime,
                d.size,
                d.privacy,
                d.favorite,
                d.created_at,
                d.updated_at,
                COUNT(c.id) as chunk_count
            FROM documents d
            LEFT JOIN chunks c ON c.document_id = d.id
            GROUP BY d.id
            ORDER BY d.updated_at DESC
            """
        ).fetchall()

        return [
            {
                "id": row["id"],
                "path": row["path"],
                "title": row["title"],
                "sha256": row["sha256"],
                "mtime": row["mtime"],
                "size": row["size"],
                "privacy": bool(row["privacy"]),
                "favorite": bool(row["favorite"]),
                "created_at": row["created_at"],
                "updated_at": row["updated_at"],
                "chunk_count": row["chunk_count"],
            }
            for row in rows
        ]

    def delete_document(self, doc_id: int) -> bool:
        """Delete a document and its chunks by ID.

        Returns True if document was found and deleted, False otherwise.
        """
        with self.transaction() as conn:
            existing = conn.execute("SELECT id FROM documents WHERE id = ?", (doc_id,)).fetchone()

            if not existing:
                return False

            conn.execute("DELETE FROM chunks WHERE document_id = ?", (doc_id,))
            conn.execute("DELETE FROM documents WHERE id = ?", (doc_id,))
            return True

    def delete_document_by_path(self, path: str) -> bool:
        """Delete a document and its chunks by file path.

        Returns True if document was found and deleted, False otherwise.
        """
        with self.transaction() as conn:
            normalized_path = self._normalize_path(path)
            existing = conn.execute(
                "SELECT id FROM documents WHERE REPLACE(path, '\\', '/') = ?",
                (normalized_path,),
            ).fetchone()

            if not existing:
                return False

            doc_id = existing["id"]
            conn.execute("DELETE FROM chunks WHERE document_id = ?", (doc_id,))
            conn.execute("DELETE FROM documents WHERE id = ?", (doc_id,))
            return True

    def get_stats(self) -> dict:
        """Get database statistics."""
        doc_count = self._conn.execute("SELECT COUNT(*) FROM documents").fetchone()[0]
        chunk_count = self._conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0]
        total_size = self._conn.execute("SELECT COALESCE(SUM(size), 0) FROM documents").fetchone()[
            0
        ]

        return {
            "document_count": doc_count,
            "chunk_count": chunk_count,
            "total_size_bytes": total_size,
        }
