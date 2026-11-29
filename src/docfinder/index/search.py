"""Semantic search interface."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import List

from docfinder.embedding.encoder import EmbeddingModel
from docfinder.index.reranker import Reranker
from docfinder.index.storage import SQLiteVectorStore


@dataclass(slots=True)
class SearchResult:
    path: Path
    title: str
    chunk_index: int
    score: float
    text: str
    metadata: dict
    kind: str = "chunk"
    note_id: int | None = None
    document_id: int | None = None


class Searcher:
    """High-level API to query the vector store."""

    def __init__(
        self,
        embedder: EmbeddingModel,
        store: SQLiteVectorStore,
        reranker: Reranker | None = None,
    ) -> None:
        self.embedder = embedder
        self.store = store
        self.reranker = reranker

    def search(
        self,
        query: str,
        *,
        top_k: int = 10,
        folders: list[str] | None = None,
        collection_ids: list[int] | None = None,
        favorite: bool | None = None,
        include_notes: bool = False,
        rerank: bool = True,
    ) -> List[SearchResult]:
        # When reranking, fetch more candidates for the cross-encoder to evaluate
        fetch_k = max(top_k * 3, 30) if self.reranker is not None else top_k

        is_code_query = query.strip().lower().startswith("code:")
        embed_input = query.strip()[5:].strip() if is_code_query else query
        if not embed_input:
            embed_input = query

        try:
            embedding = (
                self.embedder.embed_query(embed_input, task="code")
                if is_code_query
                else self.embedder.embed_query(embed_input)
            )
        except TypeError:
            embedding = self.embedder.embed_query(embed_input)

        try:
            rows = self.store.search(
                embedding,
                top_k=fetch_k,
                folders=folders,
                query_text=embed_input,
                collection_ids=collection_ids,
                favorite=favorite,
            )
        except TypeError:
            # shortcut: <legacy stores without the v3 filters>, <upgrade stores with the new search>
            rows = self.store.search(embedding, top_k=fetch_k, folders=folders)

        candidates: list[dict] = []
        for row in rows:
            candidates.append(
                {
                    "path": row["path"],
                    "title": row["title"],
                    "chunk_index": row["chunk_index"],
                    "score": float(row["score"]),
                    "text": row["text"],
                    "metadata": row.get("metadata"),
                    "document_id": row.get("document_id"),
                }
            )

        if include_notes:
            try:
                for note in self.store.search_notes(
                    embedding,
                    top_k=fetch_k,
                    folders=folders,
                    collection_ids=collection_ids,
                    favorite=favorite,
                ):
                    candidates.append(
                        {
                            "path": note["path"],
                            "title": note["title"],
                            "chunk_index": -1,
                            "score": float(note["score"]),
                            "text": note["text"],
                            "metadata": json.dumps({"kind": "note", "note_id": note["note_id"]}),
                            "document_id": note["document_id"],
                        }
                    )
            except (TypeError, AttributeError):
                # shortcut: <stores without note search>, <upgrade: any v3 store>
                pass

        if not candidates:
            return []

        if self.reranker is not None and rerank:
            reranked = self.reranker.rerank(query, candidates, top_k=top_k)
        else:
            reranked = sorted(candidates, key=lambda c: float(c["score"]), reverse=True)[:top_k]

        results: List[SearchResult] = []
        for r in reranked:
            metadata = json.loads(r["metadata"]) if r.get("metadata") else {}
            is_note = metadata.get("kind") == "note"
            results.append(
                SearchResult(
                    path=Path(r["path"]),
                    title=r["title"],
                    chunk_index=r["chunk_index"],
                    score=float(r["score"]),
                    text=r["text"],
                    metadata=metadata,
                    kind="note" if is_note else "chunk",
                    note_id=metadata.get("note_id") if is_note else None,
                    document_id=r.get("document_id"),
                )
            )
        return results
