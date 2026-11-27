"""FastAPI application backing the DocFinder web UI."""

from __future__ import annotations

import asyncio
import base64
import io
import json
import logging
import os
import queue
import sqlite3
import subprocess
import sys
import threading
import uuid
from contextlib import asynccontextmanager, nullcontext
from dataclasses import asdict
from pathlib import Path
from typing import Any, Callable, List

import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

from docfinder import __version__ as DOCFINDER_VERSION
from docfinder.config import AppConfig
from docfinder.embedding.encoder import (
    MODALITY_SPECS,
    EmbeddingConfig,
    EmbeddingModel,
    get_runtime_environment_info,
    ollama_tag_for_modalities,
)
from docfinder.index.indexer import Indexer
from docfinder.index.jobs import IndexJobQueue, run_index_event
from docfinder.index.reranker import Reranker
from docfinder.index.search import Searcher, SearchResult
from docfinder.index.storage import SQLiteVectorStore
from docfinder.index.watcher import FolderWatcher, WatchEvent, reconcile
from docfinder.ollama import (
    OllamaEmbedder,
    OllamaError,
    OllamaLLM,
    is_local_url,
    list_ollama_models,
)
from docfinder.rag.engine import RAGEngine
from docfinder.settings import load_settings, normalize_modalities
from docfinder.settings import save_settings as _save_settings
from docfinder.utils.files import (
    AUDIO_VIDEO_EXTENSIONS,
    CODE_EXTENSIONS,
    IMAGE_EXTENSIONS,
    TEXT_EXTENSIONS,
)
from docfinder.web import updater
from docfinder.web.frontend import router as frontend_router

LOGGER = logging.getLogger(__name__)

# ── Singleton EmbeddingModel ─────────────────────────────────────────────────
_embedder: EmbeddingModel | OllamaEmbedder | None = None
_embedder_lock = threading.Lock()


def _build_embedder_from_settings() -> EmbeddingModel | OllamaEmbedder:
    """Build the embedder from persisted settings (Ollama or local SentenceTransformer)."""
    settings = load_settings()
    modalities = tuple(normalize_modalities(settings.get("embedding_modalities")))
    if settings.get("embedding_backend") == "ollama" and settings.get("ollama_url"):
        ollama_model = settings.get("embedding_model") or ollama_tag_for_modalities(modalities)
        return OllamaEmbedder(
            settings["ollama_url"],
            ollama_model,
            api_key=settings.get("ollama_api_key") or "",
        )
    config = AppConfig()
    model_name = settings.get("embedding_model") or config.model_name
    return EmbeddingModel(EmbeddingConfig(model_name=model_name, modalities=modalities))


def _get_embedder() -> EmbeddingModel | OllamaEmbedder:
    """Return a cached EmbeddingModel, creating it on first call."""
    global _embedder
    if _embedder is None:
        with _embedder_lock:
            if _embedder is None:
                _embedder = _build_embedder_from_settings()
    return _embedder


def _preload_embedder() -> None:
    """Warm the embedding model in the background.

    Server startup (and the desktop window) must never block on a slow model
    download or load; a failed preload is retried lazily on first request.
    """
    try:
        _get_embedder()
    except Exception:
        LOGGER.exception("Embedding model preload failed - will retry on first use")


def _reset_embedder() -> None:
    """Drop the cached embedder so the next call rebuilds it from settings."""
    global _embedder
    with _embedder_lock:
        _embedder = None


# ── Singleton Reranker ────────────────────────────────────────────────────────
_reranker: Reranker | None = None
_reranker_lock = threading.Lock()


def _get_reranker() -> Reranker:
    """Return a cached Reranker, creating it on first call (lazy model load)."""
    global _reranker
    if _reranker is None:
        with _reranker_lock:
            if _reranker is None:
                _reranker = Reranker()
    return _reranker


# ── Async indexing job registry ───────────────────────────────────────────────
_index_jobs: dict[str, dict] = {}
# ponytail: one in-process write lock; per-DB locks if multi-DB throughput matters.
_db_write_lock = threading.Lock()

# ── GUI callback registry (set by the desktop GUI layer, not used in web mode) ─
_spotlight_hide_callback: object = None  # callable | None
_is_gui_mode: bool = False


def register_spotlight_hide_callback(callback: object) -> None:
    """Register a callable that hides the spotlight panel (called by gui.py)."""
    global _spotlight_hide_callback
    _spotlight_hide_callback = callback


def set_gui_mode(enabled: bool = True) -> None:
    """Mark the app as running inside the desktop GUI (pywebview)."""
    global _is_gui_mode
    _is_gui_mode = enabled


def _notify_indexing_done(result: dict[str, Any] | None, *, error: str | None = None) -> None:
    """Send a native notification when indexing completes (GUI mode only)."""
    if not _is_gui_mode:
        return

    from docfinder.utils.notify import send_notification

    if error:
        send_notification("DocFinder", f"Indexing failed: {error}")
    elif result:
        inserted = result.get("inserted", 0)
        updated = result.get("updated", 0)
        skipped = result.get("skipped", 0)
        total = inserted + updated + skipped
        send_notification("DocFinder", f"Indexing complete: {total} documents processed.")


def _preload_reranker() -> None:
    """Pre-load the reranker model (singleton + ensure weights are downloaded)."""
    reranker = _get_reranker()
    reranker._ensure_model()


@asynccontextmanager
async def lifespan(app: FastAPI):
    logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(message)s")
    # Pre-load the embedder in the background so the server starts (and the
    # desktop window opens) without waiting for the model download/load.
    threading.Thread(target=_preload_embedder, daemon=True).start()
    # Watched-folder sync: start the observer and catch up on offline changes.
    try:
        _start_sync()
        threading.Thread(target=_startup_reconcile, daemon=True).start()
    except Exception:  # pragma: no cover - defensive
        LOGGER.exception("failed to start folder sync")
    yield
    await asyncio.to_thread(_stop_sync)


app = FastAPI(title="DocFinder Web", version=DOCFINDER_VERSION, lifespan=lifespan)
app.include_router(frontend_router)


# ── Watched-folder sync ────────────────────────────────────────────────────

_EMBED_LOCK = threading.Lock()
_sync_store_lock = threading.Lock()
_sync_state: dict[str, Any] = {"watcher": None, "queue": None, "store": None}


def _sync_store() -> SQLiteVectorStore:
    if _sync_state["store"] is None:
        db_path = _resolve_db_path(None)
        embedder = _get_embedder()
        _sync_state["store"] = SQLiteVectorStore(db_path, dimension=embedder.dimension)
    return _sync_state["store"]


def _sync_runner(event) -> None:
    # shortcut: <one embedder shared by jobs and queries>, <serialize before sharing more>
    modalities = load_settings().get("embedding_modalities") or ["text"]
    with _EMBED_LOCK, _sync_store_lock:
        run_index_event(
            event,
            store=_sync_store(),
            embedder=_get_embedder(),
            modalities=modalities,
        )


def _start_sync() -> None:
    folders = load_settings().get("watched_folders") or []
    if not folders:
        return
    sync_queue = IndexJobQueue(_sync_runner)
    sync_queue.start()
    watcher = FolderWatcher(sync_queue.submit, debounce=2.0)
    watcher.start(folders)
    _sync_state.update(watcher=watcher, queue=sync_queue)
    LOGGER.info("watched-folder sync started for %s", folders)


def _stop_sync() -> None:
    watcher = _sync_state.get("watcher")
    sync_queue = _sync_state.get("queue")
    if watcher is not None:
        watcher.stop()
    if sync_queue is not None:
        sync_queue.stop(join=True)
    store = _sync_state.get("store")
    if store is not None:
        with _sync_store_lock:
            store.close()
    _sync_state.update(watcher=None, queue=None, store=None)


def _startup_reconcile() -> None:
    """Catch up on changes made while the app was closed."""
    try:
        folders = load_settings().get("watched_folders") or []
        if not folders:
            return
        if _sync_state.get("queue") is None:
            sync_queue = IndexJobQueue(_sync_runner)
            sync_queue.start()
            _sync_state["queue"] = sync_queue
        store = _sync_store()
        count = reconcile(folders, store, on_event=lambda ev: _sync_state["queue"].submit(ev))
        LOGGER.info("startup reconcile queued %d events", count)
    except Exception:  # pragma: no cover - defensive
        LOGGER.exception("startup reconcile failed")


class SyncFoldersPayload(BaseModel):
    add: List[str] = []
    remove: List[str] = []


@app.get("/sync/status")
async def sync_status() -> dict:
    """Watched folders plus pending job count for the sync card."""
    settings = load_settings()
    sync_queue = _sync_state.get("queue")
    return {
        "watched_folders": settings.get("watched_folders", []),
        "pending": sync_queue.pending if sync_queue else 0,
    }


@app.post("/sync/folders")
async def sync_folders(payload: SyncFoldersPayload) -> dict:
    """Add or remove watched folders; restarts the observer on success."""
    add = [a.strip() for a in payload.add if a and a.strip()]
    remove = {r.strip() for r in payload.remove if r and r.strip()}

    validated: List[Path] = []
    if add:
        validated = _validate_paths(add)  # 400/403/404 on bad input

    settings = load_settings()
    folders = [f for f in settings.get("watched_folders", []) if str(f).strip() not in remove]
    for folder in validated:
        if str(folder) not in folders:
            folders.append(str(folder))
    settings["watched_folders"] = folders
    _save_settings(settings)

    _stop_sync()
    _start_sync()
    return {"watched_folders": folders}


@app.post("/sync/reconcile")
def sync_reconcile() -> dict:
    """Manually catch up watched folders; returns queued event count."""
    folders = load_settings().get("watched_folders") or []
    if not folders:
        return {"events": 0}
    if _sync_state.get("queue") is None:
        sync_queue = IndexJobQueue(_sync_runner)
        sync_queue.start()
        _sync_state["queue"] = sync_queue
    store = _sync_store()
    count = reconcile(folders, store, on_event=lambda ev: _sync_state["queue"].submit(ev))
    return {"events": count}


# ── Organization: collections, favorites, saved searches ──────────────────


class CollectionPayload(BaseModel):
    name: str
    db: Path | None = None


class CollectionDocsPayload(BaseModel):
    document_ids: List[int]
    db: Path | None = None


class FavoritePayload(BaseModel):
    favorite: bool
    db: Path | None = None


class SavedSearchPayload(BaseModel):
    name: str
    query: str
    folders: List[str] = []
    db: Path | None = None


class NotePayload(BaseModel):
    text: str
    source: str = "manual"
    prompt: str | None = None
    db: Path | None = None


class NoteUpdatePayload(BaseModel):
    text: str
    db: Path | None = None


class GenerateNotePayload(BaseModel):
    document_id: int
    prompt: str
    page: int | None = None
    db: Path | None = None


def _open_org_store(db: Path | None) -> SQLiteVectorStore:
    resolved_db = _resolve_db_path(db)
    if not resolved_db.exists():
        raise HTTPException(status_code=404, detail="Database not found")
    return SQLiteVectorStore(resolved_db, dimension=0)


def _embed_note(text: str) -> bytes:
    embedder = _get_embedder()
    with _EMBED_LOCK:
        vectors = embedder.embed([text])
    vector = np.asarray(vectors, dtype="float32")[0]
    return vector.tobytes()


@app.get("/collections")
async def collections_list(db: Path | None = None) -> dict:
    store = _open_org_store(db)
    try:
        return {"collections": store.list_collections()}
    finally:
        store.close()


@app.post("/collections")
async def collections_create(payload: CollectionPayload) -> dict:
    name = payload.name.strip()
    if not name:
        raise HTTPException(status_code=400, detail="Empty collection name")
    store = _open_org_store(payload.db)
    try:
        try:
            with store.transaction():
                cid = store.add_collection(name)
        except ValueError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        return {"id": cid, "name": name}
    finally:
        store.close()


@app.patch("/collections/{collection_id}")
async def collections_rename(collection_id: int, payload: CollectionPayload) -> dict:
    store = _open_org_store(payload.db)
    try:
        with store.transaction():
            renamed = store.rename_collection(collection_id, payload.name.strip())
        if not renamed:
            raise HTTPException(status_code=404, detail="Collection not found")
        return {"id": collection_id, "name": payload.name.strip()}
    finally:
        store.close()


@app.delete("/collections/{collection_id}")
async def collections_delete(collection_id: int, db: Path | None = None) -> dict:
    store = _open_org_store(db)
    try:
        with store.transaction():
            deleted = store.delete_collection(collection_id)
        if not deleted:
            raise HTTPException(status_code=404, detail="Collection not found")
        return {"deleted": True}
    finally:
        store.close()


@app.post("/collections/{collection_id}/documents")
async def collections_assign(collection_id: int, payload: CollectionDocsPayload) -> dict:
    store = _open_org_store(payload.db)
    try:
        if not store.connection.execute(
            "SELECT id FROM collections WHERE id = ?", (collection_id,)
        ).fetchone():
            raise HTTPException(status_code=404, detail="Collection not found")
        with store.transaction():
            for doc_id in payload.document_ids:
                current = [c["id"] for c in store.get_document_collections(doc_id)]
                if collection_id not in current:
                    current.append(collection_id)
                store.set_document_collections(doc_id, current)
        return {"collection_id": collection_id, "document_ids": payload.document_ids}
    finally:
        store.close()


@app.delete("/collections/{collection_id}/documents/{document_id}")
async def collections_unassign(
    collection_id: int, document_id: int, db: Path | None = None
) -> dict:
    store = _open_org_store(db)
    try:
        with store.transaction():
            current = [c["id"] for c in store.get_document_collections(document_id)]
            if collection_id in current:
                current.remove(collection_id)
                store.set_document_collections(document_id, current)
        return {"collection_id": collection_id, "document_id": document_id}
    finally:
        store.close()


@app.post("/documents/{document_id}/favorite")
async def documents_favorite(document_id: int, payload: FavoritePayload) -> dict:
    store = _open_org_store(payload.db)
    try:
        row = store.connection.execute(
            "SELECT id FROM documents WHERE id = ?", (document_id,)
        ).fetchone()
        if row is None:
            raise HTTPException(status_code=404, detail="Document not found")
        with store.transaction():
            store.set_favorite(document_id, payload.favorite)
        return {"id": document_id, "favorite": payload.favorite}
    finally:
        store.close()


@app.get("/saved-searches")
async def saved_searches_list(db: Path | None = None) -> dict:
    store = _open_org_store(db)
    try:
        return {"searches": store.list_searches()}
    finally:
        store.close()


@app.post("/saved-searches")
async def saved_searches_create(payload: SavedSearchPayload) -> dict:
    store = _open_org_store(payload.db)
    try:
        with store.transaction():
            sid = store.save_search(
                payload.name.strip(), payload.query.strip(), folders=payload.folders or None
            )
        return {"id": sid}
    finally:
        store.close()


@app.delete("/saved-searches/{search_id}")
async def saved_searches_delete(search_id: int, db: Path | None = None) -> dict:
    store = _open_org_store(db)
    try:
        with store.transaction():
            deleted = store.delete_search(search_id)
        if not deleted:
            raise HTTPException(status_code=404, detail="Saved search not found")
        return {"deleted": True}
    finally:
        store.close()


# ── Notes (post-its) ───────────────────────────────────────────────────────


@app.get("/documents/{document_id}/notes")
async def notes_list(document_id: int, db: Path | None = None) -> dict:
    store = _open_org_store(db)
    try:
        return {"notes": store.list_notes(document_id)}
    finally:
        store.close()


@app.post("/documents/{document_id}/notes")
def notes_create(document_id: int, payload: NotePayload) -> dict:
    text = payload.text.strip()
    if not text:
        raise HTTPException(status_code=400, detail="Empty note text")
    store = _open_org_store(payload.db)
    try:
        row = store.connection.execute(
            "SELECT id FROM documents WHERE id = ?", (document_id,)
        ).fetchone()
        if row is None:
            raise HTTPException(status_code=404, detail="Document not found")
        embedding = _embed_note(text)
        with store.transaction():
            note_id = store.add_note(
                document_id,
                text,
                source=payload.source,
                prompt=payload.prompt,
                embedding=embedding,
            )
        return {"id": note_id}
    finally:
        store.close()


@app.patch("/notes/{note_id}")
def notes_update(note_id: int, payload: NoteUpdatePayload) -> dict:
    text = payload.text.strip()
    if not text:
        raise HTTPException(status_code=400, detail="Empty note text")
    store = _open_org_store(payload.db)
    try:
        embedding = _embed_note(text)
        with store.transaction():
            updated = store.update_note(note_id, text, embedding=embedding)
        if not updated:
            raise HTTPException(status_code=404, detail="Note not found")
        return {"id": note_id, "text": text}
    finally:
        store.close()


@app.delete("/notes/{note_id}")
async def notes_delete(note_id: int, db: Path | None = None) -> dict:
    store = _open_org_store(db)
    try:
        with store.transaction():
            deleted = store.delete_note(note_id)
        if not deleted:
            raise HTTPException(status_code=404, detail="Note not found")
        return {"deleted": True}
    finally:
        store.close()


@app.post("/notes/generate")
def notes_generate(payload: GenerateNotePayload) -> dict:
    """Draft a note with the local LLM. Never saves: the user reviews first."""
    if _rag_llm is None:
        raise HTTPException(
            status_code=503,
            detail="RAG model not loaded. Enable AI Chat in Settings and download a model first.",
        )
    prompt = payload.prompt.strip()
    if not prompt:
        raise HTTPException(status_code=400, detail="Empty prompt")

    store = _open_org_store(payload.db)
    try:
        doc_row = store.connection.execute(
            "SELECT id, privacy FROM documents WHERE id = ?", (payload.document_id,)
        ).fetchone()
        if doc_row is None:
            raise HTTPException(status_code=404, detail="Document not found")
        if (
            doc_row["privacy"]
            and isinstance(_rag_llm, OllamaLLM)
            and not is_local_url(_rag_llm.base_url)
        ):
            raise HTTPException(
                status_code=403,
                detail="This document is marked 100% privacy - note generation "
                "requires a local or localhost LLM",
            )

        n_ctx = getattr(_rag_llm, "n_ctx", 4096)
        budget = max((n_ctx - 800) * 4, 1000)
        if payload.page is not None:
            context_chunks = store.get_context_by_page(
                payload.document_id, payload.page, max_chars=budget
            )
        else:
            context_chunks = []
            total = 0
            rows = store.connection.execute(
                "SELECT text FROM chunks WHERE document_id = ? ORDER BY chunk_index",
                (payload.document_id,),
            ).fetchall()
            for row in rows:
                if total + len(row["text"]) > budget:
                    remaining = budget - total
                    if remaining > 100:
                        context_chunks.append({"text": row["text"][:remaining]})
                    break
                context_chunks.append({"text": row["text"]})
                total += len(row["text"])
        if not context_chunks:
            raise HTTPException(status_code=404, detail="No chunks found for this document")
        context = "\n\n".join(c["text"] for c in context_chunks)
    finally:
        store.close()

    messages = [
        {
            "role": "system",
            "content": (
                "You write short memory notes about documents. Use ONLY the passage "
                "provided. Reply with the note alone (max 60 words), no preamble, "
                "in the same language as the user's prompt."
            ),
        },
        {"role": "user", "content": f"Passage:\n{context}\n\nPrompt: {prompt}"},
    ]
    draft = _rag_llm.chat(messages, max_tokens=200, temperature=0.2)
    return {"draft": draft.strip()[:400]}


class SearchPayload(BaseModel):
    query: str
    db: Path | None = None
    top_k: int = 10
    folders: List[str] = []
    collection_ids: List[int] = []
    favorite: bool | None = None
    include_notes: bool = False


class OpenRequest(BaseModel):
    path: Path
    reveal: bool = False
    page: int | None = None
    line: int | None = None
    start_sec: float | None = None


class DeleteDocumentRequest(BaseModel):
    doc_id: int | None = None
    path: str | None = None


class IndexPayload(BaseModel):
    paths: List[str]
    db: str | None = None
    model: str | None = None
    chunk_chars: int | None = None
    overlap: int | None = None
    exclude_paths: List[str] = []
    privacy: bool = False
    enable_modalities: List[str] | None = None


class RAGPayload(BaseModel):
    question: str
    document_path: str
    chunk_index: int
    db: Path | None = None


class SettingsPayload(BaseModel):
    hotkey: str | None = None
    hotkey_enabled: bool | None = None
    rag_enabled: bool | None = None
    rag_model: str | None = None
    embedding_backend: str | None = None
    embedding_model: str | None = None
    embedding_modalities: List[str] | None = None
    ollama_url: str | None = None
    ollama_api_key: str | None = None
    llm_backend: str | None = None
    llm_model: str | None = None
    theme: str | None = None


class OllamaModelsPayload(BaseModel):
    url: str | None = None
    api_key: str | None = None


_EMBEDDER_RESET_KEYS = (
    "embedding_backend",
    "embedding_model",
    "embedding_modalities",
    "ollama_url",
    "ollama_api_key",
)
_LLM_RESET_KEYS = ("llm_backend", "llm_model", "rag_model", "ollama_url", "ollama_api_key")


def _resolve_db_path(db: Path | None) -> Path:
    config = AppConfig(db_path=db if db is not None else AppConfig().db_path)
    return config.resolve_db_path(Path.cwd())


def _ensure_db_parent(db_path: Path) -> None:
    db_path.parent.mkdir(parents=True, exist_ok=True)


def _write_store(db_path: Path, dimension: int, operation: Callable) -> Any:
    with _db_write_lock:
        store = SQLiteVectorStore(db_path, dimension=dimension)
        try:
            return operation(store)
        finally:
            store.close()


@app.post("/search")
async def search_documents(payload: SearchPayload) -> dict[str, List[SearchResult]]:
    query = payload.query.strip()
    if not query:
        raise HTTPException(status_code=400, detail="Empty query")

    top_k = max(1, min(payload.top_k, 50))

    resolved_db = _resolve_db_path(payload.db)
    if not resolved_db.exists():
        raise HTTPException(
            status_code=404,
            detail=f"Database not found at {resolved_db}. "
            "Please index some documents first using the 'Index folder or PDF' section above.",
        )

    embedder = _get_embedder()
    reranker = _get_reranker()
    store = SQLiteVectorStore(resolved_db, dimension=embedder.dimension)
    searcher = Searcher(embedder, store, reranker=reranker)
    folders = [f.strip() for f in payload.folders if f and f.strip()]
    try:
        with _EMBED_LOCK:
            results = searcher.search(
                query,
                top_k=top_k,
                folders=folders if folders else None,
                collection_ids=payload.collection_ids or None,
                favorite=payload.favorite,
                include_notes=payload.include_notes,
            )
    except ValueError as exc:
        # e.g. index built with a different embedding model - tell the user
        # instead of leaking a raw 500.
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    finally:
        store.close()
    return {"results": results}


@app.get("/search/folders")
async def search_folders(db: Path | None = None) -> dict[str, Any]:
    """Return currently indexed directories for search-time filtering."""
    resolved_db = _resolve_db_path(db)
    if not resolved_db.exists():
        return {"folders": []}

    store = SQLiteVectorStore(resolved_db, dimension=0)
    try:
        folders = store.list_indexed_directories()
    finally:
        store.close()

    return {"folders": folders}


# ── RAG singleton + download progress ─────────────────────────────────────
_rag_llm: Any = None
_rag_llm_lock = threading.Lock()
_rag_download: dict[str, Any] = {
    "status": "idle",  # idle | downloading | loading | ready | error
    "downloaded_bytes": 0,
    "total_bytes": 0,
    "error": None,
}


def _load_rag_llm(model_name: str | None = None) -> None:
    """Download (if needed) and load the RAG LLM.  Updates _rag_download state.

    Uses a remote Ollama LLM when configured in settings, otherwise the
    local llama.cpp GGUF pipeline.
    """
    global _rag_llm
    settings = load_settings()
    ollama_llm = (
        settings.get("llm_backend") == "ollama"
        and bool(settings.get("llm_model"))
        and bool(settings.get("ollama_url"))
    )
    if ollama_llm:
        _rag_download["status"] = "loading"
        _rag_download["error"] = None
        try:
            list_ollama_models(settings["ollama_url"], api_key=settings.get("ollama_api_key") or "")
        except OllamaError as exc:
            _rag_download["status"] = "error"
            _rag_download["error"] = str(exc)
            return
        _rag_llm = OllamaLLM(
            settings["ollama_url"],
            settings["llm_model"],
            api_key=settings.get("ollama_api_key") or "",
        )
        _rag_download["status"] = "ready"
        return

    from docfinder.rag.llm import _DEFAULT_MODELS_DIR, MODEL_TIERS, LocalLLM, ModelSpec

    # Pick the requested model or auto-select
    spec: ModelSpec | None = None
    if model_name is None:
        model_name = settings.get("rag_model") or None
    if model_name:
        for t in MODEL_TIERS:
            if t.name == model_name:
                spec = t
                break
    if spec is None:
        from docfinder.rag.llm import select_model

        spec = select_model()

    dest_dir = _DEFAULT_MODELS_DIR
    local_path = dest_dir / spec.filename

    if not local_path.exists():
        _rag_download["status"] = "downloading"
        _rag_download["downloaded_bytes"] = 0
        _rag_download["total_bytes"] = 0
        _rag_download["error"] = None

        from huggingface_hub import hf_hub_download
        from huggingface_hub.utils.tqdm import tqdm as HfTqdm

        # Monkey-patch the HF tqdm class to capture download progress
        _orig_init = HfTqdm.__init__
        _orig_update = HfTqdm.update
        outer = _rag_download

        def _patched_init(self, *a, **kw):
            _orig_init(self, *a, **kw)
            if self.total:
                outer["total_bytes"] = int(self.total)

        def _patched_update(self, n=1):
            _orig_update(self, n)
            outer["downloaded_bytes"] = int(self.n)

        HfTqdm.__init__ = _patched_init
        HfTqdm.update = _patched_update
        try:
            hf_hub_download(
                repo_id=spec.repo_id,
                filename=spec.filename,
                local_dir=str(dest_dir),
            )
        finally:
            HfTqdm.__init__ = _orig_init
            HfTqdm.update = _orig_update

    _rag_download["status"] = "loading"
    _rag_llm = LocalLLM(local_path, n_ctx=spec.ctx_size)
    _rag_download["status"] = "ready"


def _schedule_rag_load(model_name: str | None = None) -> None:
    """Load the selected chat model in the background."""
    _rag_download["status"] = "downloading"
    _rag_download["error"] = None

    async def _run() -> None:
        try:
            await asyncio.to_thread(_load_rag_llm, model_name)
        except Exception as exc:
            LOGGER.exception("RAG model download/load failed: %s", exc)
            _rag_download["status"] = "error"
            _rag_download["error"] = str(exc)

    asyncio.create_task(_run())


@app.get("/rag/models")
async def rag_models() -> dict:
    """Return available model tiers with a recommended flag."""
    from docfinder.rag.llm import _DEFAULT_MODELS_DIR, MODEL_TIERS, select_model

    recommended = select_model()
    total_ram = await asyncio.to_thread(_get_total_ram_for_rag)

    models = []
    for spec in MODEL_TIERS:
        local_path = _DEFAULT_MODELS_DIR / spec.filename
        models.append(
            {
                "name": spec.name,
                "filename": spec.filename,
                "ram_min_mb": spec.ram_min_mb,
                "recommended": spec.name == recommended.name,
                "downloaded": local_path.exists(),
                "size_label": _format_size_label(spec),
            }
        )
    return {"models": models, "total_ram_mb": total_ram}


def _get_total_ram_for_rag() -> int:
    from docfinder.rag.llm import _get_total_ram_mb

    return _get_total_ram_mb()


def _format_size_label(spec) -> str:
    """Return a human-readable approximate download size."""
    sizes = {
        "Qwen3.5-9B": "~5.7 GB",
        "Qwen3.5-4B": "~2.7 GB",
        "Qwen3.5-2B": "~1.3 GB",
    }
    return sizes.get(spec.name, "unknown")


@app.post("/rag/download")
async def rag_download(model_name: str | None = None) -> dict:
    """Start downloading and loading the RAG model in background."""
    if _rag_download["status"] in ("downloading", "loading"):
        return {"status": "already_running"}

    # Read user preference from settings
    settings = load_settings()
    chosen = model_name or settings.get("rag_model")
    _schedule_rag_load(chosen)
    return {"status": "started"}


@app.get("/rag/download/status")
async def rag_download_status() -> dict:
    """Poll download / load progress."""
    return dict(_rag_download)


@app.post("/rag/chat")
async def rag_chat(payload: RAGPayload) -> dict:
    """Answer a question using RAG over the context window of a specific chunk."""
    question = payload.question.strip()
    if not question:
        raise HTTPException(status_code=400, detail="Empty question")

    if _rag_llm is None:
        raise HTTPException(
            status_code=503,
            detail="RAG model not loaded. Enable AI Chat in Settings and download a model first.",
        )

    resolved_db = _resolve_db_path(payload.db)
    if not resolved_db.exists():
        raise HTTPException(status_code=404, detail="Database not found")

    embedder = _get_embedder()
    store = SQLiteVectorStore(resolved_db, dimension=embedder.dimension)
    try:
        # Look up document_id
        row = store.connection.execute(
            "SELECT id, privacy FROM documents WHERE REPLACE(path, '\\', '/') = ?",
            (payload.document_path.replace("\\", "/"),),
        ).fetchone()
        if row is None:
            raise HTTPException(status_code=404, detail="Document not found in index")
        doc_id = row["id"]

        if (
            row["privacy"]
            and isinstance(_rag_llm, OllamaLLM)
            and not is_local_url(_rag_llm.base_url)
        ):
            raise HTTPException(
                status_code=403,
                detail="This document was indexed in 100% privacy mode - "
                "chat requires a local or localhost LLM",
            )

        # Get context: try page-based first, fall back to fixed window
        import json as _json

        max_tokens_for_context = _rag_llm.n_ctx - 800  # reserve ~800 tokens for prompt overhead
        max_chars = max(max_tokens_for_context * 4, 1000)  # ~4 chars per token

        # Find the page of the clicked chunk
        chunk_row = store.connection.execute(
            "SELECT metadata FROM chunks WHERE document_id = ? AND chunk_index = ?",
            (doc_id, payload.chunk_index),
        ).fetchone()
        chunk_meta = (
            _json.loads(chunk_row["metadata"]) if chunk_row and chunk_row["metadata"] else {}
        )
        center_page = chunk_meta.get("page") if chunk_row else None

        if center_page is not None:
            # Page-based context: same page + expand to adjacent pages
            context_chunks = store.get_context_by_page(doc_id, center_page, max_chars=max_chars)
        else:
            # Fallback for old indexes without page metadata
            context_chunks = store.get_context_window(doc_id, payload.chunk_index, window_size=10)

        if not context_chunks:
            raise HTTPException(status_code=404, detail="No chunks found for this document")

        # Assemble context text respecting the token budget
        parts = []
        total = 0
        for c in context_chunks:
            text = c["text"]
            if total + len(text) > max_chars:
                remaining = max_chars - total
                if remaining > 100:
                    parts.append(text[:remaining] + " [...]")
                break
            parts.append(text)
            total += len(text)
        context_text = "\n\n".join(parts)

        # Generate answer
        system_prompt = (
            "You are a helpful assistant that answers questions based on the provided document "
            "context. Use ONLY the information from the context below. "
            "If the context does not contain enough information, say so clearly. "
            "Answer in the same language as the user's question."
        )
        messages = [
            {"role": "system", "content": system_prompt},
            {
                "role": "user",
                "content": f"Context:\n{context_text}\n\nQuestion: {question}",
            },
        ]
        try:
            answer = await asyncio.to_thread(
                _rag_llm.chat, messages, max_tokens=1024, temperature=0.2
            )
        except Exception as exc:
            LOGGER.exception("RAG LLM chat failed")
            raise HTTPException(
                status_code=502,
                detail=f"RAG model failed to generate a response: {exc}",
            )
    finally:
        store.close()

    return {"answer": answer, "context_chunks_used": len(context_chunks)}


class AskPayload(BaseModel):
    question: str
    db: Path | None = None
    folders: List[str] = []
    collection_ids: List[int] = []
    favorite: bool | None = None
    include_notes: bool = True
    top_k: int = 8
    max_per_doc: int = 2


def _ask_engine(resolved_db: Path) -> tuple[SQLiteVectorStore, RAGEngine]:
    """Open a store and wire a RAGEngine against the app singletons."""
    embedder = _get_embedder()
    reranker = _get_reranker()
    store = SQLiteVectorStore(resolved_db, dimension=embedder.dimension)
    searcher = Searcher(embedder, store, reranker=reranker)
    return store, RAGEngine(searcher, store, _rag_llm)


def _ask_privacy_blocked(store: SQLiteVectorStore, payload: AskPayload) -> bool:
    """A remote Ollama LLM must not read privacy-marked documents in scope."""
    if not (isinstance(_rag_llm, OllamaLLM) and not is_local_url(_rag_llm.base_url)):
        return False

    sql = "SELECT COUNT(*) AS n FROM documents d WHERE d.privacy = 1"
    params: list[Any] = []
    conditions: list[str] = []

    folders = [f.strip() for f in payload.folders if f and f.strip()]
    if folders:
        clauses = []
        for folder in folders:
            norm = store._normalize_folder(folder)
            clauses.append("(REPLACE(d.path, '\\', '/') = ? OR REPLACE(d.path, '\\', '/') LIKE ?)")
            params.extend([norm, norm + "/%"])
        conditions.append("(" + " OR ".join(clauses) + ")")

    if payload.collection_ids:
        placeholders = ",".join("?" for _ in payload.collection_ids)
        conditions.append(
            "d.id IN (SELECT document_id FROM document_collections"
            f" WHERE collection_id IN ({placeholders}))"
        )
        params.extend(payload.collection_ids)

    if payload.favorite is not None:
        conditions.append("d.favorite = ?")
        params.append(int(payload.favorite))

    if conditions:
        sql += " AND " + " AND ".join(conditions)
    row = store.connection.execute(sql, params).fetchone()
    return row["n"] > 0


def _prepared_privacy_blocked(store: SQLiteVectorStore, prepared) -> bool:
    """Defense in depth: never send a retrieved privacy doc to a remote LLM."""
    if not (isinstance(_rag_llm, OllamaLLM) and not is_local_url(_rag_llm.base_url)):
        return False
    doc_ids = {
        citation.document_id
        for citation, _ in prepared.contexts
        if citation.document_id is not None and citation.document_id >= 0
    }
    if not doc_ids:
        return False
    placeholders = ",".join("?" for _ in doc_ids)
    row = store.connection.execute(
        f"SELECT COUNT(*) AS n FROM documents WHERE privacy = 1 AND id IN ({placeholders})",
        list(doc_ids),
    ).fetchone()
    return row["n"] > 0


def _ask_validate(payload: AskPayload) -> Path:
    """Shared guards for /rag/ask and /rag/ask/stream."""
    if not payload.question.strip():
        raise HTTPException(status_code=400, detail="Empty question")
    if _rag_llm is None:
        raise HTTPException(
            status_code=503,
            detail="RAG model not loaded. Enable AI Chat in Settings and download a model first.",
        )
    resolved_db = _resolve_db_path(payload.db)
    if not resolved_db.exists():
        raise HTTPException(status_code=404, detail="Database not found")
    return resolved_db


@app.post("/rag/ask")
async def rag_ask(payload: AskPayload) -> dict:
    """Answer one question across the library, citing numbered passages."""
    resolved_db = _ask_validate(payload)
    store, engine = _ask_engine(resolved_db)
    try:
        if _ask_privacy_blocked(store, payload):
            raise HTTPException(
                status_code=403,
                detail=(
                    "The search scope includes 100% privacy documents - "
                    "chat requires a local or localhost LLM"
                ),
            )
        with _EMBED_LOCK:
            prepared = await asyncio.to_thread(
                engine.prepare,
                payload.question.strip(),
                top_k=max(1, min(payload.top_k, 20)),
                max_per_doc=max(1, min(payload.max_per_doc, 5)),
                folders=[f.strip() for f in payload.folders if f and f.strip()] or None,
                collection_ids=payload.collection_ids or None,
                favorite=payload.favorite,
                include_notes=payload.include_notes,
            )
        if _prepared_privacy_blocked(store, prepared):
            raise HTTPException(
                status_code=403,
                detail=(
                    "The retrieved context includes 100% privacy documents - "
                    "chat requires a local or localhost LLM"
                ),
            )
        answer_text = await asyncio.to_thread(engine.generate, prepared)
    except ValueError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    finally:
        store.close()

    return {
        "answer": answer_text,
        "sources": [asdict(c) for c, _ in prepared.contexts],
        "candidates": prepared.candidates,
        "passages": len(prepared.contexts),
        "confident": prepared.confident,
    }


@app.post("/rag/ask/stream")
async def rag_ask_stream(payload: AskPayload):
    """SSE stream for a cited answer: status → sources → tokens → done."""
    resolved_db = _ask_validate(payload)
    store, engine = _ask_engine(resolved_db)
    if _ask_privacy_blocked(store, payload):
        store.close()
        raise HTTPException(
            status_code=403,
            detail=(
                "The search scope includes 100% privacy documents - "
                "chat requires a local or localhost LLM"
            ),
        )

    events: "queue.Queue" = queue.Queue()

    def _sse(obj: dict) -> str:
        return f"data: {json.dumps(obj, ensure_ascii=False)}\n\n"

    def _work() -> None:
        try:
            with _EMBED_LOCK:
                prepared = engine.prepare(
                    payload.question.strip(),
                    top_k=max(1, min(payload.top_k, 20)),
                    max_per_doc=max(1, min(payload.max_per_doc, 5)),
                    folders=[f.strip() for f in payload.folders if f and f.strip()] or None,
                    collection_ids=payload.collection_ids or None,
                    favorite=payload.favorite,
                    include_notes=payload.include_notes,
                )
            if _prepared_privacy_blocked(store, prepared):
                events.put(
                    {
                        "type": "error",
                        "detail": "The retrieved context includes 100% privacy "
                        "documents - chat requires a local or localhost LLM",
                    }
                )
                return
            sources = [asdict(c) for c, _ in prepared.contexts]
            events.put({"type": "status", "state": "reading"})
            events.put(
                {
                    "type": "sources",
                    "sources": sources,
                    "candidates": prepared.candidates,
                    "confident": prepared.confident,
                }
            )
            events.put({"type": "status", "state": "writing"})
            answer = engine.generate(
                prepared,
                stream=True,
                on_token=lambda token: events.put({"type": "token", "text": token}),
            )
            events.put(
                {
                    "type": "done",
                    "answer": answer,
                    "sources": sources,
                    "candidates": prepared.candidates,
                    "confident": prepared.confident,
                }
            )
        except Exception as exc:  # pragma: no cover - defensive
            LOGGER.exception("rag ask stream failed")
            events.put({"type": "error", "detail": str(exc)})
        finally:
            events.put(None)
            store.close()

    async def _event_stream():
        yield _sse({"type": "status", "state": "searching"})
        worker = threading.Thread(target=_work, daemon=True)
        worker.start()
        while True:
            item = await asyncio.to_thread(events.get)
            if item is None:
                break
            yield _sse(item)

    return StreamingResponse(_event_stream(), media_type="text/event-stream")


_AUDIO_EXTS = frozenset({".wav", ".mp3", ".m4a", ".flac", ".ogg"})
_PREVIEW_TEXT_PREVIEW_CHARS = 200_000


def _preview_kind(suffix: str, metadata: dict) -> str:
    if suffix == ".pdf":
        return "pdf"
    if suffix in IMAGE_EXTENSIONS:
        return "image"
    if suffix in AUDIO_VIDEO_EXTENSIONS:
        return "audio" if suffix in _AUDIO_EXTS else "video"
    if suffix in (TEXT_EXTENSIONS | CODE_EXTENSIONS):
        return "text"
    return "office"


@app.get("/preview/media/{document_id}")
def preview_media(document_id: int, db: Path | None = None):
    """Serve the raw file of a document, resolved only via the database."""
    from fastapi.responses import FileResponse

    resolved_db = _resolve_db_path(db)
    if not resolved_db.exists():
        raise HTTPException(status_code=404, detail="Database not found")

    store = SQLiteVectorStore(resolved_db, dimension=0)
    try:
        row = store.connection.execute(
            "SELECT path FROM documents WHERE id = ?", (document_id,)
        ).fetchone()
    finally:
        store.close()
    if row is None:
        raise HTTPException(status_code=404, detail="Document not found")

    path = Path(row["path"])
    if not path.is_file():
        raise HTTPException(status_code=404, detail=f"File not found on disk: {path}")
    return FileResponse(path)


@app.get("/preview/{document_id}/{chunk_index}")
def preview_chunk(document_id: int, chunk_index: int, db: Path | None = None) -> dict:
    """Render one chunk of a document for the preview drawer.

    The file path is resolved ONLY from the database row (never from the
    request), so this endpoint can never read arbitrary files.
    """
    import fitz

    from docfinder.ingestion.pdf_loader import render_pdf_page_image

    resolved_db = _resolve_db_path(db)
    if not resolved_db.exists():
        raise HTTPException(status_code=404, detail="Database not found")

    store = SQLiteVectorStore(resolved_db, dimension=0)
    try:
        doc_row = store.connection.execute(
            "SELECT id, path, title FROM documents WHERE id = ?", (document_id,)
        ).fetchone()
        if doc_row is None:
            raise HTTPException(status_code=404, detail="Document not found")
        chunk_row = store.connection.execute(
            "SELECT text, metadata FROM chunks WHERE document_id = ? AND chunk_index = ?",
            (document_id, chunk_index),
        ).fetchone()
        if chunk_row is None:
            raise HTTPException(status_code=404, detail="Chunk not found")
    finally:
        store.close()

    path = Path(doc_row["path"])
    if not path.is_file():
        raise HTTPException(status_code=404, detail=f"File not found on disk: {path}")

    text = chunk_row["text"] or ""
    metadata = json.loads(chunk_row["metadata"]) if chunk_row["metadata"] else {}
    kind = _preview_kind(path.suffix.lower(), metadata)

    out: dict[str, Any] = {
        "kind": kind,
        "title": doc_row["title"] or path.name,
        "path": str(path),
        "text": text,
    }

    if kind == "pdf":
        try:
            pdf = fitz.open(path)
        except Exception as exc:
            raise HTTPException(status_code=404, detail=f"Cannot open PDF: {exc}") from exc
        try:
            out["total_pages"] = pdf.page_count
            page_no = max(1, min(int(metadata.get("page") or 1), pdf.page_count))
            out["page"] = page_no
            page = pdf[page_no - 1]
            needle = " ".join(text[:120].split())
            highlights: list[list[float]] = []
            if needle:
                try:
                    for rect in (page.search_for(needle) or [])[:4]:
                        highlights.append(
                            [
                                round(rect.x0 / page.rect.width, 4),
                                round(rect.y0 / page.rect.height, 4),
                                round(rect.width / page.rect.width, 4),
                                round(rect.height / page.rect.height, 4),
                            ]
                        )
                except Exception:  # pragma: no cover - defensive
                    highlights = []
            out["highlights"] = highlights
            image = render_pdf_page_image(path, page_no, dpi=110)
            buf = io.BytesIO()
            image.save(buf, format="PNG")
            out["image"] = "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()
        finally:
            pdf.close()

    elif kind == "text":
        try:
            raw = path.read_text(encoding="utf-8", errors="replace")
        except OSError as exc:
            raise HTTPException(status_code=404, detail=f"Cannot read file: {exc}") from exc
        if len(raw) > _PREVIEW_TEXT_PREVIEW_CHARS:
            raw = raw[:_PREVIEW_TEXT_PREVIEW_CHARS]
        lines = raw.splitlines()
        line_start = metadata.get("line_start")
        line_end = metadata.get("line_end")
        if line_start is not None:
            start = max(1, int(line_start) - 8)
            end = min(len(lines), int(line_end or line_start) + 8)
        else:
            start = 1
            end = min(len(lines), 40)
        out["lines"] = {"start": start, "end": end}
        out["text"] = "\n".join(lines[start - 1 : end]) or raw[:400]

    elif kind in ("image", "audio", "video"):
        out["media_url"] = f"/preview/media/{document_id}"
        if metadata.get("start_sec") is not None:
            out["timestamp"] = float(metadata["start_sec"])

    return out


def _open_pdf_at_page(path: Path, page: int) -> bool:
    """Best-effort open a PDF at ``page`` (macOS Preview). Returns True on success."""
    if sys.platform != "darwin":
        return False
    try:
        subprocess.Popen(["/usr/bin/open", "-a", "Preview", str(path)])
        script = (
            "on run argv\n"
            "    set pageNum to item 1 of argv\n"
            '    tell application "System Events"\n'
            "        delay 0.6\n"
            '        keystroke "g" using {command down, option down}\n'
            "        delay 0.4\n"
            "        keystroke pageNum\n"
            "        delay 0.2\n"
            "        keystroke return\n"
            "    end tell\n"
            "end run\n"
        )
        subprocess.run(
            ["/usr/bin/osascript", "-", str(int(page))],
            input=script,
            capture_output=True,
            text=True,
            timeout=10,
        )
        return True
    except Exception as exc:  # pragma: no cover - defensive
        LOGGER.debug("Could not open PDF at page %s: %s", page, exc)
        return False


@app.post("/open")
async def open_document(payload: OpenRequest) -> dict[str, str]:
    path = payload.path.expanduser()
    if not path.exists():
        raise HTTPException(status_code=404, detail=f"File not found: {path}")

    try:
        if payload.reveal:
            if os.name == "posix":
                if sys.platform == "darwin":
                    subprocess.Popen(["open", "-R", str(path)])
                else:
                    subprocess.Popen(["xdg-open", str(path.parent)])
            else:
                normalized_path = os.path.normpath(str(path))
                if not Path(normalized_path).is_absolute():
                    normalized_path = os.path.abspath(normalized_path)
                subprocess.Popen(["explorer", f"/select,{normalized_path}"])
            return {"status": "ok"}

        if payload.line is not None and payload.line > 0:
            import shutil

            # Coerce to int to break taint flow from the request payload.
            try:
                line_no = int(payload.line)
            except (TypeError, ValueError):
                line_no = 0
            if line_no <= 0:
                line_no = None
            for editor_bin, flag in (("code", "-g"), ("cursor", "-g"), ("zed", None)):
                resolved_bin = shutil.which(editor_bin)
                if resolved_bin and line_no is not None:
                    target = f"{path}:{line_no}"
                    cmd = [resolved_bin, flag, target] if flag else [resolved_bin, target]
                    subprocess.Popen(cmd)  # lgtm[py/command-line-injection]
                    return {"status": "ok"}

        # Best-effort: open PDFs at the requested page (macOS Preview via
        # AppleScript). Falls through to a normal open on other platforms.
        if payload.page is not None and payload.page > 0 and payload.line is None:
            if _open_pdf_at_page(path, payload.page):
                return {"status": "ok"}

        if os.name == "posix":  # macOS/Linux
            opener = "open" if sys.platform == "darwin" else "xdg-open"
            subprocess.Popen([opener, str(path)])
        else:
            normalized_path = os.path.normpath(str(path))
            if not Path(normalized_path).is_absolute():
                normalized_path = os.path.abspath(normalized_path)
            os.startfile(normalized_path)  # type: ignore[attr-defined]
    except Exception as exc:  # pragma: no cover - defensive
        LOGGER.error("Unable to open %s: %s", path, exc)
        raise HTTPException(status_code=500, detail=str(exc))
    return {"status": "ok"}


@app.post("/gui/spotlight/hide", include_in_schema=False)
async def spotlight_hide() -> dict[str, str]:
    """Signal the native SpotlightPanel to hide (called by spotlight.html JS)."""
    cb = _spotlight_hide_callback
    if cb is not None:
        await asyncio.to_thread(cb)  # type: ignore[arg-type]
    return {"status": "ok"}


def _pick_folder_native() -> str | None:
    """Open a native OS folder picker dialog and return the selected path, or None."""
    if sys.platform == "darwin":
        script = (
            'POSIX path of (choose folder with prompt '
            '"Select a folder to index in DocFinder:")'
        )
        proc = subprocess.run(
            ["/usr/bin/osascript", "-e", script],
            capture_output=True,
            text=True,
            timeout=120,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            return proc.stdout.strip().rstrip("/")
        return None
    try:
        import tkinter as tk
        from tkinter import filedialog

        root = tk.Tk()
        root.withdraw()
        root.attributes("-topmost", True)
        chosen = filedialog.askdirectory(title="Select folder to index")
        root.destroy()
        return chosen or None
    except Exception:
        return None


@app.post("/index/pick-folder")
async def pick_index_folder() -> dict[str, str | None]:
    """Open a native folder picker from the local server (works in web & desktop modes)."""
    chosen = await asyncio.to_thread(_pick_folder_native)
    return {"path": chosen}


@app.get("/documents")
async def list_documents(db: Path | None = None) -> dict[str, Any]:
    """List all indexed documents in the database."""
    resolved_db = _resolve_db_path(db)
    if not resolved_db.exists():
        return {
            "documents": [],
            "stats": {"document_count": 0, "chunk_count": 0, "total_size_bytes": 0},
        }

    store = SQLiteVectorStore(resolved_db, dimension=0)
    try:
        documents = store.list_documents()
        collections_by_doc: dict[int, list[dict]] = {}
        for row in store.connection.execute(
            "SELECT dc.document_id, c.id, c.name FROM document_collections dc"
            " JOIN collections c ON c.id = dc.collection_id"
        ).fetchall():
            collections_by_doc.setdefault(int(row["document_id"]), []).append(
                {"id": int(row["id"]), "name": row["name"]}
            )
        note_counts = {
            int(row["document_id"]): int(row["n"])
            for row in store.connection.execute(
                "SELECT document_id, COUNT(*) AS n FROM document_notes GROUP BY document_id"
            ).fetchall()
        }
        for document in documents:
            document["collections"] = collections_by_doc.get(document["id"], [])
            document["note_count"] = note_counts.get(document["id"], 0)
        stats = store.get_stats()
    finally:
        store.close()

    return {"documents": documents, "stats": stats}


@app.delete("/documents/cleanup")
async def cleanup_missing_files(db: Path | None = None) -> dict[str, Any]:
    """Remove documents whose files no longer exist on disk."""
    resolved_db = _resolve_db_path(db)
    if not resolved_db.exists():
        raise HTTPException(status_code=404, detail="Database not found")

    removed_count = await asyncio.to_thread(
        _write_store,
        resolved_db,
        0,
        lambda store: store.remove_missing_files(),
    )

    return {"status": "ok", "removed_count": removed_count}


@app.delete("/documents/delete-all")
async def delete_all_documents(db: Path | None = None) -> dict[str, Any]:
    """Remove every indexed document and chunk (used before reindexing)."""
    resolved_db = _resolve_db_path(db)
    if not resolved_db.exists():
        raise HTTPException(status_code=404, detail="Database not found")

    removed = await asyncio.to_thread(_write_store, resolved_db, 0, lambda store: store.clear_all())

    return {"status": "ok", "removed": removed}


@app.delete("/documents/{doc_id}")
async def delete_document_by_id(doc_id: int, db: Path | None = None) -> dict[str, Any]:
    """Delete a document by its ID."""
    resolved_db = _resolve_db_path(db)
    if not resolved_db.exists():
        raise HTTPException(status_code=404, detail="Database not found")

    deleted = await asyncio.to_thread(
        _write_store, resolved_db, 0, lambda store: store.delete_document(doc_id)
    )

    if not deleted:
        raise HTTPException(status_code=404, detail=f"Document with ID {doc_id} not found")

    return {"status": "ok", "deleted_id": doc_id}


@app.post("/documents/delete")
async def delete_document(payload: DeleteDocumentRequest, db: Path | None = None) -> dict[str, Any]:
    """Delete a document by ID or path."""
    if payload.doc_id is None and payload.path is None:
        raise HTTPException(status_code=400, detail="Either doc_id or path must be provided")

    resolved_db = _resolve_db_path(db)
    if not resolved_db.exists():
        raise HTTPException(status_code=404, detail="Database not found")

    def operation(store: SQLiteVectorStore) -> bool:
        if payload.doc_id is not None:
            return store.delete_document(payload.doc_id)
        return store.delete_document_by_path(payload.path)  # type: ignore[arg-type]

    deleted = await asyncio.to_thread(_write_store, resolved_db, 0, operation)

    if not deleted:
        raise HTTPException(status_code=404, detail="Document not found")

    return {"status": "ok"}


@app.get("/settings")
async def get_settings() -> dict:
    """Return current user settings."""
    return _public_settings(load_settings())


def _public_settings(settings: dict) -> dict:
    public = dict(settings)
    public["has_ollama_api_key"] = bool(public.pop("ollama_api_key", ""))
    public["embedding_modalities"] = normalize_modalities(public.get("embedding_modalities"))
    public["modality_specs"] = list(MODALITY_SPECS.values())
    return public


@app.post("/api/ollama/models")
async def ollama_models(payload: OllamaModelsPayload) -> dict:
    """List models on an Ollama server. Never raises: returns connected=false on error."""
    settings = load_settings()
    base_url = payload.url or settings.get("ollama_url") or ""
    saved_url = (settings.get("ollama_url") or "").rstrip("/")
    key = payload.api_key
    if key is None:
        key = (settings.get("ollama_api_key") or "") if base_url.rstrip("/") == saved_url else ""
    if not base_url:
        return {"connected": False, "models": [], "error": "No Ollama URL configured"}
    try:
        models = await asyncio.to_thread(list_ollama_models, base_url, api_key=key, timeout=5)
        return {"connected": True, "models": models, "error": None}
    except OllamaError:
        return {"connected": False, "models": [], "error": "Could not connect to Ollama server"}


@app.post("/index/reindex")
async def reindex_all(db: Path | None = None) -> dict[str, Any]:
    """Rebuild the recorded sources and atomically replace the index on success."""
    resolved_db = _resolve_db_path(db)
    if not resolved_db.exists():
        raise HTTPException(status_code=404, detail="Database not found")

    entries = await asyncio.to_thread(_load_source_manifest_locked, resolved_db)
    _require_available_sources(entries)

    job_id = str(uuid.uuid4())
    job: dict[str, Any] = {
        "id": job_id,
        "status": "running",
        "processed": 0,
        "total": 0,
        "current_file": "",
        "stats": None,
        "error": None,
    }
    _index_jobs[job_id] = job

    async def _run() -> None:
        try:
            merged = await asyncio.to_thread(_rebuild_index, resolved_db, job)
            job["status"] = "complete"
            job["stats"] = merged
            _notify_indexing_done(merged)
        except Exception as exc:
            LOGGER.exception("Reindex job %s failed: %s", job_id, exc)
            job["status"] = "error"
            job["error"] = str(exc)
            _notify_indexing_done(None, error=str(exc))

    asyncio.create_task(_run())
    return {"status": "ok", "job_id": job_id}


def _load_source_manifest(db_path: Path) -> list[dict[str, Any]]:
    store = SQLiteVectorStore(db_path, dimension=0)
    try:
        raw = store.get_meta("source_paths")
    finally:
        store.close()
    return _normalize_source_manifest(json.loads(raw) if raw else [])


def _load_source_manifest_locked(db_path: Path) -> list[dict[str, Any]]:
    with _db_write_lock:
        return _load_source_manifest(db_path)


def _require_available_sources(entries: list[dict[str, Any]]) -> list[dict[str, Any]]:
    if not entries:
        raise HTTPException(
            status_code=400, detail="No source paths recorded. Index a folder first."
        )
    missing = [entry["path"] for entry in entries if not Path(entry["path"]).exists()]
    if missing:
        raise HTTPException(
            status_code=400,
            detail="Re-index cancelled; reconnect missing source paths first: "
            + ", ".join(missing),
        )
    return entries


def _snapshot_user_data(conn) -> dict[str, Any]:
    """User-authored data keyed by document path, for a safe index rebuild."""
    notes = [
        dict(r)
        for r in conn.execute(
            "SELECT n.text, n.source, n.prompt, n.created_at, n.updated_at,"
            " d.path AS doc_path"
            " FROM document_notes n JOIN documents d ON d.id = n.document_id"
        ).fetchall()
    ]
    memberships = [
        (r["path"], int(r["collection_id"]))
        for r in conn.execute(
            "SELECT d.path AS path, dc.collection_id"
            " FROM document_collections dc JOIN documents d ON d.id = dc.document_id"
        ).fetchall()
    ]
    favorites = {
        r["path"]: {"favorite": int(r["favorite"]), "privacy": int(r["privacy"])}
        for r in conn.execute("SELECT path, favorite, privacy FROM documents").fetchall()
    }
    return {"notes": notes, "memberships": memberships, "favorites": favorites}


def _restore_user_data(conn, snapshot: dict[str, Any], *, embedder) -> None:
    """Re-attach notes, collections and favorites to the rebuilt document ids."""
    id_by_path = {
        r["path"]: int(r["id"]) for r in conn.execute("SELECT id, path FROM documents").fetchall()
    }
    conn.execute("DELETE FROM document_notes")
    conn.execute("DELETE FROM document_collections")

    note_vectors = None
    notes = snapshot.get("notes") or []
    if notes and embedder is not None:
        try:
            note_vectors = np.asarray(embedder.embed([n["text"] for n in notes]), dtype="float32")
        except Exception:  # pragma: no cover - embedding backend hiccup
            LOGGER.exception("Could not re-embed notes during reindex; keeping text only")
            note_vectors = None

    for index, note in enumerate(notes):
        doc_id = id_by_path.get(note["doc_path"])
        if doc_id is None:
            continue
        blob = sqlite3.Binary(note_vectors[index].tobytes()) if note_vectors is not None else None
        conn.execute(
            "INSERT INTO document_notes"
            "(document_id, text, source, prompt, embedding, created_at, updated_at)"
            " VALUES (?, ?, ?, ?, ?, ?, ?)",
            (
                doc_id,
                note["text"],
                note["source"],
                note["prompt"],
                blob,
                note["created_at"],
                note["updated_at"],
            ),
        )

    for path, collection_id in snapshot.get("memberships") or []:
        doc_id = id_by_path.get(path)
        if doc_id is not None:
            conn.execute(
                "INSERT OR IGNORE INTO document_collections(document_id, collection_id)"
                " VALUES (?, ?)",
                (doc_id, collection_id),
            )

    for path, flags in (snapshot.get("favorites") or {}).items():
        doc_id = id_by_path.get(path)
        if doc_id is not None:
            conn.execute(
                "UPDATE documents SET favorite = ?, privacy = MAX(privacy, ?) WHERE id = ?",
                (flags["favorite"], flags["privacy"], doc_id),
            )


def _rebuild_index(resolved_db: Path, job: dict) -> dict[str, Any]:
    embedder = _get_embedder()
    dimension = embedder.dimension
    with _db_write_lock:
        job_id = job["id"]
        staging_db = resolved_db.with_name(f".{resolved_db.name}.{job_id}.reindex")
        _ensure_db_parent(resolved_db)
        conn = sqlite3.connect(resolved_db)
        conn.row_factory = sqlite3.Row
        try:
            # Hold SQLite's cross-process write reservation through rebuild and replacement.
            conn.execute("BEGIN IMMEDIATE")
            snapshot = _snapshot_user_data(conn)
            row = conn.execute("SELECT value FROM meta WHERE key = 'source_paths'").fetchone()
            available = _require_available_sources(
                _normalize_source_manifest(json.loads(row[0]) if row else [])
            )

            stage_store = SQLiteVectorStore(staging_db, dimension=dimension)
            try:
                stage_store.set_meta("source_paths", json.dumps(available))
            finally:
                stage_store.close()

            config = AppConfig(db_path=staging_db)
            merged: dict[str, Any] = {
                "inserted": 0,
                "updated": 0,
                "skipped": 0,
                "failed": 0,
                "processed_files": [],
            }
            for entry in available:
                result = _run_index_job(
                    [Path(entry["path"])],
                    config,
                    staging_db,
                    job,
                    frozenset(entry["exclude_paths"]) or None,
                    bool(entry["privacy"]),
                    lock_db=False,
                )
                for key in ("inserted", "updated", "skipped", "failed"):
                    merged[key] += result[key]
                merged["processed_files"].extend(result["processed_files"])
            if merged["failed"]:
                raise RuntimeError(
                    f"Re-index failed for {merged['failed']} files; the existing index was kept"
                )
            _require_available_sources(available)

            conn.execute("ATTACH DATABASE ? AS rebuilt", (str(staging_db),))
            conn.execute("DELETE FROM chunks")
            conn.execute("DELETE FROM documents")
            conn.execute("DELETE FROM meta")
            conn.execute(
                """INSERT INTO documents
                   (id, path, title, sha256, mtime, size, privacy, favorite,
                    created_at, updated_at)
                   SELECT id, path, title, sha256, mtime, size, privacy, favorite,
                          created_at, updated_at
                   FROM rebuilt.documents"""
            )
            conn.execute(
                """INSERT INTO chunks
                   (id, document_id, chunk_index, text, metadata, embedding, created_at)
                   SELECT id, document_id, chunk_index, text, metadata, embedding, created_at
                   FROM rebuilt.chunks"""
            )
            conn.execute("INSERT INTO meta (key, value) SELECT key, value FROM rebuilt.meta")
            _restore_user_data(conn, snapshot, embedder=embedder)
            conn.commit()
            return merged
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()
            for suffix in ("", "-wal", "-shm"):
                try:
                    Path(f"{staging_db}{suffix}").unlink()
                except FileNotFoundError:
                    # Staging cleanup is best effort when a file was never created.
                    pass


def _normalize_source_manifest(entries: list) -> list[dict[str, Any]]:
    """Read current and legacy source-path manifests into one stable format."""
    normalized = []
    for entry in entries:
        if isinstance(entry, str):
            entry = {"path": entry}
        if not isinstance(entry, dict) or not isinstance(entry.get("path"), str):
            continue
        exclusions = entry.get("exclude_paths", [])
        normalized.append(
            {
                "path": entry["path"],
                "privacy": bool(entry.get("privacy", False)),
                "exclude_paths": [p for p in exclusions if isinstance(p, str)]
                if isinstance(exclusions, list)
                else [],
            }
        )
    return normalized


def _merge_source_manifest(
    existing: list, paths: list[Path], privacy: bool, exclude_paths: list[str]
) -> list[dict[str, Any]]:
    manifest = _normalize_source_manifest(existing)
    by_path = {os.path.normcase(os.path.abspath(entry["path"])): entry for entry in manifest}
    for path in paths:
        key = os.path.normcase(os.path.abspath(path))
        previous = by_path.get(key, {"path": str(path), "privacy": False, "exclude_paths": []})
        previous["privacy"] = bool(previous["privacy"] or privacy)
        previous["exclude_paths"] = sorted(set(exclude_paths))
        by_path[key] = previous
    return list(by_path.values())


def _save_source_manifest(
    db_path: Path, paths: list[Path], privacy: bool, exclude_paths: list[str]
) -> None:
    with _db_write_lock:
        store = SQLiteVectorStore(db_path, dimension=0)
        try:
            raw = store.get_meta("source_paths")
            previous = json.loads(raw) if raw else []
            store.set_meta(
                "source_paths",
                json.dumps(_merge_source_manifest(previous, paths, privacy, exclude_paths)),
            )
        finally:
            store.close()


@app.post("/settings")
async def update_settings(payload: SettingsPayload) -> dict:
    """Persist updated settings and return the full settings dict."""
    current = load_settings()
    before = {key: current.get(key) for key in _EMBEDDER_RESET_KEYS + _LLM_RESET_KEYS}
    for field in (
        "hotkey",
        "hotkey_enabled",
        "rag_enabled",
        "rag_model",
        "embedding_backend",
        "embedding_model",
        "embedding_modalities",
        "ollama_url",
        "ollama_api_key",
        "llm_backend",
        "llm_model",
        "theme",
    ):
        value = getattr(payload, field)
        if value is not None:
            if field == "embedding_modalities":
                value = normalize_modalities(value)
            current[field] = value
    _save_settings(current)

    after = {key: current.get(key) for key in _EMBEDDER_RESET_KEYS + _LLM_RESET_KEYS}
    if any(before[k] != after[k] for k in _EMBEDDER_RESET_KEYS):
        _reset_embedder()
    llm_changed = any(before[k] != after[k] for k in _LLM_RESET_KEYS)
    if llm_changed:
        global _rag_llm
        _rag_llm = None
        if current.get("rag_enabled"):
            _schedule_rag_load()
    return _public_settings(current)


def _compute_embed_batch_size() -> int:
    """Choose embedding batch size based on available RAM to avoid OOM.

    Note: the Indexer now does per-file adaptive throttling internally.
    This is kept for the initial batch size hint passed to the Indexer.
    """
    from docfinder.utils.memory import compute_embed_batch_size, get_memory_info

    info = get_memory_info()
    batch_size, _ = compute_embed_batch_size(info.get("available_mb"))
    return batch_size


def _run_index_job(
    paths: List[Path],
    config: AppConfig,
    resolved_db: Path,
    job: dict | None = None,
    exclude_paths: frozenset[str] | None = None,
    privacy: bool = False,
    *,
    lock_db: bool = True,
) -> dict[str, Any]:
    embedder = _get_embedder()
    dimension = embedder.dimension
    active_modalities = getattr(getattr(embedder, "config", None), "modalities", None)

    def _progress(processed: int, total: int, current_file: str) -> None:
        if job is not None:
            job["processed"] = processed
            job["total"] = total
            job["current_file"] = current_file

    with _db_write_lock if lock_db else nullcontext():
        store = SQLiteVectorStore(resolved_db, dimension=dimension)
        # No fixed embed_batch_size - Indexer adapts per-file based on available RAM
        indexer = Indexer(
            embedder,
            store,
            chunk_chars=config.chunk_chars,
            overlap=config.overlap,
            progress_callback=_progress,
            privacy=privacy,
            modalities=active_modalities if isinstance(active_modalities, (list, tuple)) else None,
        )
        try:
            stats = indexer.index(paths, exclude_paths=exclude_paths)
        finally:
            store.close()

    return {
        "inserted": stats.inserted,
        "updated": stats.updated,
        "skipped": stats.skipped,
        "failed": stats.failed,
        "processed_files": [str(path) for path in stats.processed_files],
    }


def _get_memory_info() -> dict[str, Any]:
    """Return available and total RAM in MB. Delegates to shared utility."""
    from docfinder.utils.memory import get_memory_info

    return get_memory_info()


def _get_runtime_info() -> dict[str, Any]:
    """Return runtime backend/device and indexing strategy info."""
    info = get_runtime_environment_info()
    info["indexing_mode"] = "balanced"
    info["cpu_count"] = os.cpu_count()
    return info


def _validate_paths(paths: List[str]) -> List[Path]:
    """Validate and resolve a list of raw path strings. Raises HTTPException on error."""
    logger = logging.getLogger(__name__)
    safe_base_dir = Path(os.path.realpath(str(Path.home())))
    resolved_paths: List[Path] = []

    for p in paths:
        clean_path = p.strip().replace("\r", "").replace("\n", "")
        if not clean_path:
            continue
        if "\0" in clean_path:
            raise HTTPException(status_code=400, detail="Invalid path: contains null byte")

        try:
            expanded_path = os.path.expanduser(clean_path)
            real_path = os.path.realpath(expanded_path)

            if not os.path.isabs(real_path):
                raise HTTPException(status_code=400, detail="Invalid path: must be absolute")

            safe_base_str = str(safe_base_dir) + os.sep
            real_path_str = real_path + os.sep
            if not real_path_str.startswith(safe_base_str):
                raise HTTPException(
                    status_code=403,
                    detail="Access denied: path is outside allowed directory",
                )

            validated_path = Path(real_path)
            if not validated_path.exists():
                raise HTTPException(status_code=404, detail="Path not found: %s" % clean_path)
            if not validated_path.is_dir():
                raise HTTPException(
                    status_code=400, detail="Path must be a directory: %s" % clean_path
                )
            resolved_paths.append(validated_path)

        except (ValueError, OSError) as e:
            logger.error("Invalid path '%s': %s", clean_path, e)
            raise HTTPException(status_code=400, detail="Invalid path: %s" % clean_path)

    return resolved_paths


@app.post("/index")
async def index_documents(payload: IndexPayload) -> dict[str, Any]:
    """Start an indexing job and return its ID immediately for progress polling."""
    if not payload.paths:
        raise HTTPException(status_code=400, detail="No path provided")

    if payload.enable_modalities:
        current = load_settings()
        merged_mods = normalize_modalities(
            list(current.get("embedding_modalities", ["text"])) + list(payload.enable_modalities)
        )
        if merged_mods != current.get("embedding_modalities"):
            current["embedding_modalities"] = merged_mods
            _save_settings(current)
            _reset_embedder()

    embedder = _get_embedder()
    if (
        payload.privacy
        and isinstance(embedder, OllamaEmbedder)
        and not is_local_url(embedder.base_url)
    ):
        raise HTTPException(
            status_code=400,
            detail="100% privacy mode requires a local embedding model - "
            "the configured Ollama server is remote",
        )

    config_defaults = AppConfig()
    config = AppConfig(
        db_path=Path(payload.db) if payload.db is not None else config_defaults.db_path,
        model_name=payload.model or config_defaults.model_name,
        chunk_chars=payload.chunk_chars or config_defaults.chunk_chars,
        overlap=payload.overlap or config_defaults.overlap,
    )
    resolved_db = config.resolve_db_path(Path.cwd())
    _ensure_db_parent(resolved_db)

    resolved_paths = _validate_paths(payload.paths)

    await asyncio.to_thread(
        _save_source_manifest,
        resolved_db,
        resolved_paths,
        payload.privacy,
        payload.exclude_paths,
    )

    job_id = str(uuid.uuid4())
    job: dict[str, Any] = {
        "id": job_id,
        "status": "running",
        "processed": 0,
        "total": 0,
        "current_file": "",
        "stats": None,
        "error": None,
    }
    _index_jobs[job_id] = job

    exclude: frozenset[str] | None = (
        frozenset(payload.exclude_paths) if payload.exclude_paths else None
    )

    async def _run() -> None:
        try:
            result = await asyncio.to_thread(
                _run_index_job, resolved_paths, config, resolved_db, job, exclude, payload.privacy
            )
            job["status"] = "complete"
            job["stats"] = result
            _notify_indexing_done(result)
        except Exception as exc:
            LOGGER.exception("Indexing job %s failed: %s", job_id, exc)
            job["status"] = "error"
            job["error"] = str(exc)
            _notify_indexing_done(None, error=str(exc))

    asyncio.create_task(_run())
    return {"status": "ok", "job_id": job_id}


@app.get("/index/status/{job_id}")
async def get_index_status(job_id: str) -> dict[str, Any]:
    """Poll the status of a running or completed indexing job."""
    job = _index_jobs.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Job not found")
    return job


@app.post("/index/reprocess-scanned")
async def reprocess_scanned(db: Path | None = None) -> dict[str, Any]:
    """Re-index documents that have scanned pages without OCR text."""
    resolved_db = _resolve_db_path(db)
    if not resolved_db.exists():
        raise HTTPException(status_code=404, detail="Database not found")

    store = SQLiteVectorStore(resolved_db, dimension=0)
    try:
        rows = store.connection.execute(
            """
            SELECT DISTINCT d.path AS path
            FROM documents d
            JOIN chunks c ON c.document_id = d.id
            WHERE c.metadata LIKE '%pdf_page_image%'
              AND (c.metadata NOT LIKE '%"ocr"%' OR c.metadata IS NULL)
            """
        ).fetchall()
        paths = [r["path"] for r in rows if Path(r["path"]).is_file()]
    finally:
        store.close()

    if not paths:
        return {"status": "ok", "job_id": None, "queued": 0}

    job_id = str(uuid.uuid4())
    job: dict[str, Any] = {
        "id": job_id,
        "status": "running",
        "processed": 0,
        "total": len(paths),
        "current_file": "",
        "stats": None,
        "error": None,
    }
    _index_jobs[job_id] = job

    async def _run() -> None:
        try:
            embedder = _get_embedder()
            job_store = SQLiteVectorStore(resolved_db, dimension=embedder.dimension)
            try:
                for path in paths:
                    with _EMBED_LOCK:
                        run_index_event(
                            WatchEvent(path=path, kind="changed"),
                            store=job_store,
                            embedder=embedder,
                            force=True,
                            modalities=load_settings().get("embedding_modalities") or ["text"],
                        )
                    job["processed"] += 1
                    job["current_file"] = path
            finally:
                job_store.close()
            job["status"] = "complete"
        except Exception as exc:
            LOGGER.exception("Reprocess-scanned job %s failed: %s", job_id, exc)
            job["status"] = "error"
            job["error"] = str(exc)

    asyncio.create_task(_run())
    return {"status": "ok", "job_id": job_id, "queued": len(paths)}


@app.get("/system/info")
async def get_system_info() -> dict[str, Any]:
    """Return RAM + runtime backend and indexing strategy details."""
    memory = await asyncio.to_thread(_get_memory_info)
    runtime = await asyncio.to_thread(_get_runtime_info)
    return {**memory, **runtime, "version": DOCFINDER_VERSION}


@app.post("/system/update/check")
async def check_for_update() -> dict[str, Any]:
    """Check GitHub releases for a newer DocFinder version."""
    try:
        return await asyncio.to_thread(updater.check_for_update)
    except updater.UpdateCheckError as exc:
        raise HTTPException(status_code=502, detail=str(exc))


@app.post("/system/update/install")
async def install_update() -> dict[str, Any]:
    """Download and install the latest release in the background."""
    try:
        return await asyncio.to_thread(updater.start_install)
    except updater.UpdateCheckError as exc:
        raise HTTPException(status_code=409, detail=str(exc))


@app.get("/system/update/status")
async def update_status() -> dict[str, Any]:
    """Poll update progress (downloading / installing / restarting / error)."""
    return updater.status()


class ScanPayload(BaseModel):
    paths: List[str]


@app.post("/index/scan")
async def scan_index_paths(payload: ScanPayload) -> dict[str, Any]:
    """Scan paths for supported files, report stats and any missing modality encoders."""
    if not payload.paths:
        raise HTTPException(status_code=400, detail="No path provided")

    resolved_paths = _validate_paths(payload.paths)

    _LARGE_FILE_BYTES = 100 * 1024 * 1024  # 100 MB

    def _scan() -> dict[str, Any]:
        from docfinder.utils.files import detect_missing_modalities, iter_document_paths

        settings = load_settings()
        active_mods = normalize_modalities(settings.get("embedding_modalities"))
        all_docs = list(iter_document_paths(resolved_paths))
        docs = list(iter_document_paths(resolved_paths, modalities=active_mods))
        missing_modalities = detect_missing_modalities(all_docs, active_mods)

        total_size = 0
        large_files: list[dict[str, Any]] = []
        by_type: dict[str, int] = {}
        for f in docs:
            ext = f.suffix.lower()
            by_type[ext] = by_type.get(ext, 0) + 1
            try:
                size = f.stat().st_size
                total_size += size
                if size >= _LARGE_FILE_BYTES:
                    large_files.append({"name": f.name, "path": str(f), "size_bytes": size})
            except OSError:
                pass
        return {
            "file_count": len(docs),
            "all_supported_count": len(all_docs),
            "total_size_bytes": total_size,
            "large_files": large_files,
            "by_type": by_type,
            "active_modalities": active_mods,
            "missing_modalities": missing_modalities,
        }

    return await asyncio.to_thread(_scan)
