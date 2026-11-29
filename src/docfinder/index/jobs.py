"""Single-file indexing jobs and the serialized job queue for folder sync."""

from __future__ import annotations

import logging
import queue
import threading
from pathlib import Path
from typing import Callable

import numpy as np

from docfinder.index.indexer import _parse_document, _prepare_batch_inputs
from docfinder.index.watcher import WatchEvent
from docfinder.models import ChunkRecord, DocumentMetadata

logger = logging.getLogger(__name__)

_SENTINEL = None


def run_index_event(
    event: WatchEvent,
    *,
    store,
    embedder,
    chunk_chars: int = 1200,
    overlap: int = 200,
    force: bool = False,
    modalities: list[str] | None = None,
) -> str:
    """Index (or remove) one file. Returns indexed | deleted | missing | empty."""
    path = Path(event.path)
    if event.kind == "moved" and event.old_path:
        store.move_document(event.old_path, event.path)
        force = True
    if event.kind == "deleted":
        if not path.exists():
            return "deleted" if store.delete_document_by_path(str(path)) else "missing"
        # Editors that save via unlink+rewrite must not lose notes: the file is
        # back, so fall through and re-index it as a normal change.
    if not path.is_file():
        return "missing"

    parsed = _parse_document((str(path), chunk_chars, overlap))
    if not parsed or parsed.get("status") != "ok":
        return "empty" if parsed and parsed.get("status") == "empty" else "missing"

    chunks = [
        ChunkRecord(
            document_path=path,
            index=c["index"],
            text=c["text"],
            metadata=c["metadata"],
        )
        for c in parsed["chunks"]
    ]
    if modalities is not None:
        active = set(modalities) | {"text"}

        def _allowed(metadata: dict) -> bool:
            modality = (metadata or {}).get("modality", "text")
            if modality in {"image", "pdf_page_image"}:
                return "image" in active
            if modality in {"audio", "video"}:
                return "audio" in active
            return True

        chunks = [c for c in chunks if _allowed(c.metadata)]
        if not chunks:
            return "empty"
    inputs = _prepare_batch_inputs(path, chunks)
    embeddings = embedder.embed(inputs)
    embeddings = np.asarray(embeddings, dtype="float32")

    # Preserve the privacy flag across re-index (it is user intent, not content).
    row = store.connection.execute(
        "SELECT privacy FROM documents WHERE REPLACE(path, '\\', '/') = ?",
        (str(path).replace("\\", "/"),),
    ).fetchone()
    privacy = bool(row["privacy"]) if row else False

    document = DocumentMetadata(
        path=path,
        title=parsed.get("title") or path.stem,
        sha256=parsed["sha256"],
        mtime=parsed["mtime"],
        size=parsed["size"],
    )
    with store.transaction():
        doc_id, status = store.init_document(document, privacy=privacy, force=force)
        if doc_id == -1:
            return "skipped"
        if status == "inserted":
            store.connection.execute(
                "UPDATE documents SET privacy = ? WHERE id = ?", (int(privacy), doc_id)
            )
        store.insert_chunks(doc_id, chunks, embeddings)
    return "indexed"


class IndexJobQueue:
    """Serializes index jobs so one writer touches the store at a time."""

    def __init__(self, runner: Callable[[WatchEvent], None]) -> None:
        self._runner = runner
        self._queue: "queue.Queue" = queue.Queue()
        self._worker: threading.Thread | None = None
        self._pending_count = 0
        self._count_lock = threading.Lock()

    def submit(self, event: WatchEvent) -> None:
        with self._count_lock:
            self._pending_count += 1
        self._queue.put(event)

    @property
    def pending(self) -> int:
        with self._count_lock:
            return self._pending_count

    def start(self) -> None:
        if self._worker is not None:
            return
        self._worker = threading.Thread(target=self._loop, daemon=True)
        self._worker.start()

    def stop(self, *, join: bool = True) -> None:
        if self._worker is None:
            return
        self._queue.put(_SENTINEL)
        if join:
            self._worker.join(timeout=10)
        self._worker = None

    def _loop(self) -> None:
        while True:
            event = self._queue.get()
            if event is _SENTINEL:
                return
            try:
                self._runner(event)
            except Exception:  # pragma: no cover - defensive
                logger.exception("index job failed for %s", event)
            finally:
                with self._count_lock:
                    self._pending_count -= 1
                self._queue.task_done()
