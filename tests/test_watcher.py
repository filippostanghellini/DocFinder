"""Tests for the folder watcher, reconcile and the single-file job queue."""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

import numpy as np

from docfinder.index.storage import SQLiteVectorStore
from docfinder.models import DocumentMetadata
from docfinder.utils.files import compute_sha256


def _write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


class FakeEmbedder:
    """Deterministic embedder for indexing jobs."""

    def __init__(self, dimension: int = 4) -> None:
        self.dimension = dimension

    def embed(self, texts, *, batch_size=None) -> np.ndarray:
        count = len(texts) if hasattr(texts, "__len__") else 1
        return np.zeros((count, self.dimension), dtype="float32")


def _pairs(events):
    return [(e.kind, e.path if isinstance(e.path, str) else str(e.path)) for e in events]


class TestFolderWatcher:
    def test_watcher_emits_created_changed_deleted(self, tmp_path):
        from docfinder.index.watcher import FolderWatcher

        events: list[tuple[str, str]] = []
        watcher = FolderWatcher(lambda ev: events.append((ev.kind, ev.path)), debounce=0.05)
        watcher.start([str(tmp_path)])
        try:
            target = tmp_path / "doc.txt"
            _write(target, "hello")
            assert ("created", str(target)) in _pairs(watcher.flush())

            _write(target, "hello world")
            assert ("changed", str(target)) in _pairs(watcher.flush())

            target.unlink()
            deadline = time.monotonic() + 2.0
            kinds = []
            while time.monotonic() < deadline:
                kinds = [kind for kind, _ in events]
                if "deleted" in kinds:
                    break
                time.sleep(0.05)
            assert "deleted" in kinds
            assert ("deleted", str(target)) in events
        finally:
            watcher.stop()

    def test_watcher_ignores_unsupported_extensions(self, tmp_path):
        from docfinder.index.watcher import FolderWatcher

        events: list[tuple[str, str]] = []
        watcher = FolderWatcher(lambda ev: events.append((ev.kind, ev.path)), debounce=0.05)
        watcher.start([str(tmp_path)])
        try:
            _write(tmp_path / ".DS_Store", "junk")
            _write(tmp_path / "partial.tmp", "junk")
            time.sleep(0.4)
            assert watcher.flush(timeout=0.4) == []
            assert events == []
        finally:
            watcher.stop()


class TestReconcile:
    def _store(self, tmp_path):
        return SQLiteVectorStore(tmp_path / "sync.db", dimension=4)

    def test_list_document_states(self, tmp_path):
        store = self._store(tmp_path)
        try:
            doc = DocumentMetadata(
                path=Path("/tmp/x.pdf"), title="x", sha256="s", mtime=5.0, size=7
            )
            store.init_document(doc)
            states = store.list_document_states()
            key = "/tmp/x.pdf"
            assert key in states
            assert states[key]["mtime"] == 5.0
            assert states[key]["size"] == 7
        finally:
            store.close()

    def test_reconcile_detects_change_and_missing(self, tmp_path):
        from docfinder.index.watcher import reconcile

        folder = tmp_path / "docs"
        existing = folder / "changed.txt"
        _write(existing, "v2")

        store = self._store(tmp_path)
        try:
            stale = DocumentMetadata(
                path=existing, title="changed", sha256="old", mtime=1.0, size=1
            )
            store.init_document(stale)
            gone = DocumentMetadata(
                path=folder / "gone.txt", title="gone", sha256="g", mtime=1.0, size=1
            )
            store.init_document(gone)

            events: list[tuple[str, str]] = []

            def on_event(ev):
                events.append((ev.kind, str(Path(ev.path))))

            count = reconcile([str(folder)], store, on_event=on_event)
        finally:
            store.close()
        assert count == 2
        assert ("changed", str(existing)) in events
        assert ("deleted", str(folder / "gone.txt")) in events


class TestAuditIndexedDocuments:
    def _store(self, tmp_path):
        return SQLiteVectorStore(tmp_path / "audit.db", dimension=4)

    def _add(self, store, path: Path) -> None:
        stat = path.stat()
        store.init_document(
            DocumentMetadata(
                path=path,
                title=path.stem,
                sha256=compute_sha256(path),
                mtime=stat.st_mtime,
                size=stat.st_size,
            )
        )

    def test_audit_detects_change_touch_and_missing(self, tmp_path):
        from docfinder.index.watcher import audit_indexed_documents

        same = tmp_path / "same.txt"
        touched = tmp_path / "touched.txt"
        changed = tmp_path / "changed.txt"
        gone = tmp_path / "gone.txt"
        for path in (same, touched, changed, gone):
            _write(path, f"contenuto di {path.stem}")

        store = self._store(tmp_path)
        try:
            for path in (same, touched, changed, gone):
                self._add(store, path)

            future = time.time() + 10
            os.utime(touched, (future, future))
            _write(changed, "contenuto completamente diverso")
            os.utime(changed, (future + 10, future + 10))
            gone.unlink()

            events: list[tuple[str, str]] = []
            count = audit_indexed_documents(
                store, on_event=lambda ev: events.append((ev.kind, ev.path))
            )

            assert count == 2
            assert sorted(events) == sorted(
                [
                    ("changed", str(changed).replace("\\", "/")),
                    ("deleted", str(gone).replace("\\", "/")),
                ]
            )
            states = store.list_document_states()
            key = str(touched).replace("\\", "/")
            assert states[key]["mtime"] == touched.stat().st_mtime
        finally:
            store.close()

    def test_audit_skips_watched_folders(self, tmp_path):
        from docfinder.index.watcher import audit_indexed_documents

        watched = tmp_path / "watched"
        other = tmp_path / "other"
        watched_doc = watched / "a.txt"
        other_doc = other / "b.txt"
        _write(watched_doc, "a")
        _write(other_doc, "b")

        store = self._store(tmp_path)
        try:
            self._add(store, watched_doc)
            self._add(store, other_doc)

            future = time.time() + 10
            for path in (watched_doc, other_doc):
                _write(path, "cambiato")
                os.utime(path, (future, future))

            events: list[tuple[str, str]] = []
            count = audit_indexed_documents(
                store,
                on_event=lambda ev: events.append((ev.kind, ev.path)),
                skip_folders=[str(watched)],
            )

            assert count == 1
            assert events == [("changed", str(other_doc).replace("\\", "/"))]
        finally:
            store.close()


class TestRunIndexEvent:
    def test_run_index_event_indexes_new_file_then_preserves_id(self, tmp_path):
        from docfinder.index.jobs import run_index_event
        from docfinder.index.watcher import WatchEvent

        target = tmp_path / "note.txt"
        _write(target, "prima versione del documento")

        store = SQLiteVectorStore(tmp_path / "jobs.db", dimension=4)
        try:
            embedder = FakeEmbedder()
            status = run_index_event(
                WatchEvent(path=str(target), kind="created"),
                store=store,
                embedder=embedder,
            )
            assert status == "indexed"
            rows = store.connection.execute("SELECT id, path FROM documents").fetchall()
            assert len(rows) == 1
            doc_id = rows[0]["id"]
            chunks = store.connection.execute("SELECT COUNT(*) AS n FROM chunks").fetchone()
            assert chunks["n"] >= 1

            _write(target, "seconda versione molto piu lunga del documento")
            event = WatchEvent(path=str(target), kind="changed")
            status = run_index_event(event, store=store, embedder=embedder)
            assert status == "indexed"
            rows = store.connection.execute("SELECT id FROM documents").fetchall()
            assert len(rows) == 1
            assert rows[0]["id"] == doc_id
        finally:
            store.close()

    def test_run_index_event_delete(self, tmp_path):
        from docfinder.index.jobs import run_index_event
        from docfinder.index.watcher import WatchEvent

        store = SQLiteVectorStore(tmp_path / "jobs.db", dimension=4)
        try:
            doc = DocumentMetadata(
                path=tmp_path / "gone.txt", title="g", sha256="s", mtime=1.0, size=1
            )
            store.init_document(doc)
            status = run_index_event(
                WatchEvent(path=str(tmp_path / "gone.txt"), kind="deleted"),
                store=store,
                embedder=FakeEmbedder(),
            )
            assert status == "deleted"
            assert (
                store.connection.execute("SELECT COUNT(*) AS n FROM documents").fetchone()["n"] == 0
            )
        finally:
            store.close()


class TestIndexJobQueue:
    def test_queue_serializes_jobs_in_order(self):
        from docfinder.index.jobs import IndexJobQueue
        from docfinder.index.watcher import WatchEvent

        order: list[str] = []
        queue = IndexJobQueue(lambda ev: order.append(ev.path))
        queue.start()
        for name in ("a", "b", "c"):
            queue.submit(WatchEvent(path=name, kind="created"))
        queue.stop(join=True)
        assert order == ["a", "b", "c"]
        assert queue.pending == 0


class TestMoveEvents:
    def test_watcher_move_emits_moved(self, tmp_path):
        from docfinder.index.watcher import FolderWatcher

        events = []
        watcher = FolderWatcher(lambda ev: events.append(ev), debounce=0.05)
        watcher.start([str(tmp_path)])
        try:
            src = tmp_path / "old.txt"
            _write(src, "contenuto")
            watcher.flush()
            dst = tmp_path / "new.txt"
            src.rename(dst)
            deadline = time.monotonic() + 2.0
            while time.monotonic() < deadline and not any(e.kind == "moved" for e in events):
                watcher.flush(timeout=0.3)
            moved = [e for e in events if e.kind == "moved"]
            assert moved, events
            assert moved[-1].path == str(dst)
            assert moved[-1].old_path == str(src)
        finally:
            watcher.stop()

    def test_move_preserves_document_id_and_notes(self, tmp_path):
        from docfinder.index.jobs import run_index_event
        from docfinder.index.watcher import WatchEvent

        src = tmp_path / "old.txt"
        _write(src, "prima versione")
        store = SQLiteVectorStore(tmp_path / "mv.db", dimension=4)
        try:
            run_index_event(
                WatchEvent(path=str(src), kind="created"),
                store=store,
                embedder=FakeEmbedder(),
            )
            doc_id = store.connection.execute("SELECT id FROM documents").fetchone()["id"]
            store.add_note(doc_id, "nota importante")

            dst = tmp_path / "new.txt"
            src.rename(dst)
            status = run_index_event(
                WatchEvent(path=str(dst), kind="moved", old_path=str(src)),
                store=store,
                embedder=FakeEmbedder(),
            )
            assert status == "indexed"
            row = store.connection.execute("SELECT id, path FROM documents").fetchone()
            assert row["id"] == doc_id
            assert row["path"] == str(dst)
            notes = store.connection.execute("SELECT COUNT(*) AS n FROM document_notes").fetchone()
            assert notes["n"] == 1
        finally:
            store.close()

    def test_delete_event_for_existing_file_reindexes_instead(self, tmp_path):
        from docfinder.index.jobs import run_index_event
        from docfinder.index.watcher import WatchEvent

        path = tmp_path / "keep.txt"
        _write(path, "contenuto")
        store = SQLiteVectorStore(tmp_path / "k.db", dimension=4)
        try:
            run_index_event(
                WatchEvent(path=str(path), kind="created"),
                store=store,
                embedder=FakeEmbedder(),
            )
            status = run_index_event(
                WatchEvent(path=str(path), kind="deleted"),
                store=store,
                embedder=FakeEmbedder(),
            )
            assert status in ("indexed", "skipped")
            assert (
                store.connection.execute("SELECT COUNT(*) AS n FROM documents").fetchone()["n"] == 1
            )
        finally:
            store.close()


class TestModalityFiltering:
    def test_run_index_event_drops_chunks_of_inactive_modalities(self, tmp_path, monkeypatch):
        from docfinder.index import jobs
        from docfinder.index.watcher import WatchEvent

        path = tmp_path / "scan.pdf"
        path.write_bytes(b"%PDF-1.4")

        parsed = {
            "status": "ok",
            "path": str(path),
            "sha256": "s",
            "mtime": 1.0,
            "size": 8,
            "title": "scan",
            "chunks": [
                {"index": 0, "text": "testo", "metadata": {"title": "scan"}},
                {
                    "index": 1,
                    "text": "immagine",
                    "metadata": {"title": "scan", "modality": "pdf_page_image"},
                },
            ],
        }
        monkeypatch.setattr(jobs, "_parse_document", lambda args: parsed)

        store = SQLiteVectorStore(tmp_path / "mod.db", dimension=4)
        try:
            status = jobs.run_index_event(
                WatchEvent(path=str(path), kind="created"),
                store=store,
                embedder=FakeEmbedder(),
                modalities=["text"],
            )
            assert status == "indexed"
            modalities = [
                json.loads(r["metadata"]).get("modality", "text")
                for r in store.connection.execute("SELECT metadata FROM chunks").fetchall()
            ]
            assert modalities == ["text"]
            n = store.connection.execute("SELECT COUNT(*) AS n FROM chunks").fetchone()["n"]
            assert n == 1
        finally:
            store.close()
