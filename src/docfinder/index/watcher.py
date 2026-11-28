"""Watched-folder synchronization: filesystem events, reconcile and events."""

from __future__ import annotations

import logging
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, List, Sequence

from watchdog.events import FileSystemEventHandler

from docfinder.utils.files import SUPPORTED_EXTENSIONS, compute_sha256

logger = logging.getLogger(__name__)

_KIND_CREATED = "created"
_KIND_CHANGED = "changed"
_KIND_DELETED = "deleted"


@dataclass(slots=True)
class WatchEvent:
    """One file change to process: created | changed | moved | deleted."""

    path: str
    kind: str
    old_path: str | None = None


def is_supported_file(path: str | Path) -> bool:
    return Path(path).suffix.lower() in SUPPORTED_EXTENSIONS


class _Handler(FileSystemEventHandler):
    """Routes watchdog callbacks into the debounced pending map."""

    def __init__(self, watcher: "FolderWatcher") -> None:
        super().__init__()
        self._watcher = watcher

    def on_created(self, event) -> None:
        if getattr(event, "is_directory", False):
            return
        if is_supported_file(event.src_path):
            self._watcher._pend(event.src_path, _KIND_CREATED)

    def on_modified(self, event) -> None:
        if getattr(event, "is_directory", False):
            return
        if is_supported_file(event.src_path):
            self._watcher._pend(event.src_path, _KIND_CHANGED)

    def on_deleted(self, event) -> None:
        if getattr(event, "is_directory", False):
            return
        # shortcut: <deletes are unambiguous and cheap>, <no debounce needed>
        if is_supported_file(event.src_path):
            self._watcher._emit(WatchEvent(path=event.src_path, kind=_KIND_DELETED))

    def on_moved(self, event) -> None:
        if getattr(event, "is_directory", False):
            return
        if not is_supported_file(event.dest_path):
            return
        # A move keeps the document id (and everything attached to it).
        self._watcher._emit(WatchEvent(path=event.dest_path, kind="moved", old_path=event.src_path))


class FolderWatcher:
    """Debounced watcher over a set of folders.

    ``callback`` receives one :class:`WatchEvent` per change. Deletes are
    emitted immediately; creates/changes wait ``debounce`` seconds so that
    editor save-storms collapse into one event.
    """

    def __init__(
        self,
        callback: Callable[[WatchEvent], None],
        *,
        debounce: float = 2.0,
    ) -> None:
        self._callback = callback
        self._debounce = debounce
        self._pending: dict[str, tuple[str, float]] = {}
        self._lock = threading.Lock()
        self._observer = None
        self._timer: threading.Thread | None = None
        self._stopping = threading.Event()

    # ── public API ──────────────────────────────────────────────────────

    def start(self, folders: Sequence[str]) -> None:
        from watchdog.observers import Observer

        self._stopping.clear()
        self._observer = Observer()
        handler = _Handler(self)
        for folder in folders:
            if Path(folder).is_dir():
                self._observer.schedule(handler, folder, recursive=True)
        self._observer.start()
        self._timer = threading.Thread(target=self._timer_loop, daemon=True)
        self._timer.start()

    def stop(self) -> None:
        self._stopping.set()
        if self._observer is not None:
            self._observer.stop()
            self._observer.join(timeout=5)
            self._observer = None
        if self._timer is not None:
            self._timer.join(timeout=5)
            self._timer = None
        # Emit whatever was still pending so nothing is lost on shutdown.
        for event in self._drain():
            self._emit(event)

    def flush(self, timeout: float = 2.0) -> List[WatchEvent]:
        """Process pending events now; waits up to ``timeout`` for delivery.

        Returns the collected events; used by tests and manual syncs.
        """
        collected: List[WatchEvent] = []
        quiet = 0.0
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            with self._lock:
                snapshot = dict(self._pending)
            if snapshot:
                quiet = 0.0
                collected.extend(self._drain())
            else:
                if collected and quiet >= 0.25:
                    break
                quiet += 0.05
                time.sleep(0.05)
        return collected

    # ── internals ───────────────────────────────────────────────────────

    def _pend(self, path: str, kind: str) -> None:
        with self._lock:
            existing = self._pending.get(path)
            due = time.monotonic() + self._debounce
            # A create still settling wins over a follow-up modify.
            if existing and existing[0] == _KIND_CREATED and kind == _KIND_CHANGED:
                self._pending[path] = (_KIND_CREATED, due)
            else:
                self._pending[path] = (kind, due)

    def _emit(self, event: WatchEvent) -> None:
        try:
            self._callback(event)
        except Exception:  # pragma: no cover - defensive
            logger.exception("watcher callback failed for %s", event)

    def _drain(self) -> List[WatchEvent]:
        with self._lock:
            items = list(self._pending.items())
            self._pending.clear()
        return [WatchEvent(path=path, kind=kind) for path, (kind, _) in items]

    def _timer_loop(self) -> None:
        while not self._stopping.wait(0.3):
            now = time.monotonic()
            with self._lock:
                due = [path for path, (_, deadline) in self._pending.items() if deadline <= now]
            if not due:
                continue
            with self._lock:
                events = [WatchEvent(path=path, kind=self._pending.pop(path)[0]) for path in due]
            for event in events:
                self._emit(event)


def reconcile(
    folders: Sequence[str],
    store,
    *,
    on_event: Callable[[WatchEvent], None],
) -> int:
    """Catch up on changes made while the app was closed.

    Compares mtime+size (no hashing) against the index and emits created /
    changed / deleted events for every difference. Returns the event count.
    """
    from docfinder.utils.files import iter_document_paths

    states = store.list_document_states()
    events: List[WatchEvent] = []

    disk_paths: set[str] = set()
    for path in iter_document_paths([Path(f) for f in folders if Path(f).is_dir()]):
        key = str(path).replace("\\", "/")
        disk_paths.add(key)
        state = states.get(key)
        if state is None:
            events.append(WatchEvent(path=key, kind=_KIND_CREATED))
        else:
            stat = path.stat()
            if stat.st_mtime != state["mtime"] or stat.st_size != state["size"]:
                events.append(WatchEvent(path=key, kind=_KIND_CHANGED))

    prefixes = tuple(
        str(Path(f)).replace("\\", "/").rstrip("/") + "/" for f in folders if Path(f).is_dir()
    )
    for key in states:
        if key.startswith(prefixes) and key not in disk_paths:
            events.append(WatchEvent(path=key, kind=_KIND_DELETED))

    for event in events:
        on_event(event)
    return len(events)


def audit_indexed_documents(
    store,
    *,
    on_event: Callable[[WatchEvent], None],
    skip_folders: Sequence[str] = (),
) -> int:
    """Check every indexed file against disk, cheaply.

    Files whose mtime+size are unchanged are not read. Only when the stat
    differs is the content hashed: an unchanged hash just refreshes the stored
    stat, a changed one emits a ``changed`` event. Missing files are deleted.
    ``skip_folders`` (watched folders) are left to :func:`reconcile`.
    Returns the number of events emitted.
    """
    prefixes = tuple(
        str(Path(f)).replace("\\", "/").rstrip("/") + "/" for f in skip_folders if Path(f).is_dir()
    )
    states = store.list_document_states()
    events: List[WatchEvent] = []
    restat: list[tuple[int, float, int]] = []
    for key, state in states.items():
        if prefixes and key.startswith(prefixes):
            continue
        path = Path(key)
        try:
            stat = path.stat()
        except OSError:
            events.append(WatchEvent(path=key, kind=_KIND_DELETED))
            continue
        if stat.st_mtime == state["mtime"] and stat.st_size == state["size"]:
            continue
        try:
            digest = compute_sha256(path)
        except OSError:
            events.append(WatchEvent(path=key, kind=_KIND_DELETED))
            continue
        if digest == state["sha256"]:
            restat.append((state["id"], stat.st_mtime, stat.st_size))
        else:
            events.append(WatchEvent(path=key, kind=_KIND_CHANGED))
    for doc_id, mtime, size in restat:
        store.update_document_stat(doc_id, mtime, size)
    for event in events:
        on_event(event)
    return len(events)
