"""Job Queue: buffers bursts of new images for ordered processing.

A file is only released once it has stopped changing (same size and
modification time for ``settle_seconds``), so half-finished downloads or
copies are never processed. Files that disappear while waiting are dropped.
Thread-safe: the watcher thread offers paths, the main loop takes ready ones.
"""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Generic, TypeVar

T = TypeVar("T")


@dataclass
class _Pending(Generic[T]):
    tag: T
    size: int
    mtime_ns: int
    stable_since: float


class SettlingQueue(Generic[T]):
    """Holds paths until their files are stable, then releases them in arrival order."""

    def __init__(self, settle_seconds: float, clock: Callable[[], float] = time.monotonic) -> None:
        if settle_seconds < 0:
            raise ValueError("settle_seconds must not be negative")
        self.settle_seconds = settle_seconds
        self._clock = clock
        self._lock = threading.Lock()
        self._pending: dict[Path, _Pending[T]] = {}  # insertion order = arrival order

    def offer(self, path: Path, tag: T) -> None:
        """Add or refresh a path (called on created / modified / renamed events)."""
        st = _stat(path)
        if st is None:
            return
        with self._lock:
            current = self._pending.get(path)
            if current is None or (current.size, current.mtime_ns) != st:
                self._pending[path] = _Pending(tag, st[0], st[1], self._clock())

    def ready(self) -> list[tuple[Path, T]]:
        """Remove and return the paths whose files have been stable long enough."""
        now = self._clock()
        out: list[tuple[Path, T]] = []
        with self._lock:
            for path in list(self._pending):
                p = self._pending[path]
                st = _stat(path)
                if st is None:
                    del self._pending[path]  # gone (moved away or deleted)
                elif st != (p.size, p.mtime_ns):
                    p.size, p.mtime_ns, p.stable_since = st[0], st[1], now  # still changing
                elif now - p.stable_since >= self.settle_seconds:
                    del self._pending[path]
                    out.append((path, p.tag))
        return out

    def __len__(self) -> int:
        with self._lock:
            return len(self._pending)


def _stat(path: Path) -> tuple[int, int] | None:
    try:
        st = path.stat()
    except OSError:
        return None
    if not path.is_file():
        return None
    return st.st_size, st.st_mtime_ns
