"""Folder Watcher: OS file events (created / renamed) for 'watch' sources.
Feeds candidates into the ingestion queue.

Only sources with ``mode: watch`` that are enabled and exist are watched.
Events for hidden files, temporary download files, non-images and anything
inside the library are ignored here; the pipeline applies the full filters.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from watchdog.events import FileSystemEvent, FileSystemEventHandler
from watchdog.observers import Observer

from imgsort.actions.activity_log import ActivityLog, new_batch_id
from imgsort.config import Config
from imgsort.index.store import IndexStore
from imgsort.ingestion.dedup import build_duplicate_index
from imgsort.ingestion.filters import has_image_extension
from imgsort.ingestion.job_queue import SettlingQueue
from imgsort.model.classifier import ClassifierHead
from imgsort.model.embedder import Embedder
from imgsort.pipeline import ApplyReport, ScanReport, ScanTarget, apply_scan, run_scan


def watch_targets(config: Config) -> list[ScanTarget]:
    """Enabled, existing sources in watch mode."""
    return [
        ScanTarget(s.path, s.path.name, s.recursive, s.action)
        for s in config.sources
        if s.enabled and s.mode == "watch" and s.path.is_dir()
    ]


class _Handler(FileSystemEventHandler):
    def __init__(self, target: ScanTarget, config: Config, queue: SettlingQueue[ScanTarget]) -> None:
        self.target = target
        self.config = config
        self.queue = queue

    def _consider(self, raw: str | bytes) -> None:
        path = Path(raw.decode() if isinstance(raw, bytes) else raw)
        if not wanted(path, self.target, self.config):
            return
        self.queue.offer(path, self.target)

    def on_created(self, event: FileSystemEvent) -> None:
        if not event.is_directory:
            self._consider(event.src_path)

    def on_modified(self, event: FileSystemEvent) -> None:
        if not event.is_directory:
            self._consider(event.src_path)

    def on_moved(self, event: FileSystemEvent) -> None:
        if not event.is_directory:
            self._consider(event.dest_path)  # e.g. photo.jpg.crdownload -> photo.jpg


def wanted(path: Path, target: ScanTarget, config: Config) -> bool:
    """Cheap event filter: image file in the watched folder, not hidden, not in the library."""
    try:
        rel = path.relative_to(target.path)
    except ValueError:
        return False
    if not target.recursive and len(rel.parts) != 1:
        return False
    if config.exclude.hidden and any(part.startswith(".") for part in rel.parts):
        return False
    if path.suffix.lower() in {e.lower() for e in config.exclude.temp_extensions}:
        return False
    if not has_image_extension(path):
        return False
    lib = config.library
    return not (path == lib or lib in path.parents)


class SourceWatcher:
    """Runs watchdog observers for all watch sources and fills a :class:`SettlingQueue`."""

    def __init__(self, config: Config, queue: SettlingQueue[ScanTarget]) -> None:
        self.config = config
        self.queue = queue
        self.targets = watch_targets(config)
        self._observer = Observer()

    def start(self) -> None:
        for target in self.targets:
            self._observer.schedule(
                _Handler(target, self.config, self.queue), str(target.path), recursive=target.recursive
            )
        self._observer.start()

    def stop(self) -> None:
        self._observer.stop()
        self._observer.join(timeout=5)


@dataclass
class WatchStats:
    """Totals for one watch session."""

    batches: int = 0
    sorted: int = 0
    duplicates: int = 0
    errors: int = 0


def run_watch(
    config: Config,
    embedder: Embedder,
    store: IndexStore,
    log: ActivityLog,
    queue: SettlingQueue[ScanTarget],
    *,
    dry_run: bool,
    should_stop: Callable[[], bool],
    on_batch: Callable[[ScanReport, ApplyReport | None], None] | None = None,
    sleep: Callable[[float], None] = time.sleep,
    head: ClassifierHead | None = None,
    fusion_weight: float | None = None,
) -> WatchStats:
    """Process stable files from ``queue`` until ``should_stop()`` is true.

    Each batch goes through the normal pipeline (filters, duplicates, scoring,
    decision) and, unless ``dry_run``, is moved/copied and logged. The index is
    reloaded before each batch so images sorted earlier help later decisions.
    ``should_stop`` is checked between batches, so a batch is always finished.
    """
    stats = WatchStats()
    batch_id = new_batch_id()
    while not should_stop():
        ready = queue.ready()
        if not ready:
            sleep(config.watch.poll_interval)
            continue
        index = store.load(embedder.model_version)
        report = run_scan(
            config,
            embedder,
            index,
            [],
            log=log,
            duplicates=build_duplicate_index(config, store),
            files=ready,
            head=head,
            fusion_weight=fusion_weight,
        )
        applied = None
        if not dry_run:
            applied = apply_scan(config, report, store, log, embedder.model_version, batch_id)
            stats.sorted += len(applied.applied)
            stats.errors += len(applied.errors)
        stats.batches += 1
        stats.duplicates += len(report.duplicates)
        stats.errors += len(report.errors)
        if on_batch is not None:
            on_batch(report, applied)
    return stats
