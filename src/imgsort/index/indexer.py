"""Library indexer: keep the embedding index in sync with the library folders.

Only new or changed images are embedded (incremental). Images that were
deleted or moved out of a category are removed from the index. A different
model version has no matching entries, so it is a full rebuild automatically
(hard rule 5); entries of other model versions are dropped afterwards.

Category = name of the folder directly inside the library. Only images
directly inside a category folder are indexed. ``_Unsorted``, hidden folders
(including ``.imgsort``) and loose files in the library root are skipped.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

from imgsort.config import Config
from imgsort.index.store import FileState, IndexEntry, IndexStore, relative_key
from imgsort.ingestion.filters import has_image_extension
from imgsort.model.embedder import Embedder

ProgressCallback = Callable[[int], None]

CHUNK_FILES = 256
"""Files embedded and saved per chunk, so an interrupted run keeps its progress."""


@dataclass(frozen=True)
class LibraryFile:
    """An image file found in a category folder."""

    path: Path  # absolute
    key: str  # relative to the library, POSIX
    category: str
    size: int
    mtime_ns: int


@dataclass
class IndexPlan:
    """What an index update will do."""

    to_embed: list[LibraryFile] = field(default_factory=list)
    to_remove: list[str] = field(default_factory=list)
    unchanged: int = 0


@dataclass
class IndexReport:
    """What an index update did."""

    model_version: str
    added: int = 0
    updated: int = 0
    removed: int = 0
    unchanged: int = 0
    failed: dict[Path, str] = field(default_factory=dict)
    dropped_versions: dict[str, int] = field(default_factory=dict)
    category_counts: dict[str, int] = field(default_factory=dict)

    @property
    def total(self) -> int:
        return sum(self.category_counts.values())


def scan_library(config: Config) -> list[LibraryFile]:
    """List image files in the library's category folders, sorted by key."""
    library = config.library
    files: list[LibraryFile] = []
    if not library.is_dir():
        return files
    for folder in library.iterdir():
        if not folder.is_dir() or folder.name.startswith(".") or folder.name == config.unsorted_folder:
            continue
        for f in folder.iterdir():
            if f.name.startswith(".") or not f.is_file() or not has_image_extension(f):
                continue
            st = f.stat()
            files.append(
                LibraryFile(
                    path=f,
                    key=relative_key(f, library),
                    category=folder.name,
                    size=st.st_size,
                    mtime_ns=st.st_mtime_ns,
                )
            )
    files.sort(key=lambda lf: lf.key)
    return files


def plan_update(files: list[LibraryFile], known: dict[str, FileState]) -> IndexPlan:
    """Compare files on disk with what the index knows."""
    plan = IndexPlan()
    on_disk = set()
    for lf in files:
        on_disk.add(lf.key)
        state = known.get(lf.key)
        if state is not None and state.size == lf.size and state.mtime_ns == lf.mtime_ns:
            plan.unchanged += 1
        else:
            plan.to_embed.append(lf)
    plan.to_remove = sorted(k for k in known if k not in on_disk)
    return plan


def update_index(
    config: Config,
    embedder: Embedder,
    store: IndexStore,
    rebuild: bool = False,
    batch_size: int = 32,
    progress: ProgressCallback | None = None,
    on_plan: Callable[[IndexPlan], None] | None = None,
) -> IndexReport:
    """Bring the index for ``embedder.model_version`` in sync with the library.

    Args:
        rebuild: Re-embed every image even if unchanged.
        progress: Called with the number of files processed so far in each step.
        on_plan: Called once with the plan before embedding starts (e.g. to size
            a progress bar).
    """
    version = embedder.model_version
    if rebuild:
        store.delete_model_version(version)
    known = store.file_states(version)
    plan = plan_update(scan_library(config), known)
    if on_plan is not None:
        on_plan(plan)

    report = IndexReport(model_version=version, unchanged=plan.unchanged)
    report.removed = store.remove(version, plan.to_remove)

    for start in range(0, len(plan.to_embed), CHUNK_FILES):
        chunk = plan.to_embed[start : start + CHUNK_FILES]
        by_path = {lf.path: lf for lf in chunk}
        result = embedder.embed_paths(list(by_path), batch_size=batch_size, progress=progress)
        report.failed.update(result.failed)
        entries = []
        for path, vec in zip(result.paths, result.vectors):
            lf = by_path[path]
            entries.append(IndexEntry(lf.key, lf.category, lf.size, lf.mtime_ns, vec))
            if lf.key in known:
                report.updated += 1
            else:
                report.added += 1
        store.upsert(version, entries)
        # A changed file that can no longer be read must not keep its stale embedding.
        stale = [by_path[p].key for p in result.failed if by_path[p].key in known]
        report.removed += store.remove(version, stale)

    for other in store.model_versions():
        if other != version:
            report.dropped_versions[other] = store.delete_model_version(other)

    report.category_counts = store.category_counts(version)
    return report
