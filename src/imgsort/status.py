"""Status overview (Architecture.md section 7.2, ``status``).

Collects config, library, index and source information without changing
anything: no index file is created, no model is loaded, nothing is embedded.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from imgsort.config import Config
from imgsort.index.indexer import plan_update, scan_library
from imgsort.index.store import IndexStore, default_index_path
from imgsort.ingestion.filters import has_image_extension
from imgsort.library import list_categories
from imgsort.model.backbone import BackboneError, model_version_for, select_device
from imgsort.sources.scanner import scan_folder


@dataclass(frozen=True)
class CategoryStatus:
    name: str
    on_disk: int
    indexed: int
    usable: bool  # has at least min_category_size indexed images (can auto-sort)


@dataclass(frozen=True)
class SourceStatus:
    path: Path
    exists: bool
    enabled: bool
    mode: str
    action: str
    recursive: bool
    waiting: int  # image files currently in the folder


@dataclass
class Status:
    config_path: Path
    library: Path
    library_exists: bool
    backbone: str
    model_version: str
    device: str
    training_level: int
    index_path: Path
    index_exists: bool
    indexed_total: int = 0
    other_index_versions: list[str] = field(default_factory=list)
    pending_new_or_changed: int = 0
    pending_removed: int = 0
    unsorted_count: int = 0
    categories: list[CategoryStatus] = field(default_factory=list)
    sources: list[SourceStatus] = field(default_factory=list)

    @property
    def index_up_to_date(self) -> bool:
        return self.pending_new_or_changed == 0 and self.pending_removed == 0


def collect_status(config: Config, config_path: Path) -> Status:
    """Gather the status overview. Read-only."""
    try:
        version = model_version_for(config.model.backbone, config.model.image_size)
    except BackboneError:
        version = "unknown"
    try:
        device = select_device(config.model.device).type
    except BackboneError as exc:
        device = f"unavailable ({exc})"

    index_path = default_index_path(config.library)
    status = Status(
        config_path=config_path,
        library=config.library,
        library_exists=config.library.is_dir(),
        backbone=config.model.backbone,
        model_version=version,
        device=device,
        training_level=0,  # Level 1/2 models arrive in Phase 4
        index_path=index_path,
        index_exists=index_path.is_file(),
    )

    indexed_counts: dict[str, int] = {}
    known = {}
    if status.index_exists:
        with IndexStore(index_path) as store:
            indexed_counts = store.category_counts(version)
            known = store.file_states(version)
            status.other_index_versions = [v for v in store.model_versions() if v != version]
    status.indexed_total = sum(indexed_counts.values())

    if status.library_exists:
        plan = plan_update(scan_library(config), known)
        status.pending_new_or_changed = len(plan.to_embed)
        status.pending_removed = len(plan.to_remove)
        disk = {c.name: c.image_count for c in list_categories(config)}
        for name in sorted(set(disk) | set(indexed_counts), key=str.lower):
            n_idx = indexed_counts.get(name, 0)
            status.categories.append(
                CategoryStatus(
                    name=name,
                    on_disk=disk.get(name, 0),
                    indexed=n_idx,
                    usable=n_idx >= config.decision.min_category_size,
                )
            )
        if config.unsorted_path.is_dir():
            status.unsorted_count = sum(
                1 for f in config.unsorted_path.iterdir() if f.is_file() and has_image_extension(f)
            )

    for src in config.sources:
        found = scan_folder(src.path, config.exclude, recursive=src.recursive)
        status.sources.append(
            SourceStatus(
                path=src.path,
                exists=src.path.is_dir(),
                enabled=src.enabled,
                mode=src.mode,
                action=src.action,
                recursive=src.recursive,
                waiting=len(found.candidates),
            )
        )
    return status
