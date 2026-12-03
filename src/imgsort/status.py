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
    active_model: str | None = None  # e.g. "v2"
    model_note: str | None = None  # e.g. trained for another backbone
    retrain_reasons: list[str] = field(default_factory=list)

    @property
    def index_up_to_date(self) -> bool:
        return self.pending_new_or_changed == 0 and self.pending_removed == 0


def collect_status(config: Config, config_path: Path, model_version: str | None = None) -> Status:
    """Gather the status overview. Read-only.

    ``model_version`` defaults to the configured backbone's version.
    """
    try:
        version = model_version or model_version_for(config.model.backbone, config.model.image_size)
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
        training_level=0,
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

    _model_status(config, status, version)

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


def _model_status(config: Config, status: Status, version: str) -> None:
    """Active model, and whether retraining is suggested (Architecture.md 4.3)."""
    from imgsort.actions.activity_log import ActivityLog, default_log_path
    from imgsort.training.registry import ModelRegistry

    registry = ModelRegistry(config.models_dir)
    rec = registry.active
    min_n = config.training.min_images_per_category
    trainable = [c.name for c in status.categories if c.indexed >= min_n]
    if rec is None:
        if len(trainable) >= 2:
            status.retrain_reasons.append(f"{len(trainable)} categories have {min_n}+ images: Level 1 can be trained")
        return
    if rec.backbone_version != version:
        status.model_note = f"{rec.id} was trained for {rec.backbone_version}; not used"
        status.retrain_reasons.append("the backbone changed since the last training")
        return
    status.active_model = rec.id
    status.training_level = rec.level
    new_cats = sorted(set(trainable) - set(rec.categories))
    if new_cats:
        status.retrain_reasons.append(f"{len(new_cats)} new categories since last training ({', '.join(new_cats)})")
    if rec.library_size and status.indexed_total >= rec.library_size * 1.2:
        status.retrain_reasons.append(
            f"the library grew from {rec.library_size} to {status.indexed_total} images (+20% or more)"
        )
    log_path = default_log_path(config.library)
    if log_path.is_file():
        with ActivityLog(log_path) as log:
            corrections = len(log.user_placements())
        if corrections - rec.corrections >= 50:
            status.retrain_reasons.append(f"{corrections - rec.corrections} new corrections since last training")
