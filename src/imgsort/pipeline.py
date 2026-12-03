"""Sort pipeline (Architecture.md section 4.1).

source folders → scanner → filters → embedder → scoring against the index →
decision engine → planned destination (:func:`run_scan`), then optionally
move/copy + activity log + index update (:func:`apply_scan`).

:func:`run_scan` never changes files, so it is also the dry run.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import numpy as np

from imgsort.actions.activity_log import ActionKind, ActivityLog
from imgsort.actions.mover import FileOpResult, MoveError, copy_file, move_file, sha256_of
from imgsort.config import Config
from imgsort.decision.engine import Decision, DecisionResult, classify
from imgsort.index.store import IndexData, IndexEntry, IndexStore, relative_key
from imgsort.ingestion.dedup import DuplicateIndex, DuplicateMatch, fingerprint
from imgsort.ingestion.filters import image_dimensions, too_small
from imgsort.model.classifier import ClassifierHead
from imgsort.model.embedder import Embedder
from imgsort.sources.scanner import scan_folder

ProgressCallback = Callable[[int], None]


class ScanError(Exception):
    """Raised when a scan cannot run (empty or mismatched index, invalid folder)."""


@dataclass(frozen=True)
class ScanTarget:
    """A folder to scan and how."""

    path: Path
    label: str
    recursive: bool = False
    action: str = "move"  # move | copy


@dataclass(frozen=True)
class ScanItem:
    """The outcome for one image."""

    path: Path
    source: str
    result: DecisionResult
    destination: Path  # folder the image would go to
    action: str = "move"
    embedding: np.ndarray | None = field(default=None, compare=False, repr=False)


@dataclass
class ScanReport:
    """Everything a scan found and decided."""

    items: list[ScanItem] = field(default_factory=list)
    skipped: dict[Path, str] = field(default_factory=dict)
    errors: dict[Path, str] = field(default_factory=dict)
    missing_folders: list[Path] = field(default_factory=list)
    duplicates: dict[Path, DuplicateMatch] = field(default_factory=dict)  # left in place

    def count(self, decision: Decision) -> int:
        return sum(1 for i in self.items if i.result.decision == decision)


@dataclass(frozen=True)
class AppliedItem:
    """A file that was moved or copied."""

    item: ScanItem
    op: FileOpResult
    indexed: bool  # embedding added to the index (auto-sorted into a category)


@dataclass
class ApplyReport:
    """What :func:`apply_scan` did."""

    batch_id: str
    applied: list[AppliedItem] = field(default_factory=list)
    errors: dict[Path, str] = field(default_factory=dict)


def _is_within(child: Path, parent: Path) -> bool:
    return child == parent or parent in child.parents


def scan_targets(config: Config, folder: Path | None = None, action: str = "copy") -> list[ScanTarget]:
    """The folders a scan covers: one explicit folder, or all enabled sources.

    Args:
        folder: Scan only this folder (top level). Its files are handled with
            ``action``, which defaults to ``copy`` for safety (e.g. USB drives).

    Raises:
        ScanError: If the folder is the library or inside it (hard rule 3).
    """
    if action not in ("move", "copy"):
        raise ScanError(f"Unknown action {action!r}")
    if folder is not None:
        path = Path(folder).expanduser().resolve()
        if _is_within(path, config.library):
            raise ScanError(f"{path} is the library or inside it; the library can never be a source")
        # Top level only, so a folder that contains the library never walks into it.
        return [ScanTarget(path, path.name or str(path), recursive=False, action=action)]
    return [
        ScanTarget(src.path, src.path.name, src.recursive, src.action)
        for src in config.sources
        if src.enabled
    ]


def destination_for(result: DecisionResult, config: Config) -> Path:
    """Folder an image goes to: its category for auto-sort, otherwise ``_Unsorted``."""
    if result.decision == Decision.AUTO_SORT and result.category is not None:
        return config.library / result.category
    return config.unsorted_path


def run_scan(
    config: Config,
    embedder: Embedder,
    index: IndexData,
    targets: list[ScanTarget],
    batch_size: int = 32,
    progress: ProgressCallback | None = None,
    on_total: Callable[[int], None] | None = None,
    log: ActivityLog | None = None,
    duplicates: DuplicateIndex | None = None,
    files: list[tuple[Path, ScanTarget]] | None = None,
    head: ClassifierHead | None = None,
    fusion_weight: float | None = None,
) -> ScanReport:
    """Score every image in ``targets`` and decide where it would go (no file changes).

    Args:
        files: Process exactly these files (e.g. from the watcher) instead of
            walking ``targets``.
        head, fusion_weight: Level 1+ classifier and its tuned weight. Ignored
            if the head was trained on another backbone version.
        index: Library embeddings; must use the embedder's model version.
        progress: Called with the number of images processed.
        on_total: Called once with the number of images to embed.
        log: If given, files in ``copy`` targets that were already copied
            (same path and content) are skipped.
        duplicates: If given, exact and near duplicates of library images (or
            of images earlier in this batch) are reported and left in place.

    Raises:
        ScanError: If the index is empty or from a different model version.
    """
    if len(index) == 0:
        raise ScanError("The index is empty. Run 'imgsort index' first.")
    if index.model_version != embedder.model_version:
        raise ScanError(
            f"The index was built with {index.model_version} but the model is "
            f"{embedder.model_version}. Run 'imgsort index' to rebuild it."
        )

    report = ScanReport()
    candidates: list[tuple[Path, ScanTarget]] = []
    if files is not None:
        candidates = [(Path(p), t) for p, t in files if Path(p).is_file()]
    else:
        for target in targets:
            if not target.path.is_dir():
                report.missing_folders.append(target.path)
                continue
            found = scan_folder(target.path, config.exclude, recursive=target.recursive)
            report.skipped.update(found.skipped)
            candidates.extend((path, target) for path in found.candidates)

    to_embed: list[tuple[Path, ScanTarget]] = []
    for path, target in candidates:
        if _is_within(path, config.library):  # a recursive parent source must never enter the library
            continue
        size = image_dimensions(path)
        if size is None:
            report.errors[path] = "cannot read image"
            continue
        if too_small(size, config.exclude.min_image_size_px):
            report.skipped[path] = f"too small ({size[0]}×{size[1]} px)"
            continue
        if target.action == "copy" and log is not None:
            previous = log.already_copied(path, sha256_of(path))
            if previous is not None:
                report.skipped[path] = f"already copied to {previous.dest_path}"
                continue
        if duplicates is not None:
            fp = fingerprint(path)
            match = duplicates.find(fp)
            if match is not None:
                report.duplicates[path] = match
                continue
            duplicates.add(path, fp)  # catch copies of this file later in the batch
        to_embed.append((path, target))

    if on_total is not None:
        on_total(len(to_embed))
    if not to_embed:
        return report

    targets_by_path = dict(to_embed)
    embedded = embedder.embed_paths([p for p, _ in to_embed], batch_size=batch_size, progress=progress)
    report.errors.update(embedded.failed)
    probs = None
    if head is not None and head.backbone_version == embedder.model_version and len(embedded.paths):
        probs = head.probabilities(embedded.vectors)
    results = classify(
        embedded.vectors, index, config.decision, probs, fusion_weight if probs is not None else None
    )
    for path, vec, result in zip(embedded.paths, embedded.vectors, results):
        target = targets_by_path[path]
        report.items.append(
            ScanItem(
                path=path,
                source=target.label,
                result=result,
                destination=destination_for(result, config),
                action=target.action,
                embedding=vec,
            )
        )
    return report


def apply_scan(
    config: Config,
    report: ScanReport,
    store: IndexStore,
    log: ActivityLog,
    model_version: str,
    batch_id: str,
    on_item: Callable[[ScanItem, FileOpResult | None, str | None], None] | None = None,
) -> ApplyReport:
    """Move or copy every scanned image to its destination.

    - Auto-sorted images go to their category and their embedding is added to
      the index, so the category gains an example without retraining.
    - Uncertain and unknown images go to ``_Unsorted`` (created if missing).
    - Every move/copy is recorded in the activity log, so it can be undone.
    - Duplicates are logged and left where they are.
    - A failure on one file is recorded in the report; the others continue.

    ``on_item(item, op, error)`` is called after each file (for progress output).
    """
    out = ApplyReport(batch_id=batch_id)
    for path, match in report.duplicates.items():
        log.record(
            batch_id,
            ActionKind.DUPLICATE,
            path,
            None,
            model_version=model_version,
            note=f"{match.kind} duplicate of {match.existing} (distance {match.distance}); left in place",
        )
    for item in report.items:
        r = item.result
        is_category = r.decision == Decision.AUTO_SORT and r.category is not None
        try:
            op_fn = copy_file if item.action == "copy" else move_file
            # Only _Unsorted may be created here; category folders must already exist (rule 7).
            op = op_fn(item.path, item.destination, create_dir=not is_category)
        except (MoveError, OSError) as exc:
            out.errors[item.path] = str(exc)
            if on_item is not None:
                on_item(item, None, str(exc))
            continue

        log.record(
            batch_id,
            ActionKind.COPY if item.action == "copy" else ActionKind.MOVE,
            item.path,
            op.destination,
            decision=r.decision.value,
            category=r.category,
            reason=r.reason.value,
            best=r.best,
            margin=r.margin,
            top_scores=[(c.category, c.score) for c in r.top],
            model_version=model_version,
            sha256=op.sha256,
            size=op.size,
        )

        indexed = False
        if is_category and item.embedding is not None:
            st = op.destination.stat()
            store.upsert(
                model_version,
                [
                    IndexEntry(
                        path=relative_key(op.destination, config.library),
                        category=r.category,
                        size=st.st_size,
                        mtime_ns=st.st_mtime_ns,
                        embedding=item.embedding,
                    )
                ],
            )
            indexed = True
        out.applied.append(AppliedItem(item, op, indexed))
        if on_item is not None:
            on_item(item, op, None)
    return out
