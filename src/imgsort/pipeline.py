"""Sort pipeline (Architecture.md section 4.1), Phase 1: dry-run only.

source folders → scanner → filters → embedder → scoring against the index →
decision engine → planned destination. Nothing is moved; the result says what
*would* happen. Moving, name-clash handling and the activity log arrive in
Phase 2 (``actions/``).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

from imgsort.config import Config
from imgsort.decision.engine import Decision, DecisionResult, classify
from imgsort.index.store import IndexData
from imgsort.ingestion.filters import image_dimensions, too_small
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


@dataclass(frozen=True)
class ScanItem:
    """The outcome for one image."""

    path: Path
    source: str
    result: DecisionResult
    destination: Path  # folder the image would go to


@dataclass
class ScanReport:
    """Everything a scan found and decided."""

    items: list[ScanItem] = field(default_factory=list)
    skipped: dict[Path, str] = field(default_factory=dict)
    errors: dict[Path, str] = field(default_factory=dict)
    missing_folders: list[Path] = field(default_factory=list)

    def count(self, decision: Decision) -> int:
        return sum(1 for i in self.items if i.result.decision == decision)


def _is_within(child: Path, parent: Path) -> bool:
    return child == parent or parent in child.parents


def scan_targets(config: Config, folder: Path | None = None) -> list[ScanTarget]:
    """The folders a scan covers: one explicit folder, or all enabled sources.

    Raises:
        ScanError: If the folder is the library or inside it (hard rule 3).
    """
    if folder is not None:
        path = Path(folder).expanduser().resolve()
        if _is_within(path, config.library):
            raise ScanError(f"{path} is the library or inside it; the library can never be a source")
        # Top level only, so a folder that contains the library never walks into it.
        return [ScanTarget(path, path.name or str(path), recursive=False)]
    return [
        ScanTarget(src.path, src.path.name, src.recursive) for src in config.sources if src.enabled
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
) -> ScanReport:
    """Score every image in ``targets`` and decide where it would go (no file changes).

    Args:
        index: Library embeddings; must use the embedder's model version.
        progress: Called with the number of images processed.
        on_total: Called once with the number of images to embed.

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
    to_embed: list[tuple[Path, str]] = []
    for target in targets:
        if not target.path.is_dir():
            report.missing_folders.append(target.path)
            continue
        found = scan_folder(target.path, config.exclude, recursive=target.recursive)
        report.skipped.update(found.skipped)
        for path in found.candidates:
            if _is_within(path, config.library):  # a recursive parent source must never enter the library
                continue
            size = image_dimensions(path)
            if size is None:
                report.errors[path] = "cannot read image"
            elif too_small(size, config.exclude.min_image_size_px):
                report.skipped[path] = f"too small ({size[0]}×{size[1]} px)"
            else:
                to_embed.append((path, target.label))

    if on_total is not None:
        on_total(len(to_embed))
    if not to_embed:
        return report

    labels = dict(to_embed)
    embedded = embedder.embed_paths([p for p, _ in to_embed], batch_size=batch_size, progress=progress)
    report.errors.update(embedded.failed)
    results = classify(embedded.vectors, index, config.decision)
    for path, result in zip(embedded.paths, results):
        report.items.append(ScanItem(path, labels[path], result, destination_for(result, config)))
    return report

