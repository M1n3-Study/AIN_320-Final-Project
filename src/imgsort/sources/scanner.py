"""Scanner: one-time walk of a folder (backlog, removable drive, scan FOLDER).

Lists candidate files and the reason each skipped file was skipped. Image
content checks (size, corruption) happen later in the pipeline.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from imgsort.config import ExcludeConfig
from imgsort.ingestion.filters import has_image_extension


@dataclass
class FolderScan:
    """Files found in one folder."""

    folder: Path
    candidates: list[Path] = field(default_factory=list)
    skipped: dict[Path, str] = field(default_factory=dict)


def _is_hidden(path: Path, root: Path) -> bool:
    return any(part.startswith(".") for part in path.relative_to(root).parts)


def scan_folder(folder: Path, exclude: ExcludeConfig, recursive: bool = False) -> FolderScan:
    """List image files in ``folder`` (sorted), recording why others were skipped.

    Hidden files and folders are not reported as skipped, they are ignored.
    A missing folder gives an empty result.
    """
    result = FolderScan(folder=folder)
    if not folder.is_dir():
        return result
    entries = folder.rglob("*") if recursive else folder.iterdir()
    temp = {ext.lower() for ext in exclude.temp_extensions}
    for path in sorted(entries):
        if not path.is_file():
            continue
        if exclude.hidden and _is_hidden(path, folder):
            continue
        if path.suffix.lower() in temp:
            result.skipped[path] = "temporary download file"
        elif not has_image_extension(path):
            result.skipped[path] = "not an image"
        else:
            result.candidates.append(path)
    return result
