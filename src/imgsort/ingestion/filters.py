"""Filter & Validator: image extensions only, ignore tiny images,
temporary download files and corrupt files, wait for stable file size.

Status (Phase 1): extension and minimum-size checks. Corruption is caught
when the image is embedded. Stable-size checks come in Phase 2 (watcher).
"""

from __future__ import annotations

from pathlib import Path

from PIL import Image

IMAGE_EXTENSIONS: frozenset[str] = frozenset(
    {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".gif", ".tif", ".tiff", ".heic", ".heif"}
)
"""Lower-case file extensions treated as images."""


def has_image_extension(path: Path) -> bool:
    """Return True if the file name ends in a known image extension (case-insensitive)."""
    return path.suffix.lower() in IMAGE_EXTENSIONS


def image_dimensions(path: Path) -> tuple[int, int] | None:
    """Width and height from the image header, or None if it cannot be read."""
    try:
        with Image.open(path) as img:
            return img.size
    except (OSError, ValueError, Image.DecompressionBombError):
        return None


def too_small(size: tuple[int, int], min_size_px: int) -> bool:
    """True if the shorter side is below ``min_size_px`` (icons, tiny thumbnails)."""
    return min(size) < min_size_px
