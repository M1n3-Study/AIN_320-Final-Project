"""Filter & Validator: image extensions only, ignore tiny images,
temporary download files and corrupt files, wait for stable file size.

Status: only the extension check exists so far (Phase 1). Size, temp-file,
corruption and stable-size checks come in Phase 2.
"""

from __future__ import annotations

from pathlib import Path

IMAGE_EXTENSIONS: frozenset[str] = frozenset(
    {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".gif", ".tif", ".tiff", ".heic", ".heif"}
)
"""Lower-case file extensions treated as images."""


def has_image_extension(path: Path) -> bool:
    """Return True if the file name ends in a known image extension (case-insensitive)."""
    return path.suffix.lower() in IMAGE_EXTENSIONS
