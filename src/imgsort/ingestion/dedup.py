"""Duplicate Detector: exact (file hash) and near-duplicate (perceptual hash).

New images are compared with every image in the library (category folders
and ``_Unsorted``) and with images seen earlier in the same batch. A
duplicate is **left where it is** and reported; it is never moved or deleted.

Library fingerprints are cached in the index database (``file_hashes``),
keyed by path, size and modification time, so the library is only hashed
once.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import imagehash
from PIL import Image

from imgsort.actions.mover import sha256_of
from imgsort.config import Config
from imgsort.index.store import CachedHash, IndexStore, relative_key
from imgsort.ingestion.filters import has_image_extension


@dataclass(frozen=True)
class Fingerprint:
    sha256: str
    phash: int | None  # 64-bit perceptual hash, None if the image cannot be decoded


@dataclass(frozen=True)
class DuplicateMatch:
    kind: str  # "exact" | "near"
    existing: Path
    distance: int  # differing perceptual-hash bits (0 for exact)


def fingerprint(path: Path) -> Fingerprint:
    """SHA-256 of the content plus the perceptual hash of the image."""
    return Fingerprint(sha256_of(path), perceptual_hash(path))


def perceptual_hash(path: Path) -> int | None:
    try:
        with Image.open(path) as img:
            return int(str(imagehash.phash(img)), 16)
    except (OSError, ValueError, Image.DecompressionBombError):
        return None


def hamming(a: int, b: int) -> int:
    return (a ^ b).bit_count()


MIN_INFORMATIVE_BITS = 4
"""A perceptual hash with fewer than this many 1s (or 0s) comes from a flat,
almost featureless image (blank screenshot, solid colour). All such images
share nearly the same hash, so they are only matched exactly, never as near
duplicates."""


def is_informative(phash: int) -> bool:
    ones = phash.bit_count()
    return MIN_INFORMATIVE_BITS <= ones <= 64 - MIN_INFORMATIVE_BITS


@dataclass
class DuplicateIndex:
    """Fingerprints of known images, for duplicate lookups."""

    detect_near: bool = True
    near_max_distance: int = 4
    _by_sha: dict[str, Path] = field(default_factory=dict)
    _phashes: list[tuple[int, Path]] = field(default_factory=list)

    def add(self, path: Path, fp: Fingerprint) -> None:
        self._by_sha.setdefault(fp.sha256, path)
        if fp.phash is not None and is_informative(fp.phash):
            self._phashes.append((fp.phash, path))

    def find(self, fp: Fingerprint) -> DuplicateMatch | None:
        """The best match for ``fp``: exact first, then the nearest near-duplicate."""
        if fp.sha256 in self._by_sha:
            return DuplicateMatch("exact", self._by_sha[fp.sha256], 0)
        if not self.detect_near or fp.phash is None or not is_informative(fp.phash):
            return None
        best: tuple[int, Path] | None = None
        for ph, path in self._phashes:
            d = hamming(fp.phash, ph)
            if d <= self.near_max_distance and (best is None or d < best[0]):
                best = (d, path)
        return None if best is None else DuplicateMatch("near", best[1], best[0])

    def __len__(self) -> int:
        return len(self._by_sha)


def library_images(config: Config) -> list[Path]:
    """Images directly inside category folders and ``_Unsorted`` (hidden folders skipped)."""
    out: list[Path] = []
    if not config.library.is_dir():
        return out
    for folder in config.library.iterdir():
        if not folder.is_dir() or folder.name.startswith("."):
            continue
        out.extend(
            f
            for f in folder.iterdir()
            if f.is_file() and not f.name.startswith(".") and has_image_extension(f)
        )
    return sorted(out)


def build_duplicate_index(config: Config, store: IndexStore) -> DuplicateIndex:
    """Fingerprint the library (using and refreshing the cache) into a lookup index."""
    dup = DuplicateIndex(
        detect_near=config.duplicates.detect_near,
        near_max_distance=config.duplicates.near_max_distance,
    )
    cache = store.cached_hashes()
    fresh: dict[str, CachedHash] = {}
    seen: set[str] = set()
    for path in library_images(config):
        key = relative_key(path, config.library)
        seen.add(key)
        st = path.stat()
        cached = cache.get(key)
        if cached is None or cached.size != st.st_size or cached.mtime_ns != st.st_mtime_ns:
            fp = fingerprint(path)
            cached = CachedHash(
                st.st_size, st.st_mtime_ns, fp.sha256, None if fp.phash is None else f"{fp.phash:016x}"
            )
            fresh[key] = cached
        dup.add(path, Fingerprint(cached.sha256, None if cached.phash is None else int(cached.phash, 16)))
    if fresh:
        store.put_hashes(fresh)
    stale = [k for k in cache if k not in seen]
    if stale:
        store.remove_hashes(stale)
    return dup
