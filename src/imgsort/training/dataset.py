"""Dataset Builder: library folders -> train/val/test split, class balance,
user corrections weighted higher.

The library **is** the dataset: folder name = label. Level 1 trains on the
cached embeddings in the index, so building the dataset needs no images to
be decoded.

**Stable split.** Each image is assigned to train / val / test by a hash of
its path, so an image always stays in the same split as the library grows.
That keeps the test set fixed and makes model comparisons fair. Categories
with fewer than ``training.min_images_per_category`` images are left out of
training (they keep using similarity only, like brand-new categories).
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field

import numpy as np

from imgsort.actions.activity_log import ActivityLog
from imgsort.config import Config
from imgsort.index.store import IndexData, relative_key

SPLITS = ("train", "val", "test")


@dataclass
class Split:
    """One part of the dataset."""

    paths: list[str] = field(default_factory=list)
    labels: list[str] = field(default_factory=list)
    vectors: np.ndarray = field(default_factory=lambda: np.zeros((0, 0), np.float32))
    weights: np.ndarray = field(default_factory=lambda: np.zeros(0, np.float32))

    def __len__(self) -> int:
        return len(self.paths)


@dataclass
class Dataset:
    """Train / val / test splits plus what was left out."""

    model_version: str
    categories: list[str]  # trained categories, sorted
    train: Split
    val: Split
    test: Split
    excluded: dict[str, int] = field(default_factory=dict)  # too-small category -> image count
    corrections: int = 0  # images weighted as user corrections

    def class_counts(self) -> dict[str, dict[str, int]]:
        out: dict[str, dict[str, int]] = {}
        for name in SPLITS:
            split: Split = getattr(self, name)
            for lab in split.labels:
                out.setdefault(lab, {s: 0 for s in SPLITS})[name] += 1
        return dict(sorted(out.items()))


def split_of(path: str, val_fraction: float, test_fraction: float) -> str:
    """Stable split for a library path (depends only on the path)."""
    h = int.from_bytes(hashlib.sha1(path.encode("utf-8")).digest()[:8], "big") / 2**64
    if h < test_fraction:
        return "test"
    if h < test_fraction + val_fraction:
        return "val"
    return "train"


def corrected_paths(config: Config, log: ActivityLog | None) -> set[str]:
    """Library paths (relative) of images the user placed by hand (review, cluster, merge)."""
    if log is None:
        return set()
    out = set()
    for action in log.user_placements():
        try:
            out.add(relative_key(action.dest_path, config.library))
        except Exception:  # noqa: BLE001 - outside the library: not a training image
            continue
    return out


def build_dataset(config: Config, index: IndexData, log: ActivityLog | None = None) -> Dataset:
    """Build the Level 1 dataset from the index (one model version)."""
    t = config.training
    counts: dict[str, int] = {}
    for cat in index.categories:
        counts[cat] = counts.get(cat, 0) + 1
    trained = sorted(c for c, n in counts.items() if n >= t.min_images_per_category)
    excluded = {c: n for c, n in sorted(counts.items()) if n < t.min_images_per_category}
    corrected = corrected_paths(config, log)

    rows: dict[str, list[int]] = {s: [] for s in SPLITS}
    for i, (path, cat) in enumerate(zip(index.paths, index.categories)):
        if cat in trained:
            rows[split_of(path, t.val_fraction, t.test_fraction)].append(i)

    def make(idx: list[int]) -> Split:
        if not idx:
            dim = index.vectors.shape[1] if index.vectors.ndim == 2 else 0
            return Split(vectors=np.zeros((0, dim), np.float32))
        paths = [index.paths[i] for i in idx]
        weights = np.array(
            [t.correction_weight if p in corrected else 1.0 for p in paths], dtype=np.float32
        )
        return Split(paths, [index.categories[i] for i in idx], index.vectors[idx], weights)

    train, val, test = (make(rows[s]) for s in SPLITS)
    n_corr = sum(1 for p in index.paths if p in corrected)
    return Dataset(index.model_version, trained, train, val, test, excluded, n_corr)


def without(index: IndexData, paths: set[str]) -> IndexData:
    """A copy of the index without the given paths (so test images are not matched to themselves)."""
    keep = [i for i, p in enumerate(index.paths) if p not in paths]
    return IndexData(
        index.model_version,
        [index.paths[i] for i in keep],
        [index.categories[i] for i in keep],
        index.vectors[keep] if keep else index.vectors[:0],
    )
