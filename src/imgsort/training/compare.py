"""Backbone comparison (Architecture.md 8.2, notebook 02): speed and similarity quality.

Each backbone gives scores on its own scale, so thresholds tuned for one do
not fit another. The comparison therefore uses **threshold-free** measures:

- ``loo_accuracy``: leave-one-out top-1 accuracy on the library (each image
  scored against all others),
- ``test_accuracy``: top-1 accuracy on the external test set's known images,
- ``unknown_auc``: ROC AUC of the best score for known (positive) vs unknown
  (negative) test images: 1.0 = a threshold exists that separates them
  perfectly, 0.5 = no better than chance,
- ``images_per_second``: embedding speed on this machine (image decoding
  included, after a warm-up).

Embeddings here are computed in memory only; the library index is not touched.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import numpy as np

from imgsort.config import Config
from imgsort.decision.scoring import category_scores
from imgsort.index.store import IndexData
from imgsort.model.embedder import Embedder
from imgsort.training.dataset import without
from imgsort.training.evaluate import external_test_set


@dataclass
class ScoreSet:
    """Best category scores, for distributions and threshold choice."""

    known_best: np.ndarray = field(default_factory=lambda: np.zeros(0))
    known_correct: np.ndarray = field(default_factory=lambda: np.zeros(0, bool))  # top-1 right?
    unknown_best: np.ndarray = field(default_factory=lambda: np.zeros(0))

    @property
    def accuracy(self) -> float | None:
        return float(self.known_correct.mean()) if len(self.known_correct) else None

    @property
    def unknown_auc(self) -> float | None:
        if not len(self.known_best) or not len(self.unknown_best):
            return None
        from sklearn.metrics import roc_auc_score

        y = np.r_[np.ones(len(self.known_best)), np.zeros(len(self.unknown_best))]
        return float(roc_auc_score(y, np.r_[self.known_best, self.unknown_best]))


@dataclass
class BackboneComparison:
    name: str
    model_version: str = ""
    dim: int = 0
    n_library: int = 0
    images_per_second: float = 0.0
    loo_accuracy: float | None = None
    test_accuracy: float | None = None
    unknown_auc: float | None = None
    scores: ScoreSet = field(default_factory=ScoreSet)
    error: str | None = None

    def as_dict(self) -> dict:
        d = {k: getattr(self, k) for k in (
            "name", "model_version", "dim", "n_library", "images_per_second",
            "loo_accuracy", "test_accuracy", "unknown_auc", "error")}
        d["scores"] = {
            "known_best": self.scores.known_best.tolist(),
            "known_correct": self.scores.known_correct.tolist(),
            "unknown_best": self.scores.unknown_best.tolist(),
        }
        return d


def labelled_library(config: Config) -> list[tuple[Path, str]]:
    """(image, category) for every image in the category folders (not ``_Unsorted``)."""
    from imgsort.ingestion.filters import has_image_extension

    out: list[tuple[Path, str]] = []
    if not config.library.is_dir():
        return out
    for folder in sorted(config.library.iterdir()):
        if not folder.is_dir() or folder.name.startswith(".") or folder.name == config.unsorted_folder:
            continue
        out.extend(
            (f, folder.name)
            for f in sorted(folder.iterdir())
            if f.is_file() and not f.name.startswith(".") and has_image_extension(f)
        )
    return out


def _best(queries: np.ndarray, index: IndexData, config: Config):
    ranked = category_scores(queries, index, method=config.decision.scoring, top_k=config.decision.top_k)
    return [r[0] if r else None for r in ranked]


def score_set(
    config: Config,
    index: IndexData,
    known_vectors: np.ndarray,
    known_labels: list[str],
    unknown_vectors: np.ndarray,
) -> ScoreSet:
    """Best scores of labelled and unknown queries against ``index``."""
    known = _best(known_vectors, index, config) if len(known_labels) else []
    unknown = _best(unknown_vectors, index, config) if len(unknown_vectors) else []
    return ScoreSet(
        np.array([b.score if b else 0.0 for b in known]),
        np.array([bool(b and b.category == lab) for b, lab in zip(known, known_labels)], dtype=bool),
        np.array([b.score if b else 0.0 for b in unknown]),
    )


def leave_one_out_accuracy(config: Config, index: IndexData) -> float | None:
    """Top-1 accuracy when each library image is scored against all the others."""
    if len(index) < 2:
        return None
    correct = 0
    for i, (path, cat) in enumerate(zip(index.paths, index.categories)):
        best = _best(index.vectors[i : i + 1], without(index, {path}), config)[0]
        correct += bool(best and best.category == cat)
    return correct / len(index)


def compare_backbones(
    config: Config,
    names: list[str],
    make: Callable[[str], Embedder],
    on_backbone: Callable[[str], None] | None = None,
) -> list[BackboneComparison]:
    """Embed the library and the external test set with each backbone and measure it."""
    library = labelled_library(config)
    known, unknown = external_test_set(config)
    out = []
    for name in names:
        if on_backbone:
            on_backbone(name)
        row = BackboneComparison(name)
        try:
            embedder = make(name)
            row.model_version, row.dim = embedder.model_version, embedder.dim
            if library:
                embedder.embed_paths([library[0][0]])  # warm-up (CUDA init, cuDNN autotune)
            start = time.perf_counter()
            emb = embedder.embed_paths([p for p, _ in library])
            elapsed = time.perf_counter() - start
            label = dict(library)
            index = IndexData(
                embedder.model_version,
                [p.relative_to(config.library).as_posix() for p in emb.paths],
                [label[p] for p in emb.paths],
                emb.vectors,
            )
            row.n_library = len(index)
            row.images_per_second = len(library) / elapsed if elapsed > 0 else 0.0
            row.loo_accuracy = leave_one_out_accuracy(config, index)

            k_emb = embedder.embed_paths([p for p, _ in known])
            k_label = dict(known)
            u_emb = embedder.embed_paths(unknown)
            row.scores = score_set(config, index, k_emb.vectors, [k_label[p] for p in k_emb.paths], u_emb.vectors)
            row.test_accuracy = row.scores.accuracy
            row.unknown_auc = row.scores.unknown_auc
        except Exception as exc:  # noqa: BLE001 - one failing backbone must not stop the comparison
            row.error = str(exc)
        finally:
            embedder = None
            try:
                import torch

                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            except ImportError:  # pragma: no cover
                pass
        out.append(row)
    return out
