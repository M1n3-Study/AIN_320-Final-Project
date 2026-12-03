"""Trainer: Level 1 (head on cached embeddings) and Level 2 (fine-tune top blocks).

Level 1 (Architecture.md 1.3–1.4, 3.5):

1. Build the dataset from the index (stable train / val / test split).
2. Fit logistic-regression heads for a few regularisation strengths; keep the
   one with the best validation accuracy.
3. Tune the fusion weight ``w`` on the validation set (similarity against
   the training images only).
4. Refit the head on train + val.
5. Evaluate on the test set against Level 0 and the current model; the new
   model is **promoted only if it beats the current one** (``force``
   overrides). Test images are never matched against themselves.

Level 1 leaves the backbone unchanged, so the index stays valid.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from imgsort.actions.activity_log import ActivityLog
from imgsort.config import Config
from imgsort.index.store import IndexData
from imgsort.model.classifier import ClassifierHead, fit_head
from imgsort.training.dataset import Dataset, build_dataset, without
from imgsort.training.evaluate import EvalResult, evaluate
from imgsort.training.registry import ModelRecord, ModelRegistry

REGULARIZATION_GRID = (0.1, 0.3, 1.0, 3.0, 10.0)
FUSION_GRID = tuple(round(w, 1) for w in np.linspace(0.0, 1.0, 11))


class TrainError(Exception):
    """Raised when there is not enough data to train."""


@dataclass
class TrainResult:
    record: ModelRecord
    promoted: bool
    reason: str
    dataset: Dataset
    test_new: EvalResult
    test_baseline: EvalResult  # Level 0 (similarity only)
    test_current: EvalResult | None = None  # active model before this run, if compatible
    val_accuracy_by_c: dict[float, float] = field(default_factory=dict)
    val_accuracy_by_w: dict[float, float] = field(default_factory=dict)


def _check(ds: Dataset) -> None:
    if len(ds.categories) < 2:
        too_small = ", ".join(f"{c} ({n})" for c, n in ds.excluded.items()) or "none"
        raise TrainError(
            "Training needs at least two categories with enough images "
            f"(training.min_images_per_category). Big enough: {ds.categories or 'none'}; "
            f"too small: {too_small}"
        )
    for name in ("train", "val", "test"):
        split = getattr(ds, name)
        if len(split) == 0:
            raise TrainError(f"The {name} split is empty; add more images per category")
    missing = set(ds.categories) - set(ds.train.labels)
    if missing:
        raise TrainError(f"No training images for: {sorted(missing)}; add more images")


def _top1(head: ClassifierHead, vectors: np.ndarray, labels: list[str]) -> float:
    preds = np.asarray(head.categories)[head.predict_proba(vectors).argmax(axis=1)]
    return float(np.mean(preds == np.asarray(labels)))


def train_level1(
    config: Config,
    index: IndexData,
    registry: ModelRegistry,
    log: ActivityLog | None = None,
    force: bool = False,
) -> TrainResult:
    """Train, evaluate and (if better) promote a Level 1 head."""
    ds = build_dataset(config, index, log)
    _check(ds)
    version = index.model_version

    # 2. Regularisation strength by validation accuracy.
    by_c = {}
    for c in REGULARIZATION_GRID:
        head = fit_head(ds.train.vectors, ds.train.labels, version, c, ds.train.weights)
        by_c[c] = _top1(head, ds.val.vectors, ds.val.labels)
    best_c = max(REGULARIZATION_GRID, key=lambda c: (by_c[c], -abs(np.log10(c))))
    head = fit_head(ds.train.vectors, ds.train.labels, version, best_c, ds.train.weights)

    # 3. Fusion weight by validation accuracy (ties -> more similarity, the safer signal).
    train_ref = without(index, set(ds.val.paths) | set(ds.test.paths))
    by_w = {
        w: evaluate(ds.val.vectors, ds.val.labels, train_ref, config.decision, head, w).accuracy
        for w in FUSION_GRID
    }
    best_w = max(FUSION_GRID, key=lambda w: (by_w[w], w))

    # 4. Final head on train + val.
    tv_vectors = np.concatenate([ds.train.vectors, ds.val.vectors])
    tv_labels = ds.train.labels + ds.val.labels
    tv_weights = np.concatenate([ds.train.weights, ds.val.weights])
    head = fit_head(tv_vectors, tv_labels, version, best_c, tv_weights)

    # 5. Test: new vs Level 0 vs current.
    test_ref = without(index, set(ds.test.paths))
    test_new = evaluate(ds.test.vectors, ds.test.labels, test_ref, config.decision, head, best_w)
    test_base = evaluate(ds.test.vectors, ds.test.labels, test_ref, config.decision, None, 1.0)
    current = registry.active_head(version)
    test_cur = None
    if current is not None:
        cur_head, cur_rec = current
        test_cur = evaluate(
            ds.test.vectors, ds.test.labels, test_ref, config.decision, cur_head, cur_rec.fusion_weight
        )

    to_beat, beat_name = (test_cur, f"current model {registry.active_id}") if test_cur else (test_base, "Level 0")
    better = test_new.accuracy > to_beat.accuracy or (
        test_new.accuracy == to_beat.accuracy and test_new.auto_wrong < to_beat.auto_wrong
    )
    if better and test_new.accuracy > to_beat.accuracy:
        reason = f"beats {beat_name} on the test set ({test_new.accuracy:.1%} vs {to_beat.accuracy:.1%})"
    elif better:
        reason = (
            f"same test accuracy as {beat_name} ({test_new.accuracy:.1%}) but fewer wrong "
            f"auto-sorts ({test_new.auto_wrong} vs {to_beat.auto_wrong})"
        )
    elif force:
        reason = f"promoted with --force (test {test_new.accuracy:.1%} vs {beat_name} {to_beat.accuracy:.1%})"
    else:
        reason = f"does not beat {beat_name} on the test set ({test_new.accuracy:.1%} vs {to_beat.accuracy:.1%})"
    promote = better or force

    record = ModelRecord(
        id="",
        level=1,
        created=0.0,
        backbone_version=version,
        categories=head.categories,
        fusion_weight=best_w,
        file="",
        n_train=len(ds.train),
        n_val=len(ds.val),
        n_test=len(ds.test),
        regularization=best_c,
        metrics={
            "val_accuracy": by_w[best_w],
            "test_accuracy": test_new.accuracy,
            "test_auto_wrong": float(test_new.auto_wrong),
            "baseline_test_accuracy": test_base.accuracy,
        },
        library_size=len(index),
        corrections=ds.corrections,
    )
    record = registry.add(head, record, promote=promote)
    return TrainResult(record, promote, reason, ds, test_new, test_base, test_cur, by_c, by_w)
