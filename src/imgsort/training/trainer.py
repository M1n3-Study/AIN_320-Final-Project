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

Level 2 (:func:`train_level2`) fine-tunes the top backbone blocks
(``training/finetune.py``), re-embeds the library with the new backbone,
then runs the same head fitting, fusion tuning and promotion test. Its
backbone version is new (``.../ft-vN/...``), so promotion means an index
rebuild (hard rule 5).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import numpy as np
import torch

from imgsort.actions.activity_log import ActivityLog
from imgsort.config import Config
from imgsort.index.store import IndexData
from imgsort.model.backbone import finetuned_version, load_backbone
from imgsort.model.classifier import ClassifierHead, fit_head
from imgsort.model.embedder import TorchEmbedder
from imgsort.training.finetune import EpochCallback, FinetuneResult, finetune_backbone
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


@dataclass
class _Fitted:
    head: ClassifierHead
    c: float
    w: float
    by_c: dict[float, float]
    by_w: dict[float, float]


def _fit_and_tune(config: Config, index: IndexData, ds: Dataset) -> _Fitted:
    """Choose C and the fusion weight on validation, then refit on train + val."""
    version = index.model_version
    by_c = {}
    for c in REGULARIZATION_GRID:
        head = fit_head(ds.train.vectors, ds.train.labels, version, c, ds.train.weights)
        by_c[c] = _top1(head, ds.val.vectors, ds.val.labels)
    best_c = max(REGULARIZATION_GRID, key=lambda c: (by_c[c], -abs(np.log10(c))))
    head = fit_head(ds.train.vectors, ds.train.labels, version, best_c, ds.train.weights)

    # Fusion weight by validation accuracy (ties -> more similarity, the safer signal).
    train_ref = without(index, set(ds.val.paths) | set(ds.test.paths))
    by_w = {
        w: evaluate(ds.val.vectors, ds.val.labels, train_ref, config.decision, head, w).accuracy
        for w in FUSION_GRID
    }
    best_w = max(FUSION_GRID, key=lambda w: (by_w[w], w))

    tv_vectors = np.concatenate([ds.train.vectors, ds.val.vectors])
    tv_labels = ds.train.labels + ds.val.labels
    tv_weights = np.concatenate([ds.train.weights, ds.val.weights])
    head = fit_head(tv_vectors, tv_labels, version, best_c, tv_weights)
    return _Fitted(head, best_c, best_w, by_c, by_w)


def _promotion(
    new: EvalResult, current: EvalResult | None, baseline: EvalResult, current_id: str | None, force: bool
) -> tuple[bool, str]:
    to_beat, beat_name = (current, f"current model {current_id}") if current else (baseline, "Level 0")
    better = new.accuracy > to_beat.accuracy or (
        new.accuracy == to_beat.accuracy and new.auto_wrong < to_beat.auto_wrong
    )
    if better and new.accuracy > to_beat.accuracy:
        reason = f"beats {beat_name} on the test set ({new.accuracy:.1%} vs {to_beat.accuracy:.1%})"
    elif better:
        reason = (
            f"same test accuracy as {beat_name} ({new.accuracy:.1%}) but fewer wrong "
            f"auto-sorts ({new.auto_wrong} vs {to_beat.auto_wrong})"
        )
    elif force:
        reason = f"promoted with --force (test {new.accuracy:.1%} vs {beat_name} {to_beat.accuracy:.1%})"
    else:
        reason = f"does not beat {beat_name} on the test set ({new.accuracy:.1%} vs {to_beat.accuracy:.1%})"
    return better or force, reason


def _current_eval(config: Config, index: IndexData, ds: Dataset, registry: ModelRegistry):
    """Level 0 and active-model results on the test split of ``index`` (the index in use now)."""
    test_ref = without(index, set(ds.test.paths))
    base = evaluate(ds.test.vectors, ds.test.labels, test_ref, config.decision, None, 1.0)
    current = registry.active_head(index.model_version)
    cur = None
    if current is not None:
        cur_head, cur_rec = current
        cur = evaluate(ds.test.vectors, ds.test.labels, test_ref, config.decision, cur_head, cur_rec.fusion_weight)
    return base, cur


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
    fitted = _fit_and_tune(config, index, ds)

    test_ref = without(index, set(ds.test.paths))
    test_new = evaluate(ds.test.vectors, ds.test.labels, test_ref, config.decision, fitted.head, fitted.w)
    test_base, test_cur = _current_eval(config, index, ds, registry)
    promote, reason = _promotion(test_new, test_cur, test_base, registry.active_id, force)

    record = _record(1, index, ds, fitted, test_new, test_base)
    record = registry.add(fitted.head, record, promote=promote)
    return TrainResult(record, promote, reason, ds, test_new, test_base, test_cur, fitted.by_c, fitted.by_w)


def _record(level: int, index: IndexData, ds: Dataset, fitted: _Fitted, test_new: EvalResult, test_base: EvalResult) -> ModelRecord:
    return ModelRecord(
        id="",
        level=level,
        created=0.0,
        backbone_version=index.model_version,
        categories=fitted.head.categories,
        fusion_weight=fitted.w,
        file="",
        n_train=len(ds.train),
        n_val=len(ds.val),
        n_test=len(ds.test),
        regularization=fitted.c,
        metrics={
            "val_accuracy": fitted.by_w[fitted.w],
            "test_accuracy": test_new.accuracy,
            "test_auto_wrong": float(test_new.auto_wrong),
            "baseline_test_accuracy": test_base.accuracy,
        },
        library_size=len(index),
        corrections=ds.corrections,
    )


@dataclass
class Level2Result(TrainResult):
    new_index: IndexData | None = None  # library embedded with the fine-tuned backbone
    finetune: FinetuneResult | None = None


def train_level2(
    config: Config,
    index: IndexData,
    registry: ModelRegistry,
    log: ActivityLog | None = None,
    force: bool = False,
    pretrained: bool = True,
    on_epoch: EpochCallback | None = None,
    on_stage: Callable[[str], None] | None = None,
) -> Level2Result:
    """Fine-tune the top blocks, re-embed the library, fit a head, compare, maybe promote.

    ``index`` is the index currently in use (for the dataset split and for
    comparing with the current model). Promotion changes the backbone, so the
    caller must rebuild the index for the new version (``result.new_index``
    already holds the new embeddings).
    """
    stage = on_stage or (lambda _msg: None)
    ds = build_dataset(config, index, log)
    _check(ds)
    lib = config.library
    model_id = registry.next_id()
    version = finetuned_version(config.model.backbone, config.model.image_size, model_id)

    stage("fine-tuning")
    ft = finetune_backbone(
        config,
        [lib / p for p in ds.train.paths], ds.train.labels, ds.train.weights,
        [lib / p for p in ds.val.paths], ds.val.labels,
        pretrained=pretrained, on_epoch=on_epoch,
    )

    stage("embedding the library with the fine-tuned backbone")
    backbone = load_backbone(config.model.backbone, config.model.image_size, config.model.device, pretrained=pretrained)
    backbone.model.load_state_dict(ft.backbone_state)
    backbone.model_version = version
    embedded = TorchEmbedder(backbone).embed_paths([lib / p for p in index.paths], batch_size=config.training.batch_size)
    rel = {lib / p: (p, c) for p, c in zip(index.paths, index.categories)}
    pairs = [rel[path] for path in embedded.paths]
    new_index = IndexData(version, [p for p, _ in pairs], [c for _, c in pairs], embedded.vectors)
    del backbone
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    stage("fitting the head and testing")
    new_ds = build_dataset(config, new_index, log)
    _check(new_ds)
    fitted = _fit_and_tune(config, new_index, new_ds)
    new_ref = without(new_index, set(new_ds.test.paths))
    test_new = evaluate(new_ds.test.vectors, new_ds.test.labels, new_ref, config.decision, fitted.head, fitted.w)
    test_base, test_cur = _current_eval(config, index, ds, registry)
    promote, reason = _promotion(test_new, test_cur, test_base, registry.active_id, force)

    record = _record(2, new_index, new_ds, fitted, test_new, test_base)
    record.base_backbone, record.image_size = config.model.backbone, config.model.image_size
    record.history = ft.history
    record.metrics.update({
        "finetune_best_val_accuracy": ft.best_val_accuracy,
        "finetune_seconds": ft.seconds,
        "finetune_best_epoch": float(ft.best_epoch),
    })
    record = registry.add(fitted.head, record, promote=promote, backbone_state=ft.backbone_state, model_id=model_id)
    return Level2Result(
        record, promote, reason, new_ds, test_new, test_base, test_cur, fitted.by_c, fitted.by_w,
        new_index=new_index, finetune=ft,
    )
