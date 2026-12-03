"""Tests for Phase 4: dataset builder, classifier head, evaluator, registry, trainer, engine rules."""

from pathlib import Path

import numpy as np
import pytest

from imgsort.actions.activity_log import ActionKind, ActivityLog, default_log_path
from imgsort.config import DecisionConfig, config_from_dict
from imgsort.decision.engine import Decision, Reason, classify, decide
from imgsort.decision.scoring import CategoryScore
from imgsort.index.store import IndexData
from imgsort.model.classifier import ClassifierHead, HeadError, fit_head
from imgsort.training.dataset import build_dataset, split_of, without
from imgsort.training.evaluate import evaluate, evaluate_unknown, external_test_set
from imgsort.training.registry import ModelRegistry
from imgsort.training.trainer import TrainError, train_level1
from tests.fakes import make_image

DIM = 16


def clusters(n_per: dict[str, int], spread: float = 0.15, seed: int = 0) -> IndexData:
    """Synthetic unit embeddings: one direction per category plus noise."""
    rng = np.random.default_rng(seed)
    centers = {c: rng.normal(size=DIM) for c in n_per}
    paths, cats, vecs = [], [], []
    for c, n in n_per.items():
        for i in range(n):
            v = centers[c] / np.linalg.norm(centers[c]) + rng.normal(0, spread, DIM)
            paths.append(f"{c}/{i:03d}.jpg")
            cats.append(c)
            vecs.append(v / np.linalg.norm(v))
    order = np.argsort(paths)
    return IndexData("fake/v1", [paths[i] for i in order], [cats[i] for i in order],
                     np.asarray(vecs, np.float32)[order])


@pytest.fixture
def cfg(tmp_path: Path):
    return config_from_dict(
        {
            "library": str(tmp_path / "lib"),
            "models_dir": str(tmp_path / "models"),
            "test_set": str(tmp_path / "test_set"),
            "decision": {"scoring": "top_k", "high_threshold": 0.5, "low_threshold": 0.3, "min_margin": 0.05},
            "training": {"min_images_per_category": 10},
        }
    )


# --- dataset -------------------------------------------------------------------


def test_split_is_stable_and_roughly_proportional() -> None:
    assert split_of("Cats/a.jpg", 0.15, 0.15) == split_of("Cats/a.jpg", 0.15, 0.15)
    splits = [split_of(f"x/{i}.jpg", 0.15, 0.15) for i in range(2000)]
    assert 0.11 < splits.count("test") / 2000 < 0.19
    assert 0.11 < splits.count("val") / 2000 < 0.19


def test_build_dataset_excludes_small_categories(cfg) -> None:
    index = clusters({"A": 40, "B": 40, "Tiny": 4})
    ds = build_dataset(cfg, index)
    assert ds.categories == ["A", "B"] and ds.excluded == {"Tiny": 4}
    assert len(ds.train) + len(ds.val) + len(ds.test) == 80
    assert not set(ds.train.paths) & set(ds.test.paths)
    # Adding images never moves existing ones between splits.
    bigger = build_dataset(cfg, clusters({"A": 60, "B": 60, "Tiny": 4}))
    assert set(ds.test.paths) <= set(bigger.test.paths)


def test_user_corrections_are_weighted(cfg) -> None:
    index = clusters({"A": 30, "B": 30})
    with ActivityLog(default_log_path(cfg.library)) as log:
        log.record("b", ActionKind.MOVE, Path("/src/x.jpg"), cfg.library / index.paths[0], decision="user")
        ds = build_dataset(cfg, index, log)
    weights = {p: w for split in (ds.train, ds.val, ds.test) for p, w in zip(split.paths, split.weights)}
    assert weights[index.paths[0]] == cfg.training.correction_weight
    assert weights[index.paths[1]] == 1.0 and ds.corrections == 1


def test_without_removes_paths() -> None:
    index = clusters({"A": 5})
    assert len(without(index, {index.paths[0]})) == 4


# --- head ---------------------------------------------------------------------


def test_head_learns_and_roundtrips(tmp_path: Path) -> None:
    index = clusters({"A": 30, "B": 30, "C": 30})
    head = fit_head(index.vectors, index.categories, "fake/v1")
    probs = head.predict_proba(index.vectors)
    assert np.allclose(probs.sum(axis=1), 1.0, atol=1e-5)
    acc = np.mean(np.asarray(head.categories)[probs.argmax(1)] == np.asarray(index.categories))
    assert acc > 0.95
    head.save(tmp_path / "h.npz")
    loaded = ClassifierHead.load(tmp_path / "h.npz")
    assert loaded.categories == head.categories and loaded.backbone_version == "fake/v1"
    assert np.allclose(loaded.predict_proba(index.vectors), probs, atol=1e-6)


def test_binary_head(tmp_path: Path) -> None:
    index = clusters({"A": 20, "B": 20})
    head = fit_head(index.vectors, index.categories, "v")
    p = head.probabilities(index.vectors[:1])[0]
    assert set(p) == {"A", "B"} and p[index.categories[0]] > 0.5


def test_head_needs_two_categories() -> None:
    with pytest.raises(HeadError):
        fit_head(np.ones((3, DIM)), ["A", "A", "A"], "v")


def test_head_dimension_check() -> None:
    head = fit_head(*_xy(), "v")
    with pytest.raises(HeadError, match="dimension"):
        head.predict_proba(np.ones((1, 3)))


def _xy():
    index = clusters({"A": 10, "B": 10})
    return index.vectors, index.categories


# --- engine rules at Level 1 ------------------------------------------------------


CFG = DecisionConfig(high_threshold=0.5, low_threshold=0.3, min_margin=0.05, min_probability=0.6)


def test_unknown_decided_on_similarity_even_if_classifier_is_sure() -> None:
    fused = [CategoryScore("Dogs", 0.9), CategoryScore("Cats", 0.1)]
    r = decide(fused, CFG, {"Dogs": 10}, similarity_best=0.2, probabilities={"Dogs": 0.99})
    assert (r.decision, r.reason) == (Decision.UNKNOWN, Reason.LOW_SIMILARITY)


def test_unsure_classifier_blocks_auto_sort() -> None:
    fused = [CategoryScore("Dogs", 0.7), CategoryScore("Cats", 0.3)]
    r = decide(fused, CFG, {"Dogs": 10}, similarity_best=0.6, probabilities={"Dogs": 0.55, "Cats": 0.45})
    assert r.reason == Reason.CLASSIFIER_UNSURE
    r2 = decide(fused, CFG, {"Dogs": 10}, similarity_best=0.6, probabilities={"Cats": 1.0})  # new category
    assert r2.decision == Decision.AUTO_SORT


def test_classify_uses_fusion_weight_override() -> None:
    index = clusters({"A": 5, "B": 5})
    q = index.vectors[:1]
    probs = [{"A": 0.0, "B": 1.0}]  # classifier strongly (and wrongly) prefers B
    sim_only = classify(q, index, CFG, probs, fusion_weight=1.0)[0]
    prob_only = classify(q, index, CFG, probs, fusion_weight=0.0)[0]
    assert sim_only.top[0].category == "A" and prob_only.top[0].category == "B"


# --- evaluator ----------------------------------------------------------------


def test_evaluate_counts_outcomes(cfg) -> None:
    index = clusters({"A": 20, "B": 20}, spread=0.05)
    test = [0, 1, 25]
    ref = without(index, {index.paths[i] for i in test})
    r = evaluate(index.vectors[test], [index.categories[i] for i in test], ref, cfg.decision)
    assert r.n == 3 and r.accuracy == 1.0
    assert r.auto_correct + r.auto_wrong + r.to_unsorted == 3
    assert r.confusion.sum() == 3 and r.labels == ["A", "B"]


def test_evaluate_unknown(cfg) -> None:
    index = clusters({"A": 20, "B": 20}, spread=0.05)
    rng = np.random.default_rng(5)
    far = rng.normal(size=(5, DIM)).astype(np.float32)
    far /= np.linalg.norm(far, axis=1, keepdims=True)
    u = evaluate_unknown(far, index, cfg.decision)
    assert u.n == 5 and 0.0 <= u.rate <= 1.0


def test_external_test_set_layout(cfg) -> None:
    make_image(cfg.library / "Cats" / "x.png")
    make_image(cfg.test_set / "cats" / "t1.png")  # matches category Cats (case-insensitive)
    make_image(cfg.test_set / "_unknown" / "car.png")
    make_image(cfg.test_set / "Guitars" / "g.png")  # not a library category -> unknown
    known, unknown = external_test_set(cfg)
    assert [(p.name, c) for p, c in known] == [("t1.png", "Cats")]
    assert sorted(p.name for p in unknown) == ["car.png", "g.png"]


# --- registry + trainer ----------------------------------------------------------


def test_train_promotion_rules(cfg) -> None:
    index = clusters({"A": 40, "B": 40, "C": 40}, spread=0.35)

    # Clean clusters: Level 1 only ties Level 0, so it is saved but not promoted.
    first = train_level1(cfg, index, ModelRegistry(cfg.models_dir))
    assert first.record.id == "v1" and first.record.level == 1
    assert not first.promoted and "does not beat Level 0" in first.reason
    assert ModelRegistry(cfg.models_dir).active_id is None
    assert first.test_new.n == len(first.dataset.test) > 0
    assert 0.0 <= first.record.fusion_weight <= 1.0

    # --force promotes anyway.
    forced = train_level1(cfg, index, ModelRegistry(cfg.models_dir), force=True)
    assert forced.promoted and ModelRegistry(cfg.models_dir).active_id == "v2"

    # Next run is compared with the active model, not Level 0, and does not replace it.
    third = train_level1(cfg, index, ModelRegistry(cfg.models_dir))
    assert third.test_current is not None and not third.promoted
    assert "current model v2" in third.reason
    assert ModelRegistry(cfg.models_dir).active_id == "v2"


def test_registry_backbone_mismatch_and_switching(cfg) -> None:
    index = clusters({"A": 30, "B": 30})
    train_level1(cfg, index, ModelRegistry(cfg.models_dir), force=True)
    reg = ModelRegistry(cfg.models_dir)
    assert reg.active_head("fake/v1") is not None
    assert reg.active_head("other/v2") is None  # never used with another backbone (rule 5)
    reg.deactivate()
    assert ModelRegistry(cfg.models_dir).active is None
    with pytest.raises(KeyError):
        reg.promote("v99")


def test_train_needs_enough_data(cfg) -> None:
    with pytest.raises(TrainError, match="at least two categories"):
        train_level1(cfg, clusters({"A": 40, "Tiny": 3}), ModelRegistry(cfg.models_dir))
