"""Tests for imgsort.decision.engine."""

import numpy as np
import pytest

from imgsort.config import DecisionConfig
from imgsort.decision.engine import Decision, Reason, classify, decide
from imgsort.decision.scoring import CategoryScore
from imgsort.index.store import IndexData

CFG = DecisionConfig(high_threshold=0.75, low_threshold=0.55, min_margin=0.05, min_category_size=3)
SIZES = {"A": 5, "B": 5, "Tiny": 1}


def scores(*pairs: tuple[str, float]) -> list[CategoryScore]:
    return [CategoryScore(c, s) for c, s in pairs]


def test_confident_auto_sort() -> None:
    r = decide(scores(("A", 0.9), ("B", 0.4), ("Tiny", 0.1), ("C", 0.0)), CFG, SIZES)
    assert (r.decision, r.reason, r.category) == (Decision.AUTO_SORT, Reason.CONFIDENT, "A")
    assert r.margin == pytest.approx(0.5)
    assert [c.category for c in r.top] == ["A", "B", "Tiny"]  # top 3 only


def test_low_similarity_is_unknown() -> None:
    r = decide(scores(("A", 0.5), ("B", 0.1)), CFG, SIZES)
    assert (r.decision, r.reason, r.category) == (Decision.UNKNOWN, Reason.LOW_SIMILARITY, None)


def test_between_thresholds_is_uncertain() -> None:
    r = decide(scores(("A", 0.7), ("B", 0.1)), CFG, SIZES)
    assert (r.decision, r.reason) == (Decision.UNCERTAIN, Reason.BETWEEN_THRESHOLDS)


def test_small_margin_is_uncertain() -> None:
    r = decide(scores(("A", 0.90), ("B", 0.88)), CFG, SIZES)
    assert (r.decision, r.reason) == (Decision.UNCERTAIN, Reason.SMALL_MARGIN)


def test_small_category_never_auto_sorts() -> None:
    r = decide(scores(("Tiny", 0.95), ("A", 0.2)), CFG, SIZES)
    assert (r.decision, r.reason, r.category) == (Decision.UNCERTAIN, Reason.CATEGORY_TOO_SMALL, None)


def test_threshold_boundaries_are_inclusive() -> None:
    assert decide(scores(("A", 0.75), ("B", 0.70)), CFG, SIZES).decision == Decision.AUTO_SORT
    assert decide(scores(("A", 0.55), ("B", 0.0)), CFG, SIZES).decision == Decision.UNCERTAIN


def test_single_category_margin_is_best_score() -> None:
    r = decide(scores(("A", 0.8)), CFG, SIZES)
    assert r.decision == Decision.AUTO_SORT and r.margin == pytest.approx(0.8)


def test_empty_scores_is_unknown() -> None:
    r = decide([], CFG, SIZES)
    assert (r.decision, r.reason, r.best) == (Decision.UNKNOWN, Reason.EMPTY_INDEX, None)


def test_classify_end_to_end() -> None:
    e = np.eye(3, dtype=np.float32)
    index = IndexData(
        "fake/v1",
        ["A/1", "A/2", "A/3", "B/1", "B/2", "B/3"],
        ["A", "A", "A", "B", "B", "B"],
        np.stack([e[0], e[0], e[0], e[1], e[1], e[1]]),
    )
    queries = np.stack([e[0], e[2], (e[0] + e[1]) / np.sqrt(2)]).astype(np.float32)
    results = classify(queries, index, CFG)
    assert [r.decision for r in results] == [Decision.AUTO_SORT, Decision.UNKNOWN, Decision.UNCERTAIN]
    assert results[0].category == "A"


def test_classify_uses_size_from_index() -> None:
    e = np.eye(2, dtype=np.float32)
    index = IndexData("fake/v1", ["A/1", "B/1"], ["A", "B"], np.stack([e[0], e[1]]))
    [r] = classify(e[:1], index, CFG)
    assert r.reason == Reason.CATEGORY_TOO_SMALL


def test_classify_rejects_wrong_probability_count() -> None:
    index = IndexData("fake/v1", ["A/1"], ["A"], np.eye(2, dtype=np.float32)[:1])
    with pytest.raises(ValueError, match="one entry per query"):
        classify(np.eye(2, dtype=np.float32), index, CFG, probabilities=[{}])
