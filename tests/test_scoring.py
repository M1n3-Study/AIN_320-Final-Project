"""Tests for imgsort.decision.scoring."""

import numpy as np
import pytest

from imgsort.decision.scoring import CategoryScore, category_scores, fuse
from imgsort.index.store import IndexData


def unit(*v: float) -> np.ndarray:
    a = np.asarray(v, dtype=np.float32)
    return a / np.linalg.norm(a)


@pytest.fixture
def index() -> IndexData:
    vecs = np.stack([unit(1, 0, 0), unit(1, 1, 0), unit(1, 0.2, 0), unit(0, 0, 1)])
    return IndexData("fake/v1", ["A/1", "A/2", "A/3", "B/1"], ["A", "A", "A", "B"], vecs)


def test_best_match(index: IndexData) -> None:
    [scores] = category_scores(unit(1, 0, 0)[None], index, "best_match")
    assert [s.category for s in scores] == ["A", "B"]
    assert scores[0].score == pytest.approx(1.0)
    assert scores[1].score == pytest.approx(0.0, abs=1e-6)


def test_top_k_mean(index: IndexData) -> None:
    q = unit(1, 0, 0)[None]
    [scores] = category_scores(q, index, "top_k", top_k=2)
    sims = sorted([1.0, float(unit(1, 1, 0) @ q[0]), float(unit(1, 0.2, 0) @ q[0])])[-2:]
    assert scores[0].score == pytest.approx(np.mean(sims))


def test_top_k_larger_than_category_uses_all(index: IndexData) -> None:
    [scores] = category_scores(unit(0, 0, 1)[None], index, "top_k", top_k=10)
    assert dict((s.category, s.score) for s in scores)["B"] == pytest.approx(1.0)


def test_centroid(index: IndexData) -> None:
    q = unit(1, 0, 0)[None]
    [scores] = category_scores(q, index, "centroid")
    c = index.vectors[:3].mean(axis=0)
    assert scores[0].score == pytest.approx(float(q[0] @ (c / np.linalg.norm(c))), rel=1e-5)


def test_multiple_queries(index: IndexData) -> None:
    out = category_scores(np.stack([unit(1, 0, 0), unit(0, 0, 1)]), index)
    assert [o[0].category for o in out] == ["A", "B"]


def test_empty_index_gives_empty_scores() -> None:
    empty = IndexData("fake/v1", [], [], np.zeros((0, 0), dtype=np.float32))
    assert category_scores(unit(1, 0, 0)[None], empty) == [[]]


def test_dimension_mismatch(index: IndexData) -> None:
    with pytest.raises(ValueError, match="does not match"):
        category_scores(np.ones((1, 5), dtype=np.float32), index)


def test_unknown_method(index: IndexData) -> None:
    with pytest.raises(ValueError, match="Unknown scoring"):
        category_scores(unit(1, 0, 0)[None], index, "max")


def test_fuse_similarity_only_at_level_0() -> None:
    sims = [CategoryScore("A", 0.9), CategoryScore("B", 0.5)]
    assert fuse(sims, None, 1.0) == sims
    assert fuse(sims, {"A": 0.0, "B": 1.0}, 1.0) == sims


def test_fuse_combines_and_reranks() -> None:
    sims = [CategoryScore("A", 0.6), CategoryScore("B", 0.5)]
    fused = fuse(sims, {"A": 0.1, "B": 0.9}, 0.5)
    assert [c.category for c in fused] == ["B", "A"]
    assert fused[0].score == pytest.approx(0.7)


def test_fuse_new_category_keeps_similarity() -> None:
    sims = [CategoryScore("New", 0.8), CategoryScore("A", 0.6)]
    fused = fuse(sims, {"A": 1.0}, 0.5)
    assert dict((c.category, c.score) for c in fused) == {"New": 0.8, "A": pytest.approx(0.8)}
