"""Tests for the backbone comparison and report figures (fake embedders, no GPU, no downloads)."""

from pathlib import Path

import numpy as np
import pytest

from imgsort.config import config_from_dict
from imgsort.index.store import IndexData
from imgsort.training.compare import ScoreSet, compare_backbones, labelled_library, leave_one_out_accuracy
from imgsort.training.evaluate import EvalResult
from tests.fakes import FakeEmbedder, make_image


@pytest.fixture
def cfg(tmp_path: Path):
    c = config_from_dict({
        "library": str(tmp_path / "lib"), "test_set": str(tmp_path / "ts"),
        "decision": {"scoring": "top_k", "high_threshold": 0.9, "low_threshold": 0.8},
    })
    for i in range(4):
        make_image(c.library / "Reds" / f"r{i}.png", (230 - 10 * i, 20, 20))
        make_image(c.library / "Blues" / f"b{i}.png", (20, 20, 230 - 10 * i))
    make_image(c.library / "_Unsorted" / "x.png", (9, 9, 9))
    make_image(c.test_set / "Reds" / "t.png", (210, 25, 25))
    make_image(c.test_set / "_unknown" / "g.png", (20, 220, 20))
    return c


def test_labelled_library_skips_unsorted(cfg) -> None:
    lib = labelled_library(cfg)
    assert len(lib) == 8 and {c for _, c in lib} == {"Reds", "Blues"}


def test_score_set_auc() -> None:
    perfect = ScoreSet(np.array([0.9, 0.8]), np.array([True, False]), np.array([0.1, 0.2]))
    assert perfect.unknown_auc == 1.0 and perfect.accuracy == 0.5
    assert ScoreSet(np.array([0.9]), np.array([True]), np.zeros(0)).unknown_auc is None


def test_leave_one_out() -> None:
    v = np.array([[1, 0], [0.99, 0.1], [0, 1], [0.1, 0.99]], np.float32)
    v /= np.linalg.norm(v, axis=1, keepdims=True)
    index = IndexData("v", ["a1", "a2", "b1", "b2"], ["A", "A", "B", "B"], v)
    cfg = config_from_dict({"library": "/tmp/x", "decision": {"scoring": "best_match"}})
    assert leave_one_out_accuracy(cfg, index) == 1.0


def test_compare_backbones_with_failure(cfg) -> None:
    def make(name):
        if name == "bad":
            raise RuntimeError("no weights")
        return FakeEmbedder()

    rows = compare_backbones(cfg, ["fake", "bad"], make)
    good, bad = rows
    assert good.error is None and good.n_library == 8 and good.dim == 3
    assert good.loo_accuracy == 1.0 and good.test_accuracy == 1.0
    assert good.unknown_auc is not None and good.images_per_second > 0
    assert bad.error == "no weights"
    assert good.as_dict()["scores"]["unknown_best"]


def test_figures_are_written(tmp_path: Path, cfg) -> None:
    pytest.importorskip("matplotlib")
    from imgsort.report import plot_backbones, plot_confusion, plot_score_distributions, plot_training_curve

    rows = compare_backbones(cfg, ["fake"], lambda n: FakeEmbedder())
    r = EvalResult(n=2, correct_top1=1, labels=["A", "B"], confusion=np.array([[1, 0], [1, 0]]))
    files = [
        plot_backbones(rows, tmp_path / "b.png"),
        plot_score_distributions(rows[0].scores, 0.3, 0.6, tmp_path / "s.png", "t"),
        plot_confusion(r, tmp_path / "c.png", "t"),
        plot_training_curve([{"epoch": 1, "train_loss": 1.0, "val_accuracy": 0.5},
                             {"epoch": 2, "train_loss": 0.5, "val_accuracy": 0.8}], tmp_path / "l.png", "t"),
    ]
    assert all(f.is_file() and f.stat().st_size > 1000 for f in files)
