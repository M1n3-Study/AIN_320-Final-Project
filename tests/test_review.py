"""Tests for imgsort.review.session and imgsort.decision.clustering."""

from pathlib import Path

import numpy as np
import pytest

from imgsort.actions.activity_log import ActionKind, ActivityLog, default_log_path
from imgsort.actions.undo import undo_last
from imgsort.config import ConfigError, config_from_dict
from imgsort.decision.clustering import propose_groups
from imgsort.index.indexer import update_index
from imgsort.index.store import IndexData, IndexStore, default_index_path
from imgsort.library import create_category
from imgsort.review.session import assign, load_review_items, unsorted_images
from tests.fakes import FakeEmbedder, make_image

RED, BLUE = (230, 20, 20), (20, 20, 230)


@pytest.fixture
def env(tmp_path: Path):
    lib = tmp_path / "lib"
    for i in range(3):
        make_image(lib / "Reds" / f"r{i}.png", (230 - 10 * i, 20, 20))
    make_image(lib / "_Unsorted" / "a_reddish.png", (210, 40, 30))
    make_image(lib / "_Unsorted" / "b_blue.png", BLUE)
    (lib / "_Unsorted" / "notes.txt").write_text("x")
    cfg = config_from_dict({"library": str(lib)})
    with IndexStore(default_index_path(lib)) as store, ActivityLog(default_log_path(lib)) as log:
        update_index(cfg, FakeEmbedder(), store)
        yield cfg, store, log


def test_unsorted_images(env) -> None:
    cfg, _, _ = env
    assert [p.name for p in unsorted_images(cfg)] == ["a_reddish.png", "b_blue.png"]


def test_load_review_items_scores_against_current_index(env) -> None:
    cfg, store, log = env
    loaded = load_review_items(cfg, FakeEmbedder(), store, log)
    assert [i.path.name for i in loaded.items] == ["a_reddish.png", "b_blue.png"]
    assert loaded.items[0].suggestions[0].category == "Reds"
    assert loaded.items[0].came_from is None  # not placed by imgsort in this test
    assert len(load_review_items(cfg, FakeEmbedder(), store, log, limit=1).items) == 1


def test_assign_existing_category_logs_indexes_and_undoes(env) -> None:
    cfg, store, log = env
    item = load_review_items(cfg, FakeEmbedder(), store, log).items[0]
    op = assign(cfg, item, "reds", store, log, "fake/v1", "b")  # case-insensitive
    assert op.destination == cfg.library / "Reds" / "a_reddish.png"
    assert store.category_counts("fake/v1") == {"Reds": 4}
    [action] = log.recent(1)
    assert action.kind == ActionKind.MOVE and action.decision == "user" and action.category == "Reds"

    undo_last(cfg, log, store, 1)
    assert (cfg.unsorted_path / "a_reddish.png").exists()
    assert store.category_counts("fake/v1") == {"Reds": 3}


def test_assign_new_category_requires_creating_it_first(env) -> None:
    cfg, store, log = env
    item = load_review_items(cfg, FakeEmbedder(), store, log).items[1]
    with pytest.raises(ConfigError, match="No category"):
        assign(cfg, item, "Blues", store, log, "fake/v1", "b")
    assert not (cfg.library / "Blues").exists()  # never created implicitly (rule 7)
    create_category(cfg, "Blues")
    assign(cfg, item, "Blues", store, log, "fake/v1", "b")
    assert store.category_counts("fake/v1")["Blues"] == 1


# --- clustering -------------------------------------------------------------


def unit(v):
    v = np.asarray(v, dtype=np.float32)
    return v / np.linalg.norm(v)


def test_propose_groups_finds_tight_groups() -> None:
    rng = np.random.default_rng(0)
    a = [unit([1, 0, 0] + rng.normal(0, 0.05, 3)) for _ in range(4)]
    b = [unit([0, 1, 0] + rng.normal(0, 0.05, 3)) for _ in range(3)]
    loner = [unit([0, 0, 1])]
    vectors = np.stack(a + b + loner)
    index = IndexData("v", ["Xs/1"], ["Xs"], np.stack([unit([0, 1, 0.1])]))

    groups = propose_groups(vectors, max_distance=0.3, min_group_size=3, index=index)

    assert [sorted(g.members) for g in groups] == [[0, 1, 2, 3], [4, 5, 6]]
    assert all(g.cohesion > 0.9 for g in groups)
    assert groups[1].closest_category == "Xs"


def test_min_group_size_and_small_inputs() -> None:
    two = np.stack([unit([1, 0]), unit([1, 0.01])])
    assert propose_groups(two, 0.3, min_group_size=3) == []
    assert len(propose_groups(two, 0.3, min_group_size=2)) == 1
    assert propose_groups(np.zeros((0, 2), np.float32), 0.3, 2) == []
    assert propose_groups(two[:1], 0.3, 2) == []
