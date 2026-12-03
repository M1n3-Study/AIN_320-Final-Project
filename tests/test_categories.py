"""Tests for category creation, rename and merge (and undoing them)."""

from pathlib import Path

import pytest

from imgsort.actions.activity_log import ActivityLog, default_log_path
from imgsort.actions.categories import merge_categories, rename_category
from imgsort.actions.undo import UndoStatus, undo_last
from imgsort.config import ConfigError, config_from_dict
from imgsort.index.indexer import update_index
from imgsort.index.store import IndexStore, default_index_path
from imgsort.library import create_category, find_category, validate_category_name
from tests.fakes import FakeEmbedder, make_image


@pytest.fixture
def env(tmp_path: Path):
    lib = tmp_path / "lib"
    for i in range(3):
        make_image(lib / "Guitar" / f"g{i}.png", (200, 100 + i * 10, 50))
        make_image(lib / "Guitars" / f"g{i}.png", (190, 110, 60 + i * 10))  # same names: clash on merge
    cfg = config_from_dict({"library": str(lib)})
    with IndexStore(default_index_path(lib)) as store, ActivityLog(default_log_path(lib)) as log:
        update_index(cfg, FakeEmbedder(), store)
        yield cfg, store, log


@pytest.mark.parametrize("bad", ["", "  ", ".hidden", "a/b", "a\\b", "what?", "_unsorted", "CON", "trail.", "x" * 101])
def test_invalid_names(env, bad: str) -> None:
    cfg, _, _ = env
    with pytest.raises(ConfigError):
        validate_category_name(bad, cfg)


def test_create_and_find_category(env) -> None:
    cfg, _, _ = env
    path = create_category(cfg, "  Cars ")
    assert path == cfg.library / "Cars" and path.is_dir()
    assert find_category(cfg, "cars") == "Cars"
    with pytest.raises(ConfigError, match="already exists"):
        create_category(cfg, "CARS")


def test_rename_updates_index_and_is_undoable(env) -> None:
    cfg, store, log = env
    rename_category(cfg, "Guitar", "Acoustic", store, log, "b")
    assert not (cfg.library / "Guitar").exists()
    assert len(list((cfg.library / "Acoustic").iterdir())) == 3
    counts = store.category_counts("fake/v1")
    assert counts == {"Acoustic": 3, "Guitars": 3}
    assert all(p.startswith(("Acoustic/", "Guitars/")) for p in store.load("fake/v1").paths)

    [item] = undo_last(cfg, log, store, 1).items
    assert item.status == UndoStatus.RESTORED
    assert (cfg.library / "Guitar").is_dir() and not (cfg.library / "Acoustic").exists()
    assert store.category_counts("fake/v1") == {"Guitar": 3, "Guitars": 3}


def test_rename_never_overwrites(env) -> None:
    cfg, store, log = env
    with pytest.raises(ConfigError, match="use merge"):
        rename_category(cfg, "Guitar", "guitars", store, log, "b")
    with pytest.raises(ConfigError, match="No category"):
        rename_category(cfg, "Nope", "X", store, log, "b")


def test_case_only_rename(env) -> None:
    cfg, store, log = env
    rename_category(cfg, "Guitar", "GUITAR", store, log, "b")
    assert find_category(cfg, "guitar") == "GUITAR"
    assert "GUITAR" in store.category_counts("fake/v1")


def test_merge_moves_everything_without_overwriting(env) -> None:
    cfg, store, log = env
    report = merge_categories(cfg, "Guitar", "Guitars", store, log, "b")
    assert len(report.moved) == 3 and not report.errors
    assert report.removed_folder and not (cfg.library / "Guitar").exists()
    names = sorted(p.name for p in (cfg.library / "Guitars").iterdir())
    assert names == ["g0 (1).png", "g0.png", "g1 (1).png", "g1.png", "g2 (1).png", "g2.png"]
    assert store.category_counts("fake/v1") == {"Guitars": 6}  # re-keyed, not re-embedded


def test_undo_merge_restores_files_and_index(env) -> None:
    cfg, store, log = env
    merge_categories(cfg, "Guitar", "Guitars", store, log, "b")
    report = undo_last(cfg, log, store, 3)
    assert all(i.status == UndoStatus.RESTORED for i in report.items)
    assert sorted(p.name for p in (cfg.library / "Guitar").iterdir()) == ["g0.png", "g1.png", "g2.png"]
    assert store.category_counts("fake/v1") == {"Guitar": 3, "Guitars": 3}


def test_merge_keeps_folder_with_other_files(env) -> None:
    cfg, store, log = env
    (cfg.library / "Guitar" / "notes.txt").write_text("keep me")
    report = merge_categories(cfg, "Guitar", "Guitars", store, log, "b")
    assert not report.removed_folder
    assert (cfg.library / "Guitar" / "notes.txt").exists()


def test_merge_into_itself(env) -> None:
    cfg, store, log = env
    with pytest.raises(ConfigError, match="itself"):
        merge_categories(cfg, "Guitar", "guitar", store, log, "b")
