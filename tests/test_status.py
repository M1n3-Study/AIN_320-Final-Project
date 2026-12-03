"""Tests for imgsort.status (read-only overview)."""

from pathlib import Path

from imgsort.config import config_from_dict
from imgsort.index.indexer import update_index
from imgsort.index.store import IndexStore, default_index_path
from imgsort.model.backbone import model_version_for
from imgsort.status import collect_status
from tests.fakes import FakeEmbedder, make_image


class VersionedFake(FakeEmbedder):
    """Fake embedder that claims the configured backbone's version."""

    model_version = model_version_for("mobilenet_v3_large", 224)


def make_cfg(tmp_path: Path):
    return config_from_dict(
        {
            "library": str(tmp_path / "lib"),
            "sources": [{"path": str(tmp_path / "Downloads")}, {"path": str(tmp_path / "gone")}],
            "model": {"device": "cpu"},
        }
    )


def test_status_before_index_is_read_only(tmp_path: Path) -> None:
    cfg = make_cfg(tmp_path)
    for i in range(3):
        make_image(cfg.library / "Cats" / f"{i}.png")
    make_image(tmp_path / "Downloads" / "new.png")

    st = collect_status(cfg, tmp_path / "c.yaml")

    assert not st.index_exists
    assert not (cfg.library / ".imgsort").exists()  # status must not create the index
    assert st.model_version == "mobilenet_v3_large/IMAGENET1K_V2/s224"
    assert st.device == "cpu" and st.training_level == 0
    assert [(c.name, c.on_disk, c.indexed, c.usable) for c in st.categories] == [("Cats", 3, 0, False)]
    assert st.pending_new_or_changed == 3
    assert [(s.path.name, s.exists, s.waiting) for s in st.sources] == [
        ("Downloads", True, 1),
        ("gone", False, 0),
    ]


def test_status_after_index(tmp_path: Path) -> None:
    cfg = make_cfg(tmp_path)
    for i in range(3):
        make_image(cfg.library / "Cats" / f"{i}.png")
    make_image(cfg.library / "Dogs" / "d.png")
    make_image(cfg.unsorted_path / "u.png")
    with IndexStore(default_index_path(cfg.library)) as store:
        update_index(cfg, VersionedFake(), store)

    st = collect_status(cfg, tmp_path / "c.yaml")
    assert st.index_exists and st.index_up_to_date
    assert st.indexed_total == 4
    assert {c.name: c.usable for c in st.categories} == {"Cats": True, "Dogs": False}
    assert st.unsorted_count == 1

    make_image(cfg.library / "Dogs" / "e.png")
    (cfg.library / "Cats" / "0.png").unlink()
    st = collect_status(cfg, tmp_path / "c.yaml")
    assert (st.pending_new_or_changed, st.pending_removed) == (1, 1)
    assert not st.index_up_to_date


def test_status_reports_index_from_other_model(tmp_path: Path) -> None:
    cfg = make_cfg(tmp_path)
    make_image(cfg.library / "Cats" / "a.png")
    with IndexStore(default_index_path(cfg.library)) as store:
        update_index(cfg, FakeEmbedder(), store)  # version "fake/v1", not the configured one
    st = collect_status(cfg, tmp_path / "c.yaml")
    assert st.other_index_versions == ["fake/v1"]
    assert st.indexed_total == 0
    assert st.pending_new_or_changed == 1


def test_status_missing_library(tmp_path: Path) -> None:
    st = collect_status(make_cfg(tmp_path), tmp_path / "c.yaml")
    assert not st.library_exists and st.categories == []
