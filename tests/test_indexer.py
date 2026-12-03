"""Tests for imgsort.index.indexer (uses the fake embedder, no model weights)."""

import os
from pathlib import Path

import pytest

from imgsort.config import Config, config_from_dict
from imgsort.index.indexer import scan_library, update_index
from imgsort.index.store import IndexStore, default_index_path
from tests.fakes import FakeEmbedder, make_image


class OtherFake(FakeEmbedder):
    model_version = "fake/v2"


class CountingFake(FakeEmbedder):
    def __init__(self) -> None:
        self.embedded: list[Path] = []

    def embed_paths(self, paths, batch_size=32, progress=None):
        self.embedded.extend(paths)
        return super().embed_paths(paths, batch_size=batch_size, progress=progress)


@pytest.fixture
def cfg(tmp_path: Path) -> Config:
    lib = tmp_path / "lib"
    make_image(lib / "Cats" / "a.png", (220, 10, 10))
    make_image(lib / "Cats" / "b.png", (200, 20, 20))
    make_image(lib / "Dogs" / "c.png", (10, 10, 220))
    make_image(lib / "_Unsorted" / "x.png")  # not a category
    make_image(lib / ".imgsort" / "y.png")  # hidden
    make_image(lib / "loose.png")  # not in a category folder
    make_image(lib / "Cats" / "nested" / "z.png")  # only direct children are indexed
    (lib / "Cats" / "notes.txt").write_text("not an image")
    return config_from_dict({"library": str(lib)})


@pytest.fixture
def store(cfg: Config):
    with IndexStore(default_index_path(cfg.library)) as s:
        yield s


def test_scan_library_finds_only_category_images(cfg: Config) -> None:
    files = scan_library(cfg)
    assert [(f.key, f.category) for f in files] == [
        ("Cats/a.png", "Cats"),
        ("Cats/b.png", "Cats"),
        ("Dogs/c.png", "Dogs"),
    ]


def test_first_index_adds_everything(cfg: Config, store: IndexStore) -> None:
    seen: list[int] = []
    report = update_index(cfg, FakeEmbedder(), store, progress=seen.append)
    assert (report.added, report.updated, report.removed, report.unchanged) == (3, 0, 0, 0)
    assert report.category_counts == {"Cats": 2, "Dogs": 1}
    assert report.total == 3
    assert sum(seen) == 3


def test_second_run_embeds_nothing(cfg: Config, store: IndexStore) -> None:
    update_index(cfg, FakeEmbedder(), store)
    fake = CountingFake()
    report = update_index(cfg, fake, store)
    assert fake.embedded == []
    assert (report.added, report.unchanged) == (0, 3)


def test_changed_file_is_reembedded(cfg: Config, store: IndexStore) -> None:
    update_index(cfg, FakeEmbedder(), store)
    changed = cfg.library / "Cats" / "a.png"
    make_image(changed, (0, 255, 0), size=(120, 120))
    st = changed.stat()
    os.utime(changed, ns=(st.st_atime_ns, st.st_mtime_ns + 10_000_000_000))
    fake = CountingFake()
    report = update_index(cfg, fake, store)
    assert fake.embedded == [changed]
    assert (report.added, report.updated, report.unchanged) == (0, 1, 2)


def test_deleted_and_moved_files(cfg: Config, store: IndexStore) -> None:
    update_index(cfg, FakeEmbedder(), store)
    (cfg.library / "Dogs" / "c.png").unlink()
    (cfg.library / "Cats" / "b.png").rename(cfg.library / "Dogs" / "b.png")
    report = update_index(cfg, FakeEmbedder(), store)
    assert (report.added, report.removed) == (1, 2)
    assert report.category_counts == {"Cats": 1, "Dogs": 1}


def test_rebuild_reembeds_all(cfg: Config, store: IndexStore) -> None:
    update_index(cfg, FakeEmbedder(), store)
    fake = CountingFake()
    report = update_index(cfg, fake, store, rebuild=True)
    assert len(fake.embedded) == 3
    assert report.added == 3


def test_new_model_version_rebuilds_and_drops_old(cfg: Config, store: IndexStore) -> None:
    update_index(cfg, FakeEmbedder(), store)
    report = update_index(cfg, OtherFake(), store)
    assert report.added == 3
    assert report.dropped_versions == {"fake/v1": 3}
    assert store.model_versions() == ["fake/v2"]


def test_unreadable_file_is_reported_not_indexed(cfg: Config, store: IndexStore) -> None:
    bad = cfg.library / "Dogs" / "broken.jpg"
    bad.write_bytes(b"not an image")
    report = update_index(cfg, FakeEmbedder(), store)
    assert list(report.failed) == [bad]
    assert report.category_counts == {"Cats": 2, "Dogs": 1}


def test_file_that_becomes_unreadable_loses_its_entry(cfg: Config, store: IndexStore) -> None:
    update_index(cfg, FakeEmbedder(), store)
    target = cfg.library / "Dogs" / "c.png"
    target.write_bytes(b"corrupted")
    st = target.stat()
    os.utime(target, ns=(st.st_atime_ns, st.st_mtime_ns + 10_000_000_000))
    report = update_index(cfg, FakeEmbedder(), store)
    assert list(report.failed) == [target]
    assert report.category_counts == {"Cats": 2}


def test_missing_library_gives_empty_index(tmp_path: Path) -> None:
    cfg = config_from_dict({"library": str(tmp_path / "nope")})
    assert scan_library(cfg) == []
