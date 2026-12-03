"""Tests for imgsort.ingestion.dedup and duplicate handling in the pipeline."""

import shutil
from pathlib import Path

import pytest
from PIL import Image

from imgsort.actions.activity_log import ActionKind, ActivityLog, default_log_path
from imgsort.config import config_from_dict
from imgsort.index.indexer import update_index
from imgsort.index.store import IndexStore, default_index_path
from imgsort.ingestion.dedup import (
    DuplicateIndex,
    build_duplicate_index,
    fingerprint,
    hamming,
)
from imgsort.pipeline import apply_scan, run_scan, scan_targets
from tests.fakes import FakeEmbedder


def pattern(path: Path, seed: int, size: int = 128) -> Path:
    """A noisy image with structure, so perceptual hashes are meaningful."""
    path.parent.mkdir(parents=True, exist_ok=True)
    img = Image.effect_noise((size, size), 80).convert("RGB")
    Image.Image.paste(img, (seed * 40 % 255, 50, 200), (0, 0, size // 2, size // 2))
    img.save(path)
    return path


def test_hamming() -> None:
    assert hamming(0b1011, 0b0001) == 2


def test_exact_and_near_matches(tmp_path: Path) -> None:
    a = pattern(tmp_path / "a.png", 1)
    copy = tmp_path / "copy.png"
    shutil.copy(a, copy)
    resized = tmp_path / "small.jpg"
    Image.open(a).resize((64, 64)).save(resized, quality=85)
    other = pattern(tmp_path / "other.png", 5)

    idx = DuplicateIndex(near_max_distance=8)
    idx.add(a, fingerprint(a))
    assert idx.find(fingerprint(copy)).kind == "exact"
    near = idx.find(fingerprint(resized))
    assert near is not None and near.kind == "near" and near.existing == a
    assert idx.find(fingerprint(other)) is None


def test_near_detection_can_be_disabled(tmp_path: Path) -> None:
    a = pattern(tmp_path / "a.png", 1)
    resized = tmp_path / "small.jpg"
    Image.open(a).resize((64, 64)).save(resized, quality=85)
    idx = DuplicateIndex(detect_near=False)
    idx.add(a, fingerprint(a))
    assert idx.find(fingerprint(resized)) is None


def test_build_uses_and_refreshes_cache(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    lib = tmp_path / "lib"
    a = pattern(lib / "Cats" / "a.png", 1)
    pattern(lib / "_Unsorted" / "u.png", 2)
    cfg = config_from_dict({"library": str(lib)})
    with IndexStore(default_index_path(lib)) as store:
        idx = build_duplicate_index(cfg, store)
        assert len(idx) == 2
        assert set(store.cached_hashes()) == {"Cats/a.png", "_Unsorted/u.png"}

        from imgsort.ingestion import dedup

        calls: list[Path] = []
        real = dedup.fingerprint
        monkeypatch.setattr(dedup, "fingerprint", lambda p: calls.append(p) or real(p))
        build_duplicate_index(cfg, store)
        assert calls == []  # everything came from the cache

        a.unlink()
        build_duplicate_index(cfg, store)
        assert set(store.cached_hashes()) == {"_Unsorted/u.png"}  # stale entry pruned


def test_pipeline_leaves_duplicates_in_place_and_logs_them(tmp_path: Path) -> None:
    lib, src = tmp_path / "lib", tmp_path / "Downloads"
    for i in range(3):
        pattern(lib / "Cats" / f"{i}.png", i)
    cfg = config_from_dict(
        {
            "library": str(lib),
            "sources": [{"path": str(src)}],
            "decision": {"high_threshold": 0.0, "low_threshold": 0.0, "min_margin": 0.0},
        }
    )
    src.mkdir()
    dup = src / "same_as_0.png"
    shutil.copy(lib / "Cats" / "0.png", dup)
    first = pattern(src / "new.png", 9)
    twin = src / "new_twin.png"
    shutil.copy(first, twin)

    with IndexStore(default_index_path(lib)) as store, ActivityLog(default_log_path(lib)) as log:
        update_index(cfg, FakeEmbedder(), store)
        index = store.load("fake/v1")
        report = run_scan(
            cfg, FakeEmbedder(), index, scan_targets(cfg), log=log,
            duplicates=build_duplicate_index(cfg, store),
        )
        assert report.duplicates[dup].existing == lib / "Cats" / "0.png"
        assert report.duplicates[twin].existing == first  # duplicate within the batch
        assert [i.path for i in report.items] == [first]

        apply_scan(cfg, report, store, log, "fake/v1", "b1")
        logged = [a for a in log.recent(10) if a.kind == ActionKind.DUPLICATE]
        assert {a.source_path for a in logged} == {dup, twin}
        assert all(a.dest_path is None for a in logged)

    assert dup.exists() and twin.exists()  # duplicates never moved
    assert not first.exists()


def test_flat_images_are_not_near_duplicates(tmp_path: Path) -> None:
    red = tmp_path / "red.png"
    blue = tmp_path / "blue.png"
    Image.new("RGB", (100, 100), (230, 20, 20)).save(red)
    Image.new("RGB", (100, 100), (20, 20, 230)).save(blue)
    idx = DuplicateIndex(near_max_distance=8)
    idx.add(red, fingerprint(red))
    assert idx.find(fingerprint(blue)) is None
    same = tmp_path / "same.png"
    shutil.copy(red, same)
    assert idx.find(fingerprint(same)).kind == "exact"  # exact still works
