"""Tests for the job queue, the watcher event filter and the watch loop."""

import time
from pathlib import Path

import pytest

from imgsort.actions.activity_log import ActivityLog, default_log_path
from imgsort.config import config_from_dict
from imgsort.index.indexer import update_index
from imgsort.index.store import IndexStore, default_index_path
from imgsort.ingestion.job_queue import SettlingQueue
from imgsort.pipeline import ScanTarget
from imgsort.sources.watcher import SourceWatcher, run_watch, wanted, watch_targets
from tests.fakes import FakeEmbedder, make_image


class FakeClock:
    def __init__(self) -> None:
        self.t = 0.0

    def __call__(self) -> float:
        return self.t


# --- SettlingQueue -------------------------------------------------------------


def test_queue_releases_only_stable_files(tmp_path: Path) -> None:
    clock = FakeClock()
    q: SettlingQueue[str] = SettlingQueue(2.0, clock=clock)
    f = tmp_path / "a.jpg"
    f.write_bytes(b"part")
    q.offer(f, "src")
    assert q.ready() == []
    clock.t = 1.0
    f.write_bytes(b"partial download grows")  # still changing
    assert q.ready() == []
    clock.t = 2.5
    assert q.ready() == []  # stability timer restarted at t=1.0
    clock.t = 3.1
    assert q.ready() == [(f, "src")]
    assert len(q) == 0


def test_queue_drops_vanished_files_and_keeps_order(tmp_path: Path) -> None:
    clock = FakeClock()
    q: SettlingQueue[int] = SettlingQueue(0.0, clock=clock)
    files = [tmp_path / f"{i}.jpg" for i in range(3)]
    for i, f in enumerate(files):
        f.write_bytes(b"x")
        q.offer(f, i)
    files[1].unlink()
    assert [t for _, t in q.ready()] == [0, 2]


def test_queue_ignores_missing_file(tmp_path: Path) -> None:
    q: SettlingQueue[int] = SettlingQueue(0.0)
    q.offer(tmp_path / "nope.jpg", 1)
    assert len(q) == 0


# --- event filter ----------------------------------------------------------------


@pytest.fixture
def cfg(tmp_path: Path):
    return config_from_dict(
        {
            "library": str(tmp_path / "lib"),
            "sources": [
                {"path": str(tmp_path / "Downloads"), "mode": "watch"},
                {"path": str(tmp_path / "Scans"), "mode": "scan"},
                {"path": str(tmp_path / "Off"), "mode": "watch", "enabled": False},
            ],
            "decision": {"high_threshold": 0.95, "low_threshold": 0.8},
            "watch": {"settle_seconds": 0.0, "poll_interval": 0.05},
        }
    )


def test_watch_targets_only_enabled_existing_watch_sources(cfg, tmp_path: Path) -> None:
    for name in ("Downloads", "Scans", "Off"):
        (tmp_path / name).mkdir()
    assert [t.label for t in watch_targets(cfg)] == ["Downloads"]


def test_wanted_filter(cfg, tmp_path: Path) -> None:
    t = ScanTarget(tmp_path / "Downloads", "Downloads", recursive=False)
    d = tmp_path / "Downloads"
    assert wanted(d / "a.jpg", t, cfg)
    assert not wanted(d / "a.jpg.crdownload", t, cfg)
    assert not wanted(d / "doc.pdf", t, cfg)
    assert not wanted(d / ".hidden.png", t, cfg)
    assert not wanted(d / "sub" / "a.jpg", t, cfg)  # not recursive
    assert wanted(d / "sub" / "a.jpg", ScanTarget(d, "D", recursive=True), cfg)
    assert not wanted(tmp_path / "elsewhere.jpg", t, cfg)


# --- watch loop -----------------------------------------------------------------


def _indexed(cfg):
    for i in range(3):
        make_image(cfg.library / "Reds" / f"{i}.png", (230 - 10 * i, 20, 20))
    store = IndexStore(default_index_path(cfg.library))
    update_index(cfg, FakeEmbedder(), store)
    return store


def test_run_watch_sorts_a_batch_then_stops(cfg, tmp_path: Path) -> None:
    store = _indexed(cfg)
    src = tmp_path / "Downloads"
    red = make_image(src / "new.png", (225, 25, 20))
    q: SettlingQueue[ScanTarget] = SettlingQueue(0.0)
    q.offer(red, ScanTarget(src, "Downloads"))
    batches = []

    def on_batch(report, applied):
        batches.append((report, applied))

    with ActivityLog(default_log_path(cfg.library)) as log:
        stats = run_watch(
            cfg, FakeEmbedder(), store, log, q,
            dry_run=False, should_stop=lambda: len(batches) >= 1, on_batch=on_batch,
            sleep=lambda s: None,
        )
    store.close()
    assert stats.batches == 1 and stats.sorted == 1
    assert not red.exists()
    assert (cfg.library / "Reds" / "new.png").exists()


def test_run_watch_dry_run_moves_nothing(cfg, tmp_path: Path) -> None:
    store = _indexed(cfg)
    src = tmp_path / "Downloads"
    red = make_image(src / "new.png", (225, 25, 20))
    q: SettlingQueue[ScanTarget] = SettlingQueue(0.0)
    q.offer(red, ScanTarget(src, "Downloads"))
    seen = []
    with ActivityLog(default_log_path(cfg.library)) as log:
        run_watch(
            cfg, FakeEmbedder(), store, log, q,
            dry_run=True, should_stop=lambda: bool(seen), on_batch=lambda r, a: seen.append(a),
            sleep=lambda s: None,
        )
        assert log.count() == 0
    store.close()
    assert seen == [None] and red.exists()


def test_real_file_events_reach_the_queue(cfg, tmp_path: Path) -> None:
    src = tmp_path / "Downloads"
    src.mkdir()
    q: SettlingQueue[ScanTarget] = SettlingQueue(0.0)
    watcher = SourceWatcher(cfg, q)
    watcher.start()
    try:
        staged = make_image(tmp_path / "staging.jpg")
        tmp = src / "photo.jpg.crdownload"
        tmp.write_bytes(staged.read_bytes())  # ignored: temporary download file
        tmp.rename(src / "photo.jpg")  # browser finishes the download
        deadline = time.monotonic() + 5
        got = []
        while time.monotonic() < deadline and not got:
            got = q.ready()
            time.sleep(0.05)
    finally:
        watcher.stop()
    assert [p.name for p, _ in got] == ["photo.jpg"]
