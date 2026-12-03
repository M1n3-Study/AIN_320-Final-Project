"""Tests for imgsort.pipeline (dry-run scan) with the fake colour embedder."""

from pathlib import Path

import pytest

from imgsort.config import Config, config_from_dict
from imgsort.decision.engine import Decision
from imgsort.index.indexer import update_index
from imgsort.index.store import IndexData, IndexStore, default_index_path
from imgsort.pipeline import ScanError, run_scan, scan_targets
from tests.fakes import FakeEmbedder, make_image

RED, BLUE, GREEN = (230, 20, 20), (20, 20, 230), (20, 230, 20)


@pytest.fixture
def setup(tmp_path: Path) -> tuple[Config, IndexData]:
    lib, src = tmp_path / "lib", tmp_path / "Downloads"
    for i in range(3):
        make_image(lib / "Reds" / f"r{i}.png", (230 - 10 * i, 20, 20))
        make_image(lib / "Blues" / f"b{i}.png", (20, 20, 230 - 10 * i))
    make_image(lib / "Tiny" / "g.png", GREEN)  # below min_category_size
    src.mkdir()
    cfg = config_from_dict(
        {
            "library": str(lib),
            "sources": [{"path": str(src)}],
            "decision": {"high_threshold": 0.95, "low_threshold": 0.8, "min_margin": 0.05},
        }
    )
    with IndexStore(default_index_path(lib)) as store:
        update_index(cfg, FakeEmbedder(), store)
        index = store.load(FakeEmbedder.model_version)
    return cfg, index


def test_dry_run_decisions_and_no_files_moved(setup, tmp_path: Path) -> None:
    cfg, index = setup
    src = cfg.sources[0].path
    red = make_image(src / "new_red.png", RED)
    green = make_image(src / "green.png", GREEN)
    grey = make_image(src / "grey.png", (128, 128, 128))
    make_image(src / "icon.png", RED, size=(16, 16))
    (src / "notes.txt").write_text("x")
    (src / "broken.png").write_bytes(b"not an image")
    before = sorted(p.name for p in src.iterdir())

    report = run_scan(cfg, FakeEmbedder(), index, scan_targets(cfg))

    by_name = {i.path.name: i for i in report.items}
    assert by_name["new_red.png"].result.decision == Decision.AUTO_SORT
    assert by_name["new_red.png"].destination == cfg.library / "Reds"
    assert by_name["green.png"].result.decision == Decision.UNCERTAIN  # Tiny is too small
    assert by_name["green.png"].destination == cfg.unsorted_path
    assert by_name["grey.png"].result.decision == Decision.UNKNOWN
    assert report.count(Decision.AUTO_SORT) == 1
    assert "too small" in report.skipped[src / "icon.png"]
    assert report.skipped[src / "notes.txt"] == "not an image"
    assert list(report.errors) == [src / "broken.png"]
    assert all(i.source == "Downloads" for i in report.items)
    # Dry run: the source folder is untouched and nothing appeared in the library.
    assert sorted(p.name for p in src.iterdir()) == before
    assert red.exists() and green.exists() and grey.exists()
    assert not cfg.unsorted_path.exists()


def test_explicit_folder_replaces_sources(setup, tmp_path: Path) -> None:
    cfg, index = setup
    usb = tmp_path / "usb"
    make_image(usb / "x.png", BLUE)
    targets = scan_targets(cfg, usb)
    assert [t.label for t in targets] == ["usb"]
    report = run_scan(cfg, FakeEmbedder(), index, targets)
    assert report.items[0].result.category == "Blues"


def test_library_folder_cannot_be_scanned(setup) -> None:
    cfg, _ = setup
    with pytest.raises(ScanError, match="library can never be a source"):
        scan_targets(cfg, cfg.library / "Reds")


def test_missing_source_folder_reported(setup, tmp_path: Path) -> None:
    cfg, index = setup
    report = run_scan(cfg, FakeEmbedder(), index, scan_targets(cfg, tmp_path / "gone"))
    assert report.missing_folders == [(tmp_path / "gone").resolve()]


def test_empty_index_rejected(setup) -> None:
    cfg, _ = setup
    empty = IndexData("fake/v1", [], [], FakeEmbedder().embed_images([]))
    with pytest.raises(ScanError, match="index is empty"):
        run_scan(cfg, FakeEmbedder(), empty, scan_targets(cfg))


def test_model_version_mismatch_rejected(setup) -> None:
    cfg, index = setup

    class Other(FakeEmbedder):
        model_version = "fake/v2"

    with pytest.raises(ScanError, match="rebuild"):
        run_scan(cfg, Other(), index, scan_targets(cfg))


# --- apply_scan -------------------------------------------------------------

from imgsort.actions.activity_log import ActionKind, ActivityLog, default_log_path  # noqa: E402
from imgsort.pipeline import apply_scan  # noqa: E402


def _apply(cfg, index, targets):
    with IndexStore(default_index_path(cfg.library)) as store, ActivityLog(
        default_log_path(cfg.library)
    ) as log:
        report = run_scan(cfg, FakeEmbedder(), index, targets, log=log)
        applied = apply_scan(cfg, report, store, log, FakeEmbedder.model_version, "batch1")
        return report, applied, store.count(FakeEmbedder.model_version), log.recent(50)


def test_apply_moves_logs_and_indexes(setup) -> None:
    cfg, index = setup
    src = cfg.sources[0].path
    red = make_image(src / "new_red.png", RED)
    grey = make_image(src / "grey.png", (128, 128, 128))
    make_image(cfg.library / "Reds" / "new_red.png", (200, 0, 0))  # name clash in the category

    report, applied, n_indexed, actions = _apply(cfg, index, scan_targets(cfg))

    assert not red.exists() and not grey.exists()
    dests = {a.item.path.name: a.op.destination for a in applied.applied}
    assert dests["new_red.png"] == cfg.library / "Reds" / "new_red (1).png"
    assert dests["grey.png"] == cfg.unsorted_path / "grey.png"
    assert (cfg.library / "Reds" / "new_red.png").exists()  # existing file untouched
    # Only the auto-sorted image joins the index.
    assert n_indexed == len(index) + 1
    assert {a.item.path.name: a.indexed for a in applied.applied} == {"new_red.png": True, "grey.png": False}
    # Every action is logged with its decision and model version.
    assert len(actions) == 2
    by_src = {a.source_path.name: a for a in actions}
    assert by_src["new_red.png"].kind == ActionKind.MOVE
    assert by_src["new_red.png"].category == "Reds"
    assert by_src["new_red.png"].dest_path == dests["new_red.png"]
    assert by_src["grey.png"].decision == "unknown"
    assert all(a.model_version == "fake/v1" and a.batch_id == "batch1" for a in actions)


def test_apply_copy_target_keeps_source_and_skips_repeat(setup, tmp_path: Path) -> None:
    cfg, index = setup
    usb = make_image(tmp_path / "usb" / "b.png", BLUE)
    targets = scan_targets(cfg, tmp_path / "usb")  # explicit folder: copy by default
    _, applied, _, actions = _apply(cfg, index, targets)
    assert usb.exists()
    assert applied.applied[0].op.destination == cfg.library / "Blues" / "b.png"
    assert actions[0].kind == ActionKind.COPY

    report, applied2, _, _ = _apply(cfg, index, targets)
    assert applied2.applied == []
    assert "already copied" in report.skipped[usb]


def test_apply_error_on_one_file_continues(setup, tmp_path: Path) -> None:
    cfg, index = setup
    src = cfg.sources[0].path
    make_image(src / "r.png", RED)
    make_image(src / "b.png", BLUE)
    import shutil

    with IndexStore(default_index_path(cfg.library)) as store, ActivityLog(
        default_log_path(cfg.library)
    ) as log:
        report = run_scan(cfg, FakeEmbedder(), index, scan_targets(cfg))
        shutil.rmtree(cfg.library / "Blues")  # category folder vanished after scoring
        applied = apply_scan(cfg, report, store, log, "fake/v1", "b")
    assert [a.item.path.name for a in applied.applied] == ["r.png"]
    assert list(applied.errors) == [src / "b.png"]
    assert (src / "b.png").exists()  # not moved, not lost
    assert not (cfg.library / "Blues").exists()  # category folders are never created
