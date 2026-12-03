"""Tests for imgsort.actions.undo."""

from pathlib import Path

import numpy as np
import pytest

from imgsort.actions.activity_log import ActionKind, ActivityLog, default_log_path, new_batch_id
from imgsort.actions.mover import copy_file, move_file
from imgsort.actions.undo import UndoStatus, plan_undo, undo_last
from imgsort.config import config_from_dict
from imgsort.index.store import IndexEntry, IndexStore, default_index_path, relative_key


@pytest.fixture
def env(tmp_path: Path):
    lib = tmp_path / "lib"
    (lib / "Cats").mkdir(parents=True)
    cfg = config_from_dict({"library": str(lib)})
    with ActivityLog(default_log_path(lib)) as log, IndexStore(default_index_path(lib)) as store:
        yield cfg, log, store, tmp_path


def do(kind: str, src: Path, dest_dir: Path, cfg, log, store) -> Path:
    op = (move_file if kind == "move" else copy_file)(src, dest_dir)
    log.record(
        new_batch_id(),
        ActionKind.MOVE if kind == "move" else ActionKind.COPY,
        src,
        op.destination,
        sha256=op.sha256,
    )
    store.upsert("m/v1", [IndexEntry(relative_key(op.destination, cfg.library), "Cats", 1, 1, np.ones(3))])
    return op.destination


def write(p: Path, data: bytes) -> Path:
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(data)
    return p


def test_undo_move_restores_file_and_index(env) -> None:
    cfg, log, store, tmp = env
    src = write(tmp / "Downloads" / "a.jpg", b"A")
    dest = do("move", src, cfg.library / "Cats", cfg, log, store)

    report = undo_last(cfg, log, store, 1)

    assert report.items[0].status == UndoStatus.RESTORED
    assert src.read_bytes() == b"A" and not dest.exists()
    assert store.count("m/v1") == 0
    assert plan_undo(log, 5) == []  # marked undone


def test_undo_move_with_name_taken_restores_under_new_name(env) -> None:
    cfg, log, store, tmp = env
    src = write(tmp / "Downloads" / "a.jpg", b"OLD")
    do("move", src, cfg.library / "Cats", cfg, log, store)
    write(src, b"NEWER DOWNLOAD")  # user downloaded another a.jpg meanwhile

    [item] = undo_last(cfg, log, store, 1).items

    assert item.status == UndoStatus.RESTORED
    assert item.restored_to == tmp / "Downloads" / "a (1).jpg"
    assert item.restored_to.read_bytes() == b"OLD"
    assert src.read_bytes() == b"NEWER DOWNLOAD"  # not overwritten


def test_undo_move_recreates_missing_original_folder(env) -> None:
    cfg, log, store, tmp = env
    src = write(tmp / "Downloads" / "sub" / "a.jpg", b"A")
    do("move", src, cfg.library / "Cats", cfg, log, store)
    (tmp / "Downloads" / "sub").rmdir()
    assert undo_last(cfg, log, store, 1).items[0].status == UndoStatus.RESTORED
    assert src.exists()


def test_undo_copy_removes_unchanged_copy(env) -> None:
    cfg, log, store, tmp = env
    src = write(tmp / "Telegram" / "a.jpg", b"A")
    dest = do("copy", src, cfg.library / "Cats", cfg, log, store)
    [item] = undo_last(cfg, log, store, 1).items
    assert item.status == UndoStatus.REMOVED_COPY
    assert not dest.exists() and src.exists()
    assert store.count("m/v1") == 0


def test_undo_copy_keeps_changed_copy(env) -> None:
    cfg, log, store, tmp = env
    src = write(tmp / "Telegram" / "a.jpg", b"A")
    dest = do("copy", src, cfg.library / "Cats", cfg, log, store)
    dest.write_bytes(b"EDITED")
    [item] = undo_last(cfg, log, store, 1).items
    assert item.status == UndoStatus.KEPT_CHANGED_COPY
    assert dest.read_bytes() == b"EDITED"
    assert len(plan_undo(log, 5)) == 1  # still not undone


def test_undo_when_file_vanished(env) -> None:
    cfg, log, store, tmp = env
    src = write(tmp / "Downloads" / "a.jpg", b"A")
    dest = do("move", src, cfg.library / "Cats", cfg, log, store)
    dest.unlink()
    [item] = undo_last(cfg, log, store, 1).items
    assert item.status == UndoStatus.MISSING
    assert not src.exists()
    assert plan_undo(log, 5) == []


def test_undo_n_newest_first(env) -> None:
    cfg, log, store, tmp = env
    srcs = [write(tmp / "Downloads" / f"{i}.jpg", bytes([i])) for i in range(3)]
    for s in srcs:
        do("move", s, cfg.library / "Cats", cfg, log, store)
    report = undo_last(cfg, log, store, 2)
    assert [i.action.source_path.name for i in report.items] == ["2.jpg", "1.jpg"]
    assert srcs[2].exists() and srcs[1].exists() and not srcs[0].exists()


def test_undo_nothing(env) -> None:
    cfg, log, store, _ = env
    assert undo_last(cfg, log, store, 3).items == []
