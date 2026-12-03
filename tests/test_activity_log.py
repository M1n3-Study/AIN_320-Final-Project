"""Tests for imgsort.actions.activity_log."""

from pathlib import Path

import pytest

from imgsort.actions.activity_log import (
    ActionKind,
    ActivityLog,
    default_log_path,
    new_batch_id,
)


@pytest.fixture
def log(tmp_path: Path):
    with ActivityLog(default_log_path(tmp_path / "lib")) as lg:
        yield lg


def test_log_location(tmp_path: Path) -> None:
    assert default_log_path(tmp_path / "lib") == tmp_path / "lib" / ".imgsort" / "activity.sqlite"


def test_record_and_read_back(log: ActivityLog) -> None:
    batch = new_batch_id()
    aid = log.record(
        batch,
        ActionKind.MOVE,
        Path("/src/a.jpg"),
        Path("/lib/Cats/a.jpg"),
        decision="auto_sort",
        category="Cats",
        reason="confident",
        best=0.8,
        margin=0.5,
        top_scores=[("Cats", 0.8), ("Dogs", 0.3)],
        model_version="m/v1",
        sha256="abc",
        size=3,
    )
    a = log.get(aid)
    assert a is not None
    assert (a.kind, a.source_path, a.dest_path) == (ActionKind.MOVE, Path("/src/a.jpg"), Path("/lib/Cats/a.jpg"))
    assert a.top_scores == (("Cats", 0.8), ("Dogs", 0.3))
    assert (a.category, a.model_version, a.sha256, a.batch_id) == ("Cats", "m/v1", "abc", batch)
    assert a.undone_at is None


def test_last_undoable_order_and_kinds(log: ActivityLog) -> None:
    b = new_batch_id()
    first = log.record(b, ActionKind.MOVE, Path("/s/1"), Path("/d/1"))
    log.record(b, ActionKind.DUPLICATE, Path("/s/dup"))  # nothing to undo
    second = log.record(b, ActionKind.COPY, Path("/s/2"), Path("/d/2"))
    assert [a.id for a in log.last_undoable(5)] == [second, first]
    assert [a.id for a in log.last_undoable(1)] == [second]
    assert log.last_undoable(0) == []


def test_mark_undone(log: ActivityLog) -> None:
    b = new_batch_id()
    a1 = log.record(b, ActionKind.MOVE, Path("/s/1"), Path("/d/1"))
    a2 = log.record(b, ActionKind.MOVE, Path("/s/2"), Path("/d/2"))
    log.mark_undone(a2, "restored as /s/2")
    assert [a.id for a in log.last_undoable(5)] == [a1]
    undone = log.get(a2)
    assert undone.undone_at is not None and undone.undo_note == "restored as /s/2"
    assert log.count() == 2 and log.count(include_undone=False) == 1


def test_already_copied(log: ActivityLog) -> None:
    b = new_batch_id()
    aid = log.record(b, ActionKind.COPY, Path("/tg/a.jpg"), Path("/lib/Cats/a.jpg"), sha256="h1")
    assert log.already_copied(Path("/tg/a.jpg"), "h1").id == aid
    assert log.already_copied(Path("/tg/a.jpg"), "changed") is None
    log.mark_undone(aid)
    assert log.already_copied(Path("/tg/a.jpg"), "h1") is None


def test_persists_across_reopen(tmp_path: Path) -> None:
    path = default_log_path(tmp_path / "lib")
    with ActivityLog(path) as lg:
        lg.record(new_batch_id(), ActionKind.MOVE, Path("/s"), Path("/d"))
    with ActivityLog(path) as lg:
        assert lg.count() == 1
        assert lg.recent(5)[0].source_path == Path("/s")
