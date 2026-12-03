"""Tests for imgsort.actions.mover: never overwrite, never lose data."""

import errno
import os
from pathlib import Path

import pytest

from imgsort.actions import mover
from imgsort.actions.mover import MoveError, candidate_names, copy_file, move_file, sha256_of


def write(path: Path, data: bytes) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return path


def test_candidate_names() -> None:
    names = candidate_names("photo.jpg")
    assert [next(names) for _ in range(3)] == ["photo.jpg", "photo (1).jpg", "photo (2).jpg"]
    names = candidate_names("archive.tar.gz")
    assert [next(names) for _ in range(2)] == ["archive.tar.gz", "archive.tar (1).gz"]
    names = candidate_names("README")
    assert [next(names) for _ in range(2)] == ["README", "README (1)"]


def test_move_into_empty_folder(tmp_path: Path) -> None:
    src = write(tmp_path / "src" / "a.jpg", b"AAA")
    (tmp_path / "Cats").mkdir()
    r = move_file(src, tmp_path / "Cats")
    assert r.destination == tmp_path / "Cats" / "a.jpg"
    assert not src.exists()
    assert r.destination.read_bytes() == b"AAA"
    assert r.sha256 == sha256_of(r.destination) and r.size == 3 and not r.renamed


def test_move_never_overwrites(tmp_path: Path) -> None:
    dest = tmp_path / "Cats"
    write(dest / "a.jpg", b"EXISTING")
    write(dest / "a (1).jpg", b"EXISTING 1")
    src = write(tmp_path / "src" / "a.jpg", b"NEW")
    r = move_file(src, dest)
    assert r.destination == dest / "a (2).jpg" and r.renamed
    assert (dest / "a.jpg").read_bytes() == b"EXISTING"
    assert (dest / "a (1).jpg").read_bytes() == b"EXISTING 1"
    assert r.destination.read_bytes() == b"NEW"


def test_copy_keeps_source(tmp_path: Path) -> None:
    src = write(tmp_path / "src" / "a.jpg", b"AAA")
    write(tmp_path / "Cats" / "a.jpg", b"OTHER")
    r = copy_file(src, tmp_path / "Cats")
    assert src.read_bytes() == b"AAA"
    assert r.destination == tmp_path / "Cats" / "a (1).jpg"
    assert (tmp_path / "Cats" / "a.jpg").read_bytes() == b"OTHER"


def test_copy_preserves_mtime(tmp_path: Path) -> None:
    src = write(tmp_path / "a.jpg", b"AAA")
    os.utime(src, (1_000_000_000, 1_000_000_000))
    (tmp_path / "d").mkdir()
    r = copy_file(src, tmp_path / "d")
    assert int(r.destination.stat().st_mtime) == 1_000_000_000


def test_missing_destination_folder_not_created_by_default(tmp_path: Path) -> None:
    src = write(tmp_path / "a.jpg", b"A")
    with pytest.raises(MoveError, match="does not exist"):
        move_file(src, tmp_path / "NewCategory")
    assert src.exists() and not (tmp_path / "NewCategory").exists()


def test_create_dir_when_allowed(tmp_path: Path) -> None:
    src = write(tmp_path / "a.jpg", b"A")
    r = move_file(src, tmp_path / "lib" / "_Unsorted", create_dir=True)
    assert r.destination.exists()


def test_missing_source(tmp_path: Path) -> None:
    (tmp_path / "d").mkdir()
    with pytest.raises(MoveError, match="not found"):
        move_file(tmp_path / "nope.jpg", tmp_path / "d")


def test_destination_is_a_file(tmp_path: Path) -> None:
    src = write(tmp_path / "a.jpg", b"A")
    write(tmp_path / "d", b"file")
    with pytest.raises(MoveError, match="not a folder"):
        move_file(src, tmp_path / "d")


def test_move_across_drives_falls_back_to_copy(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def no_link(src, dst):
        raise OSError(errno.EXDEV, "Invalid cross-device link")

    monkeypatch.setattr(mover.os, "link", no_link)
    write(tmp_path / "d" / "a.jpg", b"EXISTING")
    src = write(tmp_path / "a.jpg", b"NEW")
    r = move_file(src, tmp_path / "d")
    assert r.destination == tmp_path / "d" / "a (1).jpg"
    assert r.destination.read_bytes() == b"NEW" and not src.exists()
    assert (tmp_path / "d" / "a.jpg").read_bytes() == b"EXISTING"


def test_failed_source_removal_keeps_original(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    src = write(tmp_path / "a.jpg", b"DATA")
    (tmp_path / "d").mkdir()
    real_unlink = Path.unlink

    def guarded_unlink(self, missing_ok=False):
        if self == src:
            raise PermissionError("locked by another program")
        return real_unlink(self, missing_ok=missing_ok)

    monkeypatch.setattr(Path, "unlink", guarded_unlink)
    with pytest.raises(MoveError, match="Could not remove"):
        move_file(src, tmp_path / "d")
    assert src.read_bytes() == b"DATA"
    assert list((tmp_path / "d").iterdir()) == []  # our new copy was cleaned up


def test_failed_copy_leaves_no_partial_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    src = write(tmp_path / "a.jpg", b"DATA")
    (tmp_path / "d").mkdir()

    def broken_copy(fsrc, fdst, length=0):
        fdst.write(b"PART")
        raise OSError("disk full")

    monkeypatch.setattr(mover.shutil, "copyfileobj", broken_copy)
    with pytest.raises(OSError, match="disk full"):
        copy_file(src, tmp_path / "d")
    assert list((tmp_path / "d").iterdir()) == []
    assert src.read_bytes() == b"DATA"
