"""Tests for imgsort.sources.scanner and the filters it relies on."""

from pathlib import Path

from imgsort.config import ExcludeConfig
from imgsort.ingestion.filters import image_dimensions, too_small
from imgsort.sources.scanner import scan_folder
from tests.fakes import make_image


def test_scan_folder_lists_images_and_skips_others(tmp_path: Path) -> None:
    make_image(tmp_path / "b.png")
    make_image(tmp_path / "a.JPG")
    (tmp_path / "doc.pdf").write_bytes(b"x")
    (tmp_path / "big.jpg.crdownload").write_bytes(b"x")
    make_image(tmp_path / ".hidden.png")
    make_image(tmp_path / "sub" / "deep.png")

    result = scan_folder(tmp_path, ExcludeConfig())
    assert result.candidates == [tmp_path / "a.JPG", tmp_path / "b.png"]
    assert result.skipped == {
        tmp_path / "big.jpg.crdownload": "temporary download file",
        tmp_path / "doc.pdf": "not an image",
    }


def test_scan_folder_recursive_skips_hidden_folders(tmp_path: Path) -> None:
    make_image(tmp_path / "sub" / "deep.png")
    make_image(tmp_path / ".cache" / "thumb.png")
    result = scan_folder(tmp_path, ExcludeConfig(), recursive=True)
    assert result.candidates == [tmp_path / "sub" / "deep.png"]


def test_hidden_files_included_when_not_excluded(tmp_path: Path) -> None:
    make_image(tmp_path / ".hidden.png")
    result = scan_folder(tmp_path, ExcludeConfig(hidden=False))
    assert result.candidates == [tmp_path / ".hidden.png"]


def test_missing_folder_is_empty(tmp_path: Path) -> None:
    assert scan_folder(tmp_path / "nope", ExcludeConfig()).candidates == []


def test_image_dimensions_and_too_small(tmp_path: Path) -> None:
    p = make_image(tmp_path / "icon.png", size=(32, 200))
    assert image_dimensions(p) == (32, 200)
    assert too_small((32, 200), 64)
    assert not too_small((64, 64), 64)
    bad = tmp_path / "bad.png"
    bad.write_bytes(b"nope")
    assert image_dimensions(bad) is None
