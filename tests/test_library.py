"""Tests for imgsort.library (init and category listing)."""

from pathlib import Path

import pytest

from imgsort.config import ConfigError, load_config
from imgsort.library import init_project, list_categories, write_new_config


def test_init_creates_config_and_folders(tmp_path: Path) -> None:
    cfg_path = tmp_path / "config" / "config.yaml"
    result = init_project(cfg_path, library="lib", sources=["src"], base_dir=tmp_path)

    assert result.config_created and result.library_created and result.unsorted_created
    assert cfg_path.is_file()
    assert (tmp_path / "lib").is_dir()
    assert (tmp_path / "lib" / "_Unsorted").is_dir()
    assert result.categories == ()
    # The written file loads back to the same settings.
    reloaded = load_config(cfg_path, base_dir=tmp_path)
    assert reloaded.library == result.config.library
    assert [s.path for s in reloaded.sources] == [(tmp_path / "src").resolve()]


def test_init_never_overwrites_existing_config(tmp_path: Path) -> None:
    cfg_path = tmp_path / "config.yaml"
    init_project(cfg_path, library="lib", base_dir=tmp_path)
    before = cfg_path.read_text(encoding="utf-8")

    with pytest.raises(ConfigError, match="not overwriting"):
        init_project(cfg_path, library="other", base_dir=tmp_path)
    with pytest.raises(ConfigError, match="already exists"):
        init_project(cfg_path, sources=["x"], base_dir=tmp_path)
    assert cfg_path.read_text(encoding="utf-8") == before
    assert not (tmp_path / "other").exists()


def test_init_is_idempotent(tmp_path: Path) -> None:
    cfg_path = tmp_path / "config.yaml"
    init_project(cfg_path, library="lib", base_dir=tmp_path)
    again = init_project(cfg_path, library="lib", base_dir=tmp_path)
    assert not again.config_created
    assert not again.library_created
    assert not again.unsorted_created


def test_init_with_existing_config_recreates_missing_folders(tmp_path: Path) -> None:
    cfg_path = tmp_path / "config.yaml"
    cfg_path.write_text("library: lib\n", encoding="utf-8")
    result = init_project(cfg_path, base_dir=tmp_path)
    assert not result.config_created
    assert result.library_created and result.unsorted_created


def test_init_requires_library_for_new_config(tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match="library folder is required"):
        init_project(tmp_path / "config.yaml", base_dir=tmp_path)


def test_init_rejects_library_as_source(tmp_path: Path) -> None:
    cfg_path = tmp_path / "config.yaml"
    with pytest.raises(ConfigError, match="library can never be a source"):
        init_project(cfg_path, library="lib", sources=["lib"], base_dir=tmp_path)
    assert not cfg_path.exists()  # validated before writing


def test_init_rejects_library_that_is_a_file(tmp_path: Path) -> None:
    (tmp_path / "lib").write_text("not a folder", encoding="utf-8")
    with pytest.raises(ConfigError, match="not a folder"):
        init_project(tmp_path / "config.yaml", library="lib", base_dir=tmp_path)


def test_write_new_config_refuses_existing_file(tmp_path: Path) -> None:
    cfg_path = tmp_path / "config.yaml"
    cfg_path.write_text("library: keep\n", encoding="utf-8")
    with pytest.raises(ConfigError, match="already exists"):
        write_new_config(cfg_path, "lib", base_dir=tmp_path)
    assert cfg_path.read_text(encoding="utf-8") == "library: keep\n"


def test_list_categories(tmp_path: Path) -> None:
    lib = tmp_path / "lib"
    (lib / "Cats").mkdir(parents=True)
    (lib / "Cats" / "a.jpg").write_bytes(b"x")
    (lib / "Cats" / "b.PNG").write_bytes(b"x")
    (lib / "Cats" / "notes.txt").write_text("x")
    (lib / "dogs").mkdir()
    (lib / "_Unsorted").mkdir()
    (lib / ".hidden").mkdir()
    (lib / "loose.jpg").write_bytes(b"x")

    cfg_path = tmp_path / "config.yaml"
    cfg_path.write_text("library: lib\n", encoding="utf-8")
    cats = list_categories(load_config(cfg_path, base_dir=tmp_path))

    assert [(c.name, c.image_count) for c in cats] == [("Cats", 2), ("dogs", 0)]
