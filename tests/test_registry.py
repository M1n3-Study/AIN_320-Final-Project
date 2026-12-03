"""Tests for imgsort.sources.registry (sources stored in config.yaml)."""

from pathlib import Path

import pytest
import yaml

from imgsort.config import ConfigError, load_config
from imgsort.sources.registry import add_source, list_sources, remove_source, set_enabled


@pytest.fixture
def cfg_path(tmp_path: Path) -> Path:
    p = tmp_path / "config.yaml"
    p.write_text(
        "# my comment\nlibrary: lib\ndecision:\n  high_threshold: 0.4\n  low_threshold: 0.25\n",
        encoding="utf-8",
    )
    return p


def test_add_list_remove(cfg_path: Path, tmp_path: Path) -> None:
    src = add_source(cfg_path, "Downloads", mode="scan", action="copy", base_dir=tmp_path)
    assert src.path == (tmp_path / "Downloads").resolve()
    assert (src.mode, src.action, src.enabled) == ("scan", "copy", True)
    assert [s.path for s in list_sources(cfg_path, base_dir=tmp_path)] == [src.path]

    removed = remove_source(cfg_path, tmp_path / "Downloads", base_dir=tmp_path)
    assert removed == src.path
    assert list_sources(cfg_path, base_dir=tmp_path) == ()


def test_other_settings_survive_and_backup_is_kept(cfg_path: Path, tmp_path: Path) -> None:
    original = cfg_path.read_text(encoding="utf-8")
    add_source(cfg_path, "Downloads", base_dir=tmp_path)
    cfg = load_config(cfg_path, base_dir=tmp_path)
    assert cfg.decision.high_threshold == 0.4 and cfg.decision.low_threshold == 0.25
    assert (tmp_path / "config.yaml.bak").read_text(encoding="utf-8") == original
    raw = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    assert raw["sources"][0]["path"] == "Downloads"  # stored as given


def test_library_cannot_be_added(cfg_path: Path, tmp_path: Path) -> None:
    before = cfg_path.read_text(encoding="utf-8")
    for bad in ("lib", "lib/Cats"):
        with pytest.raises(ConfigError, match="library can never be a source"):
            add_source(cfg_path, bad, base_dir=tmp_path)
    with pytest.raises(ConfigError, match="library can never be a source"):
        add_source(cfg_path, ".", recursive=True, base_dir=tmp_path)
    assert cfg_path.read_text(encoding="utf-8") == before  # unchanged on error
    assert not (tmp_path / "config.yaml.bak").exists()


def test_duplicate_and_invalid_rejected(cfg_path: Path, tmp_path: Path) -> None:
    add_source(cfg_path, "Downloads", base_dir=tmp_path)
    with pytest.raises(ConfigError, match="listed twice"):
        add_source(cfg_path, str(tmp_path / "Downloads"), base_dir=tmp_path)
    with pytest.raises(ConfigError, match="action"):
        add_source(cfg_path, "Desktop", action="delete", base_dir=tmp_path)


def test_enable_disable(cfg_path: Path, tmp_path: Path) -> None:
    add_source(cfg_path, "Downloads", base_dir=tmp_path)
    assert set_enabled(cfg_path, "Downloads", False, base_dir=tmp_path).enabled is False
    assert set_enabled(cfg_path, "Downloads", True, base_dir=tmp_path).enabled is True


def test_remove_unknown(cfg_path: Path, tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match="Not a configured source"):
        remove_source(cfg_path, "nowhere", base_dir=tmp_path)


def test_missing_config(tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match="imgsort init"):
        list_sources(tmp_path / "none.yaml")
