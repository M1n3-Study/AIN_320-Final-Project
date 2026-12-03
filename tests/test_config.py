"""Tests for imgsort.config."""

from pathlib import Path

import pytest

from imgsort.config import (
    Config,
    ConfigError,
    config_from_dict,
    load_config,
    resolve_config_path,
)

EXAMPLE = Path(__file__).resolve().parents[1] / "config" / "config.example.yaml"


def test_example_config_loads(tmp_path: Path) -> None:
    cfg = load_config(EXAMPLE, base_dir=tmp_path)
    assert isinstance(cfg, Config)
    assert cfg.library == (tmp_path / "data" / "library").resolve()
    assert cfg.unsorted_path == cfg.library / "_Unsorted"
    assert len(cfg.sources) == 2
    assert cfg.sources[0].path == (tmp_path / "data/sample_sources/Downloads").resolve()
    assert cfg.model.backbone == "mobilenet_v3_large"
    assert cfg.decision.low_threshold < cfg.decision.high_threshold
    assert cfg.exclude.temp_extensions[0] == ".crdownload"


def test_minimal_config_uses_defaults(tmp_path: Path) -> None:
    cfg = config_from_dict({"library": "lib"}, base_dir=tmp_path)
    assert cfg.library == (tmp_path / "lib").resolve()
    assert cfg.sources == ()
    assert cfg.decision.scoring == "best_match"
    assert cfg.safety.first_scan_dry_run is True


def test_int_accepted_for_float_setting(tmp_path: Path) -> None:
    cfg = config_from_dict({"library": "lib", "decision": {"fusion_weight": 1}}, base_dir=tmp_path)
    assert cfg.decision.fusion_weight == 1.0
    assert isinstance(cfg.decision.fusion_weight, float)


def test_tilde_is_expanded(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("USERPROFILE", str(tmp_path))
    cfg = config_from_dict({"library": "~/lib"}, base_dir=Path("/elsewhere"))
    assert cfg.library == (tmp_path / "lib").resolve()


def test_missing_file_raises(tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match="not found"):
        load_config(tmp_path / "nope.yaml")


def test_invalid_yaml_raises(tmp_path: Path) -> None:
    bad = tmp_path / "c.yaml"
    bad.write_text("library: [unclosed\n", encoding="utf-8")
    with pytest.raises(ConfigError, match="not valid YAML"):
        load_config(bad)


def test_empty_file_requires_library(tmp_path: Path) -> None:
    empty = tmp_path / "c.yaml"
    empty.write_text("", encoding="utf-8")
    with pytest.raises(ConfigError, match="'library' is required"):
        load_config(empty)


@pytest.mark.parametrize(
    "raw, message",
    [
        ({"library": "lib", "colour": 1}, "Unknown setting"),
        ({"library": "lib", "decision": {"treshold": 0.5}}, "Unknown setting"),
        ({"library": "lib", "model": {"backbone": "vgg"}}, "model.backbone"),
        ({"library": "lib", "model": {"device": "tpu"}}, "model.device"),
        ({"library": "lib", "decision": {"scoring": "max"}}, "decision.scoring"),
        ({"library": "lib", "decision": {"high_threshold": 1.5}}, "between 0 and 1"),
        (
            {"library": "lib", "decision": {"low_threshold": 0.9, "high_threshold": 0.5}},
            "low_threshold",
        ),
        ({"library": "lib", "decision": {"top_k": "3"}}, "whole number"),
        ({"library": "lib", "safety": {"first_scan_dry_run": "yes"}}, "true or false"),
        ({"library": "lib", "exclude": {"temp_extensions": ["tmp"]}}, "start with '.'"),
        ({"library": "lib", "unsorted_folder": "a/b"}, "plain folder name"),
        ({"library": "lib", "sources": [{"mode": "scan"}]}, "missing 'path'"),
        ({"library": "lib", "sources": [{"path": "s", "action": "delete"}]}, "action"),
        ({"library": "lib", "sources": [{"path": "s", "mode": "poll"}]}, "mode"),
        ({"library": "lib", "sources": [{"path": "s"}, {"path": "s"}]}, "listed twice"),
    ],
)
def test_invalid_settings_raise(tmp_path: Path, raw: dict, message: str) -> None:
    with pytest.raises(ConfigError, match=message):
        config_from_dict(raw, base_dir=tmp_path)


def test_library_cannot_be_a_source(tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match="library can never be a source"):
        config_from_dict({"library": "lib", "sources": [{"path": "lib"}]}, base_dir=tmp_path)


def test_source_inside_library_rejected(tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match="library can never be a source"):
        config_from_dict(
            {"library": "lib", "sources": [{"path": "lib/Cats"}]}, base_dir=tmp_path
        )


def test_recursive_source_containing_library_rejected(tmp_path: Path) -> None:
    raw = {"library": "home/lib", "sources": [{"path": "home", "recursive": True}]}
    with pytest.raises(ConfigError, match="library can never be a source"):
        config_from_dict(raw, base_dir=tmp_path)


def test_non_recursive_parent_source_allowed(tmp_path: Path) -> None:
    raw = {"library": "home/lib", "sources": [{"path": "home", "recursive": False}]}
    cfg = config_from_dict(raw, base_dir=tmp_path)
    assert cfg.sources[0].path == (tmp_path / "home").resolve()


def test_resolve_config_path_priority(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("IMGSORT_CONFIG", raising=False)
    assert resolve_config_path() == Path("config/config.yaml")
    monkeypatch.setenv("IMGSORT_CONFIG", "/x/env.yaml")
    assert resolve_config_path() == Path("/x/env.yaml")
    assert resolve_config_path(Path("explicit.yaml")) == Path("explicit.yaml")


def test_duplicates_settings(tmp_path: Path) -> None:
    cfg = config_from_dict({"library": "lib"}, base_dir=tmp_path)
    assert cfg.duplicates.detect_near is True and cfg.duplicates.near_max_distance == 4
    with pytest.raises(ConfigError, match="near_max_distance"):
        config_from_dict({"library": "lib", "duplicates": {"near_max_distance": 99}}, base_dir=tmp_path)
