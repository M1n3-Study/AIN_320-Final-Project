"""Source Registry: list of source folders with per-folder settings
(path, mode watch/scan, recursive, action move/copy, enabled).
Always excludes the library folder.

Sources are stored in the ``sources:`` section of ``config.yaml``. Every
change is validated with the full config rules first (so the library can
never become a source), the previous file is kept as ``config.yaml.bak``,
and the new file is written atomically. Rewriting the file drops YAML
comments; the backup keeps the original.
"""

from __future__ import annotations

import os
import shutil
from pathlib import Path
from typing import Any

import yaml

from imgsort.config import ConfigError, SourceConfig, config_from_dict

BACKUP_SUFFIX = ".bak"
_HEADER = (
    "# Smart Image Organizer settings.\n"
    "# This file was rewritten by `imgsort sources`; the previous version is in config.yaml.bak.\n\n"
)


def _load_raw(config_path: Path) -> dict[str, Any]:
    if not config_path.is_file():
        raise ConfigError(f"Config file not found: {config_path}. Run 'imgsort init' first.")
    try:
        raw = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
    except yaml.YAMLError as exc:
        raise ConfigError(f"Config file is not valid YAML: {config_path}: {exc}") from exc
    if not isinstance(raw, dict):
        raise ConfigError("Config must be a mapping of settings")
    raw.setdefault("sources", [])
    if raw["sources"] is None:
        raw["sources"] = []
    return raw


def _save_raw(config_path: Path, raw: dict[str, Any], base_dir: Path | None) -> None:
    config_from_dict(raw, base_dir=base_dir)  # validate everything before touching the file
    shutil.copy2(config_path, config_path.with_name(config_path.name + BACKUP_SUFFIX))
    tmp = config_path.with_name(config_path.name + ".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        f.write(_HEADER)
        yaml.safe_dump(raw, f, sort_keys=False, allow_unicode=True)
    os.replace(tmp, config_path)  # atomic: the config is either old or new, never half-written


def _resolve(path: str | Path, base_dir: Path | None) -> Path:
    p = Path(path).expanduser()
    if not p.is_absolute():
        p = (base_dir or Path.cwd()) / p
    return p.resolve()


def _find(raw: dict[str, Any], path: str | Path, base_dir: Path | None) -> int:
    target = _resolve(path, base_dir)
    for i, entry in enumerate(raw["sources"]):
        if isinstance(entry, dict) and "path" in entry and _resolve(entry["path"], base_dir) == target:
            return i
    raise ConfigError(f"Not a configured source: {target}")


def list_sources(config_path: Path, base_dir: Path | None = None) -> tuple[SourceConfig, ...]:
    """The configured sources, validated."""
    return config_from_dict(_load_raw(config_path), base_dir=base_dir).sources


def add_source(
    config_path: Path,
    path: str | Path,
    mode: str = "watch",
    recursive: bool = False,
    action: str = "move",
    enabled: bool = True,
    base_dir: Path | None = None,
) -> SourceConfig:
    """Add a source folder. The path is stored as given (relative paths stay relative).

    Raises:
        ConfigError: Invalid settings, already a source, or the library (or
            inside it / a recursive parent of it).
    """
    raw = _load_raw(config_path)
    raw["sources"].append(
        {"path": str(path), "mode": mode, "recursive": recursive, "action": action, "enabled": enabled}
    )
    _save_raw(config_path, raw, base_dir)
    return config_from_dict(raw, base_dir=base_dir).sources[-1]


def remove_source(config_path: Path, path: str | Path, base_dir: Path | None = None) -> Path:
    """Remove a source folder by path. Returns its resolved path."""
    raw = _load_raw(config_path)
    i = _find(raw, path, base_dir)
    removed = _resolve(raw["sources"][i]["path"], base_dir)
    del raw["sources"][i]
    _save_raw(config_path, raw, base_dir)
    return removed


def set_enabled(
    config_path: Path, path: str | Path, enabled: bool, base_dir: Path | None = None
) -> SourceConfig:
    """Enable or temporarily disable a source."""
    raw = _load_raw(config_path)
    i = _find(raw, path, base_dir)
    raw["sources"][i]["enabled"] = enabled
    _save_raw(config_path, raw, base_dir)
    return config_from_dict(raw, base_dir=base_dir).sources[i]
