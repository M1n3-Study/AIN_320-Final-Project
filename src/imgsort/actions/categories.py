"""Rename and merge categories (Architecture.md section 5.4).

- **Rename** renames the category folder. It never overwrites: if the new
  name exists, the user should merge instead. Index entries are updated in
  place (the files are unchanged, so nothing is re-embedded). Logged as one
  ``rename`` action and undoable.
- **Merge** moves every image of one category into another, one file at a
  time with clash-safe names. Each move is logged and undoable; the emptied
  source folder is removed only if it is completely empty.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from imgsort.actions.activity_log import ActionKind, ActivityLog
from imgsort.actions.mover import MoveError, move_file
from imgsort.config import Config, ConfigError
from imgsort.index.store import IndexError_, IndexStore, relative_key
from imgsort.ingestion.filters import has_image_extension
from imgsort.library import find_category, validate_category_name


@dataclass
class MergeReport:
    moved: list[tuple[Path, Path]] = field(default_factory=list)  # (old path, new path)
    errors: dict[Path, str] = field(default_factory=dict)
    removed_folder: bool = False


def _require(config: Config, name: str) -> str:
    found = find_category(config, name)
    if found is None:
        raise ConfigError(f"No category named '{name}'")
    return found


def rename_category(
    config: Config, old: str, new: str, store: IndexStore, log: ActivityLog, batch_id: str
) -> Path:
    """Rename category ``old`` to ``new``. Returns the new folder.

    A change of letter case only (``cats`` → ``Cats``) is allowed.

    Raises:
        ConfigError: Unknown category, invalid new name, or the new name exists.
    """
    old_name = _require(config, old)
    new_name = validate_category_name(new, config)
    clash = find_category(config, new_name)
    if clash is not None and clash != old_name:
        raise ConfigError(f"Category '{clash}' already exists; use merge to combine them")
    if new_name == old_name:
        raise ConfigError("The new name is the same as the old one")
    src, dst = config.library / old_name, config.library / new_name
    if clash is None and dst.exists():
        raise ConfigError(f"'{new_name}' already exists in the library")
    if clash == old_name:
        # Case-only rename: go through a temporary name (case-insensitive file systems).
        tmp = config.library / f".rename-{new_name}"
        src.rename(tmp)
        tmp.rename(dst)
    else:
        src.rename(dst)  # dst does not exist (checked above), so nothing is overwritten
    store.rename_category(old_name, new_name)
    log.record(batch_id, ActionKind.RENAME, src, dst, category=new_name, decision="user",
               note=f"renamed category {old_name} -> {new_name}")
    return dst


def undo_rename(config: Config, src: Path, dst: Path, store: IndexStore) -> str | None:
    """Rename ``dst`` back to ``src``. Returns an error message, or None on success."""
    if not dst.is_dir():
        return f"{dst} no longer exists"
    if src.exists() and src.name.lower() != dst.name.lower():
        return f"{src} exists again; not overwriting it"
    if src.name.lower() == dst.name.lower():
        tmp = dst.with_name(f".rename-{src.name}")
        dst.rename(tmp)
        tmp.rename(src)
    else:
        dst.rename(src)
    store.rename_category(dst.name, src.name)
    return None


def merge_categories(
    config: Config,
    source: str,
    target: str,
    store: IndexStore,
    log: ActivityLog,
    batch_id: str,
) -> MergeReport:
    """Move all images of category ``source`` into ``target``.

    Raises:
        ConfigError: Unknown category, or source and target are the same.
    """
    src_name, dst_name = _require(config, source), _require(config, target)
    if src_name == dst_name:
        raise ConfigError("Cannot merge a category into itself")
    src_dir, dst_dir = config.library / src_name, config.library / dst_name
    report = MergeReport()
    for path in sorted(src_dir.iterdir()):
        if not path.is_file() or not has_image_extension(path):
            continue
        old_key = relative_key(path, config.library)
        try:
            op = move_file(path, dst_dir)
        except (MoveError, OSError) as exc:
            report.errors[path] = str(exc)
            continue
        log.record(batch_id, ActionKind.MOVE, path, op.destination, decision="user",
                   category=dst_name, sha256=op.sha256, size=op.size,
                   note=f"merge {src_name} -> {dst_name}")
        _move_index_entry(store, old_key, op.destination, dst_name, config)
        report.moved.append((path, op.destination))
    try:
        src_dir.rmdir()  # only succeeds if the folder is completely empty
        report.removed_folder = True
    except OSError:
        pass
    return report


def _move_index_entry(store: IndexStore, old_key: str, new_path: Path, category: str, config: Config) -> None:
    """Re-key an index entry after its file moved (embedding unchanged)."""
    try:
        new_key = relative_key(new_path, config.library)
    except IndexError_:
        return
    st = new_path.stat()
    store.move_entry(old_key, new_key, category, st.st_size, st.st_mtime_ns)
