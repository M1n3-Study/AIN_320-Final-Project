"""Project initialisation and library inspection (Architecture.md section 7.2, ``init``).

``init`` creates the settings file (never overwriting an existing one) and
makes sure the library folder and its ``_Unsorted`` folder exist. It never
creates category folders (hard rule 7).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import yaml

from imgsort.config import Config, ConfigError, config_from_dict, load_config
from imgsort.ingestion.filters import has_image_extension


@dataclass(frozen=True)
class CategoryInfo:
    """A category folder in the library and how many images it holds directly."""

    name: str
    path: Path
    image_count: int


@dataclass(frozen=True)
class InitResult:
    """What ``init`` did."""

    config: Config
    config_path: Path
    config_created: bool
    library_created: bool
    unsorted_created: bool
    categories: tuple[CategoryInfo, ...]


def new_config_dict(library: str, sources: Sequence[str] = ()) -> dict[str, Any]:
    """Build the settings for a new config file.

    Paths are stored as given (relative paths stay relative) so the file is
    portable. Every other setting uses the built-in defaults.
    """
    return {
        "library": str(library),
        "sources": [{"path": str(s)} for s in sources],
    }


def write_new_config(
    path: Path, library: str, sources: Sequence[str] = (), base_dir: Path | None = None
) -> Config:
    """Validate and write a new config file. Never overwrites an existing file.

    Raises:
        ConfigError: If the file already exists or the settings are invalid.
    """
    raw = new_config_dict(library, sources)
    config = config_from_dict(raw, base_dir=base_dir)  # validate before touching disk
    path.parent.mkdir(parents=True, exist_ok=True)
    header = (
        "# Smart Image Organizer settings, created by `imgsort init`.\n"
        "# Settings not listed here use their defaults; see config/config.example.yaml.\n\n"
    )
    try:
        with path.open("x", encoding="utf-8") as f:  # "x": fail if the file exists
            f.write(header)
            yaml.safe_dump(raw, f, sort_keys=False, allow_unicode=True)
    except FileExistsError as exc:
        raise ConfigError(f"Config file already exists, not overwriting: {path}") from exc
    return config


def list_categories(config: Config) -> tuple[CategoryInfo, ...]:
    """List category folders in the library, sorted by name.

    Hidden folders and the ``_Unsorted`` folder are not categories.
    Image counts include only files directly inside each folder.
    """
    if not config.library.is_dir():
        return ()
    categories = []
    for entry in sorted(config.library.iterdir(), key=lambda p: p.name.lower()):
        if not entry.is_dir() or entry.name.startswith(".") or entry.name == config.unsorted_folder:
            continue
        count = sum(1 for f in entry.iterdir() if f.is_file() and has_image_extension(f))
        categories.append(CategoryInfo(name=entry.name, path=entry, image_count=count))
    return tuple(categories)


def init_project(
    config_path: Path,
    library: str | None = None,
    sources: Sequence[str] = (),
    base_dir: Path | None = None,
) -> InitResult:
    """Create or validate the config, then prepare the library folders.

    - If ``config_path`` does not exist, ``library`` is required and a new
      config is written.
    - If it exists, it is loaded and validated. ``library`` and ``sources``
      must then be omitted or match the existing settings; the file is never
      changed.

    Raises:
        ConfigError: On invalid settings, a missing library, a conflict with an
            existing config, or a library path that is not a folder.
    """
    config_created = False
    if config_path.exists():
        config = load_config(config_path, base_dir=base_dir)
        if library is not None:
            wanted = config_from_dict({"library": library}, base_dir=base_dir).library
            if wanted != config.library:
                raise ConfigError(
                    f"Config file already exists with library {config.library}; "
                    f"not overwriting it. Edit {config_path} or use another --config."
                )
        if sources:
            raise ConfigError(
                f"Config file already exists; add sources by editing {config_path}."
            )
    else:
        if library is None:
            raise ConfigError("A library folder is required to create a new config")
        config = write_new_config(config_path, library, sources, base_dir=base_dir)
        config_created = True

    library_created = _ensure_dir(config.library, "library")
    unsorted_created = _ensure_dir(config.unsorted_path, "unsorted folder")

    return InitResult(
        config=config,
        config_path=config_path,
        config_created=config_created,
        library_created=library_created,
        unsorted_created=unsorted_created,
        categories=list_categories(config),
    )


def _ensure_dir(path: Path, what: str) -> bool:
    """Create ``path`` if missing. Return True if it was created."""
    if path.is_dir():
        return False
    if path.exists():
        raise ConfigError(f"The {what} path exists but is not a folder: {path}")
    try:
        path.mkdir(parents=True)
    except OSError as exc:
        raise ConfigError(f"Cannot create the {what} {path}: {exc.strerror or exc}") from exc
    return True


__all__ = [
    "CategoryInfo",
    "InitResult",
    "init_project",
    "list_categories",
    "new_config_dict",
    "write_new_config",
]


# --- category management (Architecture.md section 5.2–5.4) -----------------------

_FORBIDDEN_CHARS = set('/\\:*?"<>|')
_WINDOWS_RESERVED = {"con", "prn", "aux", "nul", *(f"com{i}" for i in range(1, 10)), *(f"lpt{i}" for i in range(1, 10))}


def validate_category_name(name: str, config: Config) -> str:
    """Return the cleaned name, or raise :class:`ConfigError` if it is not a valid folder name.

    Names must work on Windows, macOS and Linux, must not be hidden, and must
    not be the ``_Unsorted`` folder.
    """
    clean = name.strip()
    if not clean:
        raise ConfigError("Category name is empty")
    if clean.startswith("."):
        raise ConfigError("Category names cannot start with '.'")
    if any(c in _FORBIDDEN_CHARS or ord(c) < 32 for c in clean):
        raise ConfigError('Category names cannot contain / \\ : * ? " < > |')
    if clean.endswith((" ", ".")):
        raise ConfigError("Category names cannot end with a space or '.'")
    if clean.lower() == config.unsorted_folder.lower():
        raise ConfigError(f"'{config.unsorted_folder}' is reserved")
    if clean.split(".")[0].lower() in _WINDOWS_RESERVED:
        raise ConfigError(f"'{clean}' is a reserved name on Windows")
    if len(clean) > 100:
        raise ConfigError("Category name is too long (max 100 characters)")
    return clean


def find_category(config: Config, name: str) -> str | None:
    """The existing category whose name matches ``name`` ignoring case, if any."""
    wanted = name.strip().lower()
    for cat in list_categories(config):
        if cat.name.lower() == wanted:
            return cat.name
    return None


def create_category(config: Config, name: str) -> Path:
    """Create a new, empty category folder. Call only after the user confirmed (rule 7).

    Raises:
        ConfigError: Invalid name, or a category with that name (any case) exists.
    """
    clean = validate_category_name(name, config)
    existing = find_category(config, clean)
    if existing is not None:
        raise ConfigError(f"Category '{existing}' already exists")
    path = config.library / clean
    try:
        path.mkdir()
    except FileExistsError as exc:
        raise ConfigError(f"'{clean}' already exists in the library") from exc
    return path
