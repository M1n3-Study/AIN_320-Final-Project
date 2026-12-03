"""Configuration loading and validation (Architecture.md section 3.6).

Reads config.yaml: library path, sources, thresholds, margin,
scoring method, fusion weight, backbone.

All settings are exposed as frozen dataclasses. Relative paths in the file
are resolved against a base directory (the current working directory by
default, i.e. the project root during development) and ``~`` is expanded.
Validation errors raise :class:`ConfigError` with a readable message; this
module never prints.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any, Mapping

import yaml

DEFAULT_CONFIG_PATH = Path("config") / "config.yaml"
"""Config location used when neither ``--config`` nor ``IMGSORT_CONFIG`` is given."""

CONFIG_ENV_VAR = "IMGSORT_CONFIG"

SOURCE_MODES = ("watch", "scan")
SOURCE_ACTIONS = ("move", "copy")
BACKBONES = ("mobilenet_v3_large", "efficientnet_b0", "resnet50", "clip_vit_b32")
DEVICES = ("auto", "cpu", "cuda", "mps")
SCORING_METHODS = ("best_match", "top_k", "centroid")


class ConfigError(ValueError):
    """Raised when the configuration file is missing or invalid."""


@dataclass(frozen=True)
class SourceConfig:
    """One source folder that new images are taken from."""

    path: Path
    mode: str = "watch"
    recursive: bool = False
    action: str = "move"
    enabled: bool = True


@dataclass(frozen=True)
class ExcludeConfig:
    """Files the ingestion filters skip."""

    hidden: bool = True
    min_image_size_px: int = 64
    temp_extensions: tuple[str, ...] = (".crdownload", ".part", ".tmp", ".download")


@dataclass(frozen=True)
class ModelConfig:
    """Backbone and preprocessing settings."""

    backbone: str = "mobilenet_v3_large"
    image_size: int = 224
    device: str = "auto"


@dataclass(frozen=True)
class DecisionConfig:
    """Scoring method, thresholds and margin (Architecture.md section 5.1)."""

    scoring: str = "best_match"
    top_k: int = 3
    high_threshold: float = 0.75
    low_threshold: float = 0.55
    min_margin: float = 0.05
    fusion_weight: float = 1.0  # Level 0 only; a trained model carries its own tuned weight
    min_category_size: int = 3
    min_probability: float = 0.5  # Level 1+: classifier must be at least this sure to auto-sort


@dataclass(frozen=True)
class TrainingConfig:
    """Local training settings (Architecture.md section 3.7)."""

    batch_size: int = 64
    epochs: int = 10
    early_stopping_patience: int = 3
    mixed_precision: bool = True
    unfreeze_blocks: int = 2
    lr_head: float = 1.0e-3
    lr_backbone: float = 1.0e-4
    num_workers: int = 4
    min_images_per_category: int = 10  # smaller categories are not trained (similarity only)
    correction_weight: float = 2.0  # sample weight of images the user sorted (review, cluster)
    val_fraction: float = 0.15
    test_fraction: float = 0.15


@dataclass(frozen=True)
class DuplicatesConfig:
    """Duplicate detection (exact by SHA-256, near by perceptual hash)."""

    detect_near: bool = True
    near_max_distance: int = 4  # max differing bits of the 64-bit perceptual hash


@dataclass(frozen=True)
class ClusteringConfig:
    """Grouping of _Unsorted images into proposed new categories (``imgsort cluster``)."""

    max_distance: float = 0.7  # cosine distance (1 - similarity) below which groups are joined
    min_group_size: int = 3  # smaller groups are not proposed


@dataclass(frozen=True)
class WatchConfig:
    """Continuous sorting (``imgsort watch``)."""

    settle_seconds: float = 2.0  # a file must stop changing this long before it is sorted
    poll_interval: float = 1.0  # seconds between checks of the queue


@dataclass(frozen=True)
class SafetyConfig:
    """Safety defaults."""

    first_scan_dry_run: bool = True
    never_overwrite: bool = True


@dataclass(frozen=True)
class Config:
    """The complete, validated application configuration."""

    library: Path
    models_dir: Path = Path("models")
    test_set: Path = Path("data/test_set")
    unsorted_folder: str = "_Unsorted"
    sources: tuple[SourceConfig, ...] = ()
    exclude: ExcludeConfig = field(default_factory=ExcludeConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    decision: DecisionConfig = field(default_factory=DecisionConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    duplicates: DuplicatesConfig = field(default_factory=DuplicatesConfig)
    watch: WatchConfig = field(default_factory=WatchConfig)
    clustering: ClusteringConfig = field(default_factory=ClusteringConfig)
    safety: SafetyConfig = field(default_factory=SafetyConfig)

    @property
    def unsorted_path(self) -> Path:
        """Absolute path of the ``_Unsorted`` folder inside the library."""
        return self.library / self.unsorted_folder


def resolve_config_path(explicit: Path | None = None) -> Path:
    """Return the config file to use: explicit path, then env var, then default."""
    if explicit is not None:
        return Path(explicit)
    env = os.environ.get(CONFIG_ENV_VAR)
    if env:
        return Path(env)
    return DEFAULT_CONFIG_PATH


def load_config(path: Path | None = None, base_dir: Path | None = None) -> Config:
    """Load and validate a YAML config file.

    Args:
        path: Config file. Defaults to :func:`resolve_config_path`.
        base_dir: Directory that relative paths are resolved against.
            Defaults to the current working directory.

    Raises:
        ConfigError: If the file is missing, is not valid YAML, or fails validation.
    """
    config_path = resolve_config_path(path)
    if not config_path.is_file():
        raise ConfigError(f"Config file not found: {config_path}")
    try:
        raw = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        raise ConfigError(f"Config file is not valid YAML: {config_path}: {exc}") from exc
    if raw is None:
        raw = {}
    return config_from_dict(raw, base_dir=base_dir)


def config_from_dict(raw: Any, base_dir: Path | None = None) -> Config:
    """Build and validate a :class:`Config` from already-parsed data."""
    if not isinstance(raw, Mapping):
        raise ConfigError("Config must be a mapping of settings")
    base = Path(base_dir) if base_dir is not None else Path.cwd()

    _reject_unknown(raw, {f.name for f in fields(Config)}, "config")
    if raw.get("library") in (None, ""):
        raise ConfigError("'library' is required")

    library = _resolve_path(raw["library"], base, "library")
    unsorted_folder = str(raw.get("unsorted_folder", "_Unsorted"))
    if not unsorted_folder or Path(unsorted_folder).name != unsorted_folder:
        raise ConfigError("'unsorted_folder' must be a plain folder name inside the library")

    sources_raw = raw.get("sources") or []
    if not isinstance(sources_raw, list):
        raise ConfigError("'sources' must be a list")
    sources = tuple(_build_source(s, base, i) for i, s in enumerate(sources_raw))

    models_dir = _resolve_path(raw.get("models_dir", "models"), base, "models_dir")
    test_set = _resolve_path(raw.get("test_set", "data/test_set"), base, "test_set")

    config = Config(
        library=library,
        models_dir=models_dir,
        test_set=test_set,
        unsorted_folder=unsorted_folder,
        sources=sources,
        exclude=_build_section(ExcludeConfig, raw.get("exclude"), "exclude"),
        model=_build_section(ModelConfig, raw.get("model"), "model"),
        decision=_build_section(DecisionConfig, raw.get("decision"), "decision"),
        training=_build_section(TrainingConfig, raw.get("training"), "training"),
        duplicates=_build_section(DuplicatesConfig, raw.get("duplicates"), "duplicates"),
        watch=_build_section(WatchConfig, raw.get("watch"), "watch"),
        clustering=_build_section(ClusteringConfig, raw.get("clustering"), "clustering"),
        safety=_build_section(SafetyConfig, raw.get("safety"), "safety"),
    )
    _validate(config)
    return config


# --- helpers -----------------------------------------------------------------


def _reject_unknown(raw: Mapping, allowed: set[str], where: str) -> None:
    unknown = sorted(set(raw) - allowed)
    if unknown:
        raise ConfigError(f"Unknown setting(s) in {where}: {', '.join(map(str, unknown))}")


def _resolve_path(value: Any, base: Path, where: str) -> Path:
    if not isinstance(value, (str, os.PathLike)) or str(value) == "":
        raise ConfigError(f"'{where}' must be a path")
    p = Path(value).expanduser()
    if not p.is_absolute():
        p = base / p
    return p.resolve()


def _build_source(raw: Any, base: Path, index: int) -> SourceConfig:
    where = f"sources[{index}]"
    if not isinstance(raw, Mapping):
        raise ConfigError(f"{where} must be a mapping with at least a 'path'")
    _reject_unknown(raw, {f.name for f in fields(SourceConfig)}, where)
    if "path" not in raw:
        raise ConfigError(f"{where} is missing 'path'")
    values = dict(raw)
    values["path"] = _resolve_path(values["path"], base, f"{where}.path")
    source = _coerce(SourceConfig, values, where)
    if source.mode not in SOURCE_MODES:
        raise ConfigError(f"{where}.mode must be one of {SOURCE_MODES}, got {source.mode!r}")
    if source.action not in SOURCE_ACTIONS:
        raise ConfigError(f"{where}.action must be one of {SOURCE_ACTIONS}, got {source.action!r}")
    return source


def _build_section(cls: type, raw: Any, where: str) -> Any:
    if raw is None:
        return cls()
    if not isinstance(raw, Mapping):
        raise ConfigError(f"'{where}' must be a mapping")
    _reject_unknown(raw, {f.name for f in fields(cls)}, where)
    return _coerce(cls, dict(raw), where)


def _coerce(cls: type, values: dict, where: str) -> Any:
    """Check value types against the dataclass defaults and build the instance."""
    defaults = cls() if cls is not SourceConfig else SourceConfig(path=Path("."))
    out: dict[str, Any] = {}
    for f in fields(cls):
        if f.name not in values:
            continue
        value = values[f.name]
        expected = getattr(defaults, f.name)
        name = f"{where}.{f.name}"
        if isinstance(expected, bool):
            if not isinstance(value, bool):
                raise ConfigError(f"{name} must be true or false")
        elif isinstance(expected, int):
            if isinstance(value, bool) or not isinstance(value, int):
                raise ConfigError(f"{name} must be a whole number")
        elif isinstance(expected, float):
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ConfigError(f"{name} must be a number")
            value = float(value)
        elif isinstance(expected, str):
            if not isinstance(value, str):
                raise ConfigError(f"{name} must be text")
        elif isinstance(expected, tuple):
            if not isinstance(value, list) or not all(isinstance(v, str) for v in value):
                raise ConfigError(f"{name} must be a list of text values")
            value = tuple(value)
        out[f.name] = value
    return cls(**out)


def _is_within(child: Path, parent: Path) -> bool:
    return child == parent or parent in child.parents


def _validate(config: Config) -> None:
    m, d, t, e = config.model, config.decision, config.training, config.exclude

    if m.backbone not in BACKBONES:
        raise ConfigError(f"model.backbone must be one of {BACKBONES}, got {m.backbone!r}")
    if m.device not in DEVICES:
        raise ConfigError(f"model.device must be one of {DEVICES}, got {m.device!r}")
    if m.image_size < 32:
        raise ConfigError("model.image_size must be at least 32")

    if d.scoring not in SCORING_METHODS:
        raise ConfigError(f"decision.scoring must be one of {SCORING_METHODS}, got {d.scoring!r}")
    for name in ("high_threshold", "low_threshold", "min_margin", "fusion_weight"):
        if not 0.0 <= getattr(d, name) <= 1.0:
            raise ConfigError(f"decision.{name} must be between 0 and 1")
    if d.low_threshold > d.high_threshold:
        raise ConfigError("decision.low_threshold must not be above decision.high_threshold")
    if d.top_k < 1:
        raise ConfigError("decision.top_k must be at least 1")
    if d.min_category_size < 1:
        raise ConfigError("decision.min_category_size must be at least 1")

    if e.min_image_size_px < 0:
        raise ConfigError("exclude.min_image_size_px must not be negative")
    if any(not ext.startswith(".") for ext in e.temp_extensions):
        raise ConfigError("exclude.temp_extensions entries must start with '.'")

    for name in ("batch_size", "epochs"):
        if getattr(t, name) < 1:
            raise ConfigError(f"training.{name} must be at least 1")
    for name in ("early_stopping_patience", "unfreeze_blocks", "num_workers"):
        if getattr(t, name) < 0:
            raise ConfigError(f"training.{name} must not be negative")
    for name in ("lr_head", "lr_backbone"):
        if getattr(t, name) <= 0:
            raise ConfigError(f"training.{name} must be positive")

    if not 0.0 <= d.min_probability <= 1.0:
        raise ConfigError("decision.min_probability must be between 0 and 1")
    if t.min_images_per_category < 3:
        raise ConfigError("training.min_images_per_category must be at least 3")
    if t.correction_weight <= 0:
        raise ConfigError("training.correction_weight must be positive")
    if not (0 < t.val_fraction < 1 and 0 < t.test_fraction < 1 and t.val_fraction + t.test_fraction < 0.9):
        raise ConfigError("training.val_fraction and test_fraction must be in (0, 1) and sum below 0.9")
    if _is_within(config.models_dir, config.library):
        raise ConfigError("models_dir must not be inside the library")
    if not 0.0 < config.clustering.max_distance <= 2.0:
        raise ConfigError("clustering.max_distance must be between 0 and 2")
    if config.clustering.min_group_size < 2:
        raise ConfigError("clustering.min_group_size must be at least 2")
    if config.watch.settle_seconds < 0:
        raise ConfigError("watch.settle_seconds must not be negative")
    if config.watch.poll_interval <= 0:
        raise ConfigError("watch.poll_interval must be positive")
    if not 0 <= config.duplicates.near_max_distance <= 64:
        raise ConfigError("duplicates.near_max_distance must be between 0 and 64")

    # Hard rule 3: the library folder is never a source.
    seen: set[Path] = set()
    for i, src in enumerate(config.sources):
        if src.path in seen:
            raise ConfigError(f"sources[{i}] is listed twice: {src.path}")
        seen.add(src.path)
        if _is_within(src.path, config.library):
            raise ConfigError(
                f"sources[{i}] ({src.path}) is the library or inside it; "
                "the library can never be a source"
            )
        if src.recursive and _is_within(config.library, src.path):
            raise ConfigError(
                f"sources[{i}] ({src.path}) is recursive and contains the library; "
                "the library can never be a source"
            )
