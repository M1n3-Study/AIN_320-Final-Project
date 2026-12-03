"""Model Registry: save / load / promote model versions with their metrics.

Stored in ``models_dir`` (``models/`` by default): one file per model
(``v1.npz``, ``v2.npz``, ...) plus ``registry.json`` with each model's level,
backbone version, categories, dataset sizes, tuned fusion weight, metrics and
which model is active. ``registry.json`` is written atomically.

A model is only used for the backbone version it was trained on; after a
backbone change it is ignored until the next training (hard rule 5).
"""

from __future__ import annotations

import json
import os
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

from imgsort.model.classifier import ClassifierHead

REGISTRY_FILE = "registry.json"


@dataclass
class ModelRecord:
    id: str
    level: int
    created: float
    backbone_version: str
    categories: list[str]
    fusion_weight: float
    file: str
    n_train: int = 0
    n_val: int = 0
    n_test: int = 0
    regularization: float = 1.0
    metrics: dict[str, float] = field(default_factory=dict)
    library_size: int = 0  # indexed images when trained (for retraining suggestions)
    corrections: int = 0


class ModelRegistry:
    def __init__(self, models_dir: Path) -> None:
        self.dir = Path(models_dir)
        self._path = self.dir / REGISTRY_FILE
        self.active_id: str | None = None
        self.records: list[ModelRecord] = []
        if self._path.is_file():
            raw = json.loads(self._path.read_text(encoding="utf-8"))
            self.active_id = raw.get("active")
            self.records = [ModelRecord(**r) for r in raw.get("models", [])]

    def _write(self) -> None:
        self.dir.mkdir(parents=True, exist_ok=True)
        tmp = self._path.with_suffix(".tmp")
        tmp.write_text(
            json.dumps({"active": self.active_id, "models": [asdict(r) for r in self.records]}, indent=2),
            encoding="utf-8",
        )
        os.replace(tmp, self._path)

    def get(self, model_id: str) -> ModelRecord | None:
        return next((r for r in self.records if r.id == model_id), None)

    @property
    def active(self) -> ModelRecord | None:
        return None if self.active_id is None else self.get(self.active_id)

    def add(self, head: ClassifierHead, record: ModelRecord, promote: bool) -> ModelRecord:
        """Save a head file and its record (id and file are assigned here)."""
        n = 1 + max((int(r.id[1:]) for r in self.records if r.id[1:].isdigit()), default=0)
        record.id, record.file, record.created = f"v{n}", f"v{n}.npz", time.time()
        head.save(self.dir / record.file)
        self.records.append(record)
        if promote:
            self.active_id = record.id
        self._write()
        return record

    def promote(self, model_id: str) -> None:
        if self.get(model_id) is None:
            raise KeyError(model_id)
        self.active_id = model_id
        self._write()

    def deactivate(self) -> None:
        """Go back to Level 0 (similarity only)."""
        self.active_id = None
        self._write()

    def load_head(self, record: ModelRecord) -> ClassifierHead:
        return ClassifierHead.load(self.dir / record.file)

    def active_head(self, backbone_version: str) -> tuple[ClassifierHead, ModelRecord] | None:
        """The active head if it matches the current backbone version, else None."""
        rec = self.active
        if rec is None or rec.backbone_version != backbone_version:
            return None
        return self.load_head(rec), rec
