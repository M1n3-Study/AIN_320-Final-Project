"""Model Registry: save / load / promote model versions with their metrics.

Stored in ``models_dir`` (``models/`` by default): one file per model
(``v1.npz``, ``v2.npz``, ...) plus ``registry.json`` with each model's level,
backbone version, categories, dataset sizes, tuned fusion weight, metrics and
which model is active. ``registry.json`` is written atomically.

A model is only used for the backbone version it was trained on; after a
backbone change it is ignored until the next training (hard rule 5).

Level 2 models also store fine-tuned backbone weights (``v3_backbone.pt``).
The **active model decides the backbone**: if it carries fine-tuned weights,
every command embeds with them (and the index is rebuilt for that version);
otherwise the pretrained backbone from the config is used. A Level 1 model
trained on a fine-tuned index inherits that backbone file.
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
    base_backbone: str = ""  # config backbone name the weights belong to
    image_size: int = 0
    backbone_file: str | None = None  # Level 2: fine-tuned backbone weights
    history: list[dict] = field(default_factory=list)  # Level 2: per-epoch training log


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

    def next_id(self) -> str:
        n = 1 + max((int(r.id[1:]) for r in self.records if r.id[1:].isdigit()), default=0)
        return f"v{n}"

    def add(
        self,
        head: ClassifierHead,
        record: ModelRecord,
        promote: bool,
        backbone_state: dict | None = None,
        model_id: str | None = None,
    ) -> ModelRecord:
        """Save a head (and fine-tuned backbone weights) plus its record.

        ``model_id`` defaults to :meth:`next_id`; Level 2 passes the id it
        already used in the backbone version string.
        """
        record.id = model_id or self.next_id()
        record.file, record.created = f"{record.id}.npz", time.time()
        self.dir.mkdir(parents=True, exist_ok=True)
        if backbone_state is not None:
            import torch

            record.backbone_file = f"{record.id}_backbone.pt"
            torch.save(backbone_state, self.dir / record.backbone_file)
        elif record.backbone_file is None:  # inherit fine-tuned weights of the same backbone version
            owner = next(
                (r for r in self.records if r.backbone_version == record.backbone_version and r.backbone_file),
                None,
            )
            if owner is not None:
                record.backbone_file = owner.backbone_file
                record.base_backbone, record.image_size = owner.base_backbone, owner.image_size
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

    def active_backbone(self, backbone: str, image_size: int) -> tuple[Path | None, str]:
        """(fine-tuned weights file or None, model version) the app should embed with.

        Fine-tuned weights are only used if they were made for the configured
        backbone and image size; otherwise the pretrained backbone is used.
        """
        from imgsort.model.backbone import model_version_for

        rec = self.active
        if (
            rec is not None
            and rec.backbone_file
            and rec.base_backbone == backbone
            and rec.image_size == image_size
            and (self.dir / rec.backbone_file).is_file()
        ):
            return self.dir / rec.backbone_file, rec.backbone_version
        return None, model_version_for(backbone, image_size)

    def load_head(self, record: ModelRecord) -> ClassifierHead:
        return ClassifierHead.load(self.dir / record.file)

    def active_head(self, backbone_version: str) -> tuple[ClassifierHead, ModelRecord] | None:
        """The active head if it matches the current backbone version, else None."""
        rec = self.active
        if rec is None or rec.backbone_version != backbone_version:
            return None
        return self.load_head(rec), rec
