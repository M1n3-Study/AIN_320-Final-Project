"""Tests for Level 2 fine-tuning (CPU only, random weights, tiny images: no download, no GPU)."""

from pathlib import Path

import numpy as np
import pytest
import torch

from imgsort.config import config_from_dict
from imgsort.index.store import IndexData
from imgsort.model.backbone import BackboneError, finetuned_version, load_backbone, top_blocks
from imgsort.model.embedder import TorchEmbedder
from imgsort.model.preprocess import PreprocessSpec, build_train_transform
from imgsort.training.finetune import finetune_backbone
from imgsort.training.registry import ModelRegistry
from imgsort.training.trainer import train_level2
from tests.fakes import make_image

SIZE = 64


@pytest.fixture
def cfg(tmp_path: Path):
    return config_from_dict(
        {
            "library": str(tmp_path / "lib"),
            "models_dir": str(tmp_path / "models"),
            "model": {"backbone": "mobilenet_v3_large", "image_size": SIZE, "device": "cpu"},
            "decision": {"scoring": "top_k", "high_threshold": 0.5, "low_threshold": 0.3},
            "training": {
                "min_images_per_category": 10, "epochs": 2, "batch_size": 8, "num_workers": 0,
                "early_stopping_patience": 1, "val_fraction": 0.25, "test_fraction": 0.25,
            },
        }
    )


def _library(cfg, n: int = 16) -> list[tuple[Path, str]]:
    out = []
    for i in range(n):
        for cat, colour in (("Reds", (220 - 4 * i, 30, 30)), ("Blues", (30, 30, 220 - 4 * i))):
            p = cfg.library / cat / f"{cat.lower()}{i:02d}.png"
            make_image(p, colour, size=(80, 80))
            out.append((p, cat))
    return out


def _index(cfg, files) -> IndexData:
    emb = TorchEmbedder(load_backbone("mobilenet_v3_large", SIZE, "cpu", pretrained=False))
    res = emb.embed_paths([p for p, _ in files])
    label = dict(files)
    paths = [p.relative_to(cfg.library).as_posix() for p in res.paths]
    return IndexData(emb.model_version, paths, [label[p] for p in res.paths], res.vectors)


def test_train_transform_keeps_size_and_normalisation() -> None:
    from PIL import Image

    x = build_train_transform(PreprocessSpec(image_size=SIZE))(Image.new("RGB", (120, 90), (10, 200, 30)))
    assert tuple(x.shape) == (3, SIZE, SIZE)


def test_top_blocks() -> None:
    bb = load_backbone("mobilenet_v3_large", SIZE, "cpu", pretrained=False)
    assert len(top_blocks(bb, 2)) == 2 and top_blocks(bb, 0) == []
    bb.name = "clip_vit_b32"
    with pytest.raises(BackboneError):
        top_blocks(bb, 1)


def test_finetune_changes_only_top_blocks(cfg) -> None:
    files = _library(cfg, 6)
    paths, labels = [p for p, _ in files], [c for _, c in files]
    torch.manual_seed(0)
    start = load_backbone("mobilenet_v3_large", SIZE, "cpu", pretrained=False).model.state_dict()
    torch.manual_seed(0)  # the trainer loads the same random start
    res = finetune_backbone(cfg, paths, labels, np.ones(len(paths)), paths[:4], labels[:4], pretrained=False)
    assert 1 <= len(res.history) <= 2 and res.best_epoch >= 1
    assert set(res.backbone_state) == set(start)
    assert all(not v.is_cuda for v in res.backbone_state.values())
    n = len([k for k in start if k.startswith("features.") and k.split(".")[1].isdigit()])
    blocks = sorted({int(k.split(".")[1]) for k in start if k.startswith("features.")})
    top = set(blocks[-cfg.training.unfreeze_blocks:])
    changed = {int(k.split(".")[1]) for k in start
               if k.startswith("features.") and not torch.equal(start[k], res.backbone_state[k])}
    assert n and changed and changed <= top  # frozen blocks untouched (weights and BN statistics)


def test_weights_file_roundtrip(tmp_path: Path) -> None:
    bb = load_backbone("mobilenet_v3_large", SIZE, "cpu", pretrained=False)
    torch.save(bb.model.state_dict(), tmp_path / "w.pt")
    version = finetuned_version("mobilenet_v3_large", SIZE, "v7")
    loaded = load_backbone("mobilenet_v3_large", SIZE, "cpu", pretrained=False, weights_file=tmp_path / "w.pt", version=version)
    assert loaded.model_version == "mobilenet_v3_large/ft-v7/s64"
    x = torch.rand(1, 3, SIZE, SIZE)
    with torch.inference_mode():
        assert torch.allclose(bb.model(x), loaded.model(x), atol=1e-5)
    with pytest.raises(BackboneError):
        load_backbone("mobilenet_v3_large", SIZE, "cpu", pretrained=False, weights_file=tmp_path / "w.pt")


def test_train_level2_saves_backbone_and_switches_version(cfg) -> None:
    torch.manual_seed(0)
    files = _library(cfg)
    index = _index(cfg, files)
    reg = ModelRegistry(cfg.models_dir)
    result = train_level2(cfg, index, reg, force=True, pretrained=False)

    rec = result.record
    assert rec.level == 2 and rec.id == "v1" and result.promoted
    assert rec.backbone_version == "mobilenet_v3_large/ft-v1/s64"
    assert (cfg.models_dir / rec.backbone_file).is_file() and rec.history
    assert result.new_index.model_version == rec.backbone_version
    assert sorted(result.new_index.paths) == sorted(index.paths)

    reg = ModelRegistry(cfg.models_dir)
    weights, version = reg.active_backbone("mobilenet_v3_large", SIZE)
    assert weights == cfg.models_dir / "v1_backbone.pt" and version == rec.backbone_version
    # Another backbone or image size in the config: fine-tuned weights are not used.
    assert reg.active_backbone("resnet50", SIZE)[0] is None
    assert reg.active_backbone("mobilenet_v3_large", 224)[0] is None
    reg.deactivate()
    assert ModelRegistry(cfg.models_dir).active_backbone("mobilenet_v3_large", SIZE) == (
        None, "mobilenet_v3_large/IMAGENET1K_V2/s64"
    )


def test_level1_on_finetuned_index_inherits_backbone(cfg) -> None:
    from imgsort.model.classifier import fit_head
    from imgsort.training.registry import ModelRecord

    reg = ModelRegistry(cfg.models_dir)
    head = fit_head(np.eye(4)[[0, 0, 1, 1]], ["A", "A", "B", "B"], "mobilenet_v3_large/ft-v1/s64")
    rec2 = ModelRecord("", 2, 0, "mobilenet_v3_large/ft-v1/s64", ["A", "B"], 1.0, "",
                       base_backbone="mobilenet_v3_large", image_size=SIZE)
    reg.add(head, rec2, promote=True, backbone_state={"x": torch.zeros(1)}, model_id="v1")
    rec1 = ModelRecord("", 1, 0, "mobilenet_v3_large/ft-v1/s64", ["A", "B"], 1.0, "")
    added = reg.add(head, rec1, promote=True)
    assert added.id == "v2" and added.backbone_file == "v1_backbone.pt"
    assert ModelRegistry(cfg.models_dir).active_backbone("mobilenet_v3_large", SIZE)[1] == "mobilenet_v3_large/ft-v1/s64"
