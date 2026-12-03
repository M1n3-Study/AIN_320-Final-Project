"""Backbone loading: pretrained MobileNetV3 / EfficientNet-B0 / ResNet-50 / CLIP.
Device selection (CUDA, Apple MPS, CPU).

A backbone is loaded with its classification layer removed, so it outputs a
feature vector (the embedding before normalisation). Each backbone carries a
``model_version`` string that is stored with every index entry; embeddings
with different versions are never compared (hard rule 5).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import torch
from torch import nn
from torchvision import models

from imgsort.model.preprocess import PreprocessSpec

CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
CLIP_STD = (0.26862954, 0.26130258, 0.27577711)


class BackboneError(Exception):
    """Raised when a backbone cannot be loaded (unknown name, missing package, no weights)."""


@dataclass
class Backbone:
    """A feature extractor plus what is needed to use it consistently."""

    name: str
    model: nn.Module
    embedding_dim: int
    preprocess: PreprocessSpec
    model_version: str
    device: torch.device


def select_device(preference: str = "auto") -> torch.device:
    """Pick the compute device.

    ``auto`` prefers CUDA, then Apple MPS, then CPU. An explicit ``cuda`` or
    ``mps`` that is not available raises :class:`BackboneError`.
    """
    if preference == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    if preference == "cuda" and not torch.cuda.is_available():
        raise BackboneError("model.device is 'cuda' but CUDA is not available")
    if preference == "mps" and not torch.backends.mps.is_available():
        raise BackboneError("model.device is 'mps' but Apple MPS is not available")
    if preference not in ("cpu", "cuda", "mps"):
        raise BackboneError(f"Unknown device {preference!r}")
    return torch.device(preference)


# name -> (constructor, weights enum member, attribute holding the classifier, embedding dim)
_TORCHVISION = {
    "mobilenet_v3_large": (
        models.mobilenet_v3_large,
        models.MobileNet_V3_Large_Weights.IMAGENET1K_V2,
        "classifier",
        960,
    ),
    "efficientnet_b0": (
        models.efficientnet_b0,
        models.EfficientNet_B0_Weights.IMAGENET1K_V1,
        "classifier",
        1280,
    ),
    "resnet50": (
        models.resnet50,
        models.ResNet50_Weights.IMAGENET1K_V2,
        "fc",
        2048,
    ),
}


def model_version_for(name: str, image_size: int = 224, pretrained: bool = True) -> str:
    """The model version a backbone would have, without loading it.

    Raises:
        BackboneError: Unknown backbone name.
    """
    if name in _TORCHVISION:
        tag = _TORCHVISION[name][1].name if pretrained else "random"
    elif name == "clip_vit_b32":
        tag = "openai" if pretrained else "random"
    else:
        raise BackboneError(f"Unknown backbone {name!r}")
    return f"{name}/{tag}/s{image_size}"


def finetuned_version(name: str, image_size: int, model_id: str) -> str:
    """Model version of a Level 2 (fine-tuned) backbone, e.g. ``mobilenet_v3_large/ft-v3/s224``."""
    return f"{name}/ft-{model_id}/s{image_size}"


def top_blocks(backbone: Backbone, n: int) -> list[nn.Module]:
    """The ``n`` last blocks of a backbone (the ones Level 2 unfreezes).

    Raises:
        BackboneError: Backbone not supported for fine-tuning (CLIP).
    """
    model = backbone.model
    if backbone.name in ("mobilenet_v3_large", "efficientnet_b0"):
        blocks = list(model.features)
    elif backbone.name == "resnet50":
        blocks = [model.layer1, model.layer2, model.layer3, model.layer4]
    else:
        raise BackboneError(f"Level 2 fine-tuning is not supported for {backbone.name}")
    return blocks[-n:] if n > 0 else []


def load_backbone(
    name: str,
    image_size: int = 224,
    device: str | torch.device = "auto",
    pretrained: bool = True,
    weights_file: Path | None = None,
    version: str | None = None,
) -> Backbone:
    """Load a backbone as a frozen feature extractor in eval mode.

    Args:
        name: One of ``mobilenet_v3_large``, ``efficientnet_b0``, ``resnet50``,
            ``clip_vit_b32``.
        image_size: Input size for preprocessing.
        device: ``auto``/``cpu``/``cuda``/``mps`` or a ``torch.device``.
        pretrained: Load pretrained weights (downloaded once, then cached).
            ``False`` gives random weights and is meant for tests only.
        weights_file: Fine-tuned (Level 2) weights to load on top.
        version: Model version of those weights (required with ``weights_file``).

    Raises:
        BackboneError: Unknown name, missing optional package, or weights
            that cannot be downloaded.
    """
    dev = device if isinstance(device, torch.device) else select_device(device)
    if name in _TORCHVISION:
        model, dim, base_version, spec = _load_torchvision(name, image_size, pretrained)
    elif name == "clip_vit_b32":
        model, dim, base_version, spec = _load_clip(image_size, pretrained)
    else:
        raise BackboneError(f"Unknown backbone {name!r}")

    if weights_file is not None:
        if version is None:
            raise BackboneError("A fine-tuned weights file needs its model version")
        try:
            state = torch.load(weights_file, map_location="cpu", weights_only=True)
            model.load_state_dict(state)
        except (OSError, RuntimeError) as exc:
            raise BackboneError(f"Cannot load fine-tuned weights {weights_file}: {exc}") from exc

    model.eval().requires_grad_(False).to(dev)
    return Backbone(
        name=name,
        model=model,
        embedding_dim=dim,
        preprocess=spec,
        model_version=version if weights_file is not None else base_version,
        device=dev,
    )


def _load_torchvision(
    name: str, image_size: int, pretrained: bool
) -> tuple[nn.Module, int, str, PreprocessSpec]:
    constructor, weights, head_attr, dim = _TORCHVISION[name]
    try:
        model = constructor(weights=weights if pretrained else None)
    except Exception as exc:  # network error on first download, corrupt cache, ...
        raise BackboneError(
            f"Could not load pretrained weights for {name}. The first run needs an internet "
            f"connection to download them once. ({exc})"
        ) from exc
    setattr(model, head_attr, nn.Identity())
    version = model_version_for(name, image_size, pretrained)
    return model, dim, version, PreprocessSpec(image_size=image_size)


class _ClipImageEncoder(nn.Module):
    def __init__(self, clip_model: nn.Module) -> None:
        super().__init__()
        self.clip = clip_model

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.clip.encode_image(x)


def _load_clip(image_size: int, pretrained: bool) -> tuple[nn.Module, int, str, PreprocessSpec]:
    try:
        import open_clip
    except ImportError as exc:
        raise BackboneError(
            "Backbone 'clip_vit_b32' needs the optional package: pip install -e \".[clip]\""
        ) from exc
    tag = "openai" if pretrained else None
    try:
        clip_model = open_clip.create_model("ViT-B-32", pretrained=tag)
    except Exception as exc:  # pragma: no cover - network dependent
        raise BackboneError(f"Could not load CLIP ViT-B/32 weights: {exc}") from exc
    version = model_version_for("clip_vit_b32", image_size, pretrained)
    spec = PreprocessSpec(image_size=image_size, mean=CLIP_MEAN, std=CLIP_STD)
    return _ClipImageEncoder(clip_model), 512, version, spec
