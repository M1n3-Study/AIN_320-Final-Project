"""Preprocessor: RGB, resize, normalisation matching the backbone.
Must be identical for library images, new images and training data.

This module is the single source of image preprocessing (hard rule 6).
Every code path that turns an image file into a model input goes through
:func:`load_image` and :func:`build_transform`.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import torch
from PIL import Image, ImageOps
from torchvision import transforms

try:  # Optional HEIC/HEIF support (pip install imgsort[heic]).
    from pillow_heif import register_heif_opener

    register_heif_opener()
except ImportError:  # pragma: no cover - depends on optional package
    pass

IMAGENET_MEAN: tuple[float, float, float] = (0.485, 0.456, 0.406)
IMAGENET_STD: tuple[float, float, float] = (0.229, 0.224, 0.225)

RESIZE_RATIO = 256 / 224
"""Shorter side is resized to ``image_size * RESIZE_RATIO`` before the centre crop."""


class ImageLoadError(Exception):
    """Raised when a file cannot be opened or decoded as an image."""


@dataclass(frozen=True)
class PreprocessSpec:
    """Everything that defines preprocessing for one backbone."""

    image_size: int = 224
    mean: tuple[float, float, float] = IMAGENET_MEAN
    std: tuple[float, float, float] = IMAGENET_STD


def load_image(path: Path) -> Image.Image:
    """Open an image file as an upright RGB image.

    - Applies the EXIF orientation (photos from phones).
    - Composites transparency onto a white background (screenshots, logos),
      so transparent areas do not turn black.

    Raises:
        ImageLoadError: If the file is missing, unreadable or not an image.
    """
    try:
        with Image.open(path) as img:
            img.load()
            return to_rgb(ImageOps.exif_transpose(img))
    except (OSError, ValueError, Image.DecompressionBombError) as exc:
        raise ImageLoadError(f"{path}: {exc}") from exc


def to_rgb(img: Image.Image) -> Image.Image:
    """Convert any PIL image mode to RGB, putting transparency on white."""
    if img.mode == "RGB":
        return img.copy()
    if img.mode in ("RGBA", "LA", "PA") or (img.mode == "P" and "transparency" in img.info):
        rgba = img.convert("RGBA")
        background = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
        return Image.alpha_composite(background, rgba).convert("RGB")
    return img.convert("RGB")


def build_transform(spec: PreprocessSpec) -> transforms.Compose:
    """Return the deterministic transform: resize, centre crop, tensor, normalise."""
    return transforms.Compose(
        [
            transforms.Resize(
                round(spec.image_size * RESIZE_RATIO),
                interpolation=transforms.InterpolationMode.BILINEAR,
                antialias=True,
            ),
            transforms.CenterCrop(spec.image_size),
            transforms.ToTensor(),
            transforms.Normalize(mean=spec.mean, std=spec.std),
        ]
    )


def build_train_transform(spec: PreprocessSpec) -> transforms.Compose:
    """Augmented transform for Level 2 training: random crop, flip, colour jitter.

    Same input size and normalisation as :func:`build_transform`, so training
    and sorting see images the same way (hard rule 6).
    """
    return transforms.Compose(
        [
            transforms.RandomResizedCrop(spec.image_size, scale=(0.6, 1.0), antialias=True),
            transforms.RandomHorizontalFlip(),
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
            transforms.ToTensor(),
            transforms.Normalize(mean=spec.mean, std=spec.std),
        ]
    )


def preprocess(img: Image.Image, spec: PreprocessSpec) -> torch.Tensor:
    """Turn one image into a ``(3, image_size, image_size)`` float tensor."""
    return build_transform(spec)(to_rgb(img))
