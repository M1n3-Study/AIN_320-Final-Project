"""Tests for imgsort.model.preprocess."""

from pathlib import Path

import pytest
import torch
from PIL import Image

from imgsort.model.preprocess import (
    ImageLoadError,
    PreprocessSpec,
    load_image,
    preprocess,
    to_rgb,
)


def test_output_shape_and_dtype() -> None:
    spec = PreprocessSpec(image_size=64)
    t = preprocess(Image.new("RGB", (120, 80), (10, 20, 30)), spec)
    assert t.shape == (3, 64, 64)
    assert t.dtype == torch.float32


def test_preprocess_is_deterministic() -> None:
    spec = PreprocessSpec(image_size=32)
    img = Image.effect_noise((50, 40), 64).convert("RGB")
    assert torch.equal(preprocess(img, spec), preprocess(img, spec))


def test_normalisation_uses_spec() -> None:
    spec = PreprocessSpec(image_size=32, mean=(0.5, 0.5, 0.5), std=(0.5, 0.5, 0.5))
    t = preprocess(Image.new("RGB", (40, 40), (255, 255, 255)), spec)
    assert torch.allclose(t, torch.ones_like(t))


@pytest.mark.parametrize("mode", ["L", "RGBA", "LA", "P", "CMYK", "I;16"])
def test_to_rgb_handles_modes(mode: str) -> None:
    img = Image.new("RGB", (8, 8), (100, 150, 200)).convert(mode)
    assert to_rgb(img).mode == "RGB"


def test_transparency_becomes_white() -> None:
    img = Image.new("RGBA", (4, 4), (0, 0, 0, 0))
    assert to_rgb(img).getpixel((0, 0)) == (255, 255, 255)


def test_load_image_applies_exif_orientation(tmp_path: Path) -> None:
    img = Image.new("RGB", (40, 20), (0, 128, 0))
    exif = img.getexif()
    exif[0x0112] = 6  # rotate 90° clockwise when displayed
    path = tmp_path / "rotated.jpg"
    img.save(path, exif=exif)
    assert load_image(path).size == (20, 40)


def test_load_image_rejects_non_images(tmp_path: Path) -> None:
    bad = tmp_path / "fake.jpg"
    bad.write_bytes(b"this is not an image")
    with pytest.raises(ImageLoadError):
        load_image(bad)
    with pytest.raises(ImageLoadError):
        load_image(tmp_path / "missing.png")
