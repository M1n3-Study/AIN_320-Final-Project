"""Tests for imgsort.model.backbone and imgsort.model.embedder.

All tests run on CPU with random weights (pretrained=False), so nothing is
downloaded and no GPU is needed.
"""

from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

from imgsort.model.backbone import BackboneError, load_backbone, select_device
from imgsort.model.embedder import TorchEmbedder, l2_normalize
from tests.fakes import FakeEmbedder, make_image


@pytest.fixture(scope="module")
def cpu_embedder() -> TorchEmbedder:
    torch.manual_seed(0)
    return TorchEmbedder(
        load_backbone("mobilenet_v3_large", image_size=64, device="cpu", pretrained=False)
    )


def test_select_device_cpu() -> None:
    assert select_device("cpu") == torch.device("cpu")


def test_select_device_auto_returns_a_device() -> None:
    assert select_device("auto").type in ("cuda", "mps", "cpu")


def test_select_device_unavailable_cuda(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(BackboneError, match="CUDA is not available"):
        select_device("cuda")
    assert select_device("auto").type in ("mps", "cpu")


def test_unknown_backbone() -> None:
    with pytest.raises(BackboneError, match="Unknown backbone"):
        load_backbone("vgg16", device="cpu", pretrained=False)


def test_model_version_identifies_backbone_weights_and_size(cpu_embedder: TorchEmbedder) -> None:
    assert cpu_embedder.model_version == "mobilenet_v3_large/random/s64"


def test_embed_images_shape_and_unit_length(cpu_embedder: TorchEmbedder) -> None:
    imgs = [Image.new("RGB", (80, 60), c) for c in [(255, 0, 0), (0, 255, 0), (0, 0, 255)]]
    vecs = cpu_embedder.embed_images(imgs)
    assert vecs.shape == (3, 960)
    assert vecs.dtype == np.float32
    assert np.allclose(np.linalg.norm(vecs, axis=1), 1.0, atol=1e-5)


def test_embedding_is_deterministic(cpu_embedder: TorchEmbedder) -> None:
    img = Image.effect_noise((64, 64), 50).convert("RGB")
    a = cpu_embedder.embed_images([img])
    b = cpu_embedder.embed_images([img])
    assert np.allclose(a, b, atol=1e-6)


def test_embed_images_empty(cpu_embedder: TorchEmbedder) -> None:
    assert cpu_embedder.embed_images([]).shape == (0, 960)


def test_embed_paths_collects_failures_and_progress(
    cpu_embedder: TorchEmbedder, tmp_path: Path
) -> None:
    good = [make_image(tmp_path / f"{i}.png", (i * 40, 10, 10)) for i in range(5)]
    bad = tmp_path / "broken.jpg"
    bad.write_bytes(b"not an image")
    paths = good[:2] + [bad] + good[2:]

    seen: list[int] = []
    result = cpu_embedder.embed_paths(paths, batch_size=2, progress=seen.append)

    assert result.paths == good
    assert result.vectors.shape == (5, 960)
    assert list(result.failed) == [bad]
    assert sum(seen) == len(paths)


def test_fake_embedder_matches_interface(tmp_path: Path) -> None:
    fake = FakeEmbedder()
    red = make_image(tmp_path / "red.png", (220, 10, 10))
    red2 = make_image(tmp_path / "red2.png", (200, 30, 20))
    blue = make_image(tmp_path / "blue.png", (10, 10, 220))
    res = fake.embed_paths([red, red2, blue])
    sims = res.vectors @ res.vectors.T
    assert sims[0, 1] > sims[0, 2]


def test_l2_normalize_zero_row() -> None:
    out = l2_normalize(np.array([[0.0, 0.0], [3.0, 4.0]]))
    assert np.allclose(out, [[0.0, 0.0], [0.6, 0.8]])
