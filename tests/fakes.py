"""Test helpers: tiny generated images and a fake embedder (no model weights)."""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import numpy as np
from PIL import Image

from imgsort.model.embedder import EmbedResult, ProgressCallback, embed_paths_with, l2_normalize


def make_image(
    path: Path, color: tuple[int, int, int] = (200, 30, 30), size: tuple[int, int] = (96, 96)
) -> Path:
    """Write a small solid-colour image and return its path."""
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", size, color).save(path)
    return path


class FakeEmbedder:
    """Embeds an image as its normalised mean RGB colour, so similar colours are similar.

    Deterministic, instant, and needs no network or GPU.
    """

    model_version = "fake/v1"
    dim = 3

    def embed_images(self, images: Sequence[Image.Image]) -> np.ndarray:
        if not images:
            return np.zeros((0, self.dim), dtype=np.float32)
        means = np.stack(
            [np.asarray(img.convert("RGB"), dtype=np.float32).mean(axis=(0, 1)) + 1.0 for img in images]
        )
        return l2_normalize(means)

    def embed_paths(
        self,
        paths: Sequence[Path],
        batch_size: int = 32,
        progress: ProgressCallback | None = None,
    ) -> EmbedResult:
        return embed_paths_with(self, paths, batch_size=batch_size, progress=progress)
