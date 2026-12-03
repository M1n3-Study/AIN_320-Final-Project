"""Embedder: image -> L2-normalised embedding vector.

:class:`Embedder` is the interface the rest of the engine uses, so tests can
substitute a fake embedder that needs no model weights. :class:`TorchEmbedder`
is the real implementation on top of a :class:`~imgsort.model.backbone.Backbone`.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Protocol, Sequence

import numpy as np
import torch
from PIL import Image

from imgsort.model.backbone import Backbone, load_backbone
from imgsort.model.preprocess import ImageLoadError, build_transform, load_image, to_rgb

ProgressCallback = Callable[[int], None]
"""Called with the number of files just processed (for progress bars)."""


@dataclass
class EmbedResult:
    """Embeddings for the files that worked, and errors for the ones that did not."""

    paths: list[Path] = field(default_factory=list)
    vectors: np.ndarray = field(default_factory=lambda: np.zeros((0, 0), dtype=np.float32))
    failed: dict[Path, str] = field(default_factory=dict)


class Embedder(Protocol):
    """Anything that turns images into L2-normalised float32 vectors."""

    @property
    def model_version(self) -> str: ...

    @property
    def dim(self) -> int: ...

    def embed_images(self, images: Sequence[Image.Image]) -> np.ndarray:
        """Return an ``(n, dim)`` float32 array with unit-length rows."""
        ...

    def embed_paths(
        self,
        paths: Sequence[Path],
        batch_size: int = 32,
        progress: ProgressCallback | None = None,
    ) -> EmbedResult:
        """Embed image files; unreadable files go to ``EmbedResult.failed``."""
        ...


def l2_normalize(vectors: np.ndarray) -> np.ndarray:
    """Scale each row to unit length (rows of zeros stay zero)."""
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    return (vectors / np.maximum(norms, 1e-12)).astype(np.float32)


def embed_paths_with(
    embedder: Embedder,
    paths: Sequence[Path],
    batch_size: int = 32,
    progress: ProgressCallback | None = None,
) -> EmbedResult:
    """Shared ``embed_paths`` logic: load in batches, collect failures, call progress."""
    if batch_size < 1:
        raise ValueError("batch_size must be at least 1")
    result = EmbedResult(vectors=np.zeros((0, embedder.dim), dtype=np.float32))
    chunks: list[np.ndarray] = []
    for start in range(0, len(paths), batch_size):
        batch_paths = paths[start : start + batch_size]
        images: list[Image.Image] = []
        ok_paths: list[Path] = []
        for p in batch_paths:
            try:
                images.append(load_image(Path(p)))
                ok_paths.append(Path(p))
            except ImageLoadError as exc:
                result.failed[Path(p)] = str(exc)
        if images:
            chunks.append(embedder.embed_images(images))
            result.paths.extend(ok_paths)
        if progress is not None:
            progress(len(batch_paths))
    if chunks:
        result.vectors = np.concatenate(chunks, axis=0)
    return result


class TorchEmbedder:
    """Embedder backed by a PyTorch backbone."""

    def __init__(self, backbone: Backbone) -> None:
        self.backbone = backbone
        self._transform = build_transform(backbone.preprocess)

    @classmethod
    def from_config(
        cls,
        model_config,
        pretrained: bool = True,
        weights_file: Path | None = None,
        version: str | None = None,
    ) -> "TorchEmbedder":
        """Build from a :class:`~imgsort.config.ModelConfig` (optionally with Level 2 weights)."""
        return cls(
            load_backbone(
                model_config.backbone,
                image_size=model_config.image_size,
                device=model_config.device,
                pretrained=pretrained,
                weights_file=weights_file,
                version=version,
            )
        )

    @property
    def model_version(self) -> str:
        return self.backbone.model_version

    @property
    def dim(self) -> int:
        return self.backbone.embedding_dim

    @property
    def device(self) -> torch.device:
        return self.backbone.device

    def embed_images(self, images: Sequence[Image.Image]) -> np.ndarray:
        if not images:
            return np.zeros((0, self.dim), dtype=np.float32)
        batch = torch.stack([self._transform(to_rgb(img)) for img in images])
        with torch.inference_mode():
            features = self.backbone.model(batch.to(self.device))
        return l2_normalize(features.float().cpu().numpy())

    def embed_paths(
        self,
        paths: Sequence[Path],
        batch_size: int = 32,
        progress: ProgressCallback | None = None,
    ) -> EmbedResult:
        return embed_paths_with(self, paths, batch_size=batch_size, progress=progress)
