"""Category scoring: best match, top-k mean, centroid.
Fusion with classifier probabilities (weight w).

Inputs are L2-normalised embeddings, so a dot product is the cosine
similarity. Scores are computed for every category in the index; whether a
category may be used for auto-sorting is decided by the decision engine.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

import numpy as np

from imgsort.index.store import IndexData

SCORING_METHODS = ("best_match", "top_k", "centroid")


@dataclass(frozen=True)
class CategoryScore:
    """Score of one category for one image."""

    category: str
    score: float


def category_scores(
    queries: np.ndarray,
    index: IndexData,
    method: str = "best_match",
    top_k: int = 3,
) -> list[list[CategoryScore]]:
    """Score every category for every query embedding.

    Args:
        queries: ``(m, dim)`` unit-length embeddings of the new images.
        index: Library embeddings of the **same model version**.
        method: ``best_match``, ``top_k`` or ``centroid``.
        top_k: Number of best matches averaged by ``top_k`` (fewer if a
            category has fewer images).

    Returns:
        For each query, the categories sorted by score (highest first).
        Empty lists if the index is empty.
    """
    if method not in SCORING_METHODS:
        raise ValueError(f"Unknown scoring method {method!r}")
    if top_k < 1:
        raise ValueError("top_k must be at least 1")
    queries = np.asarray(queries, dtype=np.float32)
    if queries.ndim != 2:
        raise ValueError("queries must be a 2-D array")
    if len(index) == 0:
        return [[] for _ in range(len(queries))]
    if queries.shape[1] != index.vectors.shape[1]:
        raise ValueError(
            f"Query dimension {queries.shape[1]} does not match index dimension "
            f"{index.vectors.shape[1]} ({index.model_version})"
        )

    categories = sorted(set(index.categories))
    labels = np.asarray(index.categories)
    table = np.empty((len(queries), len(categories)), dtype=np.float32)

    if method == "centroid":
        for j, cat in enumerate(categories):
            centroid = index.vectors[labels == cat].mean(axis=0)
            centroid /= max(float(np.linalg.norm(centroid)), 1e-12)
            table[:, j] = queries @ centroid
    else:
        sims = queries @ index.vectors.T  # (m, n)
        for j, cat in enumerate(categories):
            cat_sims = sims[:, labels == cat]
            if method == "best_match":
                table[:, j] = cat_sims.max(axis=1)
            else:  # top_k
                k = min(top_k, cat_sims.shape[1])
                table[:, j] = np.sort(cat_sims, axis=1)[:, -k:].mean(axis=1)

    return [_ranked(categories, row) for row in table]


def fuse(
    similarity: list[CategoryScore],
    probabilities: Mapping[str, float] | None,
    weight: float,
) -> list[CategoryScore]:
    """Combine similarity and classifier scores: ``w × sim + (1 − w) × prob``.

    Categories the classifier does not know (created after the last training)
    keep their similarity score unchanged. With ``probabilities`` of None or
    ``weight == 1`` the similarity ranking is returned as is.
    """
    if not 0.0 <= weight <= 1.0:
        raise ValueError("weight must be between 0 and 1")
    if probabilities is None or weight == 1.0:
        return list(similarity)
    fused = []
    for cs in similarity:
        if cs.category in probabilities:
            score = weight * cs.score + (1.0 - weight) * float(probabilities[cs.category])
        else:
            score = cs.score
        fused.append(CategoryScore(cs.category, score))
    return sorted(fused, key=lambda c: (-c.score, c.category))


def _ranked(categories: list[str], row: np.ndarray) -> list[CategoryScore]:
    order = sorted(range(len(categories)), key=lambda j: (-float(row[j]), categories[j]))
    return [CategoryScore(categories[j], float(row[j])) for j in order]
