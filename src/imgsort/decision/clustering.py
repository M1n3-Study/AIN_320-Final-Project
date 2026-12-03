"""Clustering of _Unsorted/ embeddings to propose new categories.

Agglomerative clustering with cosine distance and average linkage: two
groups are joined while their average distance is below
``clustering.max_distance``. Groups smaller than ``clustering.min_group_size``
are not proposed. For each group the closest existing category is reported,
so the user can see when a group really belongs to a category that exists.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.cluster import AgglomerativeClustering

from imgsort.decision.scoring import category_scores
from imgsort.index.store import IndexData


@dataclass(frozen=True)
class ClusterGroup:
    """A proposed new category."""

    members: tuple[int, ...]  # indices into the input embeddings
    cohesion: float  # mean pairwise cosine similarity inside the group
    closest_category: str | None
    closest_score: float | None  # centroid score of the group against that category

    def __len__(self) -> int:
        return len(self.members)


def cluster_labels(vectors: np.ndarray, max_distance: float) -> np.ndarray:
    """Cluster unit-length embeddings; returns one label per row."""
    n = len(vectors)
    if n == 0:
        return np.zeros(0, dtype=int)
    if n == 1:
        return np.zeros(1, dtype=int)
    model = AgglomerativeClustering(
        n_clusters=None,
        metric="cosine",
        linkage="average",
        distance_threshold=max_distance,
    )
    return model.fit_predict(vectors)


def propose_groups(
    vectors: np.ndarray,
    max_distance: float,
    min_group_size: int,
    index: IndexData | None = None,
) -> list[ClusterGroup]:
    """Groups of similar images, largest (then most cohesive) first."""
    vectors = np.asarray(vectors, dtype=np.float32)
    labels = cluster_labels(vectors, max_distance)
    groups: list[ClusterGroup] = []
    for label in sorted(set(labels.tolist())):
        members = tuple(int(i) for i in np.flatnonzero(labels == label))
        if len(members) < max(2, min_group_size):
            continue
        sub = vectors[list(members)]
        sims = sub @ sub.T
        k = len(members)
        cohesion = float((sims.sum() - np.trace(sims)) / (k * (k - 1)))
        closest, score = None, None
        if index is not None and len(index):
            centroid = sub.mean(axis=0)
            centroid /= max(float(np.linalg.norm(centroid)), 1e-12)
            [ranked] = category_scores(centroid[None], index, method="centroid")
            if ranked:
                closest, score = ranked[0].category, ranked[0].score
        groups.append(ClusterGroup(members, cohesion, closest, score))
    groups.sort(key=lambda g: (-len(g), -g.cohesion))
    return groups
