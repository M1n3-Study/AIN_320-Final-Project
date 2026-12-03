"""Classification head (Level 1+): trained on cached embeddings,
outputs probabilities per category.

The head is a multinomial logistic regression (a single linear layer with
softmax) fitted with scikit-learn on the frozen backbone's embeddings. It is
stored as plain NumPy arrays, so prediction needs neither scikit-learn nor
PyTorch. A head is only valid for the backbone version it was trained on.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression


class HeadError(Exception):
    """Raised when a head cannot be trained or loaded."""


@dataclass
class ClassifierHead:
    categories: list[str]
    coef: np.ndarray  # (C, dim)
    intercept: np.ndarray  # (C,)
    backbone_version: str

    def predict_proba(self, vectors: np.ndarray) -> np.ndarray:
        """``(m, C)`` class probabilities (rows sum to 1)."""
        vectors = np.asarray(vectors, dtype=np.float32)
        if vectors.ndim != 2 or vectors.shape[1] != self.coef.shape[1]:
            raise HeadError(
                f"Embeddings have shape {vectors.shape}, head expects dimension {self.coef.shape[1]}"
            )
        logits = vectors @ self.coef.T + self.intercept
        logits -= logits.max(axis=1, keepdims=True)
        e = np.exp(logits)
        return (e / e.sum(axis=1, keepdims=True)).astype(np.float32)

    def probabilities(self, vectors: np.ndarray) -> list[dict[str, float]]:
        """Per image, a mapping category -> probability (for score fusion)."""
        probs = self.predict_proba(vectors)
        return [dict(zip(self.categories, map(float, row))) for row in probs]

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("wb") as f:
            np.savez(
                f,
                coef=self.coef.astype(np.float32),
                intercept=self.intercept.astype(np.float32),
                meta=np.array(json.dumps({"categories": self.categories, "backbone_version": self.backbone_version})),
            )

    @classmethod
    def load(cls, path: Path) -> "ClassifierHead":
        try:
            with np.load(path, allow_pickle=False) as data:
                meta = json.loads(str(data["meta"]))
                return cls(meta["categories"], data["coef"], data["intercept"], meta["backbone_version"])
        except (OSError, KeyError, ValueError) as exc:
            raise HeadError(f"Cannot load classifier head {path}: {exc}") from exc


def fit_head(
    vectors: np.ndarray,
    labels: list[str],
    backbone_version: str,
    c: float = 1.0,
    sample_weight: np.ndarray | None = None,
) -> ClassifierHead:
    """Fit a logistic-regression head with balanced class weights.

    Raises:
        HeadError: Fewer than two categories in ``labels``.
    """
    categories = sorted(set(labels))
    if len(categories) < 2:
        raise HeadError("Training needs at least two categories")
    model = LogisticRegression(C=c, class_weight="balanced", max_iter=5000)
    model.fit(np.asarray(vectors, dtype=np.float64), labels, sample_weight=sample_weight)
    order = [list(model.classes_).index(cat) for cat in categories]
    coef, intercept = model.coef_, model.intercept_
    if len(categories) == 2:  # sklearn stores one row for binary problems: sigmoid(z) = softmax([0, z])
        coef = np.vstack([np.zeros_like(coef[0]), coef[0]])
        intercept = np.array([0.0, intercept[0]])
    else:
        coef, intercept = coef[order], intercept[order]
    return ClassifierHead(categories, coef.astype(np.float32), intercept.astype(np.float32), backbone_version)
