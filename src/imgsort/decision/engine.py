"""Decision Engine: thresholds + margin -> auto-sort / uncertain / unknown.

Rules (Architecture.md section 3.3 and 5.1):

- **Auto-sort**: best score ≥ high threshold, margin to the 2nd category
  ≥ minimum margin, and the best category has at least
  ``min_category_size`` images.
- **Unknown**: best score < low threshold, or the index is empty.
- **Uncertain**: everything else (between thresholds, small margin, or the
  best category is too small to auto-sort into).

Uncertain and unknown images go to ``_Unsorted/`` with the top-3 suggestions.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Mapping

import numpy as np

from imgsort.config import DecisionConfig
from imgsort.decision.scoring import CategoryScore, category_scores, fuse
from imgsort.index.store import IndexData

TOP_N = 3


class Decision(str, Enum):
    AUTO_SORT = "auto_sort"
    UNCERTAIN = "uncertain"
    UNKNOWN = "unknown"


class Reason(str, Enum):
    CONFIDENT = "confident"
    EMPTY_INDEX = "empty_index"
    LOW_SIMILARITY = "low_similarity"
    BETWEEN_THRESHOLDS = "between_thresholds"
    SMALL_MARGIN = "small_margin"
    CATEGORY_TOO_SMALL = "category_too_small"


@dataclass(frozen=True)
class DecisionResult:
    """The decision for one image."""

    decision: Decision
    reason: Reason
    category: str | None  # target category for AUTO_SORT, else None
    best: float | None
    margin: float | None
    top: tuple[CategoryScore, ...]  # top-N suggestions, highest first


def decide(
    scores: list[CategoryScore],
    config: DecisionConfig,
    category_sizes: Mapping[str, int],
) -> DecisionResult:
    """Apply thresholds, margin and category size to ranked category scores."""
    top = tuple(scores[:TOP_N])
    if not scores:
        return DecisionResult(Decision.UNKNOWN, Reason.EMPTY_INDEX, None, None, None, top)

    best = scores[0]
    second = scores[1].score if len(scores) > 1 else 0.0
    margin = best.score - second

    def result(decision: Decision, reason: Reason, category: str | None = None) -> DecisionResult:
        return DecisionResult(decision, reason, category, best.score, margin, top)

    if best.score < config.low_threshold:
        return result(Decision.UNKNOWN, Reason.LOW_SIMILARITY)
    if best.score < config.high_threshold:
        return result(Decision.UNCERTAIN, Reason.BETWEEN_THRESHOLDS)
    if margin < config.min_margin:
        return result(Decision.UNCERTAIN, Reason.SMALL_MARGIN)
    if category_sizes.get(best.category, 0) < config.min_category_size:
        return result(Decision.UNCERTAIN, Reason.CATEGORY_TOO_SMALL)
    return result(Decision.AUTO_SORT, Reason.CONFIDENT, best.category)


def classify(
    queries: np.ndarray,
    index: IndexData,
    config: DecisionConfig,
    probabilities: list[Mapping[str, float]] | None = None,
) -> list[DecisionResult]:
    """Score and decide for a batch of embeddings against the index.

    ``probabilities`` (one mapping per query) come from the Level 1+
    classifier; at Level 0 it is None and decisions use similarity only.
    """
    if probabilities is not None and len(probabilities) != len(queries):
        raise ValueError("probabilities must have one entry per query")
    sizes: dict[str, int] = {}
    for cat in index.categories:
        sizes[cat] = sizes.get(cat, 0) + 1
    ranked = category_scores(queries, index, method=config.scoring, top_k=config.top_k)
    results = []
    for i, scores in enumerate(ranked):
        probs = probabilities[i] if probabilities is not None else None
        results.append(decide(fuse(scores, probs, config.fusion_weight), config, sizes))
    return results
