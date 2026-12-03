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
    CLASSIFIER_UNSURE = "classifier_unsure"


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
    similarity_best: float | None = None,
    probabilities: Mapping[str, float] | None = None,
) -> DecisionResult:
    """Apply thresholds, margin, category size and classifier confidence.

    Args:
        scores: Ranked (possibly fused) category scores.
        similarity_best: Best **similarity** score. Unknown is always decided
            on similarity, because a classifier is often confidently wrong on
            images from categories it has never seen (Architecture.md 5.1).
            Defaults to ``scores[0].score`` (Level 0: scores are similarity).
        probabilities: Level 1+ classifier output; the chosen category must
            reach ``min_probability`` if the classifier knows it.
    """
    top = tuple(scores[:TOP_N])
    if not scores:
        return DecisionResult(Decision.UNKNOWN, Reason.EMPTY_INDEX, None, None, None, top)

    best = scores[0]
    second = scores[1].score if len(scores) > 1 else 0.0
    margin = best.score - second

    def result(decision: Decision, reason: Reason, category: str | None = None) -> DecisionResult:
        return DecisionResult(decision, reason, category, best.score, margin, top)

    sim = best.score if similarity_best is None else similarity_best
    if sim < config.low_threshold:
        return result(Decision.UNKNOWN, Reason.LOW_SIMILARITY)
    if best.score < config.high_threshold:
        return result(Decision.UNCERTAIN, Reason.BETWEEN_THRESHOLDS)
    if margin < config.min_margin:
        return result(Decision.UNCERTAIN, Reason.SMALL_MARGIN)
    if probabilities is not None and best.category in probabilities:
        if probabilities[best.category] < config.min_probability:
            return result(Decision.UNCERTAIN, Reason.CLASSIFIER_UNSURE)
    if category_sizes.get(best.category, 0) < config.min_category_size:
        return result(Decision.UNCERTAIN, Reason.CATEGORY_TOO_SMALL)
    return result(Decision.AUTO_SORT, Reason.CONFIDENT, best.category)


def classify(
    queries: np.ndarray,
    index: IndexData,
    config: DecisionConfig,
    probabilities: list[Mapping[str, float]] | None = None,
    fusion_weight: float | None = None,
) -> list[DecisionResult]:
    """Score and decide for a batch of embeddings against the index.

    ``probabilities`` (one mapping per query) come from the Level 1+
    classifier; at Level 0 it is None and decisions use similarity only.
    ``fusion_weight`` overrides ``config.fusion_weight`` (a trained model
    carries its own tuned weight).
    """
    w = config.fusion_weight if fusion_weight is None else fusion_weight
    if probabilities is not None and len(probabilities) != len(queries):
        raise ValueError("probabilities must have one entry per query")
    sizes: dict[str, int] = {}
    for cat in index.categories:
        sizes[cat] = sizes.get(cat, 0) + 1
    ranked = category_scores(queries, index, method=config.scoring, top_k=config.top_k)
    results = []
    for i, scores in enumerate(ranked):
        probs = probabilities[i] if probabilities is not None else None
        sim_best = scores[0].score if scores else None
        results.append(decide(fuse(scores, probs, w), config, sizes, sim_best, probs))
    return results
