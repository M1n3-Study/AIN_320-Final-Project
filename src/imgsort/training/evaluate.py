"""Evaluator: accuracy, confusion matrix, unknown-detection rate, comparison with current model.

Evaluates the **whole decision**, not just the classifier: each test image is
scored against a reference index that does not contain the test images, then
the decision engine decides (auto-sort / uncertain / unknown) exactly as
during ``scan``. Reported:

- top-1 accuracy (is the best category the right one?),
- confusion matrix of the top-1 category,
- decision outcomes: auto-sorted correctly, auto-sorted wrongly, sent to
  ``_Unsorted`` (the threshold trade-off),
- unknown detection: share of images from unseen categories that are *not*
  auto-sorted.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from imgsort.config import DecisionConfig
from imgsort.decision.engine import Decision, classify
from imgsort.index.store import IndexData
from imgsort.model.classifier import ClassifierHead


@dataclass
class EvalResult:
    n: int = 0
    correct_top1: int = 0
    auto_correct: int = 0
    auto_wrong: int = 0
    to_unsorted: int = 0
    labels: list[str] = field(default_factory=list)  # confusion matrix row/column order
    confusion: np.ndarray = field(default_factory=lambda: np.zeros((0, 0), int))  # [true, predicted]

    @property
    def accuracy(self) -> float:
        return self.correct_top1 / self.n if self.n else 0.0

    @property
    def auto_precision(self) -> float:
        """Of the images that were auto-sorted, the share that went to the right folder."""
        total = self.auto_correct + self.auto_wrong
        return self.auto_correct / total if total else 0.0


@dataclass
class UnknownResult:
    n: int = 0
    detected: int = 0  # not auto-sorted (uncertain or unknown)

    @property
    def rate(self) -> float:
        return self.detected / self.n if self.n else 0.0


def _probabilities(head: ClassifierHead | None, vectors: np.ndarray):
    return head.probabilities(vectors) if head is not None and len(vectors) else None


def evaluate(
    vectors: np.ndarray,
    labels: list[str],
    reference: IndexData,
    decision: DecisionConfig,
    head: ClassifierHead | None = None,
    fusion_weight: float | None = None,
) -> EvalResult:
    """Evaluate decisions for labelled embeddings against ``reference``."""
    out = EvalResult(n=len(labels))
    if not labels:
        return out
    results = classify(vectors, reference, decision, _probabilities(head, vectors), fusion_weight)
    names = sorted(set(labels) | {r.top[0].category for r in results if r.top})
    pos = {c: i for i, c in enumerate(names)}
    out.labels = names
    out.confusion = np.zeros((len(names), len(names)), dtype=int)
    for true, r in zip(labels, results):
        pred = r.top[0].category if r.top else None
        if pred is not None:
            out.confusion[pos[true], pos[pred]] += 1
        out.correct_top1 += pred == true
        if r.decision == Decision.AUTO_SORT:
            if r.category == true:
                out.auto_correct += 1
            else:
                out.auto_wrong += 1
        else:
            out.to_unsorted += 1
    return out


def evaluate_unknown(
    vectors: np.ndarray,
    reference: IndexData,
    decision: DecisionConfig,
    head: ClassifierHead | None = None,
    fusion_weight: float | None = None,
) -> UnknownResult:
    """Share of images from unseen categories that are correctly not auto-sorted."""
    out = UnknownResult(n=len(vectors))
    if not len(vectors):
        return out
    results = classify(vectors, reference, decision, _probabilities(head, vectors), fusion_weight)
    out.detected = sum(1 for r in results if r.decision != Decision.AUTO_SORT)
    return out


def external_test_set(config) -> tuple[list[tuple["Path", str]], list["Path"]]:
    """Images of the external test set (``config.test_set``).

    Layout: one folder per library category (labelled images) plus
    ``_unknown/`` for images from categories the library does not have.
    Folders whose name is not a library category also count as unknown.
    """
    from pathlib import Path

    from imgsort.ingestion.filters import has_image_extension
    from imgsort.library import find_category

    root = Path(config.test_set)
    known: list[tuple[Path, str]] = []
    unknown: list[Path] = []
    if not root.is_dir():
        return known, unknown
    for folder in sorted(p for p in root.iterdir() if p.is_dir() and not p.name.startswith(".")):
        files = sorted(f for f in folder.iterdir() if f.is_file() and has_image_extension(f))
        category = None if folder.name == "_unknown" else find_category(config, folder.name)
        if category is None:
            unknown.extend(files)
        else:
            known.extend((f, category) for f in files)
    return known, unknown
