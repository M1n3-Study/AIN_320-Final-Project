"""Figures and metrics for the project report (``imgsort report``, ``imgsort compare --out``).

Writes PNG figures and JSON files into an output folder. Uses matplotlib,
which is a development dependency (``pip install -e ".[dev]"``); it is
imported only when a figure is made, so the app itself does not need it.
Notebooks call these functions instead of holding their own plotting logic.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from imgsort.training.compare import BackboneComparison, ScoreSet
from imgsort.training.evaluate import EvalResult


class ReportError(Exception):
    """Raised when figures cannot be made (matplotlib missing)."""


def _plt():
    try:
        import matplotlib

        matplotlib.use("Agg")  # files only, no window
        import matplotlib.pyplot as plt
    except ImportError as exc:
        raise ReportError('Figures need matplotlib: pip install -e ".[dev]"') from exc
    return plt


def plot_score_distributions(scores: ScoreSet, low: float, high: float, path: Path, title: str) -> Path:
    """Histogram of best scores: known (correct / wrong top-1) vs unknown, with both thresholds."""
    plt = _plt()
    fig, ax = plt.subplots(figsize=(7, 4))
    bins = np.linspace(
        min([0.0, *scores.known_best, *scores.unknown_best]),
        max([1.0, *scores.known_best, *scores.unknown_best]),
        41,
    )
    correct = scores.known_best[scores.known_correct]
    wrong = scores.known_best[~scores.known_correct]
    if len(correct):
        ax.hist(correct, bins=bins, alpha=0.7, label=f"known, top-1 correct ({len(correct)})", color="#2a9d8f")
    if len(wrong):
        ax.hist(wrong, bins=bins, alpha=0.8, label=f"known, top-1 wrong ({len(wrong)})", color="#e76f51")
    if len(scores.unknown_best):
        ax.hist(scores.unknown_best, bins=bins, alpha=0.6, label=f"unknown ({len(scores.unknown_best)})", color="#6c757d")
    ax.axvline(low, color="black", linestyle="--", linewidth=1)
    ax.axvline(high, color="black", linestyle="-", linewidth=1)
    ymax = ax.get_ylim()[1]
    ax.text(low, ymax * 0.97, f" low {low:.2f}", va="top", fontsize=8)
    ax.text(high, ymax * 0.88, f" high {high:.2f}", va="top", fontsize=8)
    ax.set_xlabel("best category score")
    ax.set_ylabel("images")
    ax.set_title(title)
    ax.legend(fontsize=8)
    return _save(fig, path)


def plot_confusion(result: EvalResult, path: Path, title: str) -> Path:
    plt = _plt()
    n = max(len(result.labels), 1)
    fig, ax = plt.subplots(figsize=(1.2 * n + 2, 1.1 * n + 1.5))
    m = result.confusion if result.labels else np.zeros((1, 1), int)
    ax.imshow(m, cmap="Blues")
    for i in range(m.shape[0]):
        for j in range(m.shape[1]):
            ax.text(j, i, str(m[i, j]), ha="center", va="center",
                    color="white" if m[i, j] > m.max() / 2 else "black")
    ax.set_xticks(range(len(result.labels)), result.labels, rotation=45, ha="right")
    ax.set_yticks(range(len(result.labels)), result.labels)
    ax.set_xlabel("predicted (top-1)")
    ax.set_ylabel("true")
    ax.set_title(f"{title}\naccuracy {result.accuracy:.1%} on {result.n} images")
    return _save(fig, path)


def plot_training_curve(history: list[dict], path: Path, title: str) -> Path:
    plt = _plt()
    epochs = [r["epoch"] for r in history]
    fig, ax1 = plt.subplots(figsize=(6, 3.8))
    ax1.plot(epochs, [r["train_loss"] for r in history], "o-", color="#e76f51", label="training loss")
    ax1.set_xlabel("epoch")
    ax1.set_ylabel("training loss")
    ax2 = ax1.twinx()
    ax2.plot(epochs, [r["val_accuracy"] for r in history], "s-", color="#2a9d8f", label="validation accuracy")
    ax2.set_ylabel("validation accuracy")
    ax2.set_ylim(0, 1.05)
    lines = ax1.get_lines() + ax2.get_lines()
    ax1.legend(lines, [ln.get_label() for ln in lines], loc="center right", fontsize=8)
    ax1.set_title(title)
    return _save(fig, path)


def plot_backbones(rows: list[BackboneComparison], path: Path) -> Path:
    """Quality (accuracies, unknown AUC) and speed per backbone."""
    plt = _plt()
    ok = [r for r in rows if r.error is None]
    names = [r.name for r in ok]
    metrics = [("leave-one-out acc.", "loo_accuracy"), ("test acc.", "test_accuracy"), ("unknown AUC", "unknown_auc")]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4), gridspec_kw={"width_ratios": [3, 2]})
    x = np.arange(len(ok))
    width = 0.8 / len(metrics)
    for k, (label, attr) in enumerate(metrics):
        vals = [getattr(r, attr) or 0.0 for r in ok]
        bars = ax1.bar(x + (k - 1) * width, vals, width, label=label)
        ax1.bar_label(bars, fmt="%.2f", fontsize=7)
    ax1.set_xticks(x, names)
    lo = min([getattr(r, a) or 1.0 for r in ok for _, a in metrics] + [0.9])
    ax1.set_ylim(max(0.0, lo - 0.1), 1.12)
    ax1.set_title("Similarity quality (threshold-free)")
    ax1.legend(fontsize=8, loc="upper center", ncol=len(metrics), frameon=False)
    bars = ax2.bar(names, [r.images_per_second for r in ok], color="#6c757d")
    ax2.bar_label(bars, fmt="%.0f", fontsize=8)
    ax2.set_title("Embedding speed (images/s, decoding included)")
    fig.tight_layout()
    return _save(fig, path)


def write_json(data, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, default=float), encoding="utf-8")
    return path


def eval_dict(r: EvalResult) -> dict:
    return {
        "images": r.n,
        "top1_accuracy": r.accuracy,
        "auto_correct": r.auto_correct,
        "auto_wrong": r.auto_wrong,
        "to_unsorted": r.to_unsorted,
        "auto_precision": r.auto_precision,
        "labels": r.labels,
        "confusion": r.confusion.tolist(),
    }


def _save(fig, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    import matplotlib.pyplot as plt

    plt.close(fig)
    return path
