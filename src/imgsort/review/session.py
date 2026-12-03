"""Review session logic for _Unsorted/: choose category, create new category, skip.
Engine-side logic only; prompting is done in cli.py.

Suggestions are recomputed against the **current** index (the library may
have grown since the image was put in ``_Unsorted``). Assigning an image moves
it into the category, logs it as a user decision (``decision = "user"``,
weighted higher in later training) and adds its embedding to the index, so
the category gains an example immediately. Every assignment is undoable.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import numpy as np

from imgsort.actions.activity_log import ActionKind, ActivityLog
from imgsort.actions.mover import FileOpResult, move_file
from imgsort.config import Config, ConfigError
from imgsort.decision.scoring import CategoryScore, category_scores
from imgsort.index.store import IndexEntry, IndexStore, relative_key
from imgsort.ingestion.filters import has_image_extension
from imgsort.library import find_category
from imgsort.model.embedder import Embedder

TOP_N = 3


@dataclass
class ReviewItem:
    """One image waiting in ``_Unsorted``."""

    path: Path
    suggestions: tuple[CategoryScore, ...]
    embedding: np.ndarray = field(repr=False)
    came_from: Path | None = None  # original location, from the activity log
    logged_reason: str | None = None  # why it was not auto-sorted


@dataclass
class ReviewLoad:
    items: list[ReviewItem] = field(default_factory=list)
    errors: dict[Path, str] = field(default_factory=dict)


def unsorted_images(config: Config) -> list[Path]:
    """Image files directly inside ``_Unsorted``, sorted by name."""
    folder = config.unsorted_path
    if not folder.is_dir():
        return []
    return sorted(
        f for f in folder.iterdir()
        if f.is_file() and not f.name.startswith(".") and has_image_extension(f)
    )


def load_review_items(
    config: Config,
    embedder: Embedder,
    store: IndexStore,
    log: ActivityLog | None = None,
    limit: int | None = None,
    batch_size: int = 32,
    progress: Callable[[int], None] | None = None,
) -> ReviewLoad:
    """Embed the images in ``_Unsorted`` and score them against the current index."""
    paths = unsorted_images(config)
    if limit is not None:
        paths = paths[:limit]
    out = ReviewLoad()
    if not paths:
        return out
    embedded = embedder.embed_paths(paths, batch_size=batch_size, progress=progress)
    out.errors.update(embedded.failed)
    index = store.load(embedder.model_version)
    if len(index):
        ranked = category_scores(
            embedded.vectors, index, method=config.decision.scoring, top_k=config.decision.top_k
        )
    else:
        ranked = [[] for _ in embedded.paths]
    for path, vec, scores in zip(embedded.paths, embedded.vectors, ranked):
        origin = log.last_placed_at(path) if log is not None else None
        out.items.append(
            ReviewItem(
                path=path,
                suggestions=tuple(scores[:TOP_N]),
                embedding=vec,
                came_from=origin.source_path if origin else None,
                logged_reason=origin.reason if origin else None,
            )
        )
    return out


def assign(
    config: Config,
    item: ReviewItem,
    category: str,
    store: IndexStore,
    log: ActivityLog,
    model_version: str,
    batch_id: str,
    note: str = "review",
) -> FileOpResult:
    """Move a reviewed image into an **existing** category, log it and index it.

    Create a new category first with :func:`imgsort.library.create_category`
    (after the user typed its name).

    Raises:
        ConfigError: The category does not exist.
        MoveError: The file could not be moved (it stays in ``_Unsorted``).
    """
    name = find_category(config, category)
    if name is None:
        raise ConfigError(f"No category named '{category}'")
    op = move_file(item.path, config.library / name)
    log.record(
        batch_id,
        ActionKind.MOVE,
        item.path,
        op.destination,
        decision="user",
        category=name,
        reason="user_choice",
        best=item.suggestions[0].score if item.suggestions else None,
        top_scores=[(c.category, c.score) for c in item.suggestions],
        model_version=model_version,
        sha256=op.sha256,
        size=op.size,
        note=note,
    )
    st = op.destination.stat()
    store.upsert(
        model_version,
        [IndexEntry(relative_key(op.destination, config.library), name, st.st_size, st.st_mtime_ns, item.embedding)],
    )
    return op
