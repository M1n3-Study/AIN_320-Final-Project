"""Activity Log (SQLite): every decision, move and correction; undo history.

Stored at ``<library>/.imgsort/activity.sqlite``. One row per action, with
the original path, destination, decision, scores, model version, content
hash and time. Actions from one ``scan`` run share a ``batch_id``.

``undo`` reverses the most recent actions that are not yet undone; the
reversal is recorded on the same row (``undone_at``, ``undo_note``) so the
history is never lost.
"""

from __future__ import annotations

import json
import sqlite3
import time
import uuid
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Sequence

from imgsort.index.store import INDEX_DIR_NAME

LOG_FILE_NAME = "activity.sqlite"
SCHEMA_VERSION = 1

_SCHEMA = """
CREATE TABLE IF NOT EXISTS meta (
    key   TEXT PRIMARY KEY,
    value TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS actions (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    batch_id      TEXT    NOT NULL,
    time          REAL    NOT NULL,
    kind          TEXT    NOT NULL,   -- move | copy | duplicate | rename
    source_path   TEXT    NOT NULL,   -- absolute
    dest_path     TEXT,               -- absolute; NULL when nothing was written
    decision      TEXT,               -- auto_sort | uncertain | unknown | user
    category      TEXT,
    reason        TEXT,
    best          REAL,
    margin        REAL,
    top_scores    TEXT,               -- JSON [[category, score], ...]
    model_version TEXT,
    sha256        TEXT,
    size          INTEGER,
    note          TEXT,
    undone_at     REAL,
    undo_note     TEXT
);
CREATE INDEX IF NOT EXISTS actions_undone ON actions (undone_at, id);
CREATE INDEX IF NOT EXISTS actions_source ON actions (source_path, sha256);
"""


class ActionKind(str, Enum):
    MOVE = "move"
    COPY = "copy"
    DUPLICATE = "duplicate"  # left in place: duplicate of a library image (nothing written)
    RENAME = "rename"  # category folder renamed (source_path = old folder, dest_path = new)


UNDOABLE_KINDS = (ActionKind.MOVE.value, ActionKind.COPY.value, ActionKind.RENAME.value)


@dataclass(frozen=True)
class Action:
    """One row of the activity log."""

    id: int
    batch_id: str
    time: float
    kind: ActionKind
    source_path: Path
    dest_path: Path | None
    decision: str | None
    category: str | None
    reason: str | None
    best: float | None
    margin: float | None
    top_scores: tuple[tuple[str, float], ...]
    model_version: str | None
    sha256: str | None
    size: int | None
    note: str | None
    undone_at: float | None
    undo_note: str | None


def default_log_path(library: Path) -> Path:
    """Where the activity log lives for a given library."""
    return library / INDEX_DIR_NAME / LOG_FILE_NAME


def new_batch_id() -> str:
    """A fresh identifier for one run (scan, watch session, review session)."""
    return uuid.uuid4().hex[:12]


class ActivityLog:
    """SQLite-backed activity log. Use as a context manager or call :meth:`close`."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(self.db_path)
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.executescript(_SCHEMA)
        row = self._conn.execute("SELECT value FROM meta WHERE key = 'schema_version'").fetchone()
        if row is None:
            with self._conn:
                self._conn.execute(
                    "INSERT INTO meta (key, value) VALUES ('schema_version', ?)", (str(SCHEMA_VERSION),)
                )
        elif int(row[0]) > SCHEMA_VERSION:
            raise RuntimeError(f"Activity log {self.db_path} was written by a newer imgsort")

    def close(self) -> None:
        self._conn.close()

    def __enter__(self) -> "ActivityLog":
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    # -- writes ----------------------------------------------------------------

    def record(
        self,
        batch_id: str,
        kind: ActionKind,
        source_path: Path,
        dest_path: Path | None = None,
        *,
        decision: str | None = None,
        category: str | None = None,
        reason: str | None = None,
        best: float | None = None,
        margin: float | None = None,
        top_scores: Sequence[tuple[str, float]] = (),
        model_version: str | None = None,
        sha256: str | None = None,
        size: int | None = None,
        note: str | None = None,
    ) -> int:
        """Append one action and return its id."""
        with self._conn:
            cur = self._conn.execute(
                "INSERT INTO actions (batch_id, time, kind, source_path, dest_path, decision, "
                "category, reason, best, margin, top_scores, model_version, sha256, size, note) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    batch_id,
                    time.time(),
                    ActionKind(kind).value,
                    str(source_path),
                    None if dest_path is None else str(dest_path),
                    decision,
                    category,
                    reason,
                    best,
                    margin,
                    json.dumps([[c, float(s)] for c, s in top_scores]),
                    model_version,
                    sha256,
                    size,
                    note,
                ),
            )
        return int(cur.lastrowid)

    def mark_undone(self, action_id: int, note: str | None = None) -> None:
        """Record that an action was reversed."""
        with self._conn:
            self._conn.execute(
                "UPDATE actions SET undone_at = ?, undo_note = ? WHERE id = ? AND undone_at IS NULL",
                (time.time(), note, action_id),
            )

    def set_meta(self, key: str, value: str) -> None:
        """Store a small app state value (e.g. that a first scan has run)."""
        if key == "schema_version":
            raise ValueError("schema_version is managed internally")
        with self._conn:
            self._conn.execute(
                "INSERT OR REPLACE INTO meta (key, value) VALUES (?, ?)", (key, value)
            )

    # -- reads -----------------------------------------------------------------

    def get_meta(self, key: str) -> str | None:
        row = self._conn.execute("SELECT value FROM meta WHERE key = ?", (key,)).fetchone()
        return None if row is None else str(row[0])

    def get(self, action_id: int) -> Action | None:
        row = self._conn.execute(f"SELECT {_COLUMNS} FROM actions WHERE id = ?", (action_id,)).fetchone()
        return None if row is None else _to_action(row)

    def last_undoable(self, n: int) -> list[Action]:
        """The ``n`` most recent move/copy/rename actions that are not undone, newest first."""
        if n < 1:
            return []
        marks = ", ".join("?" for _ in UNDOABLE_KINDS)
        rows = self._conn.execute(
            f"SELECT {_COLUMNS} FROM actions WHERE undone_at IS NULL AND kind IN ({marks}) "
            "ORDER BY id DESC LIMIT ?",
            (*UNDOABLE_KINDS, n),
        ).fetchall()
        return [_to_action(r) for r in rows]

    def last_placed_at(self, dest_path: Path) -> Action | None:
        """The most recent not-undone move/copy that put a file at ``dest_path``."""
        row = self._conn.execute(
            f"SELECT {_COLUMNS} FROM actions WHERE dest_path = ? AND kind IN (?, ?) "
            "AND undone_at IS NULL ORDER BY id DESC LIMIT 1",
            (str(dest_path), ActionKind.MOVE.value, ActionKind.COPY.value),
        ).fetchone()
        return None if row is None else _to_action(row)

    def user_placements(self) -> list[Action]:
        """Not-undone moves the user decided (review, cluster, merge): the most valuable labels."""
        rows = self._conn.execute(
            f"SELECT {_COLUMNS} FROM actions WHERE kind = ? AND decision = 'user' "
            "AND undone_at IS NULL AND dest_path IS NOT NULL ORDER BY id",
            (ActionKind.MOVE.value,),
        ).fetchall()
        return [_to_action(r) for r in rows]

    def recent(self, n: int = 20) -> list[Action]:
        """The ``n`` most recent actions of any kind, newest first."""
        rows = self._conn.execute(
            f"SELECT {_COLUMNS} FROM actions ORDER BY id DESC LIMIT ?", (n,)
        ).fetchall()
        return [_to_action(r) for r in rows]

    def already_copied(self, source_path: Path, sha256: str) -> Action | None:
        """A not-undone copy of this exact file from this source path, if any.

        Used so files in ``copy`` sources are not copied again on every scan.
        """
        row = self._conn.execute(
            f"SELECT {_COLUMNS} FROM actions WHERE kind = ? AND source_path = ? AND sha256 = ? "
            "AND undone_at IS NULL ORDER BY id DESC LIMIT 1",
            (ActionKind.COPY.value, str(source_path), sha256),
        ).fetchone()
        return None if row is None else _to_action(row)

    def count(self, include_undone: bool = True) -> int:
        sql = "SELECT COUNT(*) FROM actions" + ("" if include_undone else " WHERE undone_at IS NULL")
        return int(self._conn.execute(sql).fetchone()[0])


_COLUMNS = (
    "id, batch_id, time, kind, source_path, dest_path, decision, category, reason, best, margin, "
    "top_scores, model_version, sha256, size, note, undone_at, undo_note"
)


def _to_action(row: tuple) -> Action:
    (
        id_, batch, t, kind, src, dst, decision, category, reason, best, margin,
        top, version, sha, size, note, undone_at, undo_note,
    ) = row
    return Action(
        id=int(id_),
        batch_id=batch,
        time=float(t),
        kind=ActionKind(kind),
        source_path=Path(src),
        dest_path=None if dst is None else Path(dst),
        decision=decision,
        category=category,
        reason=reason,
        best=best,
        margin=margin,
        top_scores=tuple((c, float(s)) for c, s in json.loads(top or "[]")),
        model_version=version,
        sha256=sha,
        size=size,
        note=note,
        undone_at=undone_at,
        undo_note=undo_note,
    )
