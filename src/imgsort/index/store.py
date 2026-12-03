"""Embedding Index: vectors + category + path + model version.
Incremental updates; full rebuild when the backbone changes.

Stored in SQLite at ``<library>/.imgsort/index.sqlite``. Paths are stored
relative to the library (POSIX style) so the library can be moved. Every read
is filtered by one ``model_version``, so embeddings from different backbones
are never mixed (hard rule 5). File size and modification time are stored so
the indexer can embed only new or changed images.
"""

from __future__ import annotations

import sqlite3
import time
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Iterable

import numpy as np

INDEX_DIR_NAME = ".imgsort"
INDEX_FILE_NAME = "index.sqlite"
SCHEMA_VERSION = 1

_SCHEMA = """
CREATE TABLE IF NOT EXISTS meta (
    key   TEXT PRIMARY KEY,
    value TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS entries (
    model_version TEXT    NOT NULL,
    path          TEXT    NOT NULL,   -- relative to the library, POSIX separators
    category      TEXT    NOT NULL,
    size          INTEGER NOT NULL,
    mtime_ns      INTEGER NOT NULL,
    dim           INTEGER NOT NULL,
    embedding     BLOB    NOT NULL,   -- float32, little-endian
    added_at      REAL    NOT NULL,
    PRIMARY KEY (model_version, path)
);
CREATE INDEX IF NOT EXISTS entries_category ON entries (model_version, category);
CREATE TABLE IF NOT EXISTS file_hashes (   -- model-independent fingerprint cache
    path     TEXT    PRIMARY KEY,          -- relative to the library, POSIX separators
    size     INTEGER NOT NULL,
    mtime_ns INTEGER NOT NULL,
    sha256   TEXT    NOT NULL,
    phash    TEXT                          -- 64-bit perceptual hash, hex; NULL if not an image
);
"""


@dataclass(frozen=True)
class CachedHash:
    """Fingerprint of a library file, valid while size and mtime are unchanged."""

    size: int
    mtime_ns: int
    sha256: str
    phash: str | None


class IndexError_(Exception):
    """Raised for invalid index operations (wrong dimension, bad path, newer schema)."""


@dataclass(frozen=True)
class IndexEntry:
    """One indexed library image."""

    path: str  # relative to the library, POSIX separators
    category: str
    size: int
    mtime_ns: int
    embedding: np.ndarray


@dataclass(frozen=True)
class FileState:
    """What the index remembers about a file, to detect changes."""

    size: int
    mtime_ns: int


@dataclass
class IndexData:
    """All embeddings of one model version, ready for similarity search."""

    model_version: str
    paths: list[str]
    categories: list[str]
    vectors: np.ndarray  # (n, dim) float32, unit-length rows

    def __len__(self) -> int:
        return len(self.paths)


def default_index_path(library: Path) -> Path:
    """Where the index lives for a given library."""
    return library / INDEX_DIR_NAME / INDEX_FILE_NAME


def relative_key(path: Path, library: Path) -> str:
    """Turn an absolute file path inside the library into the stored key."""
    try:
        rel = Path(path).resolve().relative_to(Path(library).resolve())
    except ValueError as exc:
        raise IndexError_(f"{path} is not inside the library {library}") from exc
    return PurePosixPath(*rel.parts).as_posix()


class IndexStore:
    """SQLite-backed embedding index. Use as a context manager or call :meth:`close`."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(self.db_path)
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.executescript(_SCHEMA)
        self._check_schema()

    # -- lifecycle -------------------------------------------------------------

    def close(self) -> None:
        self._conn.close()

    def __enter__(self) -> "IndexStore":
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def _check_schema(self) -> None:
        row = self._conn.execute("SELECT value FROM meta WHERE key = 'schema_version'").fetchone()
        if row is None:
            with self._conn:
                self._conn.execute(
                    "INSERT INTO meta (key, value) VALUES ('schema_version', ?)",
                    (str(SCHEMA_VERSION),),
                )
        elif int(row[0]) > SCHEMA_VERSION:
            raise IndexError_(
                f"Index {self.db_path} was written by a newer imgsort (schema {row[0]})"
            )

    # -- writes ----------------------------------------------------------------

    def upsert(self, model_version: str, entries: Iterable[IndexEntry]) -> int:
        """Insert or replace entries for ``model_version``. Returns the number written.

        All embeddings of one model version must have the same dimension.
        """
        expected = self.dimension(model_version)
        rows = []
        now = time.time()
        for e in entries:
            vec = np.asarray(e.embedding, dtype="<f4").reshape(-1)
            if expected is None:
                expected = vec.size
            elif vec.size != expected:
                raise IndexError_(
                    f"Embedding for {e.path} has dimension {vec.size}, "
                    f"expected {expected} for {model_version}"
                )
            if not e.path or e.path.startswith("/") or ".." in PurePosixPath(e.path).parts:
                raise IndexError_(f"Invalid relative path in index entry: {e.path!r}")
            rows.append(
                (model_version, e.path, e.category, e.size, e.mtime_ns, vec.size, vec.tobytes(), now)
            )
        with self._conn:
            self._conn.executemany(
                "INSERT OR REPLACE INTO entries "
                "(model_version, path, category, size, mtime_ns, dim, embedding, added_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                rows,
            )
        return len(rows)

    def remove(self, model_version: str, paths: Iterable[str]) -> int:
        """Remove entries by relative path. Returns the number removed."""
        with self._conn:
            cur = self._conn.executemany(
                "DELETE FROM entries WHERE model_version = ? AND path = ?",
                [(model_version, p) for p in paths],
            )
        return cur.rowcount if cur.rowcount is not None else 0

    def delete_model_version(self, model_version: str) -> int:
        """Drop every entry of one model version (e.g. after a backbone change)."""
        with self._conn:
            cur = self._conn.execute("DELETE FROM entries WHERE model_version = ?", (model_version,))
        return cur.rowcount

    def rename_category(self, old: str, new: str) -> int:
        """Rename a category in every model version, rewriting paths ``old/x`` → ``new/x``.

        Embeddings stay valid (the files are unchanged), so nothing is re-embedded.
        Returns the number of entries changed.
        """
        prefix, n = old + "/", len(old) + 1
        with self._conn:
            cur = self._conn.execute(
                "UPDATE entries SET category = ?, path = ? || substr(path, ?) "
                "WHERE category = ? AND substr(path, 1, ?) = ?",
                (new, new + "/", n + 1, old, n, prefix),
            )
            self._conn.execute(
                "UPDATE file_hashes SET path = ? || substr(path, ?) WHERE substr(path, 1, ?) = ?",
                (new + "/", n + 1, n, prefix),
            )
        return cur.rowcount

    def move_entry(self, old_path: str, new_path: str, category: str, size: int, mtime_ns: int) -> int:
        """Re-key one file's entries (all model versions) after it was moved; embedding kept."""
        with self._conn:
            self._conn.execute("DELETE FROM entries WHERE path = ?", (new_path,))
            cur = self._conn.execute(
                "UPDATE entries SET path = ?, category = ?, size = ?, mtime_ns = ? WHERE path = ?",
                (new_path, category, size, mtime_ns, old_path),
            )
        return cur.rowcount

    def put_hashes(self, rows: dict[str, CachedHash]) -> None:
        """Insert or replace cached fingerprints by relative path."""
        with self._conn:
            self._conn.executemany(
                "INSERT OR REPLACE INTO file_hashes (path, size, mtime_ns, sha256, phash) "
                "VALUES (?, ?, ?, ?, ?)",
                [(k, h.size, h.mtime_ns, h.sha256, h.phash) for k, h in rows.items()],
            )

    def remove_hashes(self, paths: Iterable[str]) -> None:
        with self._conn:
            self._conn.executemany("DELETE FROM file_hashes WHERE path = ?", [(p,) for p in paths])

    def cached_hashes(self) -> dict[str, CachedHash]:
        rows = self._conn.execute(
            "SELECT path, size, mtime_ns, sha256, phash FROM file_hashes"
        ).fetchall()
        return {p: CachedHash(int(s), int(m), sha, ph) for p, s, m, sha, ph in rows}

    # -- reads -----------------------------------------------------------------

    def model_versions(self) -> list[str]:
        """Model versions that have entries, sorted."""
        rows = self._conn.execute(
            "SELECT DISTINCT model_version FROM entries ORDER BY model_version"
        ).fetchall()
        return [r[0] for r in rows]

    def dimension(self, model_version: str) -> int | None:
        """Embedding dimension stored for ``model_version``, or None if it has no entries."""
        row = self._conn.execute(
            "SELECT dim FROM entries WHERE model_version = ? LIMIT 1", (model_version,)
        ).fetchone()
        return None if row is None else int(row[0])

    def count(self, model_version: str) -> int:
        row = self._conn.execute(
            "SELECT COUNT(*) FROM entries WHERE model_version = ?", (model_version,)
        ).fetchone()
        return int(row[0])

    def category_counts(self, model_version: str) -> dict[str, int]:
        """Number of indexed images per category, sorted by category name."""
        rows = self._conn.execute(
            "SELECT category, COUNT(*) FROM entries WHERE model_version = ? "
            "GROUP BY category ORDER BY category",
            (model_version,),
        ).fetchall()
        return {cat: int(n) for cat, n in rows}

    def file_states(self, model_version: str) -> dict[str, FileState]:
        """Size and mtime per relative path, for change detection."""
        rows = self._conn.execute(
            "SELECT path, size, mtime_ns FROM entries WHERE model_version = ?", (model_version,)
        ).fetchall()
        return {p: FileState(size=int(s), mtime_ns=int(m)) for p, s, m in rows}

    def load(self, model_version: str) -> IndexData:
        """Load all embeddings of one model version, ordered by path."""
        rows = self._conn.execute(
            "SELECT path, category, dim, embedding FROM entries "
            "WHERE model_version = ? ORDER BY path",
            (model_version,),
        ).fetchall()
        if not rows:
            return IndexData(model_version, [], [], np.zeros((0, 0), dtype=np.float32))
        dim = int(rows[0][2])
        vectors = np.empty((len(rows), dim), dtype=np.float32)
        for i, (_, _, d, blob) in enumerate(rows):
            if int(d) != dim:
                raise IndexError_(f"Mixed dimensions stored for {model_version}")
            vectors[i] = np.frombuffer(blob, dtype="<f4")
        return IndexData(
            model_version=model_version,
            paths=[r[0] for r in rows],
            categories=[r[1] for r in rows],
            vectors=vectors,
        )
