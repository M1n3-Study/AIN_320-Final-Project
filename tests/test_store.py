"""Tests for imgsort.index.store."""

from pathlib import Path

import numpy as np
import pytest

from imgsort.index.store import (
    IndexEntry,
    IndexError_,
    IndexStore,
    default_index_path,
    relative_key,
)

V1 = "fake/v1"
V2 = "other/v2"


def entry(path: str, category: str, vec, size: int = 10, mtime_ns: int = 1) -> IndexEntry:
    return IndexEntry(path, category, size, mtime_ns, np.asarray(vec, dtype=np.float32))


@pytest.fixture
def store(tmp_path: Path):
    with IndexStore(default_index_path(tmp_path / "lib")) as s:
        yield s


def test_default_index_path_is_hidden_in_library(tmp_path: Path) -> None:
    p = default_index_path(tmp_path / "lib")
    assert p == tmp_path / "lib" / ".imgsort" / "index.sqlite"


def test_upsert_and_load_roundtrip(store: IndexStore) -> None:
    store.upsert(V1, [entry("Dogs/b.jpg", "Dogs", [0, 1, 0]), entry("Cats/a.jpg", "Cats", [1, 0, 0])])
    data = store.load(V1)
    assert data.paths == ["Cats/a.jpg", "Dogs/b.jpg"]  # ordered by path
    assert data.categories == ["Cats", "Dogs"]
    assert data.vectors.dtype == np.float32
    assert np.array_equal(data.vectors, [[1, 0, 0], [0, 1, 0]])
    assert len(data) == 2


def test_upsert_replaces_existing_path(store: IndexStore) -> None:
    store.upsert(V1, [entry("Cats/a.jpg", "Cats", [1, 0, 0], mtime_ns=1)])
    store.upsert(V1, [entry("Cats/a.jpg", "Cats", [0, 0, 1], mtime_ns=2)])
    assert store.count(V1) == 1
    assert np.array_equal(store.load(V1).vectors, [[0, 0, 1]])
    assert store.file_states(V1)["Cats/a.jpg"].mtime_ns == 2


def test_model_versions_are_kept_separate(store: IndexStore) -> None:
    store.upsert(V1, [entry("Cats/a.jpg", "Cats", [1, 0, 0])])
    store.upsert(V2, [entry("Cats/a.jpg", "Cats", [0.5] * 5)])
    assert store.model_versions() == [V1, V2]  # sorted alphabetically
    assert store.load(V1).vectors.shape == (1, 3)
    assert store.load(V2).vectors.shape == (1, 5)
    assert store.delete_model_version(V2) == 1
    assert store.model_versions() == [V1]


def test_dimension_mismatch_rejected(store: IndexStore) -> None:
    store.upsert(V1, [entry("Cats/a.jpg", "Cats", [1, 0, 0])])
    with pytest.raises(IndexError_, match="dimension"):
        store.upsert(V1, [entry("Cats/b.jpg", "Cats", [1, 0])])
    assert store.count(V1) == 1


@pytest.mark.parametrize("bad", ["", "/abs/a.jpg", "../out.jpg", "Cats/../../x.jpg"])
def test_invalid_paths_rejected(store: IndexStore, bad: str) -> None:
    with pytest.raises(IndexError_, match="Invalid relative path"):
        store.upsert(V1, [entry(bad, "Cats", [1, 0, 0])])


def test_remove_and_counts(store: IndexStore) -> None:
    store.upsert(
        V1,
        [
            entry("Cats/a.jpg", "Cats", [1, 0, 0]),
            entry("Cats/b.jpg", "Cats", [1, 0, 0]),
            entry("Dogs/c.jpg", "Dogs", [0, 1, 0]),
        ],
    )
    assert store.category_counts(V1) == {"Cats": 2, "Dogs": 1}
    store.remove(V1, ["Cats/a.jpg", "missing.jpg"])
    assert store.category_counts(V1) == {"Cats": 1, "Dogs": 1}


def test_empty_store(store: IndexStore) -> None:
    assert store.model_versions() == []
    assert store.dimension(V1) is None
    data = store.load(V1)
    assert len(data) == 0 and data.vectors.size == 0


def test_persists_across_reopen(tmp_path: Path) -> None:
    db = default_index_path(tmp_path / "lib")
    with IndexStore(db) as s:
        s.upsert(V1, [entry("Cats/a.jpg", "Cats", [1, 0, 0], size=42, mtime_ns=7)])
    with IndexStore(db) as s:
        state = s.file_states(V1)["Cats/a.jpg"]
        assert (state.size, state.mtime_ns) == (42, 7)


def test_relative_key(tmp_path: Path) -> None:
    lib = tmp_path / "lib"
    assert relative_key(lib / "Cats" / "a.jpg", lib) == "Cats/a.jpg"
    with pytest.raises(IndexError_, match="not inside the library"):
        relative_key(tmp_path / "elsewhere.jpg", lib)
