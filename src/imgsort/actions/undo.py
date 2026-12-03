"""Undo: reverse the most recent move/copy actions from the activity log.

- A **move** is reversed by moving the file back to its original folder. If
  a file with that name exists there now, it is restored under a free name
  (``photo (1).jpg``); nothing is overwritten. A missing original folder is
  recreated.
- A **copy** is reversed by removing the library copy, but **only if its
  content is unchanged** (SHA-256 matches what was copied). Otherwise the
  copy is kept and reported.
- If the file is no longer where imgsort put it, nothing is restored and the
  action is marked as undone with a note, so it does not block later undos.
- Index entries for the library file are removed in every model version.
- A category **rename** is reversed by renaming the folder back (refused if
  the old name exists again); index entries are re-keyed, not re-embedded.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path

from imgsort.actions.activity_log import Action, ActionKind, ActivityLog
from imgsort.actions.mover import MoveError, move_file, sha256_of
from imgsort.config import Config
from imgsort.index.store import IndexError_, IndexStore, relative_key


class UndoStatus(str, Enum):
    RESTORED = "restored"  # moved back to its original folder
    REMOVED_COPY = "removed_copy"  # library copy removed (original still in source)
    MISSING = "missing"  # file no longer at its destination; nothing to restore
    KEPT_CHANGED_COPY = "kept_changed_copy"  # copy was modified; kept, not undone
    FAILED = "failed"


@dataclass(frozen=True)
class UndoItem:
    action: Action
    status: UndoStatus
    restored_to: Path | None = None
    note: str | None = None


@dataclass
class UndoReport:
    items: list[UndoItem] = field(default_factory=list)

    def count(self, status: UndoStatus) -> int:
        return sum(1 for i in self.items if i.status == status)


def plan_undo(log: ActivityLog, n: int) -> list[Action]:
    """The actions ``undo n`` would reverse, newest first."""
    return log.last_undoable(n)


def _drop_from_index(store: IndexStore, path: Path, library: Path) -> None:
    try:
        key = relative_key(path, library)
    except IndexError_:
        return  # not inside the library: never indexed
    for version in store.model_versions():
        store.remove(version, [key])


def _category_of(path: Path, config: Config) -> str | None:
    """The category folder ``path`` is directly inside, or None (source folder, _Unsorted, ...)."""
    parent = path.parent
    if parent.parent != config.library or parent.name.startswith(".") or parent.name == config.unsorted_folder:
        return None
    return parent.name


def undo_action(action: Action, config: Config, log: ActivityLog, store: IndexStore) -> UndoItem:
    """Reverse one action and record the result in the log."""
    dest = action.dest_path
    if action.kind == ActionKind.RENAME and dest is not None:
        from imgsort.actions.categories import undo_rename

        error = undo_rename(config, action.source_path, dest, store)
        if error is not None:
            return UndoItem(action, UndoStatus.FAILED, note=error)
        log.mark_undone(action.id, f"renamed back to {action.source_path.name}")
        return UndoItem(action, UndoStatus.RESTORED, restored_to=action.source_path,
                        note=f"renamed back to {action.source_path.name}")
    if action.kind not in (ActionKind.MOVE, ActionKind.COPY) or dest is None:
        return UndoItem(action, UndoStatus.FAILED, note="not an undoable action")

    if not dest.is_file():
        note = f"{dest} no longer exists; nothing restored"
        log.mark_undone(action.id, note)
        _drop_from_index(store, dest, config.library)
        return UndoItem(action, UndoStatus.MISSING, note=note)

    if action.kind == ActionKind.COPY:
        if action.sha256 is not None and sha256_of(dest) != action.sha256:
            return UndoItem(
                action,
                UndoStatus.KEPT_CHANGED_COPY,
                note=f"{dest} was changed after copying; kept",
            )
        try:
            dest.unlink()
        except OSError as exc:
            return UndoItem(action, UndoStatus.FAILED, note=str(exc))
        _drop_from_index(store, dest, config.library)
        log.mark_undone(action.id, f"removed copy {dest}")
        return UndoItem(action, UndoStatus.REMOVED_COPY)

    # MOVE: put it back where it came from, under a free name.
    original = action.source_path
    try:
        op = move_file(dest, original.parent, name=original.name, create_dir=True)
    except (MoveError, OSError) as exc:
        return UndoItem(action, UndoStatus.FAILED, note=str(exc))
    back_in = _category_of(op.destination, config)
    if back_in is not None:
        # e.g. undoing a merge: the file returns to a category, so keep it indexed there.
        st = op.destination.stat()
        store.move_entry(
            relative_key(dest, config.library), relative_key(op.destination, config.library),
            back_in, st.st_size, st.st_mtime_ns,
        )
    else:
        _drop_from_index(store, dest, config.library)
    note = f"restored to {op.destination}"
    if op.renamed:
        note += " (original name was taken)"
    log.mark_undone(action.id, note)
    return UndoItem(action, UndoStatus.RESTORED, restored_to=op.destination, note=note)


def undo_last(config: Config, log: ActivityLog, store: IndexStore, n: int = 1) -> UndoReport:
    """Reverse the ``n`` most recent move/copy actions, newest first."""
    report = UndoReport()
    for action in plan_undo(log, n):
        report.items.append(undo_action(action, config, log, store))
    return report
