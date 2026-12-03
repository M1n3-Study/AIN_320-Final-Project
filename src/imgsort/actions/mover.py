"""File Mover / Copier: move or copy per source setting,
resolve name clashes, never delete or overwrite.

Safety guarantees:

- **Never overwrite.** The destination file is always created exclusively
  (hard link, or a new file opened with ``"x"``). If the name is taken, the
  next free name is tried: ``photo.jpg`` → ``photo (1).jpg`` → ``photo (2).jpg``.
  This also holds if another program creates a file at the same moment.
- **Never lose data on a move.** The source is removed only after the
  destination exists and (for copies across drives) its SHA-256 matches.
- Destination folders are not created here, except when explicitly allowed
  (``_Unsorted``); category folders are only created with user confirmation
  (hard rule 7).
"""

from __future__ import annotations

import errno
import hashlib
import os
import shutil
from dataclasses import dataclass
from pathlib import Path

MAX_CLASH_ATTEMPTS = 10_000
_CHUNK = 1024 * 1024


class MoveError(Exception):
    """Raised when a file cannot be moved or copied safely."""


@dataclass(frozen=True)
class FileOpResult:
    """Outcome of a move or copy."""

    source: Path
    destination: Path
    sha256: str
    size: int
    renamed: bool  # True if a clash-free name different from the original was used


def sha256_of(path: Path) -> str:
    """SHA-256 hex digest of a file's content."""
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(_CHUNK), b""):
            h.update(chunk)
    return h.hexdigest()


def candidate_names(name: str):
    """Yield ``name``, then ``stem (1).ext``, ``stem (2).ext``, ..."""
    p = Path(name)
    stem, suffix = p.stem, p.suffix
    if name.startswith(".") and suffix == "":
        stem, suffix = name, ""
    yield name
    for n in range(1, MAX_CLASH_ATTEMPTS):
        yield f"{stem} ({n}){suffix}"


def _check_source(src: Path) -> int:
    if not src.is_file():
        raise MoveError(f"Source file not found: {src}")
    return src.stat().st_size


def _check_dest_dir(dest_dir: Path, create: bool) -> None:
    if dest_dir.is_dir():
        return
    if dest_dir.exists():
        raise MoveError(f"Destination is not a folder: {dest_dir}")
    if not create:
        raise MoveError(f"Destination folder does not exist: {dest_dir}")
    dest_dir.mkdir(parents=True)


def _copy_exclusive(src: Path, dest_dir: Path, name: str) -> Path:
    """Copy ``src`` into ``dest_dir`` under the first free name, created exclusively."""
    for candidate in candidate_names(name):
        dst = dest_dir / candidate
        try:
            fdst = dst.open("xb")
        except FileExistsError:
            continue
        try:
            with fdst, src.open("rb") as fsrc:
                shutil.copyfileobj(fsrc, fdst, _CHUNK)
            shutil.copystat(src, dst)
        except BaseException:
            dst.unlink(missing_ok=True)  # remove our own partial copy
            raise
        return dst
    raise MoveError(f"No free file name for {name} in {dest_dir}")


def _link_exclusive(src: Path, dest_dir: Path, name: str) -> Path | None:
    """Hard-link ``src`` under the first free name. None if linking is not possible here."""
    for candidate in candidate_names(name):
        dst = dest_dir / candidate
        try:
            os.link(src, dst)
            return dst
        except FileExistsError:
            continue
        except OSError as exc:
            if exc.errno in (errno.EXDEV, errno.EPERM, errno.EACCES, errno.ENOTSUP, errno.EMLINK) or (
                os.name == "nt"
            ):
                return None  # other drive, or a file system without hard links (FAT, exFAT)
            raise
    raise MoveError(f"No free file name for {name} in {dest_dir}")


def copy_file(
    src: Path, dest_dir: Path, name: str | None = None, create_dir: bool = False
) -> FileOpResult:
    """Copy ``src`` into ``dest_dir``; the source is left unchanged."""
    src, dest_dir = Path(src), Path(dest_dir)
    size = _check_source(src)
    _check_dest_dir(dest_dir, create_dir)
    original = name or src.name
    dst = _copy_exclusive(src, dest_dir, original)
    digest = sha256_of(dst)
    if digest != sha256_of(src):
        dst.unlink(missing_ok=True)
        raise MoveError(f"Copy of {src} did not match the original; nothing changed")
    return FileOpResult(src, dst, digest, size, renamed=dst.name != original)


def move_file(
    src: Path, dest_dir: Path, name: str | None = None, create_dir: bool = False
) -> FileOpResult:
    """Move ``src`` into ``dest_dir`` without ever overwriting a file.

    Uses a hard link + unlink on the same drive (fast, atomic name claim),
    otherwise copy + verify + remove the source.
    """
    src, dest_dir = Path(src), Path(dest_dir)
    size = _check_source(src)
    _check_dest_dir(dest_dir, create_dir)
    original = name or src.name
    digest = sha256_of(src)

    dst = _link_exclusive(src, dest_dir, original)
    if dst is None:
        dst = _copy_exclusive(src, dest_dir, original)
        if sha256_of(dst) != digest:
            dst.unlink(missing_ok=True)
            raise MoveError(f"Copy of {src} did not match the original; nothing changed")
    try:
        src.unlink()
    except OSError as exc:
        # Keep the user's original; remove only the new name we created.
        dst.unlink(missing_ok=True)
        raise MoveError(f"Could not remove {src} after copying it: {exc}") from exc
    return FileOpResult(src, dst, digest, size, renamed=dst.name != original)
