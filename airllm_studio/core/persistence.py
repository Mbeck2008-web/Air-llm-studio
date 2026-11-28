"""Crash-safe JSON persistence helpers for local application state."""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path
from typing import Any


def atomic_write_json(path: Path, payload: Any, *, mode: int = 0o600) -> None:
    """Write JSON to a same-directory temp file, fsync it, then atomically replace."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=str(path.parent),
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            tmp_path = Path(handle.name)
            try:
                os.chmod(tmp_path, mode)
            except OSError:
                pass
            json.dump(payload, handle, indent=2)
            handle.flush()
            os.fsync(handle.fileno())

        os.replace(str(tmp_path), str(path))
        try:
            os.chmod(path, mode)
        except OSError:
            pass

        # Persist the directory entry where supported. Some filesystems do
        # not allow directory fsync; the JSON file itself is already synced.
        try:
            flags = getattr(os, "O_DIRECTORY", 0) | os.O_RDONLY
            dir_fd = os.open(str(path.parent), flags)
            try:
                os.fsync(dir_fd)
            finally:
                os.close(dir_fd)
        except OSError:
            pass
    finally:
        if tmp_path is not None:
            try:
                tmp_path.unlink(missing_ok=True)
            except OSError:
                pass
