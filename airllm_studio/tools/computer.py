"""Permission-scoped local computer tools.

The model never receives arbitrary shell access. Reads are limited to user-granted
folders; writes require a one-time confirmation from the desktop UI.
"""

from __future__ import annotations

import json
import os
import platform
import tempfile
from pathlib import Path
from typing import Callable, Iterable

from .base import BaseTool, ToolResult

MAX_READ_BYTES = 128 * 1024
MAX_WRITE_BYTES = 64 * 1024
MAX_LIST_ENTRIES = 100


def _inside(path: Path, roots: Iterable[str], *, allow_missing: bool = False) -> Path:
    candidate = path.expanduser()
    if not candidate.is_absolute():
        raise ValueError("Use an absolute file path.")
    try:
        resolved = candidate.resolve(strict=not allow_missing)
    except (OSError, RuntimeError) as exc:
        raise ValueError(f"Path could not be resolved: {exc}") from exc
    for raw_root in roots:
        try:
            root = Path(raw_root).expanduser().resolve(strict=True)
            if root.is_dir() and (resolved == root or root in resolved.parents):
                return resolved
        except (OSError, RuntimeError):
            continue
    raise ValueError("That path is outside the folders you approved in Settings.")


class ComputerTool(BaseTool):
    name = "computer"
    description = (
        "Safe local computer access. JSON actions: "
        'system_info {}; list_files {"path": "/approved/folder"}; '
        'read_file {"path": "/approved/folder/file.txt"}; '
        'write_file {"path": "/approved/folder/file.txt", "content": "text"}. '
        "Reads require an approved folder; every write asks the user."
    )

    def __init__(
        self,
        approved_folders: Callable[[], list[str]],
        request_approval: Callable[[str, str], bool],
    ) -> None:
        self._approved_folders = approved_folders
        self._request_approval = request_approval

    def run(self, arguments: str) -> ToolResult:
        try:
            args = json.loads(arguments or "{}")
            if not isinstance(args, dict):
                raise ValueError("Tool arguments must be a JSON object.")
            action = str(args.get("action", "")).lower()
            if action in {"system_info", "get_system_info"}:
                return self._system_info()
            if action == "list_files":
                return self._list_files(str(args.get("path", "")))
            if action == "read_file":
                return self._read_file(str(args.get("path", "")))
            if action == "write_file":
                return self._write_file(
                    str(args.get("path", "")), str(args.get("content", ""))
                )
            raise ValueError(
                "Unknown action. Choose system_info, list_files, read_file, or write_file."
            )
        except Exception as exc:
            return ToolResult(False, f"Computer tool failed: {exc}")

    def _system_info(self) -> ToolResult:
        import psutil

        vm = psutil.virtual_memory()
        try:
            free_disk = psutil.disk_usage(str(Path.home())).free / (1024 ** 3)
        except Exception:
            free_disk = None
        details = {
            "system": platform.system(),
            "release": platform.release(),
            "architecture": platform.machine(),
            "processor": platform.processor() or "unknown",
            "logical_cpu_cores": os.cpu_count(),
            "memory_total_gb": round(vm.total / (1024 ** 3), 1),
            "memory_available_gb": round(vm.available / (1024 ** 3), 1),
            "home_volume_free_gb": round(free_disk, 1) if free_disk is not None else None,
        }
        return ToolResult(True, json.dumps(details, indent=2), details)

    def _list_files(self, raw_path: str) -> ToolResult:
        root = _inside(Path(raw_path), self._approved_folders())
        if not root.is_dir():
            raise ValueError("The selected path is not a directory.")
        rows = []
        for item in sorted(root.iterdir(), key=lambda p: p.name.lower())[:MAX_LIST_ENTRIES]:
            try:
                st = item.lstat()
                rows.append({
                    "name": item.name,
                    "type": "directory" if item.is_dir() else "file",
                    "size_bytes": st.st_size if item.is_file() else None,
                })
            except OSError:
                continue
        return ToolResult(True, json.dumps(rows, indent=2), {"path": str(root), "entries": rows})

    def _read_file(self, raw_path: str) -> ToolResult:
        path = _inside(Path(raw_path), self._approved_folders())
        if not path.is_file():
            raise ValueError("The selected path is not a regular file.")
        if path.stat().st_size > MAX_READ_BYTES:
            raise ValueError(f"File is larger than the {MAX_READ_BYTES // 1024} KB read limit.")
        data = path.read_bytes()
        if b"\x00" in data:
            raise ValueError("Binary files are not supported.")
        content = data.decode("utf-8")
        return ToolResult(True, f"File: {path}\n\n{content}", {"path": str(path), "content": content})

    def _write_file(self, raw_path: str, content: str) -> ToolResult:
        path = _inside(Path(raw_path), self._approved_folders(), allow_missing=True)
        parent = _inside(path.parent, self._approved_folders())
        if not parent.is_dir():
            raise ValueError("Parent folder does not exist.")
        payload = content.encode("utf-8")
        if len(payload) > MAX_WRITE_BYTES:
            raise ValueError(f"Write exceeds the {MAX_WRITE_BYTES // 1024} KB limit.")
        action = "Replace" if path.exists() else "Create"
        detail = f"{action} file:\n{path}\n\nBytes: {len(payload)}"
        if not self._request_approval("Allow file write?", detail):
            return ToolResult(False, "The user denied or did not approve this file write.")
        fd, temp_name = tempfile.mkstemp(prefix=".airllm-write-", dir=str(parent))
        try:
            with os.fdopen(fd, "wb") as handle:
                handle.write(payload)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(temp_name, path)
        finally:
            try:
                os.unlink(temp_name)
            except FileNotFoundError:
                pass
        return ToolResult(True, f"Wrote {len(payload)} bytes to {path}", {
            "path": str(path), "bytes": len(payload)
        })
