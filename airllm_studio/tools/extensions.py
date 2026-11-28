"""User-installed Python tool extensions.

Installing an extension is an explicit user action. Extensions execute as the
current user and are not sandboxed; the UI warns before installation.
"""

from __future__ import annotations

import importlib.util
import re
import shutil
from pathlib import Path

from .base import BaseTool

MAX_EXTENSION_BYTES = 512 * 1024
_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,79}\.py$")


def install_extension(source_path: str, extensions_dir: Path) -> str:
    source = Path(source_path).expanduser()
    if not source.is_file() or source.suffix.lower() != ".py":
        raise ValueError("Choose a Python .py extension file.")
    if source.stat().st_size > MAX_EXTENSION_BYTES:
        raise ValueError("Tool extension files must be 512 KB or smaller.")
    name = source.name
    if not _NAME_RE.fullmatch(name) or name in {"__init__.py", "base.py", "registry.py"}:
        raise ValueError("That extension filename is not allowed.")
    content = source.read_text(encoding="utf-8")
    compile(content, name, "exec")
    extensions_dir.mkdir(parents=True, exist_ok=True)
    destination = extensions_dir / name
    if destination.exists():
        raise FileExistsError(f"An extension named {name} is already installed.")
    shutil.copy2(source, destination)
    try:
        destination.chmod(0o600)
    except OSError:
        pass
    return name


def load_extensions(registry, extensions_dir: Path) -> list[str]:
    loaded = []
    if not extensions_dir.is_dir():
        return loaded
    for path in sorted(extensions_dir.glob("*.py")):
        module_name = "airllm_user_extension_" + re.sub(r"\W", "_", path.stem)
        try:
            spec = importlib.util.spec_from_file_location(module_name, path)
            if spec is None or spec.loader is None:
                continue
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            register = getattr(module, "register_tools", None)
            if callable(register):
                register(registry)
            else:
                tools = getattr(module, "TOOLS", [])
                for tool in tools:
                    if not isinstance(tool, BaseTool):
                        raise TypeError("TOOLS must contain BaseTool instances.")
                    registry.register(tool)
            loaded.append(path.name)
        except Exception as exc:
            loaded.append(f"{path.name} (failed: {exc})")
    return loaded
