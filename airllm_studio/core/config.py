"""Application paths and settings."""

from __future__ import annotations

import json
import os
import tempfile
import threading
from copy import deepcopy
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, Optional


_CONFIG_SAVE_LOCK = threading.RLock()


def _default_data_dir() -> Path:
    from airllm_studio.runtime_env import apply_sandbox_environment

    return apply_sandbox_environment()


@dataclass
class AppConfig:
    data_dir: Path = field(default_factory=_default_data_dir)
    hf_token: str = ""
    trust_remote_code: bool = False
    default_temperature: float = 0.7
    default_max_tokens: int = 512
    default_top_p: float = 0.9
    tools_enabled: bool = False
    web_search_enabled: bool = False
    local_computer_enabled: bool = False
    activity_visualization: bool = False
    extensions_enabled: bool = False
    approved_folders: list = field(default_factory=list)
    compression: Optional[str] = None  # None | "4bit" | "8bit"
    delete_original_after_split: bool = False
    demo_mode: bool = False  # force mock engine even if airllm is installed
    # Master switch (chat header toggle): use AirLLM layer streaming when loading
    airllm_enabled: bool = True
    system_prompt: str = ""

    @property
    def models_path(self) -> Path:
        return self.data_dir / "models.json"

    @property
    def chats_dir(self) -> Path:
        return self.data_dir / "chats"

    @property
    def settings_path(self) -> Path:
        return self.data_dir / "settings.json"

    @property
    def shards_dir(self) -> Path:
        return self.data_dir / "layer_shards"

    @property
    def cache_dir(self) -> Path:
        return self.data_dir / "cache"

    def ensure_dirs(self) -> None:
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.chats_dir.mkdir(parents=True, exist_ok=True)
        self.shards_dir.mkdir(parents=True, exist_ok=True)
        self.cache_dir.mkdir(parents=True, exist_ok=True)

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["data_dir"] = str(self.data_dir)
        return d

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "AppConfig":
        cfg = cls()
        if "data_dir" in data and data["data_dir"]:
            cfg.data_dir = Path(data["data_dir"])
        for key in (
            "hf_token",
            "trust_remote_code",
            "default_temperature",
            "default_max_tokens",
            "default_top_p",
            "tools_enabled",
            "web_search_enabled",
            "local_computer_enabled",
            "activity_visualization",
            "extensions_enabled",
            "approved_folders",
            "compression",
            "delete_original_after_split",
            "demo_mode",
            "airllm_enabled",
            "system_prompt",
        ):
            if key in data:
                setattr(cfg, key, data[key])
        folders = getattr(cfg, "approved_folders", [])
        cfg.approved_folders = [str(x) for x in folders if isinstance(x, str)][:64] if isinstance(folders, list) else []
        return cfg

    def save(self) -> None:
        self.ensure_dirs()
        payload = self.to_dict()
        # settings.json can contain an HF token. Write a private temp file and
        # atomically replace the previous settings so crashes cannot leave a
        # partially-written JSON document behind.
        with _CONFIG_SAVE_LOCK:
            tmp_path: Optional[Path] = None
            try:
                with tempfile.NamedTemporaryFile(
                    mode="w",
                    encoding="utf-8",
                    dir=str(self.data_dir),
                    prefix=".settings-",
                    suffix=".tmp",
                    delete=False,
                ) as f:
                    tmp_path = Path(f.name)
                    try:
                        os.chmod(tmp_path, 0o600)
                    except OSError:
                        pass
                    json.dump(payload, f, indent=2)
                    f.flush()
                    os.fsync(f.fileno())
                os.replace(str(tmp_path), str(self.settings_path))
                try:
                    os.chmod(self.settings_path, 0o600)
                except OSError:
                    pass
            finally:
                if tmp_path is not None:
                    try:
                        tmp_path.unlink(missing_ok=True)
                    except OSError:
                        pass

    @classmethod
    def load(cls) -> "AppConfig":
        cfg = cls()
        if cfg.settings_path.exists():
            try:
                # Settings may contain a Hugging Face access token. Tighten
                # permissions on existing files created by older app versions.
                try:
                    os.chmod(cfg.settings_path, 0o600)
                except OSError:
                    pass
                with open(cfg.settings_path, encoding="utf-8") as f:
                    data = json.load(f)
                cfg = cls.from_dict(data)
            except (json.JSONDecodeError, OSError, TypeError):
                pass
        cfg.ensure_dirs()
        return cfg


_config: Optional[AppConfig] = None


def get_config(reload: bool = False) -> AppConfig:
    global _config
    if _config is None or reload:
        _config = AppConfig.load()
    return _config


def update_config(**kwargs: Any) -> AppConfig:
    cfg = get_config()
    for k, v in kwargs.items():
        if hasattr(cfg, k):
            setattr(cfg, k, v)
    cfg.save()
    return cfg
