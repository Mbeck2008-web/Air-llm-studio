"""The local-computer and extension tools obey the app's Pro tools gate."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from airllm_studio.core import config as config_module
from airllm_studio.core.config import AppConfig
from airllm_studio.core.session import StudioSession


class TestComputerToolEntitlement(unittest.TestCase):
    def test_computer_and_extensions_require_tools_entitlement(self):
        previous = config_module._config
        with tempfile.TemporaryDirectory() as tmp:
            cfg = AppConfig(data_dir=Path(tmp), demo_mode=True)
            cfg.ensure_dirs()
            cfg.tools_enabled = True
            cfg.local_computer_enabled = True
            cfg.extensions_enabled = True
            config_module._config = cfg
            try:
                session = StudioSession(cfg=cfg)
                self.assertFalse(session.can_use("tools"))
                self.assertNotIn("computer", session._build_tool_registry(use_computer=True).names())

                # Simulate an entitled account to verify the same settings expose
                # the requested local tool only after the permission is granted.
                session.can_use = lambda capability: capability == "tools"
                names = session._build_tool_registry(use_computer=True).names()
                self.assertIn("computer", names)
            finally:
                config_module._config = previous


if __name__ == "__main__":
    unittest.main()
