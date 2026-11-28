"""Tests for explicitly installed local tool extensions."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from airllm_studio.tools.extensions import install_extension, load_extensions
from airllm_studio.tools.registry import ToolRegistry


class TestToolExtensions(unittest.TestCase):
    def test_installs_and_registers_an_extension(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "sample_tool.py"
            source.write_text(
                "from airllm_studio.tools.base import BaseTool, ToolResult\n"
                "class SampleTool(BaseTool):\n"
                "    name = 'sample'\n"
                "    description = 'test tool'\n"
                "    def run(self, arguments):\n"
                "        return ToolResult(True, 'ok')\n"
                "TOOLS = [SampleTool()]\n",
                encoding="utf-8",
            )
            ext_dir = root / "extensions"
            self.assertEqual(install_extension(str(source), ext_dir), "sample_tool.py")
            registry = ToolRegistry()
            self.assertEqual(load_extensions(registry, ext_dir), ["sample_tool.py"])
            self.assertIn("sample", registry.names())
            self.assertEqual(registry.run("sample", "").output, "ok")

    def test_rejects_non_python_and_oversized_extension_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            not_python = root / "plugin.txt"
            not_python.write_text("pass", encoding="utf-8")
            with self.assertRaises(ValueError):
                install_extension(str(not_python), root / "extensions")
            too_large = root / "large.py"
            too_large.write_text("#" + ("x" * (512 * 1024)), encoding="utf-8")
            with self.assertRaises(ValueError):
                install_extension(str(too_large), root / "extensions")

    def test_rejects_invalid_python_before_copying(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            bad = root / "broken.py"
            bad.write_text("def invalid(:", encoding="utf-8")
            with self.assertRaises(SyntaxError):
                install_extension(str(bad), root / "extensions")
            self.assertFalse((root / "extensions" / "broken.py").exists())


if __name__ == "__main__":
    unittest.main()
