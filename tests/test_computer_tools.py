"""Tests for permission-scoped local computer actions."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from airllm_studio.tools.computer import ComputerTool


class TestComputerTool(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name) / "approved"
        self.root.mkdir()
        self.outside = Path(self.tmp.name) / "outside"
        self.outside.mkdir()
        self.requests = []
        self.approved = False
        self.tool = ComputerTool(
            approved_folders=lambda: [str(self.root)],
            request_approval=self._approve,
        )

    def tearDown(self):
        self.tmp.cleanup()

    def _approve(self, title, details):
        self.requests.append((title, details))
        return self.approved

    def call_tool(self, action, **args):
        return self.tool.run(json.dumps({"action": action, **args}))

    def test_reads_only_user_approved_folder(self):
        path = self.root / "notes.txt"
        path.write_text("hello", encoding="utf-8")
        result = self.call_tool("read_file", path=str(path))
        self.assertTrue(result.success)
        self.assertIn("hello", result.output)

        blocked = self.call_tool("read_file", path=str(self.outside / "secret.txt"))
        self.assertFalse(blocked.success)
        self.assertIn("outside", blocked.output.lower())

    def test_path_traversal_and_symlink_escape_are_blocked(self):
        outside_file = self.outside / "secret.txt"
        outside_file.write_text("secret", encoding="utf-8")
        traversal = self.call_tool(
            "read_file", path=str(self.root / ".." / "outside" / "secret.txt")
        )
        self.assertFalse(traversal.success)
        link = self.root / "escape.txt"
        try:
            link.symlink_to(outside_file)
        except (OSError, NotImplementedError):
            self.skipTest("symlinks are unavailable")
        self.assertFalse(self.call_tool("read_file", path=str(link)).success)

    def test_file_writes_require_one_time_approval(self):
        path = self.root / "new.txt"
        denied = self.call_tool("write_file", path=str(path), content="no")
        self.assertFalse(denied.success)
        self.assertFalse(path.exists())
        self.assertEqual(len(self.requests), 1)

        self.approved = True
        accepted = self.call_tool("write_file", path=str(path), content="yes")
        self.assertTrue(accepted.success)
        self.assertEqual(path.read_text(encoding="utf-8"), "yes")
        self.assertEqual(len(self.requests), 2)

    def test_system_info_is_read_only(self):
        result = self.call_tool("system_info")
        self.assertTrue(result.success)
        details = json.loads(result.output)
        self.assertIn("architecture", details)
        self.assertIn("memory_available_gb", details)


if __name__ == "__main__":
    unittest.main()
