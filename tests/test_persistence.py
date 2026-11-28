"""Tests for atomic local JSON persistence and chat deletion semantics."""

from __future__ import annotations

import json
import os
import stat
import tempfile
import unittest
from pathlib import Path

from airllm_studio.core.chat_store import ChatStore, Message
from airllm_studio.core.persistence import atomic_write_json


class TestAtomicJsonPersistence(unittest.TestCase):
    def test_write_replaces_file_with_valid_json_and_private_permissions(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "state.json"
            atomic_write_json(path, {"version": 1, "items": ["a", "b"]})
            self.assertEqual(
                json.loads(path.read_text(encoding="utf-8")),
                {"version": 1, "items": ["a", "b"]},
            )
            self.assertEqual(list(Path(tmp).glob(".state.json.*.tmp")), [])
            if os.name == "posix":
                mode = stat.S_IMODE(path.stat().st_mode)
                self.assertEqual(mode & 0o077, 0)


class TestChatStoreDeletionDuringGeneration(unittest.TestCase):
    def test_deleted_chat_is_not_resurrected_by_a_late_generation_result(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = ChatStore(chats_dir=Path(tmp))
            chat = store.create()
            store.add_message(chat.id, Message(role="user", content="hello"))
            store.add_message(chat.id, Message(role="assistant", content=""))

            store.delete(chat.id)
            updated = store.update_last_assistant(chat.id, "late result")

            self.assertIsNone(updated)
            self.assertFalse((Path(tmp) / f"{chat.id}.json").exists())
            self.assertEqual(json.loads((Path(tmp) / "index.json").read_text()), [])


if __name__ == "__main__":
    unittest.main()
