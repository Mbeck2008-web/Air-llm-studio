"""Regression tests for settings, model identifiers, and worker lifecycle."""

from __future__ import annotations

import os
import stat
import tempfile
import threading
import time
import unittest
from pathlib import Path

from airllm_studio.core import config as config_module
from airllm_studio.core.config import AppConfig
from airllm_studio.core.model_manager import (
    DownloadPaused,
    LibraryEntry,
    ModelManager,
    validate_repo_id,
)
from airllm_studio.core.session import StudioSession


class TestModelRepositoryValidation(unittest.TestCase):
    def test_accepts_hugging_face_repo_ids(self) -> None:
        self.assertEqual(validate_repo_id("meta-llama/Llama-3.1-8B"), "meta-llama/Llama-3.1-8B")
        self.assertEqual(validate_repo_id("tiny-model"), "tiny-model")

    def test_rejects_path_traversal_and_invalid_ids(self) -> None:
        for value in (
            "",
            "../outside",
            "org/../outside",
            "/absolute/path",
            "org//model",
            "org/model name",
            "org\\model",
        ):
            with self.subTest(repo_id=value):
                with self.assertRaises(ValueError):
                    validate_repo_id(value)


class TestPrivateAtomicSettings(unittest.TestCase):
    def test_settings_are_round_tripped_with_private_permissions(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cfg = AppConfig(
                data_dir=Path(tmp),
                hf_token="hf_test_secret",
                trust_remote_code=True,
            )
            cfg.save()

            path = cfg.settings_path
            self.assertTrue(path.is_file())
            loaded = AppConfig.from_dict(__import__("json").loads(path.read_text(encoding="utf-8")))
            self.assertEqual(loaded.hf_token, "hf_test_secret")
            self.assertTrue(loaded.trust_remote_code)
            self.assertFalse(AppConfig(data_dir=Path(tmp)).trust_remote_code)

            if os.name == "posix":
                mode = stat.S_IMODE(path.stat().st_mode)
                self.assertEqual(mode & 0o077, 0, "settings.json must not be group/world accessible")


class _ManagerTestCase(unittest.TestCase):
    def setUp(self) -> None:
        self._previous_config = config_module._config
        self._tmp = tempfile.TemporaryDirectory()
        self.cfg = AppConfig(data_dir=Path(self._tmp.name), demo_mode=True)
        self.cfg.ensure_dirs()
        config_module._config = self.cfg
        self.manager = ModelManager()

    def tearDown(self) -> None:
        config_module._config = self._previous_config
        self._tmp.cleanup()


class TestDownloadWorkerLifecycle(_ManagerTestCase):
    def test_duplicate_requests_share_one_worker(self) -> None:
        started = threading.Event()
        release = threading.Event()
        calls = []

        def fake_prepare(repo_id, on_progress=None, compression=None, variant_label="", pause_event=None):
            calls.append(repo_id)
            started.set()
            release.wait(timeout=5)
            return LibraryEntry(repo_id=repo_id, status="ready")

        self.manager.download_and_prepare = fake_prepare
        first = self.manager.download_and_prepare_async("test-org/test-model")
        self.assertTrue(started.wait(timeout=2), "worker did not start")

        second = self.manager.download_and_prepare_async("test-org/test-model")
        self.assertIs(first, second, "duplicate request should reuse the active worker")

        release.set()
        first.join(timeout=5)
        self.assertFalse(first.is_alive())
        self.assertEqual(calls, ["test-org/test-model"])

    def test_delete_waits_for_worker_and_blocks_new_preparation(self) -> None:
        started = threading.Event()
        release = threading.Event()

        def fake_prepare(repo_id, on_progress=None, compression=None, variant_label="", pause_event=None):
            started.set()
            self.assertTrue(pause_event.wait(timeout=5))
            self.assertTrue(release.wait(timeout=5))
            raise DownloadPaused(repo_id)

        self.manager.download_and_prepare = fake_prepare
        repo_id = "test-org/test-model"
        worker = self.manager.download_and_prepare_async(repo_id)
        self.assertTrue(started.wait(timeout=2), "worker did not start")

        result = {}

        def delete() -> None:
            result["summary"] = self.manager.delete_download(repo_id, delete_cache=False)

        deleting = threading.Thread(target=delete, daemon=True)
        deleting.start()
        deadline = time.monotonic() + 3
        while time.monotonic() < deadline:
            with self.manager._lock:
                deleting_now = repo_id in self.manager._deleting_repos
            if deleting_now:
                break
            time.sleep(0.01)
        self.assertTrue(deleting_now, "deletion guard was not installed")

        with self.assertRaises(RuntimeError):
            self.manager.download_and_prepare_async(repo_id)

        release.set()
        deleting.join(timeout=5)
        worker.join(timeout=1)

        self.assertFalse(deleting.is_alive())
        self.assertFalse(worker.is_alive())
        self.assertEqual(result["summary"]["repo_id"], repo_id)
        self.assertIsNone(self.manager.jobs.get(repo_id))
        self.assertNotIn(repo_id, self.manager._active_threads)
        self.assertNotIn(repo_id, self.manager._deleting_repos)


class TestSessionStopSemantics(unittest.TestCase):
    def setUp(self) -> None:
        self._previous_config = config_module._config
        self._tmp = tempfile.TemporaryDirectory()
        self.cfg = AppConfig(data_dir=Path(self._tmp.name), demo_mode=True)
        self.cfg.ensure_dirs()
        config_module._config = self.cfg
        self.session = StudioSession(cfg=self.cfg)

    def tearDown(self) -> None:
        self.session.busy = False
        config_module._config = self._previous_config
        self._tmp.cleanup()

    def test_stop_does_not_claim_completion_before_worker_exits(self) -> None:
        self.session.busy = True
        result = self.session.stop()

        self.assertTrue(result["ok"])
        self.assertTrue(self.session.busy)
        self.assertTrue(self.session.engine._stop.is_set())
        self.assertFalse(
            any(event.get("kind") == "gen_done" for event in self.session.drain_events())
        )

    def test_delete_unloads_active_model_before_deleting_its_shards(self) -> None:
        repo_id = "test-org/test-model"
        order = []
        deleted = threading.Event()

        class FakeEngine:
            loaded_repo = repo_id
            status = "ready"
            model_info = None
            is_loaded = True

            def stop_generation(self):
                order.append("stop")

            def unload(self):
                order.append("unload")
                self.loaded_repo = None

        self.session.engine = FakeEngine()
        self.session.busy = True
        self.session.selected_repo = repo_id

        def fake_delete(model_repo, delete_cache=True):
            order.append("delete")
            deleted.set()
            return {"repo_id": model_repo, "freed_gb": 1.0}

        self.session.models.delete_download = fake_delete
        self.session.delete_download(repo_id)

        self.assertTrue(deleted.wait(timeout=3), "delete worker did not finish")
        self.assertEqual(order, ["stop", "unload", "delete"])
        self.assertIsNone(self.session.selected_repo)

    def test_invalid_model_ids_are_rejected_at_the_session_boundary(self) -> None:
        added = self.session.add_repo("../not-a-model")
        prepared = self.session.prepare("../not-a-model")

        self.assertFalse(added["ok"])
        self.assertFalse(prepared["ok"])
        self.assertFalse(self.session.models.get("../not-a-model"))


if __name__ == "__main__":
    unittest.main()
