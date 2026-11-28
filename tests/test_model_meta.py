"""Tests for checkpoint-aware size, MoE and disk-space estimation."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from airllm_studio.core import config as config_module
from airllm_studio.core.config import AppConfig
from airllm_studio.core.model_manager import ModelManager
from airllm_studio.core.model_meta import (
    ModelInfo,
    disk_space_warning,
    estimate_airllm_memory_gb,
    estimate_full_load_memory_gb,
    estimate_kv_cache_gb,
    parse_model_info,
)


class TestCheckpointAwareMetadata(unittest.TestCase):
    def test_uses_safetensors_index_total_size_for_disk_estimate(self) -> None:
        checkpoint_bytes = 6 * (1024 ** 3)
        info = parse_model_info(
            "example-org/custom-model",
            {
                "model_type": "llama",
                "num_hidden_layers": 32,
                "hidden_size": 4096,
                "intermediate_size": 11008,
                "max_position_embeddings": 131072,
                "torch_dtype": "bfloat16",
            },
            {"metadata": {"total_size": checkpoint_bytes, "format": "pt"}},
        )

        self.assertEqual(info.dtype, "bfloat16")
        self.assertEqual(info.context_length, 131072)
        self.assertAlmostEqual(info.estimated_disk_gb or 0, 6.0, places=5)
        self.assertTrue(
            any("safetensors index metadata" in note for note in info.notes)
        )

    def test_quantized_dtype_is_reflected_in_estimates(self) -> None:
        info = parse_model_info(
            "example-org/quantized-model",
            {
                "model_type": "llama",
                "num_hidden_layers": 2,
                "hidden_size": 64,
                "intermediate_size": 128,
                "quantization_config": {"load_in_4bit": True},
            },
        )
        self.assertEqual(info.dtype, "int4")
        self.assertAlmostEqual(
            info.estimated_disk_gb or 0,
            (info.total_params_raw or 0) * 0.5 / 1e9,
            places=9,
        )

    def test_top_level_total_size_is_also_supported(self) -> None:
        checkpoint_bytes = 3 * (1024 ** 3)
        info = parse_model_info(
            "example-org/custom-model",
            {"model_type": "llama", "torch_dtype": "float16"},
            {"total_size": checkpoint_bytes},
        )
        self.assertAlmostEqual(info.estimated_disk_gb or 0, 3.0, places=5)

    def test_moe_architecture_estimate_counts_all_experts(self) -> None:
        dense_config = {
            "model_type": "llama",
            "num_hidden_layers": 2,
            "hidden_size": 64,
            "intermediate_size": 128,
            "vocab_size": 128,
        }
        moe_config = {
            "model_type": "mixtral",
            "num_hidden_layers": 2,
            "hidden_size": 64,
            "intermediate_size": 128,
            "vocab_size": 128,
            "num_local_experts": 8,
            "num_experts_per_tok": 2,
        }
        dense = parse_model_info("example-org/dense-model", dense_config)
        moe = parse_model_info("example-org/moe-model", moe_config)

        self.assertTrue(moe.is_moe)
        self.assertEqual(moe.num_experts, 8)
        self.assertGreater(moe.total_params or 0, (dense.total_params or 0) * 4)
        self.assertTrue(
            any("all routed and shared experts" in note for note in moe.notes)
        )

    def test_moe_specific_intermediate_size_is_preferred(self) -> None:
        info = parse_model_info(
            "example-org/moe-model",
            {
                "model_type": "deepseek_v3",
                "num_hidden_layers": 2,
                "hidden_size": 128,
                "intermediate_size": 512,
                "moe_intermediate_size": 256,
                "n_routed_experts": 16,
                "num_experts_per_tok": 4,
            },
        )
        self.assertTrue(info.is_moe)
        self.assertEqual(info.intermediate_size, 256)

    def test_int4_checkpoint_disk_size_is_not_mistaken_for_fp16_parameter_count(self) -> None:
        info = ModelInfo(
            repo_id="example-org/int4-model",
            dtype="int4",
            estimated_disk_gb=8.0,
        )
        self.assertEqual(estimate_full_load_memory_gb(info), 10.0)

    def test_quantization_bits_string_is_normalized(self) -> None:
        info = parse_model_info(
            "example-org/quantized-model",
            {
                "model_type": "llama",
                "num_hidden_layers": 2,
                "hidden_size": 64,
                "intermediate_size": 128,
                "quantization_config": {"bits": "4"},
            },
        )
        self.assertEqual(info.dtype, "int4")

    def test_long_context_memory_estimate_includes_kv_cache(self) -> None:
        base = dict(
            repo_id="example-org/long-context-model",
            num_layers=32,
            hidden_size=4096,
            num_attention_heads=32,
            num_key_value_heads=8,
            intermediate_size=11008,
            total_params=7.0,
            dtype="int4",
        )
        short = ModelInfo(**base, context_length=4096)
        long = ModelInfo(**base, context_length=131072)

        short_kv = estimate_kv_cache_gb(short)
        long_kv = estimate_kv_cache_gb(long)

        self.assertGreater(long_kv, 15.0)
        self.assertAlmostEqual(
            long_kv - short_kv,
            15.5,
            delta=0.1,
        )
        # KV cache remains FP16/BF16-sized even when the checkpoint weights are 4-bit.
        self.assertGreater(
            estimate_full_load_memory_gb(long),
            estimate_full_load_memory_gb(short) + 15.0,
        )
        self.assertGreater(
            estimate_airllm_memory_gb(long),
            estimate_airllm_memory_gb(short) + 15.0,
        )

    def test_unknown_size_does_not_apply_a_fake_ten_gb_blocker(self) -> None:
        ok, message = disk_space_warning(
            ModelInfo(repo_id="example-org/unknown-model"), free_gb=1.0
        )
        self.assertTrue(ok)
        self.assertIn("repository size", message)
        self.assertIn("before downloading weights", message)


class TestActualRepositoryDiskPreflight(unittest.TestCase):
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

    def test_actual_hub_size_blocks_before_demo_or_download_starts(self) -> None:
        repo_id = "example-org/large-model"
        info = ModelInfo(
            repo_id=repo_id,
            estimated_disk_gb=8.0,
            notes=["Parameter count inferred from model name"],
        )
        self.manager.upsert_info(info, status="listed")
        self.manager.fetch_remote_info = lambda repo_id, progress=None: info
        self.manager._hf_repo_size_gb = lambda repo_id: 100.0

        demo_started = []
        self.manager._demo_prepare = lambda *args, **kwargs: demo_started.append(True)

        with patch("airllm_studio.core.model_manager.free_disk_gb", return_value=50.0):
            with self.assertRaisesRegex(RuntimeError, "Nothing was downloaded"):
                self.manager.download_and_prepare(repo_id)

        self.assertEqual(demo_started, [])
        self.assertEqual(
            self.manager.get(repo_id).status,
            "downloading",
            "job metadata should retain the failed state for the async wrapper to mark error",
        )


if __name__ == "__main__":
    unittest.main()
