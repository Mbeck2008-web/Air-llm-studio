"""Regression tests for model-context-aware prompt preparation."""

from __future__ import annotations

import unittest

from airllm_studio.core.engine import GenerationConfig, InferenceEngine
from airllm_studio.core.model_meta import ModelInfo


class _RecordingTokenizer:
    def __init__(self) -> None:
        self.truncation_side = "right"
        self.model_max_length = 10**30
        self.calls = []
        self.side_seen = None

    def __call__(self, prompts, **kwargs):
        self.side_seen = self.truncation_side
        self.calls.append({"prompts": prompts, **kwargs})
        return {"input_ids": "input-token-array"}


class TestContextAwarePromptPreparation(unittest.TestCase):
    def _make_engine(self, context_length: int):
        engine = InferenceEngine()
        engine._model = object()
        engine._tokenizer = _RecordingTokenizer()
        engine._info = ModelInfo(
            repo_id="example-org/context-model",
            context_length=context_length,
            raw_config={"max_position_embeddings": context_length},
        )
        engine._layer_total = 0
        captured = {}

        def fake_stream(model, tokenizer, input_ids, gen_cfg, emit):
            captured["max_new_tokens"] = gen_cfg.max_new_tokens
            captured["input_ids"] = input_ids
            return "test response"

        engine._run_generate_streaming = fake_stream
        return engine, captured

    def test_prompt_budget_reserves_generation_tokens_and_keeps_latest_turn(self) -> None:
        engine, captured = self._make_engine(context_length=128)
        events = []

        result = engine._airllm_generate(
            "long chat history followed by the latest user request",
            GenerationConfig(max_new_tokens=32),
            lambda kind, message="", **data: events.append((kind, message, data)),
        )

        tokenizer = engine._tokenizer
        self.assertEqual(result, "test response")
        self.assertEqual(tokenizer.calls[0]["max_length"], 96)
        self.assertTrue(tokenizer.calls[0]["truncation"])
        self.assertEqual(tokenizer.side_seen, "left")
        self.assertEqual(tokenizer.truncation_side, "right", "tokenizer setting must be restored")
        self.assertEqual(captured["max_new_tokens"], 32)

    def test_generation_is_capped_to_fit_the_model_context(self) -> None:
        engine, captured = self._make_engine(context_length=32)
        events = []

        engine._airllm_generate(
            "prompt",
            GenerationConfig(max_new_tokens=100),
            lambda kind, message="", **data: events.append((kind, message, data)),
        )

        self.assertEqual(engine._tokenizer.calls[0]["max_length"], 1)
        self.assertEqual(captured["max_new_tokens"], 31)
        self.assertTrue(
            any("capped at 31 tokens" in message for _, message, _ in events)
        )

    def test_unknown_context_uses_conservative_fallback(self) -> None:
        engine = InferenceEngine()
        model = object()
        tokenizer = _RecordingTokenizer()

        self.assertEqual(engine._context_limit(model, tokenizer), 4096)

    def test_context_is_discovered_from_model_config_when_repo_metadata_is_missing(self) -> None:
        engine = InferenceEngine()
        model = type("FakeModel", (), {"config": {"max_position_embeddings": 4096}})()
        tokenizer = _RecordingTokenizer()

        self.assertEqual(engine._context_limit(model, tokenizer), 4096)


if __name__ == "__main__":
    unittest.main()
