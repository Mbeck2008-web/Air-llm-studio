#!/usr/bin/env python3
"""Measure generation throughput for an already prepared local model."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def main() -> int:
    parser = argparse.ArgumentParser(description="Benchmark AirLLM Studio generation speed")
    parser.add_argument("--repo", required=True, help="Prepared Hugging Face repo id")
    parser.add_argument("--tokens", type=int, default=128, help="Maximum output tokens")
    parser.add_argument(
        "--prompt",
        default="Explain how a transformer language model generates its next token.",
    )
    args = parser.parse_args()
    if args.tokens < 1 or args.tokens > 4096:
        parser.error("--tokens must be between 1 and 4096")

    from airllm_studio.core.config import get_config
    from airllm_studio.core.engine import EngineEvent, GenerationConfig, InferenceEngine
    from airllm_studio.core.model_manager import ModelManager

    cfg = get_config()
    manager = ModelManager()
    entry = manager.get(args.repo)
    if entry is None or not (
        entry.status in ("ready", "loaded") or entry.shards_path or entry.local_path
    ):
        parser.error(
            f"{args.repo} is not prepared. Prepare it in the Studio Library first."
        )
    info = entry.model_info()
    engine = InferenceEngine()
    engine.cfg = cfg

    print(f"Loading {args.repo} ...", flush=True)
    engine.load(args.repo, info=info, shards_path=entry.shards_path)
    started = time.perf_counter()
    backend_rate = {}

    def on_event(event: EngineEvent) -> None:
        rate = event.data.get("tokens_per_second")
        if event.kind == "progress" and rate is not None:
            backend_rate["tokens_per_second"] = float(rate)
            print(f"Backend: {float(rate):.2f} tokens/sec", flush=True)

    output = engine.generate(
        [{"role": "user", "content": args.prompt}],
        gen_cfg=GenerationConfig(
            temperature=0.0,
            max_new_tokens=args.tokens,
            top_p=1.0,
            use_cache=True,
        ),
        on_event=on_event,
    )
    elapsed = max(time.perf_counter() - started, 1e-9)
    tokenizer = getattr(engine, "_tokenizer", None)
    try:
        output_tokens = len(tokenizer.encode(output, add_special_tokens=False))
    except Exception:
        output_tokens = None
    report = {
        "repo": args.repo,
        "requested_max_tokens": args.tokens,
        "output_tokens": output_tokens,
        "elapsed_seconds": round(elapsed, 3),
        "tokens_per_second": (
            round(output_tokens / elapsed, 3) if output_tokens is not None else None
        ),
        "backend_tokens_per_second": backend_rate.get("tokens_per_second"),
    }
    print(json.dumps(report, indent=2))
    engine.unload()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
