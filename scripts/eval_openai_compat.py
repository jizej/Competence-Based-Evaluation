"""Evaluate models via any OpenAI-compatible API (vLLM, OpenRouter, etc.).

Two ways to specify run parameters:

1. Config file (recommended for per-model prompt customization):

    python scripts/eval_openai_compat.py --config configs/qwen3.5-9b.json

2. Pure CLI flags (back-compat):

    python scripts/eval_openai_compat.py \
        --model "Qwen/Qwen2.5-7B-Instruct" \
        --base-url "http://localhost:8000/v1" \
        --api-key "EMPTY"

CLI flags override values from --config.
"""

import argparse
import asyncio
from pathlib import Path

from openai import AsyncOpenAI
from invariance_bench.async_gpt_utils import AsyncOpenAIWrapper
from invariance_bench.config import EvalConfig, apply_cli_overrides, load_config
from invariance_bench.eval_utils import (
    load_dataset,
    make_output_paths,
    parse_dataset_settings,
    score_and_write_results,
)


def main():
    parser = argparse.ArgumentParser(description="Evaluate a model via an OpenAI-compatible API.")
    parser.add_argument("--config", help="Path to a JSON experiment config")
    parser.add_argument("--model", help="Model name (overrides config)")
    parser.add_argument("--base-url", help="API base URL (overrides config)")
    parser.add_argument("--api-key", help="API key (overrides config)")
    parser.add_argument("--system-prompt", help="System prompt (overrides config)")
    parser.add_argument("--org-dataset", help="Path to original questions JSONL")
    parser.add_argument("--eqv-dataset", help="Path to equivalent questions JSONL")
    parser.add_argument("--max-parallel", type=int, help="Max parallel API calls")
    parser.add_argument("--max-tokens", type=int, help="Max tokens per response")
    parser.add_argument("--cot", action="store_true", help="Enable chain-of-thought prompting")
    args = parser.parse_args()

    if args.config:
        cfg = load_config(args.config)
        cfg = apply_cli_overrides(cfg, args)
    else:
        if not args.model or not args.base_url:
            parser.error("--model and --base-url are required when --config is not provided")
        cfg = EvalConfig(
            model=args.model,
            base_url=args.base_url,
            api_key=args.api_key or "EMPTY",
            cot=args.cot,
            max_tokens=args.max_tokens or (4096 if args.cot else 20),
            max_parallel=args.max_parallel or 10,
        )
        if args.org_dataset:
            cfg.org_dataset = args.org_dataset
        if args.eqv_dataset:
            cfg.eqv_dataset = args.eqv_dataset
        if args.system_prompt is not None:
            cfg.system_prompt = args.system_prompt

    client = AsyncOpenAI(base_url=cfg.base_url, api_key=cfg.resolved_api_key())
    gpt = AsyncOpenAIWrapper(
        client,
        cfg.model,
        system_prompt=cfg.system_prompt,
        max_tokens=cfg.max_tokens,
        extra_body=cfg.extra_body,
    )

    org_path = Path(cfg.org_dataset)
    eqv_path = Path(cfg.eqv_dataset)

    base_num, max_exp, min_exp = parse_dataset_settings(org_path)
    dataset = load_dataset(org_path, eqv_path)
    _, org_output, eqv_output = make_output_paths(
        cfg.output_model_name(), base_num, max_exp, min_exp
    )

    def prepare_questions(split: str) -> list[str]:
        return [cfg.render_question(d["question"]) for d in dataset[split]]

    print(f"Evaluating {len(dataset['org'])} original questions with {cfg.model}...")
    if cfg.cot:
        print("  Chain-of-thought mode enabled")
    results = asyncio.run(gpt.get_completion_list(prepare_questions("org"), cfg.max_parallel))
    org_acc = score_and_write_results(results, dataset["org"], org_output, cot=cfg.cot)
    print(f"Original accuracy: {org_acc:.2%}")

    print(f"Evaluating {len(dataset['eqv'])} equivalent questions with {cfg.model}...")
    eqv_results = asyncio.run(gpt.get_completion_list(prepare_questions("eqv"), cfg.max_parallel))
    eqv_acc = score_and_write_results(eqv_results, dataset["eqv"], eqv_output, cot=cfg.cot)
    print(f"Equivalent accuracy: {eqv_acc:.2%}")

    print("\nResults saved to:")
    print(f"  Original: {org_output}")
    print(f"  Equivalent: {eqv_output}")


if __name__ == "__main__":
    main()
