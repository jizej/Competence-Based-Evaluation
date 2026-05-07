"""Generate OpenAI-compatible batch request JSONL files for evaluation.

Two ways to specify parameters:

1. Config file (per-model prompts and settings):

    python scripts/eval_gpt_generate_batch_request.py --config configs/qwen3.5-9b.json

2. Pure CLI flags (back-compat):

    python scripts/eval_gpt_generate_batch_request.py --model "gpt-4o-mini"
    python scripts/eval_gpt_generate_batch_request.py --model "gpt-4.1" --cot

CLI flags override values from --config.
"""

import argparse
import json
import time
from pathlib import Path

from invariance_bench.config import EvalConfig, apply_cli_overrides, load_config
from invariance_bench.eval_utils import load_dataset, parse_dataset_settings


def _is_reasoning_model(model_name: str) -> bool:
    """gpt-5, o1, o3 families require max_completion_tokens, not max_tokens."""
    name = model_name.lower()
    return name.startswith(("gpt-5", "o1", "o3", "o4"))


def write_batch_jsonl(questions, output_path, cfg: EvalConfig):
    reasoning = _is_reasoning_model(cfg.model)
    with open(output_path, "w") as f:
        for idx, q in enumerate(questions, 1):
            content = cfg.render_question(q["question"])
            messages = []
            if cfg.system_prompt:
                messages.append({"role": "system", "content": cfg.system_prompt})
            messages.append({"role": "user", "content": content})
            body: dict = {
                "model": cfg.model,
                "messages": messages,
            }
            if reasoning:
                # Reasoning models reject max_tokens; use max_completion_tokens
                # and default to minimal reasoning effort for yes/no tasks.
                body["max_completion_tokens"] = max(cfg.max_tokens, 1024)
                body.setdefault("reasoning_effort", "minimal")
            else:
                body["max_tokens"] = cfg.max_tokens
            if cfg.extra_body:
                body.update(cfg.extra_body)
            obj = {
                "custom_id": f"request-{idx}",
                "method": "POST",
                "url": "/v1/chat/completions",
                "body": body,
            }
            f.write(json.dumps(obj) + "\n")


def main():
    parser = argparse.ArgumentParser(description="Generate batch request JSONL files.")
    parser.add_argument("--config", help="Path to a JSON experiment config")
    parser.add_argument("--model", help="Model name (overrides config)")
    parser.add_argument("--system-prompt", help="System prompt (overrides config)")
    parser.add_argument("--org-dataset", help="Path to original questions JSONL")
    parser.add_argument("--eqv-dataset", help="Path to equivalent questions JSONL")
    parser.add_argument("--max-tokens", type=int, help="Max tokens per response")
    parser.add_argument("--cot", action="store_true", help="Enable chain-of-thought")
    args = parser.parse_args()

    if args.config:
        cfg = load_config(args.config)
        cfg = apply_cli_overrides(cfg, args)
    else:
        if not args.model:
            parser.error("--model is required when --config is not provided")
        cfg = EvalConfig(
            model=args.model,
            cot=args.cot,
            max_tokens=args.max_tokens or (4096 if args.cot else 20),
        )
        if args.org_dataset:
            cfg.org_dataset = args.org_dataset
        if args.eqv_dataset:
            cfg.eqv_dataset = args.eqv_dataset
        if args.system_prompt is not None:
            cfg.system_prompt = args.system_prompt

    org_path = Path(cfg.org_dataset)
    eqv_path = Path(cfg.eqv_dataset)

    base_num, max_exp, min_exp = parse_dataset_settings(org_path)
    dataset = load_dataset(org_path, eqv_path)

    timestr = time.strftime("%Y%m%d-%H%M%S")
    safe_model = cfg.output_model_name().split("/")[-1]
    cot_tag = "_cot" if cfg.cot else ""

    batch_request_root = Path("./data/batch_requests")
    batch_request_root.mkdir(parents=True, exist_ok=True)

    batch_org_output = batch_request_root / (
        f"{timestr}_batch_request_original_{safe_model}{cot_tag}_base{base_num}_maxExp{max_exp}_minExp{min_exp}.jsonl"
    )
    batch_eqv_output = batch_request_root / (
        f"{timestr}_batch_request_equivalent_{safe_model}{cot_tag}_base{base_num}_maxExp{max_exp}_minExp{min_exp}.jsonl"
    )

    write_batch_jsonl(dataset["org"], batch_org_output, cfg)
    write_batch_jsonl(dataset["eqv"], batch_eqv_output, cfg)

    print("Batch requests written to:")
    print(f"  Original: {batch_org_output}")
    print(f"  Equivalent: {batch_eqv_output}")
    if cfg.cot:
        print(f"  CoT mode enabled, max_tokens={cfg.max_tokens}")


if __name__ == "__main__":
    main()
