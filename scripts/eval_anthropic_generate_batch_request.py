"""Generate Anthropic Message Batches API request JSONL files.

Mirrors scripts/eval_gpt_generate_batch_request.py but emits Anthropic's
batch request format. Each line:

    {"custom_id": "request-1",
     "params": {
        "model": "claude-opus-4-7",
        "max_tokens": 20,
        "system": "...",
        "messages": [{"role": "user", "content": "..."}]
     }}

Submit with the Anthropic Python SDK:

    import json
    from anthropic import Anthropic
    client = Anthropic()
    requests = [json.loads(l) for l in open(jsonl_path)]
    batch = client.messages.batches.create(requests=requests)
    print(batch.id)

Or via the web UI by uploading the JSONL file.

Usage:
    python scripts/eval_anthropic_generate_batch_request.py --config configs/claude-opus-4-7.json
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from invariance_bench.config import EvalConfig, apply_cli_overrides, load_config
from invariance_bench.eval_utils import load_dataset


def write_anthropic_batch_jsonl(questions, output_path, cfg: EvalConfig):
    with open(output_path, "w") as f:
        for idx, q in enumerate(questions, 1):
            content = cfg.render_question(q["question"])
            params: dict = {
                "model": cfg.model,
                "max_tokens": cfg.max_tokens,
                "messages": [{"role": "user", "content": content}],
            }
            if cfg.system_prompt:
                params["system"] = cfg.system_prompt
            obj = {
                "custom_id": f"request-{idx}",
                "params": params,
            }
            f.write(json.dumps(obj) + "\n")


def main():
    parser = argparse.ArgumentParser(description="Generate Anthropic batch request JSONL files.")
    parser.add_argument("--config", required=True, help="Path to a JSON experiment config")
    parser.add_argument("--model", help="Model name (overrides config)")
    parser.add_argument("--system-prompt", help="System prompt (overrides config)")
    parser.add_argument("--org-dataset", help="Path to original questions JSONL")
    parser.add_argument("--eqv-dataset", help="Path to equivalent questions JSONL")
    parser.add_argument("--max-tokens", type=int, help="Max tokens per response")
    parser.add_argument("--cot", action="store_true", help="Enable chain-of-thought")
    args = parser.parse_args()

    cfg = load_config(args.config)
    cfg = apply_cli_overrides(cfg, args)

    org_path = Path(cfg.org_dataset)
    eqv_path = Path(cfg.eqv_dataset)
    dataset = load_dataset(org_path, eqv_path)

    timestr = time.strftime("%Y%m%d-%H%M%S")
    safe_model = cfg.output_model_name().replace("/", "_")
    cot_tag = "_cot" if cfg.cot else ""

    out_root = Path("./data/batch_requests")
    out_root.mkdir(parents=True, exist_ok=True)

    org_out = out_root / f"{timestr}_anthropic_request_original_{safe_model}{cot_tag}_{org_path.stem}.jsonl"
    eqv_out = out_root / f"{timestr}_anthropic_request_equivalent_{safe_model}{cot_tag}_{eqv_path.stem}.jsonl"

    write_anthropic_batch_jsonl(dataset["org"], org_out, cfg)
    write_anthropic_batch_jsonl(dataset["eqv"], eqv_out, cfg)

    print("Anthropic batch requests written to:")
    print(f"  Original:   {org_out}  ({len(dataset['org'])} requests)")
    print(f"  Equivalent: {eqv_out}  ({len(dataset['eqv'])} requests)")
    print()
    print("To submit:")
    print(f"  python -c \"import json; from anthropic import Anthropic; c=Anthropic(); ")
    print(f"    b=c.messages.batches.create(requests=[json.loads(l) for l in open('{org_out}')]);")
    print(f"    print(b.id)\"")


if __name__ == "__main__":
    main()
