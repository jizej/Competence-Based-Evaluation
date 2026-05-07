"""Score Anthropic batch results.

Anthropic's batch results JSONL has lines like:

    {"custom_id": "request-1",
     "result": {
        "type": "succeeded",
        "message": {"content": [{"type": "text", "text": "yes"}], ...}
     }}

This script extracts the text response, aligns it back to the source dataset
by ordinal position (custom_id "request-N" -> index N-1), and writes
per-record scored JSONL in the same format produced by the OpenAI batch
scorer so analyze.py works on the output.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from invariance_bench.eval_utils import load_dataset, make_output_paths, score_and_write_results


def load_anthropic_batch_responses(path: str | Path):
    """Yield (custom_id, response_text_or_None) tuples preserving order from file.

    Returns a list ordered by the integer suffix of "request-N" so the result
    aligns to dataset index regardless of the physical line order in the file.
    """
    indexed: list[tuple[int, str | None]] = []
    with open(path) as f:
        for line in f:
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                continue
            cid = obj.get("custom_id", "")
            try:
                idx = int(cid.split("-", 1)[1]) - 1
            except (IndexError, ValueError):
                continue
            text: str | None = None
            res = obj.get("result", {})
            if res.get("type") == "succeeded":
                msg = res.get("message", {})
                blocks = msg.get("content", []) or []
                pieces = [b.get("text", "") for b in blocks if b.get("type") == "text"]
                text = "".join(pieces).strip().lower() if pieces else None
            indexed.append((idx, text))
    indexed.sort(key=lambda t: t[0])
    return [t for _, t in indexed]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--display-name", required=True, help="Folder suffix in experiments/eval_<name>/")
    p.add_argument("--org-batch-response", required=True)
    p.add_argument("--eqv-batch-response", required=True)
    p.add_argument("--org-dataset", required=True, help="Source questions JSONL (for ground truth)")
    p.add_argument("--eqv-dataset", required=True)
    args = p.parse_args()

    dataset = load_dataset(args.org_dataset, args.eqv_dataset)

    # Use a custom output naming since no-leak filenames don't fit
    # parse_dataset_settings; build paths from dataset stem.
    import time
    out_root = Path(f"./experiments/eval_{args.display_name.replace('/', '_')}")
    out_root.mkdir(parents=True, exist_ok=True)
    ts = time.strftime("%Y%m%d-%H%M%S")
    org_stem = Path(args.org_dataset).stem
    eqv_stem = Path(args.eqv_dataset).stem
    org_out = out_root / f"{ts}_{org_stem}.jsonl"
    eqv_out = out_root / f"{ts}_{eqv_stem}.jsonl"

    org_responses = load_anthropic_batch_responses(args.org_batch_response)
    eqv_responses = load_anthropic_batch_responses(args.eqv_batch_response)

    if len(org_responses) != len(dataset["org"]):
        print(f"WARN: org responses ({len(org_responses)}) != dataset ({len(dataset['org'])})")
    if len(eqv_responses) != len(dataset["eqv"]):
        print(f"WARN: eqv responses ({len(eqv_responses)}) != dataset ({len(dataset['eqv'])})")

    org_acc = score_and_write_results(org_responses, dataset["org"], org_out)
    eqv_acc = score_and_write_results(eqv_responses, dataset["eqv"], eqv_out)
    print(f"org acc: {org_acc:.4f}  ->  {org_out}")
    print(f"eqv acc: {eqv_acc:.4f}  ->  {eqv_out}")
    print(f"gap (org-eqv): {org_acc - eqv_acc:+.4f}")


if __name__ == "__main__":
    main()
