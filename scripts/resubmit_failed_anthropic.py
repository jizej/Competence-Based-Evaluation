"""Resubmit only the failed requests from completed Anthropic batches.

For each Anthropic batch in `submitted_batches.json` whose output file contains
non-succeeded entries, this:
  1. Collects the set of failed custom_ids,
  2. Builds a retry input JSONL by filtering the original request file to
     just those custom_ids,
  3. Submits the retry as a new Anthropic batch,
  4. Appends a new tracking record with `is_retry: true` and
     `parent_request_file` pointing back at the original.

The watcher (`poll_batches.py`) will download retry outputs into
`data/batch_output/`. A separate merge step will then fold them back into the
parents' output files.

Usage:
    python scripts/resubmit_failed_anthropic.py            # plan + ask
    python scripts/resubmit_failed_anthropic.py --execute  # actually submit
"""
from __future__ import annotations

import argparse
import datetime
import json
import os
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

for line in (ROOT / ".env").read_text().splitlines():
    line = line.strip()
    if line.startswith("export "):
        line = line[7:]
    if "=" in line and not line.startswith("#"):
        k, v = line.split("=", 1)
        os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))

from anthropic import Anthropic

TRACKING = ROOT / "data/batch_requests/submitted_batches.json"
REQUEST_DIR = ROOT / "data/batch_requests"


def now_iso() -> str:
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def find_failed_custom_ids(output_path: Path) -> set[str]:
    """Return custom_ids whose result.type != 'succeeded'."""
    failed: set[str] = set()
    with open(output_path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            o = json.loads(line)
            if o.get("result", {}).get("type") != "succeeded":
                failed.add(o["custom_id"])
    return failed


def build_retry_input(original_request_path: Path, failed_ids: set[str], retry_path: Path) -> int:
    """Filter original request JSONL to just the failed custom_ids; write retry file."""
    n = 0
    with open(original_request_path) as src, open(retry_path, "w") as dst:
        for line in src:
            line_s = line.strip()
            if not line_s:
                continue
            o = json.loads(line_s)
            if o.get("custom_id") in failed_ids:
                dst.write(line)
                n += 1
    return n


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--execute", action="store_true", help="Actually submit (default: dry-run)")
    args = p.parse_args()

    records = json.loads(TRACKING.read_text())
    timestr = time.strftime("%Y%m%d-%H%M%S")

    # Find Anthropic records with failures, skip retries themselves
    candidates = []
    for rec in records:
        if rec.get("provider") != "anthropic":
            continue
        if rec.get("is_retry"):
            continue
        out = rec.get("output_file_path")
        if not out:
            continue
        cnt = rec.get("last_counts", {}) or {}
        n_err = (cnt.get("errored", 0) or 0) + (cnt.get("expired", 0) or 0) + (cnt.get("canceled", 0) or 0)
        if n_err > 0:
            candidates.append(rec)

    if not candidates:
        print("No Anthropic batches with errors to retry.")
        return

    print(f"Found {len(candidates)} Anthropic batch(es) with errors:")
    plans = []
    for rec in candidates:
        out_path = ROOT / rec["output_file_path"]
        orig_req_path = ROOT / rec["request_file"]
        failed_ids = find_failed_custom_ids(out_path)
        retry_name = f"retry_{timestr}_{orig_req_path.stem}.jsonl"
        retry_path = REQUEST_DIR / retry_name
        plans.append({
            "rec": rec,
            "failed_ids": failed_ids,
            "retry_path": retry_path,
            "orig_req_path": orig_req_path,
        })
        print(f"  - {orig_req_path.name}")
        print(f"      -> {len(failed_ids)} failed custom_ids -> {retry_name}")

    if not args.execute:
        print("\nDry-run. Re-run with --execute to actually submit.")
        return

    client = Anthropic()
    new_records = list(records)
    for plan in plans:
        rec = plan["rec"]
        retry_path = plan["retry_path"]
        n = build_retry_input(plan["orig_req_path"], plan["failed_ids"], retry_path)
        print(f"\n--- Retrying {plan['orig_req_path'].name}  ({n} requests)")

        with open(retry_path) as f:
            requests = [json.loads(l) for l in f if l.strip()]
        try:
            batch = client.messages.batches.create(requests=requests)
        except Exception as e:
            print(f"  ERROR: {type(e).__name__}: {e}")
            continue
        print(f"  batch_id={batch.id} status={batch.processing_status}")

        new_records.append({
            "provider": "anthropic",
            "request_file": str(retry_path.relative_to(ROOT)),
            "submitted_at": now_iso(),
            "batch_id": batch.id,
            "status": batch.processing_status,
            "is_retry": True,
            "parent_request_file": rec["request_file"],
            "parent_output_file": rec["output_file_path"],
        })
        TRACKING.write_text(json.dumps(new_records, indent=2))
        time.sleep(1)

    print(f"\nDone. {len(new_records)} total tracked.")


if __name__ == "__main__":
    main()
