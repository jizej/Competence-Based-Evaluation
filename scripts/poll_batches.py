"""Poll submitted batches; download results when complete.

Reads `data/batch_requests/submitted_batches.json`, checks each batch's
status with its provider's API, and downloads the response JSONL into
`data/batch_output/<request-stem>_output.jsonl` for any batch that has
finished. Updates the tracking file in place with `output_file_path`,
`status`, and `completed_at`.

Usage:
    python scripts/poll_batches.py            # one pass, exit
    python scripts/poll_batches.py --watch    # loop until everything resolves
    python scripts/poll_batches.py --watch --interval 300   # custom poll interval (s)
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from datetime import datetime, timezone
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
from openai import OpenAI

TRACKING = ROOT / "data/batch_requests/submitted_batches.json"
OUTPUT_DIR = ROOT / "data/batch_output"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

TERMINAL_OPENAI = {"completed", "failed", "expired", "cancelled"}
TERMINAL_ANTHROPIC = {"ended"}


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def poll_openai(client: OpenAI, rec: dict) -> str:
    """Returns 'completed', 'pending', or 'failed' (incl. cancelled/expired)."""
    b = client.batches.retrieve(rec["batch_id"])
    counts = b.request_counts
    rec["last_status"] = b.status
    rec["last_counts"] = {"completed": counts.completed, "failed": counts.failed, "total": counts.total} if counts else None

    if b.status not in TERMINAL_OPENAI:
        return "pending"

    if b.status != "completed":
        rec["status"] = b.status
        rec["resolved_at"] = now_iso()
        rec["errors"] = str(b.errors) if b.errors else None
        return "failed"

    stem = Path(rec["request_file"]).stem
    out_path = OUTPUT_DIR / f"{stem}_output.jsonl"
    content = client.files.content(b.output_file_id).content
    out_path.write_bytes(content)
    rec["output_file_path"] = str(out_path.relative_to(ROOT))
    rec["status"] = "completed"
    rec["resolved_at"] = now_iso()

    if b.error_file_id:
        err_path = OUTPUT_DIR / f"{stem}_errors.jsonl"
        err_path.write_bytes(client.files.content(b.error_file_id).content)
        rec["error_file_path"] = str(err_path.relative_to(ROOT))

    return "completed"


def poll_anthropic(client: Anthropic, rec: dict) -> str:
    b = client.messages.batches.retrieve(rec["batch_id"])
    counts = b.request_counts
    rec["last_status"] = b.processing_status
    rec["last_counts"] = {
        "succeeded": counts.succeeded,
        "errored": counts.errored,
        "expired": counts.expired,
        "canceled": counts.canceled,
        "processing": counts.processing,
    } if counts else None

    if b.processing_status not in TERMINAL_ANTHROPIC:
        return "pending"

    stem = Path(rec["request_file"]).stem
    out_path = OUTPUT_DIR / f"{stem}_output.jsonl"
    with open(out_path, "w") as f:
        for res in client.messages.batches.results(rec["batch_id"]):
            f.write(json.dumps(res.model_dump()) + "\n")
    rec["output_file_path"] = str(out_path.relative_to(ROOT))
    rec["status"] = "ended"
    rec["resolved_at"] = now_iso()

    if rec["last_counts"]["errored"] or rec["last_counts"]["expired"] or rec["last_counts"]["canceled"]:
        return "completed_with_errors"
    return "completed"


def one_pass() -> dict:
    records = json.loads(TRACKING.read_text())
    oai = OpenAI()
    ant = Anthropic()
    summary = {"completed": 0, "pending": 0, "failed": 0, "already_done": 0}

    for rec in records:
        label = Path(rec["request_file"]).name[:60]
        if rec.get("output_file_path"):
            summary["already_done"] += 1
            continue

        try:
            if rec["provider"] == "openai":
                outcome = poll_openai(oai, rec)
            else:
                outcome = poll_anthropic(ant, rec)
        except Exception as e:
            print(f"  ERR {rec['batch_id']}: {type(e).__name__}: {e}")
            summary["pending"] += 1
            continue

        cnt = rec.get("last_counts")
        if outcome == "pending":
            print(f"  · {rec['provider']:9s} {rec['batch_id'][:32]}  {rec['last_status']:12s}  counts={cnt}  ({label})")
            summary["pending"] += 1
        elif outcome == "failed":
            print(f"  ✗ {rec['provider']:9s} {rec['batch_id'][:32]}  {rec['last_status']}  errors={rec.get('errors')}  ({label})")
            summary["failed"] += 1
        else:
            note = " (with errors)" if outcome == "completed_with_errors" else ""
            print(f"  ✓ {rec['provider']:9s} {rec['batch_id'][:32]}  -> {Path(rec['output_file_path']).name}{note}")
            summary["completed"] += 1

    TRACKING.write_text(json.dumps(records, indent=2))
    return summary


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--watch", action="store_true", help="Loop until all batches resolve")
    p.add_argument("--interval", type=int, default=180, help="Seconds between polls (watch mode)")
    args = p.parse_args()

    if not args.watch:
        print(f"[{now_iso()}] poll pass")
        s = one_pass()
        print(f"\nSummary: {s}")
        return

    while True:
        print(f"\n[{now_iso()}] poll pass")
        s = one_pass()
        print(f"Summary: {s}")
        total_unresolved = s["pending"]
        if total_unresolved == 0:
            print("All batches resolved.")
            return
        time.sleep(args.interval)


if __name__ == "__main__":
    main()
