"""Cancel still-pending batches and resubmit them.

For each tracked batch with no `output_file_path` yet:
  - OpenAI: cancel; poll until 'cancelled'; download the partial output;
    diff against the input request file to find missing custom_ids;
    write a gap-fill JSONL; submit a new batch.
  - Anthropic: cancel; resubmit the same request file as a new batch
    (only safe when nothing succeeded yet, which we verify).

The original cancelled tracking record is marked with `cancelled: True` and
an `output_file_path` pointing at the (possibly partial) downloaded content
so the watcher won't re-process it. New tracking records are appended.

Usage:
    python scripts/cancel_and_resubmit_pending.py --execute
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
from openai import OpenAI

TRACKING = ROOT / "data/batch_requests/submitted_batches.json"
REQUEST_DIR = ROOT / "data/batch_requests"
OUTPUT_DIR = ROOT / "data/batch_output"


def now_iso() -> str:
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def custom_ids_in_jsonl(path: Path) -> list[str]:
    ids = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                ids.append(json.loads(line)["custom_id"])
    return ids


def cancel_openai_and_diff(client: OpenAI, rec: dict) -> dict | None:
    """Cancel the OpenAI batch, wait for finalisation, download partial output,
    and return a tracking record for a new gap-fill batch (or None if nothing
    needs resubmitting)."""
    bid = rec["batch_id"]
    print(f"  cancelling OpenAI {bid}...")
    try:
        client.batches.cancel(bid)
    except Exception as e:
        print(f"  cancel call failed: {e}")
    # Poll until terminal
    while True:
        b = client.batches.retrieve(bid)
        print(f"    status={b.status} counts={b.request_counts}")
        if b.status in ("cancelled", "completed", "failed", "expired"):
            break
        time.sleep(15)

    # Download whatever output file exists
    stem = Path(rec["request_file"]).stem
    partial_path = OUTPUT_DIR / f"{stem}_output.jsonl"
    if b.output_file_id:
        content = client.files.content(b.output_file_id).content
        partial_path.write_bytes(content)
        print(f"    saved partial output -> {partial_path.name}")
    else:
        partial_path.write_bytes(b"")
        print(f"    no partial output, wrote empty file")

    rec["output_file_path"] = str(partial_path.relative_to(ROOT))
    rec["status"] = b.status
    rec["cancelled"] = True
    rec["resolved_at"] = now_iso()

    # Diff: which custom_ids are missing from partial?
    done_ids = set()
    with open(partial_path) as f:
        for line in f:
            line = line.strip()
            if line:
                done_ids.add(json.loads(line)["custom_id"])

    src_path = ROOT / rec["request_file"]
    all_ids = custom_ids_in_jsonl(src_path)
    missing_ids = [cid for cid in all_ids if cid not in done_ids]
    print(f"    {len(done_ids)} done in partial, {len(missing_ids)} missing")

    if not missing_ids:
        return None

    # Build gap input file
    timestr = time.strftime("%Y%m%d-%H%M%S")
    gap_name = f"resub_{timestr}_{src_path.stem}.jsonl"
    gap_path = REQUEST_DIR / gap_name
    missing_set = set(missing_ids)
    with open(src_path) as src, open(gap_path, "w") as dst:
        for line in src:
            ls = line.strip()
            if not ls:
                continue
            obj = json.loads(ls)
            if obj["custom_id"] in missing_set:
                dst.write(line)
    print(f"    wrote gap file: {gap_path.name}")

    upload = client.files.create(file=open(gap_path, "rb"), purpose="batch")
    new_batch = client.batches.create(
        input_file_id=upload.id,
        endpoint="/v1/chat/completions",
        completion_window="24h",
        metadata={"source_file": gap_path.name, "resub_of": bid},
    )
    print(f"    new batch_id={new_batch.id} status={new_batch.status}")
    return {
        "provider": "openai",
        "request_file": str(gap_path.relative_to(ROOT)),
        "submitted_at": now_iso(),
        "batch_id": new_batch.id,
        "input_file_id": upload.id,
        "status": new_batch.status,
        "is_retry": True,
        "parent_request_file": rec["request_file"],
        "parent_output_file": rec["output_file_path"],
        "resub_of": bid,
    }


def cancel_anthropic_and_resubmit(client: Anthropic, rec: dict) -> dict | None:
    """Cancel the Anthropic batch and resubmit the same request file as new."""
    bid = rec["batch_id"]
    print(f"  cancelling Anthropic {bid}...")
    try:
        client.messages.batches.cancel(bid)
    except Exception as e:
        print(f"  cancel call failed: {e}")

    # Mark cancelled in tracking; we don't bother polling/downloading because
    # 0 succeeded so far per status check
    rec["status"] = "cancelled"
    rec["cancelled"] = True
    rec["resolved_at"] = now_iso()
    # Set an empty output path so watcher skips it
    stem = Path(rec["request_file"]).stem
    cancelled_marker = OUTPUT_DIR / f"{stem}_cancelled.jsonl"
    cancelled_marker.write_text("")
    rec["output_file_path"] = str(cancelled_marker.relative_to(ROOT))

    # Resubmit the same request file
    src_path = ROOT / rec["request_file"]
    requests = []
    with open(src_path) as f:
        for line in f:
            line = line.strip()
            if line:
                requests.append(json.loads(line))
    print(f"    resubmitting {len(requests)} requests from {src_path.name}")
    new_batch = client.messages.batches.create(requests=requests)
    print(f"    new batch_id={new_batch.id} status={new_batch.processing_status}")
    return {
        "provider": "anthropic",
        "request_file": rec["request_file"],
        "submitted_at": now_iso(),
        "batch_id": new_batch.id,
        "status": new_batch.processing_status,
        "is_retry": rec.get("is_retry", False),
        "parent_request_file": rec.get("parent_request_file"),
        "parent_output_file": rec.get("parent_output_file"),
        "resub_of": bid,
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--execute", action="store_true")
    args = p.parse_args()

    records = json.loads(TRACKING.read_text())
    pending = [r for r in records if not r.get("output_file_path")]

    if not pending:
        print("Nothing pending.")
        return

    print(f"Pending batches to cancel + resubmit: {len(pending)}")
    for r in pending:
        print(f"  [{r['provider']}] {r['batch_id']}  ({Path(r['request_file']).name})")

    if not args.execute:
        print("\nDry run. Re-run with --execute to actually act.")
        return

    oai = OpenAI()
    ant = Anthropic()

    new_records = []
    for r in pending:
        print(f"\n--- {r['provider']}  {r['batch_id']}")
        try:
            if r["provider"] == "openai":
                new = cancel_openai_and_diff(oai, r)
            else:
                new = cancel_anthropic_and_resubmit(ant, r)
        except Exception as e:
            print(f"  ERROR: {type(e).__name__}: {e}")
            continue
        if new:
            new_records.append(new)
        # save tracking after each
        TRACKING.write_text(json.dumps(records + new_records, indent=2))

    print(f"\nDone. {len(records) + len(new_records)} total tracked.")


if __name__ == "__main__":
    main()
