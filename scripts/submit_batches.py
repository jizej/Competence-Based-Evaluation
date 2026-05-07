"""Submit all generated batch request JSONL files (OpenAI + Anthropic).

Auto-detects provider by filename: files matching `*anthropic_request*` go to
Anthropic; everything else is treated as OpenAI batch format. Submits each
file as a single batch and writes the returned batch IDs to
`data/batch_requests/submitted_batches.json` incrementally so partial
failures don't lose information.

Usage:
    python scripts/submit_batches.py 'data/batch_requests/20260505-*.jsonl'
"""
from __future__ import annotations

import datetime
import glob
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

# Load .env
for line in (ROOT / ".env").read_text().splitlines():
    line = line.strip()
    if line.startswith("export "):
        line = line[7:]
    if "=" in line and not line.startswith("#"):
        k, v = line.split("=", 1)
        os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))

from anthropic import Anthropic
from openai import OpenAI

TRACKING_FILE = ROOT / "data/batch_requests/submitted_batches.json"


def load_tracking() -> list[dict]:
    if TRACKING_FILE.exists():
        return json.loads(TRACKING_FILE.read_text())
    return []


def save_tracking(records: list[dict]) -> None:
    TRACKING_FILE.write_text(json.dumps(records, indent=2))


def submit_openai(client: OpenAI, path: Path) -> dict:
    print(f"  uploading {path.name} ({path.stat().st_size / 1e6:.1f} MB)...")
    with open(path, "rb") as f:
        upload = client.files.create(file=f, purpose="batch")
    print(f"  file_id={upload.id}")
    batch = client.batches.create(
        input_file_id=upload.id,
        endpoint="/v1/chat/completions",
        completion_window="24h",
        metadata={"source_file": path.name},
    )
    print(f"  batch_id={batch.id} status={batch.status}")
    return {
        "batch_id": batch.id,
        "input_file_id": upload.id,
        "status": batch.status,
    }


def submit_anthropic(client: Anthropic, path: Path) -> dict:
    requests = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                requests.append(json.loads(line))
    print(f"  loaded {len(requests)} requests from {path.name}")
    batch = client.messages.batches.create(requests=requests)
    print(f"  batch_id={batch.id} status={batch.processing_status}")
    return {
        "batch_id": batch.id,
        "status": batch.processing_status,
    }


def main():
    if len(sys.argv) < 2:
        print("Usage: submit_batches.py <glob-pattern>")
        sys.exit(2)

    paths = sorted(Path(p).resolve() for p in glob.glob(sys.argv[1]))
    if not paths:
        print(f"No files matched: {sys.argv[1]}")
        sys.exit(2)

    print(f"Found {len(paths)} files to submit:")
    for p in paths:
        provider = "anthropic" if "anthropic_request" in p.name else "openai"
        print(f"  [{provider}] {p.name}")
    print()

    records = load_tracking()
    already_submitted = {r["request_file"] for r in records}

    oai = OpenAI()
    ant = Anthropic()

    for path in paths:
        rel = str(path.relative_to(ROOT))
        if rel in already_submitted:
            print(f"SKIP (already submitted): {path.name}")
            continue

        provider = "anthropic" if "anthropic_request" in path.name else "openai"
        print(f"--- Submitting [{provider}] {path.name}")
        try:
            if provider == "openai":
                info = submit_openai(oai, path)
            else:
                info = submit_anthropic(ant, path)
        except Exception as e:
            print(f"  ERROR: {type(e).__name__}: {e}")
            continue

        records.append({
            "provider": provider,
            "request_file": rel,
            "submitted_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
            **info,
        })
        save_tracking(records)
        print(f"  saved -> {TRACKING_FILE.relative_to(ROOT)}")
        # gentle pacing
        time.sleep(1)

    print()
    print(f"Done. {len(records)} total batches tracked in {TRACKING_FILE}")


if __name__ == "__main__":
    main()
