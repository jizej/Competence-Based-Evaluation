"""Merge retry batch outputs back into their parent output files.

For every tracking record with `is_retry: true` whose retry has finished
downloading, this script:
  1. Loads the parent output JSONL into a dict keyed by custom_id,
  2. Loads the retry output JSONL,
  3. For each entry in the retry, overwrites the parent's entry with the
     retry's entry (regardless of succeeded/errored — retry result wins),
  4. Writes the merged output back to the parent's output_file_path.

The original (pre-merge) parent file is backed up to `<path>.before_merge`
on the first merge, so re-running is idempotent and safe.

Usage:
    python scripts/merge_retry_outputs.py
"""
from __future__ import annotations

import json
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TRACKING = ROOT / "data/batch_requests/submitted_batches.json"


def load_jsonl_by_id(path: Path) -> dict:
    """Return dict[custom_id] -> raw_line."""
    by_id: dict[str, str] = {}
    with open(path) as f:
        for line in f:
            line = line.rstrip("\n")
            if not line.strip():
                continue
            o = json.loads(line)
            by_id[o["custom_id"]] = line
    return by_id


def request_n(custom_id: str) -> int:
    """Parse request-N suffix; fall back to lexical."""
    try:
        return int(custom_id.split("-", 1)[1])
    except (IndexError, ValueError):
        return 1 << 30


def get_response_status(line: str) -> str:
    """succeeded / errored — supports both OpenAI and Anthropic shapes."""
    o = json.loads(line)
    res = o.get("result")
    if isinstance(res, dict) and "type" in res:
        return res["type"]
    resp = o.get("response")
    if isinstance(resp, dict):
        return "succeeded" if resp.get("status_code", 0) == 200 else "errored"
    return "errored"


def main():
    records = json.loads(TRACKING.read_text())

    retries = [r for r in records if r.get("is_retry") and r.get("output_file_path")]
    if not retries:
        print("No retry outputs ready to merge.")
        return

    by_parent: dict[str, list] = {}
    for r in retries:
        if r.get("parent_output_file"):
            by_parent.setdefault(r["parent_output_file"], []).append(r)

    for parent_rel, retry_recs in by_parent.items():
        parent_path = ROOT / parent_rel
        if not parent_path.exists():
            print(f"SKIP (parent missing): {parent_rel}")
            continue

        backup = parent_path.with_suffix(parent_path.suffix + ".before_merge")
        if not backup.exists():
            shutil.copy2(parent_path, backup)
            print(f"backed up parent -> {backup.name}")

        merged: dict[str, str] = load_jsonl_by_id(parent_path)
        retry_total = 0
        added = replaced = 0
        for rr in retry_recs:
            retry_path = ROOT / rr["output_file_path"]
            if not retry_path.exists():
                continue
            with open(retry_path) as f:
                for line in f:
                    line = line.rstrip("\n")
                    if not line.strip():
                        continue
                    o = json.loads(line)
                    cid = o["custom_id"]
                    retry_total += 1
                    if cid in merged:
                        # Prefer succeeded; if existing is succeeded and new isn't, keep existing
                        old_ok = get_response_status(merged[cid]) == "succeeded"
                        new_ok = get_response_status(line) == "succeeded"
                        if new_ok or not old_ok:
                            merged[cid] = line
                            replaced += 1
                    else:
                        merged[cid] = line
                        added += 1

        # Sort by request-N suffix so dataset-index-based scorers align correctly
        sorted_cids = sorted(merged.keys(), key=request_n)
        with open(parent_path, "w") as f:
            for cid in sorted_cids:
                f.write(merged[cid] + "\n")

        ok = err = 0
        for cid in sorted_cids:
            if get_response_status(merged[cid]) == "succeeded":
                ok += 1
            else:
                err += 1
        print(f"merged {len(retry_recs)} retry file(s) -> {parent_rel}")
        print(f"  retry entries={retry_total}  added={added}  replaced={replaced}  total={len(merged)}  final: {ok} succeeded / {err} other")


if __name__ == "__main__":
    main()
