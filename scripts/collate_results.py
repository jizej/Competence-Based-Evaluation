"""Collate batch outputs into accuracy + invariance metrics per (model, dataset).

Reads parent output files in data/batch_output/, pairs them with their
ground-truth datasets, and prints:
  - org accuracy, eqv accuracy
  - invariance: among pairs where both org and eqv produced a parseable
    yes/no, % of pairs where the model gave the SAME answer
  - per-N breakdown of accuracy and invariance
"""
from __future__ import annotations

import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

DATASETS = {
    "pos": {
        "org": "data/datasets/original_questions_pos_minN4_maxN2048_shufnames.jsonl",
        "eqv": "data/datasets/equivalent_questions_pos_minN4_maxN2048_shufnames.jsonl",
    },
    "depth": {
        "org": "data/datasets/original_questions_depth_minN4_maxN64_shufnames.jsonl",
        "eqv": "data/datasets/equivalent_questions_depth_minN4_maxN64_shufnames.jsonl",
    },
}

MODELS = [
    ("gpt-5", "openai", {
        "pos": ("20260505-175934_batch_request_original_gpt-5_basepos_maxExpminN4_minExpmaxN2048_output.jsonl",
                "20260505-175934_batch_request_equivalent_gpt-5_basepos_maxExpminN4_minExpmaxN2048_output.jsonl"),
        "depth": ("20260505-175935_batch_request_original_gpt-5_basedepth_maxExpminN4_minExpmaxN64_output.jsonl",
                  "20260505-175935_batch_request_equivalent_gpt-5_basedepth_maxExpminN4_minExpmaxN64_output.jsonl"),
    }),
    ("gpt-5-mini", "openai", {
        "pos": ("20260505-175935_batch_request_original_gpt-5-mini_basepos_maxExpminN4_minExpmaxN2048_output.jsonl",
                "20260505-175935_batch_request_equivalent_gpt-5-mini_basepos_maxExpminN4_minExpmaxN2048_output.jsonl"),
        "depth": ("20260505-175936_batch_request_original_gpt-5-mini_basedepth_maxExpminN4_minExpmaxN64_output.jsonl",
                  "20260505-175936_batch_request_equivalent_gpt-5-mini_basedepth_maxExpminN4_minExpmaxN64_output.jsonl"),
    }),
    ("claude-opus-4-7", "anthropic", {
        "pos": ("20260505-175937_anthropic_request_original_claude-opus-4-7_original_questions_pos_minN4_maxN2048_shufnames_output.jsonl",
                "20260505-175937_anthropic_request_equivalent_claude-opus-4-7_equivalent_questions_pos_minN4_maxN2048_shufnames_output.jsonl"),
        "depth": ("20260505-175938_anthropic_request_original_claude-opus-4-7_original_questions_depth_minN4_maxN64_shufnames_output.jsonl",
                  "20260505-175938_anthropic_request_equivalent_claude-opus-4-7_equivalent_questions_depth_minN4_maxN64_shufnames_output.jsonl"),
    }),
    ("claude-sonnet-4-6", "anthropic", {
        "pos": ("20260505-175939_anthropic_request_original_claude-sonnet-4-6_original_questions_pos_minN4_maxN2048_shufnames_output.jsonl",
                "20260505-175939_anthropic_request_equivalent_claude-sonnet-4-6_equivalent_questions_pos_minN4_maxN2048_shufnames_output.jsonl"),
        "depth": ("20260505-175940_anthropic_request_original_claude-sonnet-4-6_original_questions_depth_minN4_maxN64_shufnames_output.jsonl",
                  "20260505-175940_anthropic_request_equivalent_claude-sonnet-4-6_equivalent_questions_depth_minN4_maxN64_shufnames_output.jsonl"),
    }),
]


YES_NO = re.compile(r"\b(yes|no)\b", re.IGNORECASE)


def request_n(custom_id: str) -> int:
    try:
        return int(custom_id.split("-", 1)[1])
    except (IndexError, ValueError):
        return 1 << 30


def extract_response(line: str, provider: str) -> str | None:
    o = json.loads(line)
    if provider == "openai":
        try:
            text = o["response"]["body"]["choices"][0]["message"]["content"]
        except (KeyError, TypeError):
            return None
    else:  # anthropic
        res = o.get("result", {})
        if res.get("type") != "succeeded":
            return None
        blocks = res.get("message", {}).get("content", []) or []
        text = "".join(b.get("text", "") for b in blocks if b.get("type") == "text")
    return text or None


def extract_yes_no(text: str | None) -> str | None:
    if not text:
        return None
    m = YES_NO.search(text.strip().lower())
    return m.group(1) if m else None


def load_responses(path: Path, provider: str, expected_n: int) -> list[str | None]:
    """Return responses ordered by request-N suffix; pad with None up to expected_n."""
    by_id = {}
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            o = json.loads(line)
            by_id[o["custom_id"]] = extract_response(line, provider)
    out = []
    for i in range(1, expected_n + 1):
        out.append(by_id.get(f"request-{i}"))
    return out


def load_dataset(path: Path) -> list[dict]:
    out = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                out.append(json.loads(line))
    return out


def per_n(values: list, ns: list[int]) -> dict[int, list]:
    bins: dict[int, list] = {}
    for v, n in zip(values, ns):
        bins.setdefault(n, []).append(v)
    return bins


def main():
    # Header: parse-rate, conditional-acc (acc among parsed), and invariance
    print(f"{'model':<22} {'dataset':<6} {'N':>5}  {'org_par%':>8} {'eqv_par%':>8}  {'org_acc':>8}  {'eqv_acc':>8}  {'org_acc|p':>9}  {'eqv_acc|p':>9}  {'inv|p':>8}")
    print("-" * 110)

    for model_name, provider, files in MODELS:
        for ds_name, (org_fn, eqv_fn) in files.items():
            org_path = ROOT / "data/batch_output" / org_fn
            eqv_path = ROOT / "data/batch_output" / eqv_fn
            org_ds = load_dataset(ROOT / DATASETS[ds_name]["org"])
            n_total = len(org_ds)

            if not org_path.exists() or not eqv_path.exists():
                print(f"{model_name:<22} {ds_name:<6}  --   missing files")
                continue

            org_resp = load_responses(org_path, provider, n_total)
            eqv_resp = load_responses(eqv_path, provider, n_total)
            org_yn = [extract_yes_no(r) for r in org_resp]
            eqv_yn = [extract_yes_no(r) for r in eqv_resp]
            ground = [d["answer"] for d in org_ds]
            ns = [d["num_elements"] for d in org_ds]

            def metrics(idxs):
                """Return (org_par%, eqv_par%, org_acc, eqv_acc, org_acc|p, eqv_acc|p, inv|p) over idxs."""
                org_p = sum(1 for i in idxs if org_yn[i])
                eqv_p = sum(1 for i in idxs if eqv_yn[i])
                org_c = sum(1 for i in idxs if org_yn[i] == ground[i])
                eqv_c = sum(1 for i in idxs if eqv_yn[i] == ground[i])
                org_cp = sum(1 for i in idxs if org_yn[i] and org_yn[i] == ground[i])
                eqv_cp = sum(1 for i in idxs if eqv_yn[i] and eqv_yn[i] == ground[i])
                pairs = [(org_yn[i], eqv_yn[i]) for i in idxs if org_yn[i] and eqv_yn[i]]
                inv = (sum(1 for o, e in pairs if o == e) / len(pairs)) if pairs else float("nan")
                n = len(idxs)
                return (
                    org_p / n if n else 0.0,
                    eqv_p / n if n else 0.0,
                    org_c / n if n else 0.0,
                    eqv_c / n if n else 0.0,
                    org_cp / org_p if org_p else float("nan"),
                    eqv_cp / eqv_p if eqv_p else float("nan"),
                    inv,
                )

            all_idxs = list(range(n_total))
            m = metrics(all_idxs)
            print(f"{model_name:<22} {ds_name:<6} {'all':>5}  {m[0]:>8.2%} {m[1]:>8.2%}  {m[2]:>8.4f}  {m[3]:>8.4f}  {m[4]:>9.4f}  {m[5]:>9.4f}  {m[6]:>8.4f}")

            buckets: dict[int, list[int]] = {}
            for i, n in enumerate(ns):
                buckets.setdefault(n, []).append(i)
            for n in sorted(buckets.keys()):
                m = metrics(buckets[n])
                print(f"{'':<22} {'':<6} {n:>5}  {m[0]:>8.2%} {m[1]:>8.2%}  {m[2]:>8.4f}  {m[3]:>8.4f}  {m[4]:>9.4f}  {m[5]:>9.4f}  {m[6]:>8.4f}")
            print()


if __name__ == "__main__":
    main()
