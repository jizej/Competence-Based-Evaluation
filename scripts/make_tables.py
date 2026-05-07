"""Emit LaTeX tables for the all-models comparison on the pos dataset.

Produces two booktabs-style tables under tables/:
  - all_models_pos_summary.tex: per-model overall Accuracy (org/eqv), Δ, Invariance
  - all_models_pos_per_n.tex:   per-model accuracy at each N bucket (org)
  - all_models_pos_invariance_per_n.tex: per-model invariance at each N bucket

Invariance := fraction of paired (org, eqv) responses where the model gave
the SAME yes/no, computed only over pairs where both produced a parseable
yes/no.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TABLES_DIR = ROOT / "tables"
TABLES_DIR.mkdir(parents=True, exist_ok=True)

POS_ORG_DS = ROOT / "data/datasets/original_questions_pos_minN4_maxN2048_shufnames.jsonl"
POS_EQV_DS = ROOT / "data/datasets/equivalent_questions_pos_minN4_maxN2048_shufnames.jsonl"

# (display_label, source_kind, *args)
# source_kind:
#   'gpt4_scored'  -> args: (model_id,) ; reads experiments/eval_gpt_batch_request/<id>_<split>_base2_maxExp11_minExp2.jsonl
#   'gpt5_raw'     -> args: (model_id, org_output_filename, eqv_output_filename)
#   'qwen_scored'  -> args: (org_path, eqv_path)
SOURCES = [
    ("GPT-4o-mini",  "raw_pos", "gpt-4o-mini",
     "20260506-183651_batch_request_original_gpt-4o-mini_basepos_maxExpminN4_minExpmaxN2048_output.jsonl",
     "20260506-183651_batch_request_equivalent_gpt-4o-mini_basepos_maxExpminN4_minExpmaxN2048_output.jsonl"),
    ("GPT-4o",       "raw_pos", "gpt-4o",
     "20260506-170129_batch_request_original_gpt-4o_basepos_maxExpminN4_minExpmaxN2048_output.jsonl",
     "20260506-170129_batch_request_equivalent_gpt-4o_basepos_maxExpminN4_minExpmaxN2048_output.jsonl"),
    ("GPT-4.1-mini", "raw_pos", "gpt-4.1-mini",
     "20260506-183653_batch_request_original_gpt-4.1-mini_basepos_maxExpminN4_minExpmaxN2048_output.jsonl",
     "20260506-183653_batch_request_equivalent_gpt-4.1-mini_basepos_maxExpminN4_minExpmaxN2048_output.jsonl"),
    ("GPT-4.1",      "raw_pos", "gpt-4.1",
     "20260506-170127_batch_request_original_gpt-4.1_basepos_maxExpminN4_minExpmaxN2048_output.jsonl",
     "20260506-170127_batch_request_equivalent_gpt-4.1_basepos_maxExpminN4_minExpmaxN2048_output.jsonl"),
    ("GPT-5-mini",   "raw_pos", "gpt-5-mini",
     "20260505-175935_batch_request_original_gpt-5-mini_basepos_maxExpminN4_minExpmaxN2048_output.jsonl",
     "20260505-175935_batch_request_equivalent_gpt-5-mini_basepos_maxExpminN4_minExpmaxN2048_output.jsonl"),
    ("GPT-5",        "raw_pos", "gpt-5",
     "20260505-175934_batch_request_original_gpt-5_basepos_maxExpminN4_minExpmaxN2048_output.jsonl",
     "20260505-175934_batch_request_equivalent_gpt-5_basepos_maxExpminN4_minExpmaxN2048_output.jsonl"),
    ("Qwen3.5-9B",   "qwen_scored",
     "experiments/eval_qwen3.5-9b_noleak/20260505-172851_original_basepos_maxExpminN4_minExpmaxN2048.jsonl",
     "experiments/eval_qwen3.5-9b_noleak/20260505-172851_equivalent_basepos_maxExpminN4_minExpmaxN2048.jsonl"),
    ("Qwen3.5-27B",  "qwen_scored",
     "experiments/eval_qwen3.5-27b_noleak/20260506-003624_original_basepos_maxExpminN4_minExpmaxN2048.jsonl",
     "experiments/eval_qwen3.5-27b_noleak/20260506-003624_equivalent_basepos_maxExpminN4_minExpmaxN2048.jsonl"),
]

YN_RE = re.compile(r"\b(yes|no)\b", re.IGNORECASE)


def extract_yn(text: str | None) -> str | None:
    if not text:
        return None
    m = YN_RE.search(text)
    return m.group(1).lower() if m else None


def load_jsonl(path: Path) -> list[dict]:
    out = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                out.append(json.loads(line))
    return out


def load_pair(label: str, kind: str, *args) -> tuple[list[dict], list[dict]]:
    """Return (org_records, eqv_records); each record has keys:
    answer (gt), num_elements, predicted_yn (or None)."""
    if kind == "gpt4_scored":
        model_id = args[0]
        base = ROOT / "experiments/eval_gpt_batch_request"
        org_path = base / f"{model_id}_original_base2_maxExp11_minExp2.jsonl"
        eqv_path = base / f"{model_id}_equivalent_base2_maxExp11_minExp2.jsonl"
        org = load_jsonl(org_path)
        eqv = load_jsonl(eqv_path)
        for r in org + eqv:
            r["predicted_yn"] = extract_yn(r.get("model_response"))
        return org, eqv

    if kind == "raw_pos":
        _, org_fn, eqv_fn = args
        org_resp_path = ROOT / "data/batch_output" / org_fn
        eqv_resp_path = ROOT / "data/batch_output" / eqv_fn
        # Build dict[custom_id] -> predicted_yn
        def respond(p):
            d = {}
            for line in open(p):
                line = line.strip()
                if not line:
                    continue
                o = json.loads(line)
                try:
                    text = o["response"]["body"]["choices"][0]["message"]["content"]
                except (KeyError, TypeError):
                    text = None
                d[o["custom_id"]] = extract_yn(text)
            return d
        org_pred = respond(org_resp_path)
        eqv_pred = respond(eqv_resp_path)
        org_ds = load_jsonl(POS_ORG_DS)
        eqv_ds = load_jsonl(POS_EQV_DS)
        org = [{"answer": d["answer"], "num_elements": d["num_elements"],
                "predicted_yn": org_pred.get(f"request-{i}")} for i, d in enumerate(org_ds, 1)]
        eqv = [{"answer": d["answer"], "num_elements": d["num_elements"],
                "predicted_yn": eqv_pred.get(f"request-{i}")} for i, d in enumerate(eqv_ds, 1)]
        return org, eqv

    if kind == "qwen_scored":
        org_path = ROOT / args[0]
        eqv_path = ROOT / args[1]
        org = load_jsonl(org_path)
        eqv = load_jsonl(eqv_path)
        for r in org + eqv:
            r["predicted_yn"] = r.get("extracted_answer") or extract_yn(r.get("model_response"))
        return org, eqv

    raise ValueError(kind)


def metrics(org: list[dict], eqv: list[dict]) -> dict:
    """Return overall and per-N metrics."""
    def acc(items):
        return sum(1 for r in items if r["predicted_yn"] == r["answer"]) / len(items)

    def inv_pairs(o, e):
        return [(a["predicted_yn"], b["predicted_yn"]) for a, b in zip(o, e)
                if a["predicted_yn"] is not None and b["predicted_yn"] is not None]

    org_acc = acc(org)
    eqv_acc = acc(eqv)
    pairs = inv_pairs(org, eqv)
    inv = (sum(1 for a, b in pairs if a == b) / len(pairs)) if pairs else float("nan")

    by_n: dict[int, dict] = {}
    ns_set = sorted({r["num_elements"] for r in org})
    for n in ns_set:
        o_n = [r for r in org if r["num_elements"] == n]
        e_n = [r for r in eqv if r["num_elements"] == n]
        pn = inv_pairs(o_n, e_n)
        by_n[n] = {
            "org_acc": acc(o_n),
            "eqv_acc": acc(e_n),
            "inv": (sum(1 for a, b in pn if a == b) / len(pn)) if pn else float("nan"),
        }

    return {"org_acc": org_acc, "eqv_acc": eqv_acc, "delta": org_acc - eqv_acc, "inv": inv, "by_n": by_n}


def fmt_pct(x: float) -> str:
    if x != x:  # NaN
        return "--"
    return f"{x*100:.1f}"


def fmt_signed(x: float) -> str:
    if x != x:
        return "--"
    return f"{x*100:+.1f}"


def write_summary_table(rows: list[tuple[str, dict]]):
    lines = []
    lines.append(r"% Auto-generated by scripts/make_tables.py")
    lines.append(r"\begin{table}[t]")
    lines.append(r"\centering")
    lines.append(r"\caption{Per-model accuracy and invariance on the \textsc{pos} dataset (\(N\!\in\!\{4,8,\ldots,2048\}\), 4000 questions per split). \textbf{Acc.\,Org} and \textbf{Acc.\,Eqv} are accuracy on original and equivalent splits; \(\Delta\) is their difference; \textbf{Inv.} is the fraction of paired questions where the model gave the same yes/no on both phrasings (over pairs with parseable answers). All values are percentages.}")
    lines.append(r"\label{tab:all_models_pos_summary}")
    lines.append(r"\begin{tabular}{lrrrr}")
    lines.append(r"\toprule")
    lines.append(r"Model & Acc.\,Org & Acc.\,Eqv & \(\Delta\) & Inv. \\")
    lines.append(r"\midrule")
    for label, m in rows:
        lines.append(
            f"{label} & {fmt_pct(m['org_acc'])} & {fmt_pct(m['eqv_acc'])} "
            f"& {fmt_signed(m['delta'])} & {fmt_pct(m['inv'])} \\\\"
        )
    lines.append(r"\bottomrule")
    lines.append(r"\end{tabular}")
    lines.append(r"\end{table}")
    out = TABLES_DIR / "all_models_pos_summary.tex"
    out.write_text("\n".join(lines) + "\n")
    print(f"wrote {out}")


def write_per_n_table(rows: list[tuple[str, dict]], metric_key: str, caption: str, label: str, fname: str):
    ns = sorted(rows[0][1]["by_n"].keys())
    col_spec = "l" + "r" * len(ns)
    n_header = " & ".join(str(n) for n in ns)

    lines = []
    lines.append(r"% Auto-generated by scripts/make_tables.py")
    lines.append(r"\begin{table*}[t]")
    lines.append(r"\centering")
    lines.append(r"\caption{" + caption + "}")
    lines.append(r"\label{" + label + r"}")
    lines.append(r"\begin{tabular}{" + col_spec + "}")
    lines.append(r"\toprule")
    lines.append(r"Model & \multicolumn{" + str(len(ns)) + r"}{c}{\(N\)} \\")
    lines.append(r"\cmidrule(lr){2-" + str(len(ns) + 1) + "}")
    lines.append(r" & " + n_header + r" \\")
    lines.append(r"\midrule")
    for label_, m in rows:
        cells = " & ".join(fmt_pct(m["by_n"][n][metric_key]) for n in ns)
        lines.append(f"{label_} & {cells} \\\\")
    lines.append(r"\bottomrule")
    lines.append(r"\end{tabular}")
    lines.append(r"\end{table*}")
    out = TABLES_DIR / fname
    out.write_text("\n".join(lines) + "\n")
    print(f"wrote {out}")


def main():
    rows = []
    for entry in SOURCES:
        label, kind, *args = entry
        org, eqv = load_pair(label, kind, *args)
        m = metrics(org, eqv)
        rows.append((label, m))
        print(f"{label:<14}  org={fmt_pct(m['org_acc'])}  eqv={fmt_pct(m['eqv_acc'])}  Δ={fmt_signed(m['delta'])}  inv={fmt_pct(m['inv'])}")

    write_summary_table(rows)
    write_per_n_table(rows, "org_acc",
                      caption=r"Per-model accuracy on the original \textsc{pos} split, by problem size \(N\). Values are percentages.",
                      label="tab:all_models_pos_org_acc_per_n",
                      fname="all_models_pos_per_n.tex")
    write_per_n_table(rows, "inv",
                      caption=r"Per-model invariance on the \textsc{pos} dataset, by problem size \(N\). Invariance is the fraction of (original, equivalent) pairs receiving the same yes/no answer (over pairs with parseable answers). Values are percentages.",
                      label="tab:all_models_pos_invariance_per_n",
                      fname="all_models_pos_invariance_per_n.tex")


if __name__ == "__main__":
    main()
