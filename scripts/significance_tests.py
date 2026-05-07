"""Significance tests on the org/eqv accuracy gap for each model.

For each model we have 4000 paired observations (org_i, eqv_i) on the same
logical question. The natural test for whether the org-eqv accuracy gap
differs from zero is McNemar's test on the discordant cells:

      org_correct=T  org_correct=F
eqv_correct=T   a              c
eqv_correct=F   b              d

  H0: P(org=T, eqv=F) == P(org=F, eqv=T)   (i.e. b == c)
  Test stat: chi2 = (|b-c|-1)^2 / (b+c) under continuity correction.

We also report a 95% paired-bootstrap CI on the gap, plus Holm-Bonferroni
adjusted p-values across the 8 models. Outputs a LaTeX table.

Per-N variants of McNemar are also reported in a wide table to show where
the gap is concentrated.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parent.parent
TABLES_DIR = ROOT / "tables"
TABLES_DIR.mkdir(parents=True, exist_ok=True)

POS_ORG_DS = ROOT / "data/datasets/original_questions_pos_minN4_maxN2048_shufnames.jsonl"
POS_EQV_DS = ROOT / "data/datasets/equivalent_questions_pos_minN4_maxN2048_shufnames.jsonl"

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


def extract_yn(t):
    if not t:
        return None
    m = YN_RE.search(t)
    return m.group(1).lower() if m else None


def load_jsonl(p: Path):
    out = []
    with open(p) as f:
        for line in f:
            line = line.strip()
            if line:
                out.append(json.loads(line))
    return out


def load_pair(label, kind, *args):
    """Returns ndarray of shape (N,2) bool: [:,0]=org_correct, [:,1]=eqv_correct,
    plus ndarray of N values."""
    if kind == "gpt4_scored":
        mid = args[0]
        base = ROOT / "experiments/eval_gpt_batch_request"
        org = load_jsonl(base / f"{mid}_original_base2_maxExp11_minExp2.jsonl")
        eqv = load_jsonl(base / f"{mid}_equivalent_base2_maxExp11_minExp2.jsonl")
        org_corr = np.array([extract_yn(r.get("model_response")) == r["answer"].lower() for r in org])
        eqv_corr = np.array([extract_yn(r.get("model_response")) == r["answer"].lower() for r in eqv])
        ns = np.array([r["num_elements"] for r in org])
    elif kind == "raw_pos":
        _, org_fn, eqv_fn = args
        org_pred = {}
        for line in open(ROOT / "data/batch_output" / org_fn):
            line = line.strip()
            if line:
                o = json.loads(line)
                try:
                    text = o["response"]["body"]["choices"][0]["message"]["content"]
                except Exception:
                    text = None
                org_pred[o["custom_id"]] = extract_yn(text)
        eqv_pred = {}
        for line in open(ROOT / "data/batch_output" / eqv_fn):
            line = line.strip()
            if line:
                o = json.loads(line)
                try:
                    text = o["response"]["body"]["choices"][0]["message"]["content"]
                except Exception:
                    text = None
                eqv_pred[o["custom_id"]] = extract_yn(text)
        org_ds = load_jsonl(POS_ORG_DS)
        eqv_ds = load_jsonl(POS_EQV_DS)
        org_corr = np.array([org_pred.get(f"request-{i}") == d["answer"]
                             for i, d in enumerate(org_ds, 1)])
        eqv_corr = np.array([eqv_pred.get(f"request-{i}") == d["answer"]
                             for i, d in enumerate(eqv_ds, 1)])
        ns = np.array([d["num_elements"] for d in org_ds])
    elif kind == "qwen_scored":
        org = load_jsonl(ROOT / args[0])
        eqv = load_jsonl(ROOT / args[1])
        org_corr = np.array([(r.get("extracted_answer") or extract_yn(r.get("model_response"))) == r["answer"] for r in org])
        eqv_corr = np.array([(r.get("extracted_answer") or extract_yn(r.get("model_response"))) == r["answer"] for r in eqv])
        ns = np.array([r["num_elements"] for r in org])
    else:
        raise ValueError(kind)
    return np.column_stack([org_corr.astype(bool), eqv_corr.astype(bool)]), ns


def mcnemar(b: int, c: int):
    """Returns (chi2_with_continuity_correction, p_value, test_used).

    Uses exact binomial when b+c <= 25, otherwise continuity-corrected chi2.
    """
    n = b + c
    if n == 0:
        return 0.0, 1.0, "trivial"
    if n <= 25:
        # Exact: 2-sided binomial test on min(b,c) ~ Bin(n, 0.5)
        p = stats.binomtest(min(b, c), n, p=0.5, alternative="two-sided").pvalue
        # Compute chi2 anyway for reporting
        chi2 = (abs(b - c) - 1) ** 2 / n if n > 0 else 0.0
        return chi2, float(p), "exact"
    chi2 = (abs(b - c) - 1) ** 2 / n
    p = 1.0 - stats.chi2.cdf(chi2, df=1)
    return float(chi2), float(p), "asymptotic"


def gap_bootstrap_ci(pairs: np.ndarray, B: int = 10000, alpha: float = 0.05, seed: int = 0):
    """95% percentile bootstrap CI on org_acc - eqv_acc."""
    rng = np.random.default_rng(seed)
    n = len(pairs)
    idx = rng.integers(0, n, size=(B, n))
    org = pairs[:, 0][idx].mean(axis=1)
    eqv = pairs[:, 1][idx].mean(axis=1)
    gaps = org - eqv
    lo = np.quantile(gaps, alpha / 2)
    hi = np.quantile(gaps, 1 - alpha / 2)
    return float(lo), float(hi)


def holm(pvals: list[float]) -> list[float]:
    m = len(pvals)
    order = sorted(range(m), key=lambda i: pvals[i])
    adj = [0.0] * m
    running_max = 0.0
    for rank, i in enumerate(order):
        adj_i = (m - rank) * pvals[i]
        running_max = max(running_max, adj_i)
        adj[i] = min(running_max, 1.0)
    return adj


def per_model_table(rows):
    # Build LaTeX
    lines = [
        r"% Auto-generated by scripts/significance_tests.py",
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{McNemar's test on the original/equivalent accuracy gap, per model on the \textsc{pos} dataset (\(N=4000\) paired questions). \(b\) is the number of pairs with org correct and eqv wrong; \(c\) is the reverse. Gap = (org\_acc \(-\) eqv\_acc), with 95\% paired-bootstrap CI (\(B=10000\)). \(p_{\text{McNemar}}\) uses the continuity-corrected \(\chi^2\) statistic; \(p_{\text{Holm}}\) is the Holm-Bonferroni adjusted \(p\) across the 8 models.}",
        r"\label{tab:all_models_pos_mcnemar}",
        r"\begin{tabular}{lrrrrrrr}",
        r"\toprule",
        r"Model & \(b\) & \(c\) & Gap & 95\% CI & \(\chi^2\) & \(p_{\text{McNemar}}\) & \(p_{\text{Holm}}\) \\",
        r"\midrule",
    ]
    for r in rows:
        ci = f"[{r['ci_lo']*100:+.1f}, {r['ci_hi']*100:+.1f}]"
        p_disp = f"{r['p']:.2g}" if r['p'] >= 1e-3 else r"\textless\,0.001"
        ph_disp = f"{r['p_holm']:.2g}" if r['p_holm'] >= 1e-3 else r"\textless\,0.001"
        lines.append(
            f"{r['label']} & {r['b']} & {r['c']} & {r['gap']*100:+.1f} & "
            f"{ci} & {r['chi2']:.1f} & {p_disp} & {ph_disp} \\\\"
        )
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]
    out = TABLES_DIR / "all_models_pos_mcnemar.tex"
    out.write_text("\n".join(lines))
    print(f"wrote {out}")


def sig_cell(b_minus_c: int, p: float) -> str:
    r"""LaTeX cell with `\cellcolor{...}` encoding direction (sign of b-c) and
    significance (intensity from p). Requires `\usepackage[table]{xcolor}`."""
    if p < 0.001:
        intensity = 40
    elif p < 0.01:
        intensity = 25
    elif p < 0.05:
        intensity = 12
    else:
        intensity = 0
    text = f"{b_minus_c:+d}"
    if intensity == 0 or b_minus_c == 0:
        return text
    hue = "red" if b_minus_c > 0 else "blue"
    return rf"\cellcolor{{{hue}!{intensity}}}{text}"


def per_n_table(per_n_rows, ns):
    n_cols = len(ns)
    lines = [
        r"% Auto-generated by scripts/significance_tests.py",
        r"% Requires: \usepackage[table]{xcolor} in the document preamble.",
        r"\begin{table*}[t]",
        r"\centering",
        r"\caption{Per-model McNemar's test on the org/eqv gap, broken out by problem size \(N\). Each cell shows \(b\!-\!c\) (pairs flipped org-right/eqv-wrong minus the reverse). Cell color encodes direction and significance: \colorbox{red!40}{\strut~red~} = org\(>\)eqv (model degrades on rephrasing), \colorbox{blue!40}{\strut~blue~} = eqv\(>\)org; shade intensifies with smaller \(p\) (light \(p<0.05\), medium \(p<0.01\), dark \(p<0.001\); McNemar continuity-corrected, exact for \(b\!+\!c\!\le\!25\)). Uncolored cells are not significant at \(p<0.05\). Each row is independent (no multiplicity correction within a row).}",
        r"\label{tab:all_models_pos_mcnemar_per_n}",
        r"\begin{tabular}{l" + "r" * n_cols + "}",
        r"\toprule",
        r"Model & \multicolumn{" + str(n_cols) + r"}{c}{\(N\)} \\",
        r"\cmidrule(lr){2-" + str(n_cols + 1) + "}",
        r" & " + " & ".join(str(n) for n in ns) + r" \\",
        r"\midrule",
    ]
    for r in per_n_rows:
        cells = [sig_cell(d["b"] - d["c"], d["p"]) for d in (r["per_n"][n] for n in ns)]
        lines.append(f"{r['label']} & " + " & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table*}", ""]
    out = TABLES_DIR / "all_models_pos_mcnemar_per_n.tex"
    out.write_text("\n".join(lines))
    print(f"wrote {out}")


def main():
    results = []
    for entry in SOURCES:
        label, kind, *args = entry
        pairs, ns = load_pair(label, kind, *args)
        a = int(np.sum(pairs[:, 0] & pairs[:, 1]))
        b = int(np.sum(pairs[:, 0] & ~pairs[:, 1]))
        c = int(np.sum(~pairs[:, 0] & pairs[:, 1]))
        d_ = int(np.sum(~pairs[:, 0] & ~pairs[:, 1]))
        N = len(pairs)
        gap = (b - c) / N
        chi2, p, kind_test = mcnemar(b, c)
        ci_lo, ci_hi = gap_bootstrap_ci(pairs)

        # Per-N
        per_n = {}
        for n in sorted(set(ns.tolist())):
            mask = ns == n
            sub = pairs[mask]
            b_n = int(np.sum(sub[:, 0] & ~sub[:, 1]))
            c_n = int(np.sum(~sub[:, 0] & sub[:, 1]))
            chi2_n, p_n, _ = mcnemar(b_n, c_n)
            per_n[int(n)] = {"b": b_n, "c": c_n, "chi2": chi2_n, "p": p_n}

        results.append({
            "label": label, "N": N, "a": a, "b": b, "c": c, "d": d_,
            "gap": gap, "ci_lo": ci_lo, "ci_hi": ci_hi,
            "chi2": chi2, "p": p, "test": kind_test, "per_n": per_n,
        })

    # Holm-Bonferroni adjustment across the 8 overall p-values
    pvals = [r["p"] for r in results]
    p_holm = holm(pvals)
    for r, ph in zip(results, p_holm):
        r["p_holm"] = ph

    # Print summary
    print(f"{'Model':<14} {'b':>4} {'c':>4} {'gap%':>8} {'95% CI':>20} {'chi2':>7} {'p':>10} {'p_holm':>10}")
    for r in results:
        ci_str = f"[{r['ci_lo']*100:+.1f},{r['ci_hi']*100:+.1f}]"
        p_str = f"{r['p']:.3g}"
        ph_str = f"{r['p_holm']:.3g}"
        print(f"{r['label']:<14} {r['b']:>4} {r['c']:>4} {r['gap']*100:>+7.1f}% {ci_str:>20} "
              f"{r['chi2']:>7.1f} {p_str:>10} {ph_str:>10}  ({r['test']})")

    per_model_table(results)
    ns_sorted = sorted(results[0]["per_n"].keys())
    per_n_table(results, ns_sorted)


if __name__ == "__main__":
    main()
