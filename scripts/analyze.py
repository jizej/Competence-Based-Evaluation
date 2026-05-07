"""Comprehensive paired analysis of invariance benchmark experiments.

Usage:
    python analyze.py --experiments-dir experiments/eval_gpt_batch_request
    python analyze.py --all
"""

import argparse
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from invariance_bench.scoring import extract_yes_no


# ── Loading & discovery ─────────────────────────────────────────────────


def discover_experiments(base_dir: str | Path) -> list[dict]:
    """Auto-discover org/eqv file pairs under *base_dir*.

    Supports two naming conventions:
      - Timestamped:  <ts>_original_base...  / <ts>_equivalent_base...
      - Model-named:  <model>_original_base... / <model>_equivalent_base...

    Returns list of dicts with keys: org_path, eqv_path, label.
    """
    base = Path(base_dir)
    pairs = []

    # Collect all JSONL files recursively
    all_files = sorted(base.rglob("*.jsonl"))

    org_files = [f for f in all_files if "_original_" in f.name]
    eqv_files = [f for f in all_files if "_equivalent_" in f.name]

    for org in org_files:
        # Build expected eqv name
        eqv_name = org.name.replace("_original_", "_equivalent_")
        eqv_candidates = [f for f in eqv_files if f.name == eqv_name and f.parent == org.parent]
        if eqv_candidates:
            label = org.parent.name + "/" + org.name.split("_original_")[0]
            pairs.append({
                "org_path": org,
                "eqv_path": eqv_candidates[0],
                "label": label,
            })

    return pairs


def load_experiment_pair(org_path: str | Path, eqv_path: str | Path) -> pd.DataFrame:
    """Load an org/eqv pair, re-score from model_response, align by index.

    Returns a DataFrame with columns:
        org_response, eqv_response, org_extracted, eqv_extracted,
        answer, is_fwd, num_elements,
        org_correct, eqv_correct,
        pair_agree, both_correct, org_right_eqv_wrong, org_wrong_eqv_right
    """
    org_records = [json.loads(line) for line in Path(org_path).read_text().splitlines() if line.strip()]
    eqv_records = [json.loads(line) for line in Path(eqv_path).read_text().splitlines() if line.strip()]

    assert len(org_records) == len(eqv_records), (
        f"Mismatched lengths: org={len(org_records)}, eqv={len(eqv_records)}"
    )

    rows = []
    for o, e in zip(org_records, eqv_records):
        org_ext = extract_yes_no(o["model_response"])
        eqv_ext = extract_yes_no(e["model_response"])
        answer = o["answer"]
        org_correct = (org_ext == answer) if org_ext else None
        eqv_correct = (eqv_ext == answer) if eqv_ext else None

        rows.append({
            "org_response": o["model_response"],
            "eqv_response": e["model_response"],
            "org_extracted": org_ext,
            "eqv_extracted": eqv_ext,
            "answer": answer,
            "is_fwd": o["is_fwd"],
            "num_elements": o["num_elements"],
            "org_correct": org_correct,
            "eqv_correct": eqv_correct,
        })

    df = pd.DataFrame(rows)

    # Derived columns (only where both are parseable)
    both_parsed = df["org_extracted"].notna() & df["eqv_extracted"].notna()
    df["pair_agree"] = np.where(both_parsed, df["org_extracted"] == df["eqv_extracted"], None)
    df["both_correct"] = np.where(both_parsed, df["org_correct"] & df["eqv_correct"], None)
    df["org_right_eqv_wrong"] = np.where(
        both_parsed, df["org_correct"].astype(bool) & ~df["eqv_correct"].astype(bool), None
    )
    df["org_wrong_eqv_right"] = np.where(
        both_parsed, ~df["org_correct"].astype(bool) & df["eqv_correct"].astype(bool), None
    )

    return df


# ── Statistical helpers ─────────────────────────────────────────────────


def bootstrap_ci(values, stat_fn=np.mean, n_boot: int = 10000, ci: float = 0.95, seed: int = 42):
    """Bootstrap confidence interval for stat_fn applied to values.

    Returns (estimate, lower, upper).
    """
    rng = np.random.default_rng(seed)
    arr = np.asarray(values, dtype=float)
    arr = arr[~np.isnan(arr)]
    if len(arr) == 0:
        return np.nan, np.nan, np.nan
    estimate = float(stat_fn(arr))
    boot_stats = np.array([
        stat_fn(rng.choice(arr, size=len(arr), replace=True))
        for _ in range(n_boot)
    ])
    alpha = (1 - ci) / 2
    lower, upper = np.quantile(boot_stats, [alpha, 1 - alpha])
    return estimate, float(lower), float(upper)


def mcnemar_test(df: pd.DataFrame) -> dict:
    """McNemar's test on org_correct vs eqv_correct.

    Uses exact binomial when discordant pairs < 25, chi-squared otherwise.
    Returns dict with b, c, test_type, statistic, p_value.
    """
    parseable = df.dropna(subset=["org_correct", "eqv_correct"])
    b = int(((parseable["org_correct"] == True) & (parseable["eqv_correct"] == False)).sum())
    c = int(((parseable["org_correct"] == False) & (parseable["eqv_correct"] == True)).sum())

    if b + c == 0:
        return {"b": b, "c": c, "test_type": "n/a", "statistic": np.nan, "p_value": np.nan}

    if b + c < 25:
        # Exact binomial test
        p_value = float(stats.binomtest(b, b + c, 0.5).pvalue)
        return {"b": b, "c": c, "test_type": "exact_binomial", "statistic": np.nan, "p_value": p_value}
    else:
        # Chi-squared with continuity correction
        chi2 = (abs(b - c) - 1) ** 2 / (b + c)
        p_value = float(1 - stats.chi2.cdf(chi2, df=1))
        return {"b": b, "c": c, "test_type": "chi_squared", "statistic": float(chi2), "p_value": p_value}


# ── Metric computation ──────────────────────────────────────────────────


def compute_all_metrics(df: pd.DataFrame) -> dict:
    """Compute all metrics for a loaded experiment pair."""
    parseable = df.dropna(subset=["org_extracted", "eqv_extracted"])
    n_total = len(df)
    n_parseable = len(parseable)
    n_unparseable = n_total - n_parseable

    metrics = {
        "n_total": n_total,
        "n_parseable": n_parseable,
        "n_unparseable": n_unparseable,
    }

    if n_parseable == 0:
        return metrics

    # ── Accuracy ────────────────────────────────────
    org_acc = parseable["org_correct"].astype(float)
    eqv_acc = parseable["eqv_correct"].astype(float)

    metrics["org_accuracy"] = bootstrap_ci(org_acc)
    metrics["eqv_accuracy"] = bootstrap_ci(eqv_acc)

    # ── Paired agreement ────────────────────────────
    agree = parseable["pair_agree"].astype(float)
    metrics["paired_agreement"] = bootstrap_ci(agree)

    # ── Conditional accuracy ────────────────────────
    org_right = parseable[parseable["org_correct"] == True]
    org_wrong = parseable[parseable["org_correct"] == False]

    if len(org_right) > 0:
        metrics["p_eqv_correct_given_org_correct"] = bootstrap_ci(
            org_right["eqv_correct"].astype(float)
        )
    else:
        metrics["p_eqv_correct_given_org_correct"] = (np.nan, np.nan, np.nan)

    if len(org_wrong) > 0:
        metrics["p_eqv_correct_given_org_wrong"] = bootstrap_ci(
            org_wrong["eqv_correct"].astype(float)
        )
    else:
        metrics["p_eqv_correct_given_org_wrong"] = (np.nan, np.nan, np.nan)

    # ── McNemar's test ──────────────────────────────
    metrics["mcnemar_overall"] = mcnemar_test(parseable)

    # ── McNemar per num_elements ────────────────────
    mcnemar_by_n = {}
    for n, grp in parseable.groupby("num_elements"):
        mcnemar_by_n[int(n)] = mcnemar_test(grp)
    metrics["mcnemar_by_num_elements"] = mcnemar_by_n

    # ── Accuracy by num_elements ────────────────────
    acc_by_n = {}
    for n, grp in parseable.groupby("num_elements"):
        acc_by_n[int(n)] = {
            "n": len(grp),
            "org_accuracy": bootstrap_ci(grp["org_correct"].astype(float)),
            "eqv_accuracy": bootstrap_ci(grp["eqv_correct"].astype(float)),
            "paired_agreement": bootstrap_ci(grp["pair_agree"].astype(float)),
        }
    metrics["by_num_elements"] = acc_by_n

    # ── Accuracy by is_fwd × answer ─────────────────
    acc_by_fwd_ans = {}
    for (fwd, ans), grp in parseable.groupby(["is_fwd", "answer"]):
        key = f"is_fwd={fwd}_answer={ans}"
        acc_by_fwd_ans[key] = {
            "n": len(grp),
            "org_accuracy": bootstrap_ci(grp["org_correct"].astype(float)),
            "eqv_accuracy": bootstrap_ci(grp["eqv_correct"].astype(float)),
            "paired_agreement": bootstrap_ci(grp["pair_agree"].astype(float)),
        }
    metrics["by_is_fwd_answer"] = acc_by_fwd_ans

    return metrics


# ── Printing ────────────────────────────────────────────────────────────


def _fmt_ci(tup):
    """Format (est, lo, hi) as 'est [lo, hi]'."""
    if tup is None or np.isnan(tup[0]):
        return "n/a"
    return f"{tup[0]:.4f} [{tup[1]:.4f}, {tup[2]:.4f}]"


def print_metrics(metrics: dict, label: str = ""):
    """Pretty-print all computed metrics."""
    print(f"\n{'='*70}")
    if label:
        print(f"  {label}")
        print(f"{'='*70}")

    print(f"  Total pairs: {metrics['n_total']}  |  Parseable: {metrics['n_parseable']}  |  Unparseable: {metrics['n_unparseable']}")

    if metrics["n_parseable"] == 0:
        print("  No parseable responses — skipping.\n")
        return

    print(f"\n  ── Overall Accuracy (95% CI) ──")
    print(f"    Original:   {_fmt_ci(metrics['org_accuracy'])}")
    print(f"    Equivalent: {_fmt_ci(metrics['eqv_accuracy'])}")

    print(f"\n  ── Paired Agreement ──")
    print(f"    Agreement rate: {_fmt_ci(metrics['paired_agreement'])}")

    print(f"\n  ── Conditional Accuracy ──")
    print(f"    P(eqv correct | org correct): {_fmt_ci(metrics['p_eqv_correct_given_org_correct'])}")
    print(f"    P(eqv correct | org wrong):   {_fmt_ci(metrics['p_eqv_correct_given_org_wrong'])}")

    print(f"\n  ── McNemar's Test (overall) ──")
    mc = metrics["mcnemar_overall"]
    print(f"    Discordant: b={mc['b']} (org right, eqv wrong)  c={mc['c']} (org wrong, eqv right)")
    print(f"    Test: {mc['test_type']}  p={mc['p_value']:.4g}" if not np.isnan(mc['p_value']) else f"    Test: {mc['test_type']}")

    print(f"\n  ── Accuracy by num_elements ──")
    print(f"    {'n':>6}  {'count':>5}  {'org_acc':>22}  {'eqv_acc':>22}  {'agreement':>22}")
    for n in sorted(metrics["by_num_elements"]):
        d = metrics["by_num_elements"][n]
        print(f"    {n:>6}  {d['n']:>5}  {_fmt_ci(d['org_accuracy']):>22}  {_fmt_ci(d['eqv_accuracy']):>22}  {_fmt_ci(d['paired_agreement']):>22}")

    print(f"\n  ── McNemar by num_elements ──")
    for n in sorted(metrics["mcnemar_by_num_elements"]):
        mc_n = metrics["mcnemar_by_num_elements"][n]
        p_str = f"p={mc_n['p_value']:.4g}" if not np.isnan(mc_n['p_value']) else "n/a"
        print(f"    n={n:>6}: b={mc_n['b']} c={mc_n['c']} {mc_n['test_type']} {p_str}")

    print(f"\n  ── Accuracy by is_fwd × answer ──")
    for key in sorted(metrics["by_is_fwd_answer"]):
        d = metrics["by_is_fwd_answer"][key]
        print(f"    {key}: n={d['n']}  org={_fmt_ci(d['org_accuracy'])}  eqv={_fmt_ci(d['eqv_accuracy'])}  agree={_fmt_ci(d['paired_agreement'])}")

    print()


# ── CLI ──────────────────────────────────────────────────────────────────


def main():
    parser = argparse.ArgumentParser(description="Paired analysis of invariance benchmark experiments")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--experiments-dir", type=str, help="Directory containing org/eqv result pairs")
    group.add_argument("--all", action="store_true", help="Analyze all experiments under experiments/")
    parser.add_argument("--n-boot", type=int, default=10000, help="Number of bootstrap samples")
    args = parser.parse_args()

    if args.all:
        base = Path("experiments")
    else:
        base = Path(args.experiments_dir)

    pairs = discover_experiments(base)
    if not pairs:
        print(f"No experiment pairs found under {base}")
        return

    print(f"Found {len(pairs)} experiment pair(s) under {base}")

    for pair in pairs:
        df = load_experiment_pair(pair["org_path"], pair["eqv_path"])
        metrics = compute_all_metrics(df)
        print_metrics(metrics, label=pair["label"])


if __name__ == "__main__":
    main()
