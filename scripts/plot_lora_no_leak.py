"""Plot baseline-vs-LoRA invariance figures on the no-leak held-out evals.

Reproduces the figure style used in notebooks/visualize_results.ipynb but
compares Qwen3.5-9B baseline against the LoRA fine-tune for each of the two
held-out relations (pos and depth). Saves to figures/qwen_lora/ by default.

Run from repo root:
    .venv-train/bin/python scripts/plot_lora_no_leak.py
    .venv-train/bin/python scripts/plot_lora_no_leak.py --exclude-leak
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.lines import Line2D


# ---- Paper-quality matplotlib defaults ---------------------------------
plt.rcParams.update({
    "figure.dpi": 150,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.02,
    "font.family": "serif",
    "font.serif": ["DejaVu Serif", "Times New Roman", "Times"],
    "mathtext.fontset": "dejavuserif",
    "font.size": 9,
    "axes.titlesize": 9,
    "axes.labelsize": 9,
    "axes.linewidth": 0.8,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "legend.fontsize": 8,
    "legend.frameon": False,
    "lines.linewidth": 1.4,
    "lines.markersize": 4.5,
    "axes.grid": True,
    "grid.alpha": 0.35,
    "grid.linewidth": 0.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
})

REPO = Path(__file__).resolve().parents[1]

# Eval files (no-leak, shufnames). The LoRA cells use the with-leak-trained
# checkpoint at experiments/finetune_qwen3.5-9b_lora; the no-leak retrain is
# still running and will be plotted separately when ready.
# Four models on the no-leak (shufnames) held-out evals:
#   - 9B baseline                  -> experiments/eval_qwen3.5-9b_noleak
#   - 9B LoRA trained on with-leak -> experiments/eval_qwen3.5-9b-lora_noleak
#   - 9B LoRA retrained on no-leak -> experiments/eval_qwen3.5-9b-lora-retrained_noleak
#   - 27B baseline                 -> experiments/eval_qwen3.5-27b_noleak
EVAL_FILES = {
    "pos": {
        "Qwen3.5-9B": {
            "Original":   REPO / "experiments/eval_qwen3.5-9b_noleak/20260505-172851_original_basepos_maxExpminN4_minExpmaxN2048.jsonl",
            "Equivalent": REPO / "experiments/eval_qwen3.5-9b_noleak/20260505-172851_equivalent_basepos_maxExpminN4_minExpmaxN2048.jsonl",
        },
        "Qwen3.5-9B+LoRA(leak)": {
            "Original":   REPO / "experiments/eval_qwen3.5-9b-lora_noleak/20260505-172852_original_basepos_maxExpminN4_minExpmaxN2048.jsonl",
            "Equivalent": REPO / "experiments/eval_qwen3.5-9b-lora_noleak/20260505-172852_equivalent_basepos_maxExpminN4_minExpmaxN2048.jsonl",
        },
        "Qwen3.5-9B+LoRA(no-leak)": {
            "Original":   REPO / "experiments/eval_qwen3.5-9b-lora-retrained_noleak/20260505-222347_original_basepos_maxExpminN4_minExpmaxN2048.jsonl",
            "Equivalent": REPO / "experiments/eval_qwen3.5-9b-lora-retrained_noleak/20260505-222347_equivalent_basepos_maxExpminN4_minExpmaxN2048.jsonl",
        },
    },
    "depth": {
        "Qwen3.5-9B": {
            "Original":   REPO / "experiments/eval_qwen3.5-9b_noleak/20260505-172851_original_basedepth_maxExpminN4_minExpmaxN64.jsonl",
            "Equivalent": REPO / "experiments/eval_qwen3.5-9b_noleak/20260505-172851_equivalent_basedepth_maxExpminN4_minExpmaxN64.jsonl",
        },
        "Qwen3.5-9B+LoRA(leak)": {
            "Original":   REPO / "experiments/eval_qwen3.5-9b-lora_noleak/20260505-173126_original_basedepth_maxExpminN4_minExpmaxN64.jsonl",
            "Equivalent": REPO / "experiments/eval_qwen3.5-9b-lora_noleak/20260505-173126_equivalent_basedepth_maxExpminN4_minExpmaxN64.jsonl",
        },
        "Qwen3.5-9B+LoRA(no-leak)": {
            "Original":   REPO / "experiments/eval_qwen3.5-9b-lora-retrained_noleak/20260505-222347_original_basedepth_maxExpminN4_minExpmaxN64.jsonl",
            "Equivalent": REPO / "experiments/eval_qwen3.5-9b-lora-retrained_noleak/20260505-222347_equivalent_basedepth_maxExpminN4_minExpmaxN64.jsonl",
        },
    },
}

MODEL_ORDER = [
    "Qwen3.5-9B",
    "Qwen3.5-9B+LoRA(leak)",
    "Qwen3.5-9B+LoRA(no-leak)",
]
MODEL_LS = {
    "Qwen3.5-9B": "-",
    "Qwen3.5-9B+LoRA(leak)": "--",
    "Qwen3.5-9B+LoRA(no-leak)": ":",
}
MODEL_MK = {
    "Qwen3.5-9B": "o",
    "Qwen3.5-9B+LoRA(leak)": "D",
    "Qwen3.5-9B+LoRA(no-leak)": "s",
}
PAL_OEQ = {"Original":   "#1f77b4", "Equivalent": "#d62728"}
PAL_DIR = {True:         "#2ca02c", False:        "#9467bd"}
PAL_ANS = {"yes":        "#1f77b4", "no":         "#d62728"}
PAL_MOD = {
    "Qwen3.5-9B": "#4c72b0",
    "Qwen3.5-9B+LoRA(leak)": "#dd8452",
    "Qwen3.5-9B+LoRA(no-leak)": "#55a868",
}


def _load(reln: str) -> pd.DataFrame:
    frames = []
    for model, splits in EVAL_FILES[reln].items():
        for label, path in splits.items():
            with open(path) as f:
                rows = [json.loads(l) for l in f]
            df = pd.DataFrame(rows)
            df["model_label"] = model
            df["type"] = label
            df["correct"] = df["correct"].fillna(False)
            df["num_elements"] = df["num_elements"].astype(int)
            frames.append(df)
    return pd.concat(frames, ignore_index=True)


def _x_ticks(reln: str):
    if reln == "pos":
        return [4, 16, 64, 256, 1024]
    return [4, 8, 16, 32, 64]


def _fmt_n(v: int) -> str:
    return f"{v // 1024}K" if v >= 1024 else str(int(v))


def _format_x(ax, reln: str):
    ax.set_xscale("log", base=2)
    ticks = _x_ticks(reln)
    ax.set_xticks(ticks)
    ax.set_xticklabels([_fmt_n(v) for v in ticks])
    ax.tick_params(axis="x", which="minor", length=0)
    ax.set_xlabel("Number of elements $N$ (log scale)")


def _format_y(ax, ylim=(0.3, 1.02)):
    ax.set_ylim(*ylim)
    ax.set_ylabel("Accuracy")
    ax.axhline(0.5, color="gray", lw=0.6, ls=":", alpha=0.7, zorder=0)


def _acc_table(df: pd.DataFrame, group_col):
    return (df.groupby(["num_elements", group_col, "model_label"])["correct"]
              .mean().reset_index(name="accuracy"))


def _plot_panel(ax, df, hue_col, palette, hue_order, reln, *,
                hue_label_map=None, title="", ylim=(0.3, 1.02)):
    table = _acc_table(df, hue_col)
    for h in hue_order:
        for m in MODEL_ORDER:
            sub = (table[(table[hue_col] == h) & (table["model_label"] == m)]
                   .sort_values("num_elements"))
            if sub.empty:
                continue
            label_h = hue_label_map[h] if hue_label_map else str(h)
            ax.plot(sub["num_elements"], sub["accuracy"],
                    color=palette[h],
                    linestyle=MODEL_LS[m], marker=MODEL_MK[m],
                    markerfacecolor=palette[h], markeredgecolor=palette[h],
                    label=f"{label_h} · {m}")
    _format_x(ax, reln)
    _format_y(ax, ylim=ylim)
    ax.set_title(title, loc="left", fontweight="bold")


def _plot_overall(ax, df, reln, *, title="", show_legend=False, ylim=(0.3, 1.02)):
    table = (df.groupby(["num_elements", "model_label"])["correct"]
               .mean().reset_index(name="accuracy"))
    for m in MODEL_ORDER:
        sub = table[table["model_label"] == m].sort_values("num_elements")
        ax.plot(sub["num_elements"], sub["accuracy"],
                color=PAL_MOD[m],
                linestyle=MODEL_LS[m], marker=MODEL_MK[m],
                markerfacecolor=PAL_MOD[m], markeredgecolor=PAL_MOD[m],
                label=m)
    _format_x(ax, reln)
    _format_y(ax, ylim=ylim)
    ax.set_title(title, loc="left", fontweight="bold")
    if show_legend:
        ax.legend(loc="lower left", handlelength=2.4, borderpad=0.3,
                  labelspacing=0.25)


def _color_only_legend(ax, palette, labels, **kw):
    handles = [Line2D([0], [0], color=palette[k], lw=1.8, label=lbl)
               for k, lbl in labels]
    kw.setdefault("loc", "lower left")
    kw.setdefault("handlelength", 1.6)
    kw.setdefault("borderpad", 0.3)
    kw.setdefault("labelspacing", 0.25)
    ax.legend(handles=handles, **kw)


def _model_style_handles():
    return [Line2D([0], [0], color="black",
                   linestyle=MODEL_LS[m], marker=MODEL_MK[m],
                   markerfacecolor="black", markeredgecolor="black",
                   lw=1.2, label=m)
            for m in MODEL_ORDER]


def _print_summary(df: pd.DataFrame, reln: str) -> None:
    print(f"\n=== {reln} ===")
    for m in MODEL_ORDER:
        for t in ("Original", "Equivalent"):
            mask = (df["model_label"] == m) & (df["type"] == t)
            n = int(mask.sum())
            if n == 0:
                print(f"  {m:<18} {t:<11}: missing")
                continue
            acc = df.loc[mask, "correct"].mean()
            print(f"  {m:<18} {t:<11}: {acc:.4f}  ({n})")


def _draw_2x2(df: pd.DataFrame, reln: str, out_dir: Path, *, ylim) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(6.4, 5.0), sharex=True, sharey=True)

    _plot_overall(axes[0, 0], df, reln, title="(a) Overall",
                  show_legend=True, ylim=ylim)

    _plot_panel(axes[0, 1], df, hue_col="type", palette=PAL_OEQ,
                hue_order=["Original", "Equivalent"], reln=reln,
                title="(b) Original vs. equivalent", ylim=ylim)
    _color_only_legend(axes[0, 1], PAL_OEQ,
                       [("Original", "Original"), ("Equivalent", "Equivalent")])

    _plot_panel(axes[1, 0], df, hue_col="is_fwd", palette=PAL_DIR,
                hue_order=[True, False], reln=reln,
                hue_label_map={True: "Forward", False: "Backward"},
                title="(c) Forward vs. backward", ylim=ylim)
    _color_only_legend(axes[1, 0], PAL_DIR,
                       [(True, "Forward"), (False, "Backward")])

    _plot_panel(axes[1, 1], df, hue_col="answer", palette=PAL_ANS,
                hue_order=["yes", "no"], reln=reln,
                hue_label_map={"yes": "Answer = yes", "no": "Answer = no"},
                title="(d) By ground-truth answer", ylim=ylim)
    _color_only_legend(axes[1, 1], PAL_ANS,
                       [("yes", "Yes"), ("no", "No")])

    for ax in axes[0, :]:
        ax.set_xlabel("")
    for ax in axes[:, 1]:
        ax.set_ylabel("")

    fig.legend(handles=_model_style_handles(),
               loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.04),
               handlelength=2.6, columnspacing=1.0, frameon=False)
    fig.suptitle(f"Held-out relation: {reln}  (no-leak eval)",
                 y=1.13, fontsize=10)
    fig.tight_layout(w_pad=1.0, h_pad=0.8, rect=(0, 0, 1, 0.92))

    for ext in ("pdf", "png"):
        fig.savefig(out_dir / f"qwen_lora_{reln}_invariance_panels.{ext}")
    plt.close(fig)


def _draw_strip(df: pd.DataFrame, reln: str, out_dir: Path, *, ylim) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(6.6, 2.7), sharey=True)

    _plot_panel(axes[0], df, hue_col="type", palette=PAL_OEQ,
                hue_order=["Original", "Equivalent"], reln=reln,
                title="(a) Original vs. equivalent", ylim=ylim)
    _color_only_legend(axes[0], PAL_OEQ,
                       [("Original", "Original"), ("Equivalent", "Equivalent")])

    _plot_panel(axes[1], df, hue_col="is_fwd", palette=PAL_DIR,
                hue_order=[True, False], reln=reln,
                hue_label_map={True: "Forward", False: "Backward"},
                title="(b) Forward vs. backward", ylim=ylim)
    _color_only_legend(axes[1], PAL_DIR,
                       [(True, "Forward"), (False, "Backward")])

    _plot_panel(axes[2], df, hue_col="answer", palette=PAL_ANS,
                hue_order=["yes", "no"], reln=reln,
                hue_label_map={"yes": "Yes", "no": "No"},
                title="(c) By ground-truth answer", ylim=ylim)
    _color_only_legend(axes[2], PAL_ANS, [("yes", "Yes"), ("no", "No")])

    for ax in axes:
        ax.set_xlabel("")
    for ax in axes[1:]:
        ax.set_ylabel("")
    fig.supxlabel("Number of elements $N$ (log scale)", y=0.02, fontsize=9)
    fig.legend(handles=_model_style_handles(),
               loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.07),
               handlelength=2.6, columnspacing=1.0, frameon=False)
    fig.tight_layout(w_pad=1.4, rect=(0, 0.04, 1, 0.88))

    for ext in ("pdf", "png"):
        fig.savefig(out_dir / f"qwen_lora_{reln}_invariance_strip.{ext}")
    plt.close(fig)


def _draw_singletons(df: pd.DataFrame, reln: str, out_dir: Path, *, ylim) -> None:
    def save_single(panel_fn, fname, *, figsize=(3.2, 2.4),
                    inline_legend=None, **kw):
        fig, ax = plt.subplots(figsize=figsize)
        panel_fn(ax, df, reln=reln, ylim=ylim, **kw)
        if inline_legend is not None:
            palette, labels = inline_legend
            handles = [Line2D([0], [0], color=palette[k], lw=1.8, label=lbl)
                       for k, lbl in labels]
            handles += _model_style_handles()
            ax.legend(handles=handles, loc="lower left", handlelength=2.2,
                      borderpad=0.3, labelspacing=0.25)
        fig.tight_layout()
        for ext in ("pdf", "png"):
            fig.savefig(out_dir / f"{fname}.{ext}")
        plt.close(fig)

    save_single(_plot_overall, f"qwen_lora_{reln}_acc_by_scale", title="Overall")
    save_single(_plot_panel, f"qwen_lora_{reln}_acc_org_vs_eqv",
                hue_col="type", palette=PAL_OEQ,
                hue_order=["Original", "Equivalent"],
                title="Original vs. equivalent",
                inline_legend=(PAL_OEQ, [("Original", "Original"),
                                         ("Equivalent", "Equivalent")]))
    save_single(_plot_panel, f"qwen_lora_{reln}_acc_fwd_vs_bkw",
                hue_col="is_fwd", palette=PAL_DIR,
                hue_order=[True, False],
                hue_label_map={True: "Forward", False: "Backward"},
                title="Forward vs. backward",
                inline_legend=(PAL_DIR, [(True, "Forward"), (False, "Backward")]))
    save_single(_plot_panel, f"qwen_lora_{reln}_acc_yes_vs_no",
                hue_col="answer", palette=PAL_ANS,
                hue_order=["yes", "no"],
                hue_label_map={"yes": "Answer = yes", "no": "Answer = no"},
                title="By ground-truth answer",
                inline_legend=(PAL_ANS, [("yes", "Yes"), ("no", "No")]))


def main() -> None:
    global MODEL_ORDER, EVAL_FILES

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--exclude-leak", action="store_true",
        help="Drop the 'Qwen3.5-9B+LoRA(leak)' model and write to "
             "figures/qwen_lora_main/ by default. Use this for the main-text "
             "figures; the full appendix version stays in figures/qwen_lora/.",
    )
    parser.add_argument(
        "--out-dir", type=Path, default=None,
        help="Override output directory. Defaults to figures/qwen_lora/ "
             "(or figures/qwen_lora_main/ when --exclude-leak is set).",
    )
    args = parser.parse_args()

    if args.exclude_leak:
        MODEL_ORDER = [m for m in MODEL_ORDER if "(leak)" not in m]
        EVAL_FILES = {
            reln: {m: splits for m, splits in models.items() if m in MODEL_ORDER}
            for reln, models in EVAL_FILES.items()
        }
        default_out = REPO / "figures/qwen_lora_main"
    else:
        default_out = REPO / "figures/qwen_lora"

    out_dir = args.out_dir or default_out
    out_dir.mkdir(parents=True, exist_ok=True)

    # Y-axis range per relation: depth lives high (0.5–1.0); pos drops near
    # chance, so widen the floor.
    ylim_by_reln = {"pos": (0.2, 1.02), "depth": (0.5, 1.02)}

    for reln in ("pos", "depth"):
        df = _load(reln)
        _print_summary(df, reln)
        ylim = ylim_by_reln[reln]
        _draw_2x2(df, reln, out_dir, ylim=ylim)
        _draw_strip(df, reln, out_dir, ylim=ylim)
        _draw_singletons(df, reln, out_dir, ylim=ylim)

    print(f"\nFigures saved to {out_dir}")


if __name__ == "__main__":
    main()
