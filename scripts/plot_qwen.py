"""Regenerate the Qwen-family figures (figures/qwen/qwen_*) with Qwen3.5 labels.

Mirrors notebooks/visualize_results.ipynb (cells 0-4) but as a standalone
script. Reads pre-scored JSONL from experiments/eval_qwen3.5-*/, re-extracts
yes/no from model_response defensively, and emits the same 6-figure set:

  qwen_acc_by_scale, qwen_acc_org_vs_eqv, qwen_acc_fwd_vs_bkw,
  qwen_acc_yes_vs_no, qwen_invariance_panels, qwen_invariance_strip
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.lines import Line2D

ROOT = Path(__file__).resolve().parent.parent
FIG_DIR = ROOT / "figures/qwen"
FIG_DIR.mkdir(parents=True, exist_ok=True)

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

QWEN_MODELS = [
    ("qwen3.5-9b", "Qwen3.5-9B",
     ROOT / "experiments/eval_qwen3.5-9b/20260503-224543_original_base2_maxExp11_minExp2.jsonl",
     ROOT / "experiments/eval_qwen3.5-9b/20260503-224543_equivalent_base2_maxExp11_minExp2.jsonl"),
    ("qwen3.5-27b", "Qwen3.5-27B",
     ROOT / "experiments/eval_qwen3.5-27b/20260503-225335_original_base2_maxExp11_minExp2.jsonl",
     ROOT / "experiments/eval_qwen3.5-27b/20260503-225335_equivalent_base2_maxExp11_minExp2.jsonl"),
]
MODEL_ORDER = [label for _, label, _, _ in QWEN_MODELS]

QWEN_LS = {"Qwen3.5-9B": "-", "Qwen3.5-27B": "--"}
QWEN_MK = {"Qwen3.5-9B": "o", "Qwen3.5-27B": "D"}
QWEN_MFC = {"Qwen3.5-9B": None, "Qwen3.5-27B": None}
QWEN_PAL_MOD = {"Qwen3.5-9B": "#4c72b0", "Qwen3.5-27B": "#dd8452"}

PAL_OEQ = {"Original": "#1f77b4", "Equivalent": "#d62728"}
PAL_DIR = {True: "#2ca02c", False: "#9467bd"}
PAL_ANS = {"yes": "#1f77b4", "no": "#d62728"}

X_TICKS = [4, 16, 64, 256, 1024]
YLIM = (0.4, 1.02)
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


def load_results() -> pd.DataFrame:
    frames = []
    for mt, label, org_path, eqv_path in QWEN_MODELS:
        for path, lbl in ((org_path, "Original"), (eqv_path, "Equivalent")):
            recs = load_jsonl(path)
            df = pd.DataFrame(recs)
            yn = df.get("extracted_answer")
            if yn is None:
                yn = df["model_response"].fillna("").map(extract_yn)
            else:
                yn = yn.fillna(df["model_response"].fillna("").map(extract_yn))
            df["correct"] = (yn == df["answer"].str.lower()).fillna(False)
            df["model_type"] = mt
            df["model_label"] = label
            df["type"] = lbl
            frames.append(df)
    out = pd.concat(frames, ignore_index=True)
    out["num_elements"] = out["num_elements"].astype(int)
    return out


# ---- Plot helpers (same as notebook style) ----

def _fmt_n(v):
    return f"{v//1024}K" if v >= 1024 else str(int(v))


def _format_x(ax):
    ax.set_xscale("log", base=2)
    ax.set_xticks(X_TICKS)
    ax.set_xticklabels([_fmt_n(v) for v in X_TICKS])
    ax.tick_params(axis="x", which="minor", length=0)
    ax.set_xlabel("Number of elements $N$ (log scale)")


def _format_y(ax, ylim=YLIM):
    ax.set_ylim(*ylim)
    ax.set_ylabel("Accuracy")
    ax.axhline(0.5, color="gray", lw=0.6, ls=":", alpha=0.7, zorder=0)


def acc_table(df, group_col):
    return (df.groupby(["num_elements", group_col, "model_label"])["correct"]
              .mean().reset_index(name="accuracy"))


def plot_panel(ax, df, hue_col, palette, hue_order=None, hue_label_map=None,
               title="", ylim=YLIM):
    table = acc_table(df, hue_col)
    if hue_order is None:
        hue_order = sorted(table[hue_col].unique())
    for h in hue_order:
        for m in MODEL_ORDER:
            sub = table[(table[hue_col] == h) & (table["model_label"] == m)].sort_values("num_elements")
            if sub.empty:
                continue
            label_h = hue_label_map[h] if hue_label_map else str(h)
            mfc = QWEN_MFC.get(m)
            ax.plot(sub["num_elements"], sub["accuracy"],
                    color=palette[h],
                    linestyle=QWEN_LS[m],
                    marker=QWEN_MK[m],
                    markerfacecolor=mfc if mfc is not None else palette[h],
                    markeredgecolor=palette[h],
                    markeredgewidth=0.8 if mfc == "none" else 0,
                    label=f"{label_h} · {m}")
    _format_x(ax)
    _format_y(ax, ylim=ylim)
    ax.set_title(title, loc="left", fontweight="bold")


def plot_overall_panel(ax, df, palette=QWEN_PAL_MOD, title="", show_legend=True,
                       legend_kw=None, ylim=YLIM):
    table = (df.groupby(["num_elements", "model_label"])["correct"]
               .mean().reset_index(name="accuracy"))
    for m in MODEL_ORDER:
        sub = table[table["model_label"] == m].sort_values("num_elements")
        mfc = QWEN_MFC.get(m)
        ax.plot(sub["num_elements"], sub["accuracy"],
                color=palette[m],
                linestyle=QWEN_LS[m],
                marker=QWEN_MK[m],
                markerfacecolor=mfc if mfc is not None else palette[m],
                markeredgecolor=palette[m],
                markeredgewidth=0.8 if mfc == "none" else 0,
                label=m)
    _format_x(ax)
    _format_y(ax, ylim=ylim)
    ax.set_title(title, loc="left", fontweight="bold")
    if show_legend:
        kw = dict(loc="lower left", ncol=1, handlelength=2.4,
                  borderpad=0.3, labelspacing=0.25)
        if legend_kw:
            kw.update(legend_kw)
        ax.legend(**kw)


def color_only_legend(ax, palette, labels, **kwargs):
    handles = [Line2D([0], [0], color=palette[k], lw=1.8, label=lbl) for k, lbl in labels]
    kwargs.setdefault("loc", "lower left")
    kwargs.setdefault("handlelength", 1.6)
    kwargs.setdefault("borderpad", 0.3)
    kwargs.setdefault("labelspacing", 0.25)
    ax.legend(handles=handles, **kwargs)


def model_style_handles():
    handles = []
    for m in MODEL_ORDER:
        mfc = QWEN_MFC.get(m)
        handles.append(Line2D([0], [0], color="black",
                              linestyle=QWEN_LS[m], marker=QWEN_MK[m],
                              markerfacecolor=mfc if mfc is not None else "black",
                              markeredgecolor="black",
                              markeredgewidth=0.8 if mfc == "none" else 0,
                              lw=1.2, label=m))
    return handles


def main():
    results = load_results()
    print("Qwen-family on pos (Qwen3.5 labels):")
    for m in MODEL_ORDER:
        for t in ("Original", "Equivalent"):
            mask = (results["model_label"] == m) & (results["type"] == t)
            acc = results.loc[mask, "correct"].mean()
            print(f"  {m:<14} {t:<11}: {acc:.2%}")

    # 2x2 panels
    fig, axes = plt.subplots(2, 2, figsize=(6.4, 5.0), sharex=True, sharey=True)
    plot_overall_panel(axes[0, 0], results, title="(a) Overall", show_legend=True)
    plot_panel(axes[0, 1], results, hue_col="type", palette=PAL_OEQ,
               hue_order=["Original", "Equivalent"],
               title="(b) Original vs. equivalent")
    color_only_legend(axes[0, 1], PAL_OEQ,
                      [("Original", "Original"), ("Equivalent", "Equivalent")])
    plot_panel(axes[1, 0], results, hue_col="is_fwd", palette=PAL_DIR,
               hue_order=[True, False],
               hue_label_map={True: "Forward", False: "Backward"},
               title="(c) Forward vs. backward")
    color_only_legend(axes[1, 0], PAL_DIR,
                      [(True, "Forward"), (False, "Backward")])
    plot_panel(axes[1, 1], results, hue_col="answer", palette=PAL_ANS,
               hue_order=["yes", "no"],
               hue_label_map={"yes": "Answer = yes", "no": "Answer = no"},
               title="(d) By ground-truth answer")
    color_only_legend(axes[1, 1], PAL_ANS,
                      [("yes", "Yes"), ("no", "No")])
    for ax in axes[0, :]:
        ax.set_xlabel("")
    for ax in axes[:, 1]:
        ax.set_ylabel("")
    fig.legend(handles=model_style_handles(), loc="upper center", ncol=2,
               bbox_to_anchor=(0.5, 1.005), handlelength=2.6, columnspacing=1.6,
               frameon=False)
    fig.tight_layout(w_pad=1.0, h_pad=0.8, rect=(0, 0, 1, 0.96))
    for ext in ("pdf", "png"):
        fig.savefig(FIG_DIR / f"qwen_invariance_panels.{ext}")
    plt.close(fig)

    # 1x3 strip
    fig, axes = plt.subplots(1, 3, figsize=(6.6, 2.7), sharey=True)
    plot_panel(axes[0], results, hue_col="type", palette=PAL_OEQ,
               hue_order=["Original", "Equivalent"],
               title="(a) Original vs. equivalent")
    color_only_legend(axes[0], PAL_OEQ,
                      [("Original", "Original"), ("Equivalent", "Equivalent")])
    plot_panel(axes[1], results, hue_col="is_fwd", palette=PAL_DIR,
               hue_order=[True, False],
               hue_label_map={True: "Forward", False: "Backward"},
               title="(b) Forward vs. backward")
    color_only_legend(axes[1], PAL_DIR,
                      [(True, "Forward"), (False, "Backward")])
    plot_panel(axes[2], results, hue_col="answer", palette=PAL_ANS,
               hue_order=["yes", "no"],
               hue_label_map={"yes": "Yes", "no": "No"},
               title="(c) By ground-truth answer")
    color_only_legend(axes[2], PAL_ANS, [("yes", "Yes"), ("no", "No")])
    for ax in axes:
        ax.set_xlabel("")
    for ax in axes[1:]:
        ax.set_ylabel("")
    fig.supxlabel("Number of elements $N$ (log scale)", y=0.02, fontsize=9)
    fig.legend(handles=model_style_handles(), loc="upper center", ncol=2,
               bbox_to_anchor=(0.5, 1.02), handlelength=2.6, columnspacing=1.6,
               frameon=False)
    fig.tight_layout(w_pad=1.4, rect=(0, 0.04, 1, 0.94))
    for ext in ("pdf", "png"):
        fig.savefig(FIG_DIR / f"qwen_invariance_strip.{ext}")
    plt.close(fig)

    # Standalone single-panel figures
    def _save_single(panel_fn, fname, inline_legend=None, **panel_kwargs):
        fig, ax = plt.subplots(figsize=(3.2, 2.4))
        panel_fn(ax, results, **panel_kwargs)
        if inline_legend is not None:
            palette, labels = inline_legend
            handles = [Line2D([0], [0], color=palette[k], lw=1.8, label=lbl)
                       for k, lbl in labels]
            handles += model_style_handles()
            ax.legend(handles=handles, loc="lower left", handlelength=2.2,
                      borderpad=0.3, labelspacing=0.25)
        fig.tight_layout()
        for ext in ("pdf", "png"):
            fig.savefig(FIG_DIR / f"{fname}.{ext}")
        plt.close(fig)

    _save_single(plot_overall_panel, "qwen_acc_by_scale", title="Overall")
    _save_single(plot_panel, "qwen_acc_org_vs_eqv",
                 hue_col="type", palette=PAL_OEQ,
                 hue_order=["Original", "Equivalent"],
                 title="Original vs. equivalent",
                 inline_legend=(PAL_OEQ, [("Original", "Original"),
                                          ("Equivalent", "Equivalent")]))
    _save_single(plot_panel, "qwen_acc_fwd_vs_bkw",
                 hue_col="is_fwd", palette=PAL_DIR,
                 hue_order=[True, False],
                 hue_label_map={True: "Forward", False: "Backward"},
                 title="Forward vs. backward",
                 inline_legend=(PAL_DIR, [(True, "Forward"), (False, "Backward")]))
    _save_single(plot_panel, "qwen_acc_yes_vs_no",
                 hue_col="answer", palette=PAL_ANS,
                 hue_order=["yes", "no"],
                 hue_label_map={"yes": "Answer = yes", "no": "Answer = no"},
                 title="By ground-truth answer",
                 inline_legend=(PAL_ANS, [("yes", "Yes"), ("no", "No")]))

    print(f"Updated 6 figures under {FIG_DIR}/ (qwen_*.pdf|png)")


if __name__ == "__main__":
    main()
