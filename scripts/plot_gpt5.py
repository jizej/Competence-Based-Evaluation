"""Generate paper-style figures for the gpt-5 family on pos and depth datasets.

Produces the same 6-figure set per dataset that the notebook does for
gpt-4 / qwen / qwen_lora — saved under figures/gpt/ with prefix:
  gpt5_pos_<plot>.{pdf,png}
  gpt5_depth_<plot>.{pdf,png}

Where <plot> is one of:
  acc_by_scale, acc_org_vs_eqv, acc_fwd_vs_bkw, acc_yes_vs_no,
  invariance_panels, invariance_strip
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.lines import Line2D

ROOT = Path(__file__).resolve().parent.parent
FIG_DIR = ROOT / "figures/gpt"
FIG_DIR.mkdir(parents=True, exist_ok=True)

# ---- Paper-quality matplotlib defaults (single-column figures) ----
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

OUTPUT_FILES = {
    ("gpt-5", "pos", "org"): "20260505-175934_batch_request_original_gpt-5_basepos_maxExpminN4_minExpmaxN2048_output.jsonl",
    ("gpt-5", "pos", "eqv"): "20260505-175934_batch_request_equivalent_gpt-5_basepos_maxExpminN4_minExpmaxN2048_output.jsonl",
    ("gpt-5", "depth", "org"): "20260505-175935_batch_request_original_gpt-5_basedepth_maxExpminN4_minExpmaxN64_output.jsonl",
    ("gpt-5", "depth", "eqv"): "20260505-175935_batch_request_equivalent_gpt-5_basedepth_maxExpminN4_minExpmaxN64_output.jsonl",
    ("gpt-5-mini", "pos", "org"): "20260505-175935_batch_request_original_gpt-5-mini_basepos_maxExpminN4_minExpmaxN2048_output.jsonl",
    ("gpt-5-mini", "pos", "eqv"): "20260505-175935_batch_request_equivalent_gpt-5-mini_basepos_maxExpminN4_minExpmaxN2048_output.jsonl",
    ("gpt-5-mini", "depth", "org"): "20260505-175936_batch_request_original_gpt-5-mini_basedepth_maxExpminN4_minExpmaxN64_output.jsonl",
    ("gpt-5-mini", "depth", "eqv"): "20260505-175936_batch_request_equivalent_gpt-5-mini_basedepth_maxExpminN4_minExpmaxN64_output.jsonl",
}

PRETTY = {"gpt-5": "GPT-5", "gpt-5-mini": "GPT-5-mini"}
MODELS = ["gpt-5", "gpt-5-mini"]
MODEL_ORDER = [PRETTY[m] for m in MODELS]

# Style maps for GPT-5 family. Mini = open marker, dashed; full = filled, solid.
GPT5_LS = {"GPT-5": "-", "GPT-5-mini": "--"}
GPT5_MK = {"GPT-5": "o", "GPT-5-mini": "D"}
GPT5_MFC = {"GPT-5": None, "GPT-5-mini": "none"}
GPT5_PAL_MOD = {"GPT-5": "#1f78b4", "GPT-5-mini": "#a6cee3"}

PAL_OEQ = {"Original": "#1f77b4", "Equivalent": "#d62728"}
PAL_DIR = {True: "#2ca02c", False: "#9467bd"}
PAL_ANS = {"yes": "#1f77b4", "no": "#d62728"}

X_TICKS_BY_DS = {
    "pos": [4, 16, 64, 256, 1024],
    "depth": [4, 8, 16, 32, 64],
}

YN_RE = re.compile(r"\b(yes|no)\b", re.IGNORECASE)


def extract_yn(text: str | None) -> str | None:
    if not text:
        return None
    m = YN_RE.search(text)
    return m.group(1).lower() if m else None


def load_responses(path: Path) -> dict[str, str | None]:
    out: dict[str, str | None] = {}
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            o = json.loads(line)
            try:
                text = o["response"]["body"]["choices"][0]["message"]["content"]
            except (KeyError, TypeError):
                text = None
            out[o["custom_id"]] = extract_yn(text)
    return out


def load_dataset(path: Path) -> list[dict]:
    out = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                out.append(json.loads(line))
    return out


def build_results_df(ds_name: str) -> pd.DataFrame:
    """Produce notebook-style dataframe for one dataset variant (pos or depth)."""
    frames = []
    for model in MODELS:
        for split, label in (("org", "Original"), ("eqv", "Equivalent")):
            resp_path = ROOT / "data/batch_output" / OUTPUT_FILES[(model, ds_name, split)]
            ds_path = ROOT / DATASETS[ds_name][split]
            responses = load_responses(resp_path)
            items = load_dataset(ds_path)
            recs = []
            for i, d in enumerate(items, 1):
                cid = f"request-{i}"
                pred = responses.get(cid)
                gt = d["answer"]
                correct = (pred == gt) if pred is not None else False
                recs.append({
                    "correct": correct,
                    "is_fwd": d["is_fwd"],
                    "answer": d["answer"],
                    "num_elements": int(d["num_elements"]),
                    "model_type": model,
                    "type": label,
                })
            df = pd.DataFrame(recs)
            df["model_label"] = df["model_type"].map(PRETTY)
            frames.append(df)
    return pd.concat(frames, ignore_index=True)


# ---- Plot helpers (lifted/adapted from notebooks/visualize_results.ipynb) ----

def _fmt_n(v):
    return f"{v//1024}K" if v >= 1024 else str(int(v))


def _format_x(ax, ticks):
    ax.set_xscale("log", base=2)
    ax.set_xticks(ticks)
    ax.set_xticklabels([_fmt_n(v) for v in ticks])
    ax.tick_params(axis="x", which="minor", length=0)
    ax.set_xlabel("Number of elements $N$ (log scale)")


def _format_y(ax, ylim=(0.4, 1.02)):
    ax.set_ylim(*ylim)
    ax.set_ylabel("Accuracy")
    ax.axhline(0.5, color="gray", lw=0.6, ls=":", alpha=0.7, zorder=0)


def acc_table(df, group_col):
    return (df.groupby(["num_elements", group_col, "model_label"])["correct"]
              .mean().reset_index(name="accuracy"))


def plot_panel(ax, df, hue_col, palette, ticks, hue_order=None, hue_label_map=None,
               title="", ylim=(0.4, 1.02)):
    table = acc_table(df, hue_col)
    if hue_order is None:
        hue_order = sorted(table[hue_col].unique())
    for h in hue_order:
        for m in MODEL_ORDER:
            sub = table[(table[hue_col] == h) & (table["model_label"] == m)].sort_values("num_elements")
            if sub.empty:
                continue
            label_h = hue_label_map[h] if hue_label_map else str(h)
            mfc = GPT5_MFC.get(m)
            ax.plot(sub["num_elements"], sub["accuracy"],
                    color=palette[h],
                    linestyle=GPT5_LS[m],
                    marker=GPT5_MK[m],
                    markerfacecolor=mfc if mfc is not None else palette[h],
                    markeredgecolor=palette[h],
                    markeredgewidth=0.8 if mfc == "none" else 0,
                    label=f"{label_h} · {m}")
    _format_x(ax, ticks)
    _format_y(ax, ylim=ylim)
    ax.set_title(title, loc="left", fontweight="bold")


def plot_overall_panel(ax, df, ticks, palette=GPT5_PAL_MOD, title="", show_legend=True,
                       legend_kw=None, ylim=(0.4, 1.02)):
    table = (df.groupby(["num_elements", "model_label"])["correct"]
               .mean().reset_index(name="accuracy"))
    for m in MODEL_ORDER:
        sub = table[table["model_label"] == m].sort_values("num_elements")
        mfc = GPT5_MFC.get(m)
        ax.plot(sub["num_elements"], sub["accuracy"],
                color=palette[m],
                linestyle=GPT5_LS[m],
                marker=GPT5_MK[m],
                markerfacecolor=mfc if mfc is not None else palette[m],
                markeredgecolor=palette[m],
                markeredgewidth=0.8 if mfc == "none" else 0,
                label=m)
    _format_x(ax, ticks)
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
        mfc = GPT5_MFC.get(m)
        handles.append(Line2D([0], [0], color="black",
                              linestyle=GPT5_LS[m],
                              marker=GPT5_MK[m],
                              markerfacecolor=mfc if mfc is not None else "black",
                              markeredgecolor="black",
                              markeredgewidth=0.8 if mfc == "none" else 0,
                              lw=1.2, label=m))
    return handles


def plot_all(ds_name: str, results: pd.DataFrame, prefix: str, ylim: tuple[float, float] = (0.4, 1.02)):
    ticks = X_TICKS_BY_DS[ds_name]

    # ---- 2x2 invariance panels ----
    fig, axes = plt.subplots(2, 2, figsize=(6.4, 5.2), sharex=True, sharey=True)

    plot_overall_panel(axes[0, 0], results, ticks, title="(a) Overall",
                       palette=GPT5_PAL_MOD, show_legend=True,
                       legend_kw=dict(loc="lower left", ncol=2, columnspacing=1.0,
                                      handlelength=1.6, handletextpad=0.4),
                       ylim=ylim)

    plot_panel(axes[0, 1], results, hue_col="type", palette=PAL_OEQ, ticks=ticks,
               hue_order=["Original", "Equivalent"],
               title="(b) Original vs. equivalent", ylim=ylim)
    color_only_legend(axes[0, 1], PAL_OEQ,
                      [("Original", "Original"), ("Equivalent", "Equivalent")],
                      loc="lower left")

    plot_panel(axes[1, 0], results, hue_col="is_fwd", palette=PAL_DIR, ticks=ticks,
               hue_order=[True, False],
               hue_label_map={True: "Forward", False: "Backward"},
               title="(c) Forward vs. backward", ylim=ylim)
    color_only_legend(axes[1, 0], PAL_DIR,
                      [(True, "Forward"), (False, "Backward")], loc="lower left")

    plot_panel(axes[1, 1], results, hue_col="answer", palette=PAL_ANS, ticks=ticks,
               hue_order=["yes", "no"],
               hue_label_map={"yes": "Answer = yes", "no": "Answer = no"},
               title="(d) By ground-truth answer", ylim=ylim)
    color_only_legend(axes[1, 1], PAL_ANS,
                      [("yes", "Yes"), ("no", "No")], loc="lower left")

    for ax in axes[0, :]:
        ax.set_xlabel("")
    for ax in axes[:, 1]:
        ax.set_ylabel("")

    fig.legend(handles=model_style_handles(), loc="upper center", ncol=2,
               bbox_to_anchor=(0.5, 1.005), handlelength=2.4, columnspacing=1.4,
               frameon=False)
    fig.tight_layout(w_pad=1.0, h_pad=0.8, rect=(0, 0, 1, 0.95))
    for ext in ("pdf", "png"):
        fig.savefig(FIG_DIR / f"{prefix}_invariance_panels.{ext}")
    plt.close(fig)

    # ---- 1x3 strip ----
    fig, axes = plt.subplots(1, 3, figsize=(6.6, 2.7), sharey=True)
    plot_panel(axes[0], results, hue_col="type", palette=PAL_OEQ, ticks=ticks,
               hue_order=["Original", "Equivalent"],
               title="(a) Original vs. equivalent", ylim=ylim)
    color_only_legend(axes[0], PAL_OEQ,
                      [("Original", "Original"), ("Equivalent", "Equivalent")])
    plot_panel(axes[1], results, hue_col="is_fwd", palette=PAL_DIR, ticks=ticks,
               hue_order=[True, False],
               hue_label_map={True: "Forward", False: "Backward"},
               title="(b) Forward vs. backward", ylim=ylim)
    color_only_legend(axes[1], PAL_DIR,
                      [(True, "Forward"), (False, "Backward")])
    plot_panel(axes[2], results, hue_col="answer", palette=PAL_ANS, ticks=ticks,
               hue_order=["yes", "no"],
               hue_label_map={"yes": "Yes", "no": "No"},
               title="(c) By ground-truth answer", ylim=ylim)
    color_only_legend(axes[2], PAL_ANS, [("yes", "Yes"), ("no", "No")])
    for ax in axes:
        ax.set_xlabel("")
    for ax in axes[1:]:
        ax.set_ylabel("")
    fig.supxlabel("Number of elements $N$ (log scale)", y=0.02, fontsize=9)
    fig.legend(handles=model_style_handles(), loc="upper center", ncol=2,
               bbox_to_anchor=(0.5, 1.02), handlelength=2.4, columnspacing=1.4,
               frameon=False)
    fig.tight_layout(w_pad=1.4, rect=(0, 0.04, 1, 0.92))
    for ext in ("pdf", "png"):
        fig.savefig(FIG_DIR / f"{prefix}_invariance_strip.{ext}")
    plt.close(fig)

    # ---- Standalone single-panel figures ----
    def _save_single(panel_fn, fname, inline_legend=None, **panel_kwargs):
        fig, ax = plt.subplots(figsize=(3.4, 2.6))
        panel_fn(ax, results, ticks=ticks, ylim=ylim, **panel_kwargs)
        if inline_legend is not None:
            palette, labels = inline_legend
            handles = [Line2D([0], [0], color=palette[k], lw=1.8, label=lbl)
                       for k, lbl in labels]
            handles += model_style_handles()
            ax.legend(handles=handles, loc="lower left", handlelength=2.2,
                      borderpad=0.3, labelspacing=0.2, fontsize=7)
        fig.tight_layout()
        for ext in ("pdf", "png"):
            fig.savefig(FIG_DIR / f"{fname}.{ext}")
        plt.close(fig)

    _save_single(plot_overall_panel, f"{prefix}_acc_by_scale",
                 title="Overall", palette=GPT5_PAL_MOD,
                 legend_kw=dict(ncol=2, columnspacing=1.0,
                                handlelength=1.6, handletextpad=0.4, fontsize=7))

    _save_single(plot_panel, f"{prefix}_acc_org_vs_eqv",
                 hue_col="type", palette=PAL_OEQ,
                 hue_order=["Original", "Equivalent"],
                 title="Original vs. equivalent",
                 inline_legend=(PAL_OEQ, [("Original", "Original"),
                                          ("Equivalent", "Equivalent")]))

    _save_single(plot_panel, f"{prefix}_acc_fwd_vs_bkw",
                 hue_col="is_fwd", palette=PAL_DIR,
                 hue_order=[True, False],
                 hue_label_map={True: "Forward", False: "Backward"},
                 title="Forward vs. backward",
                 inline_legend=(PAL_DIR, [(True, "Forward"), (False, "Backward")]))

    _save_single(plot_panel, f"{prefix}_acc_yes_vs_no",
                 hue_col="answer", palette=PAL_ANS,
                 hue_order=["yes", "no"],
                 hue_label_map={"yes": "Answer = yes", "no": "Answer = no"},
                 title="By ground-truth answer",
                 inline_legend=(PAL_ANS, [("yes", "Yes"), ("no", "No")]))


def main():
    for ds in ("pos", "depth"):
        results = build_results_df(ds)
        # Print summary
        print(f"=== {ds} ===")
        for m in MODELS:
            for t in ("Original", "Equivalent"):
                mask = (results["model_type"] == m) & (results["type"] == t)
                acc = results.loc[mask, "correct"].mean()
                print(f"  {PRETTY[m]:<14} {t:<11}: {acc:.2%}")
        ylim = (0.4, 1.02) if ds == "pos" else (0.4, 1.02)
        # Adjust if any value drops below the floor
        if results["correct"].groupby([results["num_elements"], results["model_label"]]).mean().min() < 0.4:
            ylim = (0.0, 1.02)
        plot_all(ds, results, prefix=f"gpt5_{ds}", ylim=ylim)
        print(f"  -> figures/gpt/gpt5_{ds}_*.{{pdf,png}}")
    print("Done.")


if __name__ == "__main__":
    main()
