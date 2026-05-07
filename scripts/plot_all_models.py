"""All-models comparison figures on the pos and depth datasets.

Produces:
  figures/all_models/all_models_pos_*.{pdf,png}    -- 8 models on pos
  figures/all_models/all_models_depth_*.{pdf,png}  -- 5 models on depth

Sources per (model, dataset):
  - GPT-5, GPT-5-mini, GPT-4.1, GPT-4o (pos and depth):
      raw batch outputs in data/batch_output/, scored in-memory.
  - GPT-4o-mini, GPT-4.1-mini (pos only):
      pre-scored JSONL in experiments/eval_gpt_batch_request/.
  - Qwen3.5-9B (pos and depth):
      pre-scored JSONL in experiments/eval_qwen3.5-9b/.
  - Qwen3.5-27B (pos only):
      pre-scored JSONL in experiments/eval_qwen3.5-27b/.

GPT-4 scored fields are re-extracted from `model_response` because the
upstream gpt-4.1-mini scoring is buggy (2000/4000 wrong `correct` fields).
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.lines import Line2D

ROOT = Path(__file__).resolve().parent.parent
FIG_DIR = ROOT / "figures/all_models"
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
    "legend.fontsize": 7,
    "legend.frameon": False,
    "lines.linewidth": 1.3,
    "lines.markersize": 4.0,
    "axes.grid": True,
    "grid.alpha": 0.35,
    "grid.linewidth": 0.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
})

# ---- Dataset paths (ground truth) ----
DATASETS = {
    "pos": {
        "shuf": {
            "org": ROOT / "data/datasets/original_questions_pos_minN4_maxN2048_shufnames.jsonl",
            "eqv": ROOT / "data/datasets/equivalent_questions_pos_minN4_maxN2048_shufnames.jsonl",
        },
        "base2": {  # pre-shufnames; same questions, different name pool
            "org": ROOT / "data/datasets/original_questions_base2_maxExp11_minExp2.jsonl",
            "eqv": ROOT / "data/datasets/equivalent_questions_base2_maxExp11_minExp2.jsonl",
        },
    },
    "depth": {
        "shuf": {
            "org": ROOT / "data/datasets/original_questions_depth_minN4_maxN64_shufnames.jsonl",
            "eqv": ROOT / "data/datasets/equivalent_questions_depth_minN4_maxN64_shufnames.jsonl",
        },
    },
}

# ---- Sources per (model, dataset) ----
# Each entry: dict with kind in {raw, scored} and the relevant paths.
SOURCES: dict[tuple[str, str], dict] = {
    # GPT-4 mini variants — new shufnames runs.
    ("GPT-4o-mini", "pos"): {
        "kind": "raw", "ds_variant": "shuf",
        "org": ROOT / "data/batch_output/20260506-183651_batch_request_original_gpt-4o-mini_basepos_maxExpminN4_minExpmaxN2048_output.jsonl",
        "eqv": ROOT / "data/batch_output/20260506-183651_batch_request_equivalent_gpt-4o-mini_basepos_maxExpminN4_minExpmaxN2048_output.jsonl",
    },
    ("GPT-4o-mini", "depth"): {
        "kind": "raw", "ds_variant": "shuf",
        "org": ROOT / "data/batch_output/20260506-183652_batch_request_original_gpt-4o-mini_basedepth_maxExpminN4_minExpmaxN64_output.jsonl",
        "eqv": ROOT / "data/batch_output/20260506-183652_batch_request_equivalent_gpt-4o-mini_basedepth_maxExpminN4_minExpmaxN64_output.jsonl",
    },
    ("GPT-4.1-mini", "pos"): {
        "kind": "raw", "ds_variant": "shuf",
        "org": ROOT / "data/batch_output/20260506-183653_batch_request_original_gpt-4.1-mini_basepos_maxExpminN4_minExpmaxN2048_output.jsonl",
        "eqv": ROOT / "data/batch_output/20260506-183653_batch_request_equivalent_gpt-4.1-mini_basepos_maxExpminN4_minExpmaxN2048_output.jsonl",
    },
    ("GPT-4.1-mini", "depth"): {
        "kind": "raw", "ds_variant": "shuf",
        "org": ROOT / "data/batch_output/20260506-183654_batch_request_original_gpt-4.1-mini_basedepth_maxExpminN4_minExpmaxN64_output.jsonl",
        "eqv": ROOT / "data/batch_output/20260506-183654_batch_request_equivalent_gpt-4.1-mini_basedepth_maxExpminN4_minExpmaxN64_output.jsonl",
    },
    # Large GPT-4 variants — new shufnames runs.
    ("GPT-4o", "pos"): {
        "kind": "raw", "ds_variant": "shuf",
        "org": ROOT / "data/batch_output/20260506-170129_batch_request_original_gpt-4o_basepos_maxExpminN4_minExpmaxN2048_output.jsonl",
        "eqv": ROOT / "data/batch_output/20260506-170129_batch_request_equivalent_gpt-4o_basepos_maxExpminN4_minExpmaxN2048_output.jsonl",
    },
    ("GPT-4o", "depth"): {
        "kind": "raw", "ds_variant": "shuf",
        "org": ROOT / "data/batch_output/20260506-170130_batch_request_original_gpt-4o_basedepth_maxExpminN4_minExpmaxN64_output.jsonl",
        "eqv": ROOT / "data/batch_output/20260506-170130_batch_request_equivalent_gpt-4o_basedepth_maxExpminN4_minExpmaxN64_output.jsonl",
    },
    ("GPT-4.1", "pos"): {
        "kind": "raw", "ds_variant": "shuf",
        "org": ROOT / "data/batch_output/20260506-170127_batch_request_original_gpt-4.1_basepos_maxExpminN4_minExpmaxN2048_output.jsonl",
        "eqv": ROOT / "data/batch_output/20260506-170127_batch_request_equivalent_gpt-4.1_basepos_maxExpminN4_minExpmaxN2048_output.jsonl",
    },
    ("GPT-4.1", "depth"): {
        "kind": "raw", "ds_variant": "shuf",
        "org": ROOT / "data/batch_output/20260506-170128_batch_request_original_gpt-4.1_basedepth_maxExpminN4_minExpmaxN64_output.jsonl",
        "eqv": ROOT / "data/batch_output/20260506-170128_batch_request_equivalent_gpt-4.1_basedepth_maxExpminN4_minExpmaxN64_output.jsonl",
    },
    # GPT-5 family — already on new shufnames data.
    ("GPT-5-mini", "pos"): {
        "kind": "raw", "ds_variant": "shuf",
        "org": ROOT / "data/batch_output/20260505-175935_batch_request_original_gpt-5-mini_basepos_maxExpminN4_minExpmaxN2048_output.jsonl",
        "eqv": ROOT / "data/batch_output/20260505-175935_batch_request_equivalent_gpt-5-mini_basepos_maxExpminN4_minExpmaxN2048_output.jsonl",
    },
    ("GPT-5-mini", "depth"): {
        "kind": "raw", "ds_variant": "shuf",
        "org": ROOT / "data/batch_output/20260505-175936_batch_request_original_gpt-5-mini_basedepth_maxExpminN4_minExpmaxN64_output.jsonl",
        "eqv": ROOT / "data/batch_output/20260505-175936_batch_request_equivalent_gpt-5-mini_basedepth_maxExpminN4_minExpmaxN64_output.jsonl",
    },
    ("GPT-5", "pos"): {
        "kind": "raw", "ds_variant": "shuf",
        "org": ROOT / "data/batch_output/20260505-175934_batch_request_original_gpt-5_basepos_maxExpminN4_minExpmaxN2048_output.jsonl",
        "eqv": ROOT / "data/batch_output/20260505-175934_batch_request_equivalent_gpt-5_basepos_maxExpminN4_minExpmaxN2048_output.jsonl",
    },
    ("GPT-5", "depth"): {
        "kind": "raw", "ds_variant": "shuf",
        "org": ROOT / "data/batch_output/20260505-175935_batch_request_original_gpt-5_basedepth_maxExpminN4_minExpmaxN64_output.jsonl",
        "eqv": ROOT / "data/batch_output/20260505-175935_batch_request_equivalent_gpt-5_basedepth_maxExpminN4_minExpmaxN64_output.jsonl",
    },
    # Qwen — shufnames (no-leak) runs for both pos and depth.
    ("Qwen3.5-9B", "pos"): {
        "kind": "scored", "ds_variant": "shuf",
        "org": ROOT / "experiments/eval_qwen3.5-9b_noleak/20260505-172851_original_basepos_maxExpminN4_minExpmaxN2048.jsonl",
        "eqv": ROOT / "experiments/eval_qwen3.5-9b_noleak/20260505-172851_equivalent_basepos_maxExpminN4_minExpmaxN2048.jsonl",
    },
    ("Qwen3.5-9B", "depth"): {
        "kind": "scored", "ds_variant": "shuf",
        "org": ROOT / "experiments/eval_qwen3.5-9b_noleak/20260505-172851_original_basedepth_maxExpminN4_minExpmaxN64.jsonl",
        "eqv": ROOT / "experiments/eval_qwen3.5-9b_noleak/20260505-172851_equivalent_basedepth_maxExpminN4_minExpmaxN64.jsonl",
    },
    ("Qwen3.5-27B", "pos"): {
        "kind": "scored", "ds_variant": "shuf",
        "org": ROOT / "experiments/eval_qwen3.5-27b_noleak/20260506-003624_original_basepos_maxExpminN4_minExpmaxN2048.jsonl",
        "eqv": ROOT / "experiments/eval_qwen3.5-27b_noleak/20260506-003624_equivalent_basepos_maxExpminN4_minExpmaxN2048.jsonl",
    },
    ("Qwen3.5-27B", "depth"): {
        "kind": "scored", "ds_variant": "shuf",
        "org": ROOT / "experiments/eval_qwen3.5-27b_noleak/20260506-003624_original_basedepth_maxExpminN4_minExpmaxN64.jsonl",
        "eqv": ROOT / "experiments/eval_qwen3.5-27b_noleak/20260506-003624_equivalent_basedepth_maxExpminN4_minExpmaxN64.jsonl",
    },
}

# Display order; only rows with a (model, ds) key in SOURCES are plotted per dataset.
MODEL_ORDER = [
    "GPT-4o-mini", "GPT-4o",
    "GPT-4.1-mini", "GPT-4.1",
    "GPT-5-mini", "GPT-5",
    "Qwen3.5-9B", "Qwen3.5-27B",
]

PAL_MOD = {
    "GPT-4o-mini":   "#a6cee3", "GPT-4o":   "#1f78b4",
    "GPT-4.1-mini":  "#fdbf6f", "GPT-4.1":  "#ff7f00",
    "GPT-5-mini":    "#b2df8a", "GPT-5":    "#33a02c",
    "Qwen3.5-9B":    "#cab2d6", "Qwen3.5-27B": "#6a3d9a",
}
MK = {
    "GPT-4o-mini": "o", "GPT-4o": "o",
    "GPT-4.1-mini": "D", "GPT-4.1": "D",
    "GPT-5-mini": "s", "GPT-5": "s",
    "Qwen3.5-9B": "^", "Qwen3.5-27B": "^",
}
LS = {
    "GPT-4o-mini": "--", "GPT-4o": "-",
    "GPT-4.1-mini": "--", "GPT-4.1": "-",
    "GPT-5-mini": "--", "GPT-5": "-",
    "Qwen3.5-9B": "--", "Qwen3.5-27B": "-",
}
MFC = {
    "GPT-4o-mini": "none", "GPT-4o": None,
    "GPT-4.1-mini": "none", "GPT-4.1": None,
    "GPT-5-mini": "none", "GPT-5": None,
    "Qwen3.5-9B": "none", "Qwen3.5-27B": None,
}

PAL_OEQ = {"Original": "#1f77b4", "Equivalent": "#d62728"}
PAL_DIR = {True: "#2ca02c", False: "#9467bd"}
PAL_ANS = {"yes": "#1f77b4", "no": "#d62728"}

X_TICKS_BY_DS = {
    "pos": [4, 16, 64, 256, 1024],
    "depth": [4, 8, 16, 32, 64],
}

YN_RE = re.compile(r"\b(yes|no)\b", re.IGNORECASE)


def extract_yn(text):
    if not text:
        return None
    m = YN_RE.search(text)
    return m.group(1).lower() if m else None


def _load_jsonl(path: Path) -> list[dict]:
    out = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                out.append(json.loads(line))
    return out


def _load_pair(model: str, ds_name: str) -> pd.DataFrame | None:
    src = SOURCES.get((model, ds_name))
    if src is None:
        return None
    if not src["org"].exists() or not src["eqv"].exists():
        return None

    frames = []
    if src["kind"] == "raw":
        # Score in-memory from batch outputs against ground-truth dataset.
        gt = DATASETS[ds_name][src["ds_variant"]]
        for split, lbl, resp_path, gt_path in (("org", "Original", src["org"], gt["org"]),
                                                 ("eqv", "Equivalent", src["eqv"], gt["eqv"])):
            responses: dict[str, str | None] = {}
            for line in open(resp_path):
                line = line.strip()
                if not line:
                    continue
                o = json.loads(line)
                try:
                    text = o["response"]["body"]["choices"][0]["message"]["content"]
                except (KeyError, TypeError):
                    text = None
                responses[o["custom_id"]] = extract_yn(text)
            items = _load_jsonl(gt_path)
            recs = []
            for i, d in enumerate(items, 1):
                pred = responses.get(f"request-{i}")
                recs.append({
                    "correct": (pred == d["answer"]) if pred is not None else False,
                    "is_fwd": d["is_fwd"],
                    "answer": d["answer"],
                    "num_elements": int(d["num_elements"]),
                    "type": lbl,
                })
            frames.append(pd.DataFrame(recs))
    else:  # "scored"
        for split, lbl, path in (("org", "Original", src["org"]),
                                  ("eqv", "Equivalent", src["eqv"])):
            df = pd.DataFrame(_load_jsonl(path))
            yn = df.get("extracted_answer")
            extracted = df["model_response"].fillna("").map(extract_yn)
            yn = extracted if yn is None else yn.fillna(extracted)
            df["correct"] = (yn == df["answer"].str.lower()).fillna(False)
            df["type"] = lbl
            df = df[["correct", "is_fwd", "answer", "num_elements", "type"]]
            frames.append(df)

    out = pd.concat(frames, ignore_index=True)
    out["model_label"] = model
    out["num_elements"] = out["num_elements"].astype(int)
    return out


def build_results(ds_name: str) -> pd.DataFrame:
    frames = []
    for m in MODEL_ORDER:
        df = _load_pair(m, ds_name)
        if df is not None and len(df) > 0:
            frames.append(df)
    if not frames:
        return pd.DataFrame()
    return pd.concat(frames, ignore_index=True)


# ---- Plot helpers ----

def _fmt_n(v):
    return f"{v//1024}K" if v >= 1024 else str(int(v))


def _format_x(ax, ticks):
    ax.set_xscale("log", base=2)
    ax.set_xticks(ticks)
    ax.set_xticklabels([_fmt_n(v) for v in ticks])
    ax.tick_params(axis="x", which="minor", length=0)
    ax.set_xlabel("Number of elements $N$ (log scale)")


def _format_y(ax, ylim=(0.0, 1.02)):
    ax.set_ylim(*ylim)
    ax.set_ylabel("Accuracy")
    ax.axhline(0.5, color="gray", lw=0.6, ls=":", alpha=0.7, zorder=0)


def acc_table(df, group_col):
    return (df.groupby(["num_elements", group_col, "model_label"])["correct"]
              .mean().reset_index(name="accuracy"))


def plot_panel(ax, df, hue_col, palette, ticks, models, hue_order=None, hue_label_map=None,
               title="", ylim=(0.0, 1.02)):
    table = acc_table(df, hue_col)
    if hue_order is None:
        hue_order = sorted(table[hue_col].unique())
    for h in hue_order:
        for m in models:
            sub = table[(table[hue_col] == h) & (table["model_label"] == m)].sort_values("num_elements")
            if sub.empty:
                continue
            label_h = hue_label_map[h] if hue_label_map else str(h)
            mfc = MFC.get(m)
            ax.plot(sub["num_elements"], sub["accuracy"],
                    color=palette[h], linestyle=LS[m], marker=MK[m],
                    markerfacecolor=mfc if mfc is not None else palette[h],
                    markeredgecolor=palette[h],
                    markeredgewidth=0.7 if mfc == "none" else 0,
                    label=f"{label_h} · {m}")
    _format_x(ax, ticks)
    _format_y(ax, ylim=ylim)
    ax.set_title(title, loc="left", fontweight="bold")


def plot_overall_panel(ax, df, ticks, models, title="", show_legend=True,
                       legend_kw=None, ylim=(0.0, 1.02)):
    table = (df.groupby(["num_elements", "model_label"])["correct"]
               .mean().reset_index(name="accuracy"))
    for m in models:
        sub = table[table["model_label"] == m].sort_values("num_elements")
        if sub.empty:
            continue
        mfc = MFC.get(m)
        ax.plot(sub["num_elements"], sub["accuracy"],
                color=PAL_MOD[m], linestyle=LS[m], marker=MK[m],
                markerfacecolor=mfc if mfc is not None else PAL_MOD[m],
                markeredgecolor=PAL_MOD[m],
                markeredgewidth=0.7 if mfc == "none" else 0,
                label=m)
    _format_x(ax, ticks)
    _format_y(ax, ylim=ylim)
    ax.set_title(title, loc="left", fontweight="bold")
    if show_legend:
        kw = dict(loc="lower left", ncol=2, columnspacing=1.0,
                  handlelength=1.6, handletextpad=0.4, borderpad=0.3,
                  labelspacing=0.25, fontsize=7)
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


def model_style_handles(models):
    handles = []
    for m in models:
        mfc = MFC.get(m)
        handles.append(Line2D([0], [0], color="black",
                              linestyle=LS[m], marker=MK[m],
                              markerfacecolor=mfc if mfc is not None else "black",
                              markeredgecolor="black",
                              markeredgewidth=0.7 if mfc == "none" else 0,
                              lw=1.0, label=m))
    return handles


def plot_dataset(ds_name: str):
    results = build_results(ds_name)
    if results.empty:
        print(f"No data for {ds_name}; skipping.")
        return

    models = [m for m in MODEL_ORDER if m in results["model_label"].unique().tolist()]
    print(f"\n=== {ds_name} ({len(models)} models) ===")
    for m in models:
        for t in ("Original", "Equivalent"):
            mask = (results["model_label"] == m) & (results["type"] == t)
            n = int(mask.sum())
            acc = results.loc[mask, "correct"].mean() if n else float("nan")
            print(f"  {m:<14} {t:<11}: {acc:.2%}  ({n})")

    ticks = X_TICKS_BY_DS[ds_name]
    ylim = (0.0, 1.02)
    prefix = f"all_models_{ds_name}"

    # 2x2 invariance panels
    fig, axes = plt.subplots(2, 2, figsize=(7.4, 6.0), sharex=True, sharey=True)
    plot_overall_panel(axes[0, 0], results, ticks, models, title="(a) Overall",
                       show_legend=True, ylim=ylim)
    plot_panel(axes[0, 1], results, hue_col="type", palette=PAL_OEQ, ticks=ticks, models=models,
               hue_order=["Original", "Equivalent"],
               title="(b) Original vs. equivalent", ylim=ylim)
    color_only_legend(axes[0, 1], PAL_OEQ,
                      [("Original", "Original"), ("Equivalent", "Equivalent")])
    plot_panel(axes[1, 0], results, hue_col="is_fwd", palette=PAL_DIR, ticks=ticks, models=models,
               hue_order=[True, False],
               hue_label_map={True: "Forward", False: "Backward"},
               title="(c) Forward vs. backward", ylim=ylim)
    color_only_legend(axes[1, 0], PAL_DIR,
                      [(True, "Forward"), (False, "Backward")])
    plot_panel(axes[1, 1], results, hue_col="answer", palette=PAL_ANS, ticks=ticks, models=models,
               hue_order=["yes", "no"],
               hue_label_map={"yes": "Answer = yes", "no": "Answer = no"},
               title="(d) By ground-truth answer", ylim=ylim)
    color_only_legend(axes[1, 1], PAL_ANS,
                      [("yes", "Yes"), ("no", "No")])
    for ax in axes[0, :]:
        ax.set_xlabel("")
    for ax in axes[:, 1]:
        ax.set_ylabel("")
    fig.legend(handles=model_style_handles(models), loc="upper center",
               ncol=min(len(models), 4),
               bbox_to_anchor=(0.5, 1.005), handlelength=2.4, columnspacing=1.4,
               frameon=False, fontsize=7)
    fig.tight_layout(w_pad=1.0, h_pad=0.8, rect=(0, 0, 1, 0.94))
    for ext in ("pdf", "png"):
        fig.savefig(FIG_DIR / f"{prefix}_invariance_panels.{ext}")
    plt.close(fig)

    # 1x3 strip
    fig, axes = plt.subplots(1, 3, figsize=(7.6, 2.9), sharey=True)
    plot_panel(axes[0], results, hue_col="type", palette=PAL_OEQ, ticks=ticks, models=models,
               hue_order=["Original", "Equivalent"],
               title="(a) Original vs. equivalent", ylim=ylim)
    color_only_legend(axes[0], PAL_OEQ,
                      [("Original", "Original"), ("Equivalent", "Equivalent")])
    plot_panel(axes[1], results, hue_col="is_fwd", palette=PAL_DIR, ticks=ticks, models=models,
               hue_order=[True, False],
               hue_label_map={True: "Forward", False: "Backward"},
               title="(b) Forward vs. backward", ylim=ylim)
    color_only_legend(axes[1], PAL_DIR,
                      [(True, "Forward"), (False, "Backward")])
    plot_panel(axes[2], results, hue_col="answer", palette=PAL_ANS, ticks=ticks, models=models,
               hue_order=["yes", "no"],
               hue_label_map={"yes": "Yes", "no": "No"},
               title="(c) By ground-truth answer", ylim=ylim)
    color_only_legend(axes[2], PAL_ANS, [("yes", "Yes"), ("no", "No")])
    for ax in axes:
        ax.set_xlabel("")
    for ax in axes[1:]:
        ax.set_ylabel("")
    fig.supxlabel("Number of elements $N$ (log scale)", y=0.02, fontsize=9)
    fig.legend(handles=model_style_handles(models), loc="upper center",
               ncol=min(len(models), 4),
               bbox_to_anchor=(0.5, 1.02), handlelength=2.4, columnspacing=1.4,
               frameon=False, fontsize=7)
    fig.tight_layout(w_pad=1.4, rect=(0, 0.04, 1, 0.90))
    for ext in ("pdf", "png"):
        fig.savefig(FIG_DIR / f"{prefix}_invariance_strip.{ext}")
    plt.close(fig)

    # Standalone single-panel figures
    def _save_single(panel_fn, fname, inline_legend=None, **panel_kwargs):
        fig, ax = plt.subplots(figsize=(4.0, 3.0))
        panel_fn(ax, results, ticks=ticks, models=models, ylim=ylim, **panel_kwargs)
        if inline_legend is not None:
            palette, labels = inline_legend
            handles = [Line2D([0], [0], color=palette[k], lw=1.8, label=lbl)
                       for k, lbl in labels]
            handles += model_style_handles(models)
            ax.legend(handles=handles, loc="lower left", handlelength=2.0,
                      borderpad=0.3, labelspacing=0.2, fontsize=6, ncol=2,
                      columnspacing=0.8)
        fig.tight_layout()
        for ext in ("pdf", "png"):
            fig.savefig(FIG_DIR / f"{fname}.{ext}")
        plt.close(fig)

    _save_single(plot_overall_panel, f"{prefix}_acc_by_scale", title="Overall")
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
    print(f"  -> figures/all_models/{prefix}_*.{{pdf,png}}")


def main():
    for ds in ("pos", "depth"):
        plot_dataset(ds)
    print("\nDone.")


if __name__ == "__main__":
    main()
