"""Plot training and eval loss curves for the 9B and 27B no-leak LoRA runs.

Parses the trainer-stdout logs that look like:

    {'loss': '0.66', 'grad_norm': '0.15', 'learning_rate': '0.0002', ...,
     'mean_token_accuracy': '0.83', 'epoch': '0.18'}
    {'eval_loss': '0.66', 'eval_runtime': ..., 'eval_mean_token_accuracy': '0.83',
     'epoch': '0.18'}

(The training script prints these dicts directly to stdout each `logging_steps`/`eval_steps`.)

Run from repo root:
    .venv-train/bin/python scripts/plot_lora_training_curves.py
Output:
    figures/qwen_lora_main/training_curves.{pdf,png}
    figures/qwen_lora_main/training_curves_zoom.{pdf,png}  (eval-only zoom)
"""
from __future__ import annotations

import ast
import re
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


REPO = Path(__file__).resolve().parents[1]

RUNS = {
    "Qwen3.5-9B+LoRA(no-leak)":  REPO / "experiments/finetune_qwen3.5-9b_lora_noleak.log",
}
COLORS = {
    "Qwen3.5-9B+LoRA(no-leak)":  "#55a868",
}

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

LOG_LINE_RE = re.compile(r"^\{'(loss|eval_loss).*\}$")


def parse_log(path: Path) -> tuple[list[dict], list[dict]]:
    """Return (train_rows, eval_rows). Each row has 'epoch' and other fields as floats."""
    train, evalr = [], []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not LOG_LINE_RE.match(line):
                continue
            try:
                d = ast.literal_eval(line)
            except (ValueError, SyntaxError):
                continue
            row = {k: float(v) if isinstance(v, str) and v.replace(".", "").replace("-", "").replace("e", "").replace("+", "").isdigit() else v
                   for k, v in d.items()}
            # Coerce known numeric fields explicitly.
            for k in ("loss", "eval_loss", "epoch", "grad_norm", "learning_rate",
                      "mean_token_accuracy", "eval_mean_token_accuracy"):
                if k in row and isinstance(row[k], str):
                    try:
                        row[k] = float(row[k])
                    except ValueError:
                        pass
            if "eval_loss" in row:
                evalr.append(row)
            else:
                train.append(row)
    return train, evalr


def smooth(xs, ys, win=15):
    """Running mean (boxcar). Skip the first/last few that are window-edge."""
    if len(ys) < win:
        return xs, ys
    kernel = np.ones(win) / win
    smoothed = np.convolve(ys, kernel, mode="valid")
    pad = (win - 1) // 2
    return xs[pad:-(win - 1 - pad)], smoothed


def plot_main(out_dir: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.7), sharex=True)

    ax_train = axes[0]
    ax_eval = axes[1]

    for label, log_path in RUNS.items():
        train, evalr = parse_log(log_path)
        if not train:
            print(f"WARN: no train rows in {log_path}")
            continue
        c = COLORS[label]
        # Raw training loss (light), smoothed (bold)
        x = [r["epoch"] for r in train]
        y = [r["loss"] for r in train]
        ax_train.plot(x, y, color=c, alpha=0.18, lw=0.6, label=None)
        xs, ys = smooth(np.asarray(x), np.asarray(y), win=15)
        ax_train.plot(xs, ys, color=c, lw=1.6, label=label)

        # Eval loss + eval token_acc on twin axes
        if evalr:
            ex = [r["epoch"] for r in evalr]
            ey = [r["eval_loss"] for r in evalr]
            ax_eval.plot(ex, ey, color=c, marker="o", lw=1.4, label=label)

    ax_train.set_xlabel("Epoch")
    ax_train.set_ylabel("Training loss")
    ax_train.set_title("(a) Training loss", loc="left", fontweight="bold")
    ax_train.legend(loc="upper right")
    ax_train.set_xlim(0, 1.0)

    ax_eval.set_xlabel("Epoch")
    ax_eval.set_ylabel("Validation loss")
    ax_eval.set_title("(b) Validation loss", loc="left", fontweight="bold")
    ax_eval.set_xlim(0, 1.0)
    ax_eval.legend(loc="upper right")

    fig.tight_layout(w_pad=1.4)
    for ext in ("pdf", "png"):
        fig.savefig(out_dir / f"training_curves.{ext}")
    plt.close(fig)
    print(f"Wrote training_curves.[pdf|png]")


def plot_token_acc(out_dir: Path) -> None:
    """Companion: validation token-level accuracy."""
    fig, ax = plt.subplots(figsize=(3.6, 2.7))
    for label, log_path in RUNS.items():
        _, evalr = parse_log(log_path)
        if not evalr:
            continue
        ex = [r["epoch"] for r in evalr]
        ey = [r.get("eval_mean_token_accuracy") for r in evalr]
        ax.plot(ex, ey, color=COLORS[label], marker="o", lw=1.4, label=label)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Validation token accuracy")
    ax.set_title("Validation token accuracy", loc="left", fontweight="bold")
    ax.set_xlim(0, 1.0)
    ax.legend(loc="lower right")
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(out_dir / f"training_token_acc.{ext}")
    plt.close(fig)
    print(f"Wrote training_token_acc.[pdf|png]")


def print_summary() -> None:
    print("\nSummary:")
    for label, log_path in RUNS.items():
        train, evalr = parse_log(log_path)
        n_train = len(train)
        n_eval = len(evalr)
        if train:
            first_loss = train[0]["loss"]
            last_loss = train[-1]["loss"]
        else:
            first_loss = last_loss = float("nan")
        print(f"  {label}:")
        print(f"    train rows: {n_train}  (first loss={first_loss:.3f}  last loss={last_loss:.3f})")
        print(f"    eval rows : {n_eval}")
        for r in evalr:
            print(f"      epoch={r['epoch']:.3f}  eval_loss={r['eval_loss']:.4f}  "
                  f"eval_token_acc={r.get('eval_mean_token_accuracy', float('nan')):.4f}")


def main() -> None:
    out_dir = REPO / "figures/qwen_lora_main"
    out_dir.mkdir(parents=True, exist_ok=True)
    plot_main(out_dir)
    plot_token_acc(out_dir)
    print_summary()
    print(f"\nFigures saved to {out_dir}")


if __name__ == "__main__":
    main()
