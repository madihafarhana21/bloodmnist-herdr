"""Collect the bake-off results and render the comparison table + plot.

Reads worktrees/bake-*/results/*.json (each approach lives on its own branch,
checked out as a worktree) plus any results/*.json already merged to main, prints a markdown table, and writes
assets/accuracy_params_time.png.

Run from the repo root:  python make_report.py
"""
import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, NullFormatter

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "assets" / "accuracy_params_time.png"

LABELS = {
    "classical": "Classical (PCA + GBDT/LogReg)",
    "cnn_scratch": "Small CNN from scratch",
    "resnet18_transfer": "ResNet-18 transfer (timm)",
}
# Fixed categorical order (blue, orange, aqua); colour follows the approach.
COLORS = {"classical": "#257de0", "cnn_scratch": "#f47230", "resnet18_transfer": "#00b894"}
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"


def load():
    paths = sorted(ROOT.glob("worktrees/bake-*/results/*.json")) + sorted(ROOT.glob("results/*.json"))
    rows = {}
    for p in paths:  # worktree copy wins over a merged copy on main
        r = json.loads(p.read_text())
        rows.setdefault(r["approach"], r)
    return sorted(rows.values(), key=lambda r: r["accuracy"])


def table(rows):
    lines = [
        "| Approach | Test accuracy | Macro-F1 | AUC (OvR) | Params | Train time |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for r in sorted(rows, key=lambda r: -r["accuracy"]):
        lines.append(
            f"| {LABELS.get(r['approach'], r['approach'])} | {r['accuracy']:.4f} | {r['macro_f1']:.4f} "
            f"| {r['auc_ovr']:.4f} | {r['n_params']:,} | {r['train_seconds'] / 60:.1f} min |"
        )
    return "\n".join(lines)


def plot(rows):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), sharey=True)
    panels = [
        ("n_params", "Parameters (log scale)", lambda v: f"{v / 1e6:.1f}M" if v >= 1e6 else f"{v / 1e3:.0f}k"),
        ("train_seconds", "Training time, CPU (log scale)", lambda v: f"{v / 60:.0f} min"),
    ]
    for ax, (key, xlabel, fmt) in zip(axes, panels):
        for r in rows:
            x, y = r[key], r["accuracy"] * 100
            above = r["approach"] == "resnet18_transfer"  # CNN & classical labelled below
            ax.scatter(x, y, s=110, color=COLORS[r["approach"]], edgecolor="white", linewidth=2, zorder=3,
                       label=LABELS[r["approach"]])
            ax.annotate(f"{LABELS[r['approach']].split(' (')[0]}\n{y:.1f}% · {fmt(x)}", (x, y),
                        xytext=(0, 12 if above else -14), textcoords="offset points",
                        ha="center", va="bottom" if above else "top",
                        fontsize=8.5, color=INK)
        ax.set_xscale("log")
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _, f=fmt: f(v)))
        ax.xaxis.set_minor_formatter(NullFormatter())
        if key == "train_seconds":
            ax.set_xticks([m * 60 for m in (2, 5, 10, 30, 60, 120)])
        ax.set_xlabel(xlabel, color=INK2)
        ax.grid(True, which="major", color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        for s in ("left", "bottom"):
            ax.spines[s].set_color("#bbbbbb")
        ax.tick_params(colors=INK2, labelsize=9)
        lo, hi = min(r[key] for r in rows), max(r[key] for r in rows)
        ax.set_xlim(lo / 2, hi * 2)
    axes[0].set_ylabel("Test accuracy (%)", color=INK2)
    axes[0].set_ylim(80, 101)
    axes[0].set_yticks(range(80, 101, 5))
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, frameon=False, fontsize=9)
    fig.suptitle("BloodMNIST bake-off: accuracy vs. model size vs. training cost", color=INK, fontsize=12)
    fig.tight_layout(rect=(0, 0.07, 1, 0.97))
    OUT.parent.mkdir(exist_ok=True)
    fig.savefig(OUT, dpi=150, facecolor="white")
    print(f"wrote {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    rows = load()
    print(table(rows))
    plot(rows)
