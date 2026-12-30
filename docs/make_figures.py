"""Draw the figures of docs/REPORT.md into docs/img/.

    .venv\\Scripts\\python docs/make_figures.py

Reads checkpoints/ and reports/ (not in git), so it runs only where the models were evaluated.
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "img"
BLUE, ORANGE, INK, MUTED, GRID = "#257de0", "#f47230", "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.family": "Segoe UI", "font.size": 10, "text.color": INK, "axes.edgecolor": GRID,
                     "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED, "savefig.dpi": 160})


def load(path: str):
    return json.loads((ROOT / path).read_text(encoding="utf-8"))


def axes(title: str, height: float = 3.4):
    fig, ax = plt.subplots(figsize=(7, height), layout="constrained")
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_axisbelow(True)
    ax.set_title(title, loc="left", fontsize=12, color=INK, pad=12)
    return fig, ax


def learning_curves() -> None:
    fig, ax = axes("Both models level off after about 40 epochs")
    for name, label, color, shift in [("cnn_transformer", "CNN-Transformer", BLUE, 7), ("lstm", "LSTM", ORANGE, -7)]:
        h = load(f"checkpoints/islr_{name}.history.json")
        y = [100 * e["top1"] for e in h]
        ax.plot([e["epoch"] for e in h], y, color=color, lw=2, label=label)
        ax.annotate(f"best {max(y):.1f}%", (h[-1]["epoch"], y[-1]), xytext=(6, shift), textcoords="offset points", va="center")
    ax.set(xlabel="Epoch", ylabel="Top-1 on 3 unseen ISLR signers (%)", ylim=(0, 70), xlim=(0, 68))
    ax.set_xticks(range(0, 61, 10))
    ax.grid(axis="y", color=GRID)
    ax.legend(frameon=False, loc="lower right")
    fig.savefig(OUT / "learning_curves.png")


def model_comparison() -> None:
    # The first two come from the reports. The last two are copied from docs/RESULTS.md (averaged run, Kaggle run).
    rows = [("LSTM, ISLR", 100 * load("reports/islr_lstm/report.json")["top1"]),
            ("CNN-Transformer, ISLR", 100 * load("reports/islr_cnn_transformer/report.json")["top1"]),
            ("Both averaged, ISLR", 62.1),
            ("CNN-Transformer, ISLR + PopSign", 66.5)]
    fig, ax = axes("More training data helped most, but the 75% target was missed", 2.6)
    bars = ax.barh([r[0] for r in rows], [r[1] for r in rows], color=BLUE, height=0.55)
    ax.bar_label(bars, fmt="%.1f%%", padding=-40, color="white")
    ax.axvline(75, color=MUTED, lw=1, ls="--")
    ax.text(76, 1.5, "target 75%", color=MUTED, va="center")
    ax.invert_yaxis()
    ax.tick_params(axis="y", length=0, labelcolor=INK)
    ax.set(xlabel="Top-1 on the same 13,220 clips of 3 unseen ISLR signers (%)", xlim=(0, 100))
    ax.grid(axis="x", color=GRID)
    fig.savefig(OUT / "model_comparison.png")


def hand_frames() -> None:
    bins = load("reports/islr_cnn_transformer/analysis.json")["by_hand_frames"]
    fig, ax = axes("Clips with few hand frames are the hardest")
    labels = [f"{b['bin'].replace('-', '–')}\n({b['share']:.0%} of clips)" for b in bins]
    bars = ax.bar(labels, [100 * b["top1"] for b in bins], color=BLUE, width=0.6)
    ax.bar_label(bars, fmt="%.0f%%", padding=3, color=INK)
    ax.set(xlabel="Frames in the clip with a detected hand", ylabel="Top-1 (%)", ylim=(0, 80))
    ax.grid(axis="y", color=GRID)
    fig.savefig(OUT / "hand_frames.png")


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    for figure in (learning_curves, model_comparison, hand_frames):
        figure()
    print("figures written to", OUT)
