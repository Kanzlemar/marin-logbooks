# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0
"""Plot D1024 paired learning curves and early forecasts from seed_curves.py."""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from .joint_figure import GRAY, TEAL
from .recipe_figure import BLUE, INK, RUST

STYLES = {
    "ordinary": ("16\u00d7 baseline", INK, "o"),
    "odds32": ("32\u00d7 sampling", TEAL, "s"),
    "global20": ("2\u00d7 global attention LR", RUST, "^"),
}


def speed_figure(report: dict, output: Path):
    """Show the extended first seed and how strongly token ratios depend on the baseline slope."""
    results = report["results"]["equal"]
    fig, (curve, speed) = plt.subplots(1, 2, figsize=(13.7, 5.6), gridspec_kw={"width_ratios": [1.1, 1]})
    fig.subplots_adjust(left=0.079, right=0.957, bottom=0.255, top=0.695, wspace=0.22)
    fig.text(0.044, 0.9, "How much training would match this gain?", weight="bold", fontsize=20)
    fig.text(
        0.044,
        0.83,
        "Left shows one shuffle at every save. "
        "Right compares the early prediction with interpolated 16\u00d7 equivalents across all three shuffles.",
        color=GRAY,
    )
    idx = report["metrics"].index("gain4")
    for ax in (curve, speed):
        ax.set_axisbelow(True)
        ax.tick_params(length=0, pad=6)
        ax.grid(axis="y", color="#e1e8ee", linewidth=0.8)
    curve.set_title("Gain over 4K   ·   mBPB, seed 262144", loc="left", pad=16, weight="bold", fontsize=13)
    steps = report["steps"]
    for arm, (name, color, marker) in STYLES.items():
        y = np.array(results["first_seed"][arm])[:, idx] * 1000
        curve.plot(range(len(y)), y, marker=marker, color=color, label=name, lw=2, ms=5)
    curve.set_xticks(range(8), [2, 4, 8, 16, *steps])
    curve.set_xlabel("Extension updates", color=GRAY, labelpad=8)
    speed.set_title("Equivalent tokens   ·   three paired seeds", loc="left", pad=16, weight="bold", fontsize=13)
    speed.set_yscale("log", base=2)
    speed.set_yticks([0.5, 1, 2, 4, 8], ["0.5\u00d7", "1\u00d7", "2\u00d7", "4\u00d7", "8\u00d7"])
    speed.set_ylim(0.34, 8.3)
    speed.axhline(1, lw=1, color=INK)
    speed.axvspan(-0.5, 0.5, color="#f0f5fa", zorder=-1)
    speed.set_xticks(range(5), ["Early fit", *steps])
    speed.set_xlim(-0.5, 4.5)
    speed.set_xlabel("Extension updates", color=GRAY, labelpad=8)
    for j, arm in enumerate(("odds32", "global20")):
        _, color, marker = STYLES[arm]
        val = results["contrasts"][arm]["gain4"]
        for i, ratio in enumerate([val["early_speed"], *val["equivalent_speed"]]):
            x = i + (j - 0.5) * 0.36
            if ratio is None:
                speed.text(x, 0.4, "n/a", fontsize=9, color=color, ha="center", va="center")
                continue
            speed.scatter(x, ratio, color=color, marker=marker, s=52, zorder=4)
            speed.annotate(
                f"{ratio:.2f}\u00d7",
                (x, ratio),
                xytext=(0, 9 if ratio >= 1 else -17),
                textcoords="offset points",
                color=color,
                ha="center",
                fontsize=9,
            )
    fig.legend(
        *curve.get_legend_handles_labels(),
        loc="center left",
        bbox_to_anchor=(0.034, 0.125),
        frameon=False,
        ncol=3,
        fontsize=10,
    )
    fig.text(
        0.044,
        0.046,
        "1\u00d7 means equal training tokens. "
        "n/a means no rising adjacent baseline segment brackets the gain. Ratios exclude wall time.",
        color=GRAY,
        fontsize=10,
    )
    fig.savefig(output, dpi=150)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    report = json.loads(args.report.read_text())
    results = report["results"]["equal"]
    steps = report["steps"]
    plt.rcParams.update(
        {
            "font.size": 11,
            "text.color": INK,
            "xtick.color": GRAY,
            "ytick.color": GRAY,
            "axes.spines.left": False,
            "axes.spines.right": False,
            "axes.spines.top": False,
            "axes.edgecolor": "#cdd8e0",
            "axes.titlecolor": INK,
        }
    )
    fig, axes = plt.subplots(2, 2, figsize=(13.7, 9))
    fig.subplots_adjust(left=0.092, right=0.958, bottom=0.162, top=0.784, wspace=0.23, hspace=0.53)
    fig.text(0.045, 0.94, "Mochiko D1024   /   Learning to use 262K tokens", fontsize=21, weight="bold")
    fig.text(
        0.045,
        0.898,
        "Each update adds 4.19M tokens. The three recipes start from one 65K checkpoint. "
        "Books and code have equal weight.",
        color=GRAY,
    )
    for ax in axes.flat:
        ax.grid(axis="y", color="#e1e8ee", linewidth=0.8)
        ax.set_axisbelow(True)
        ax.tick_params(length=0, pad=6)
    for ax, key, title in zip(
        axes[0], ["gain4", "full"], ["Context gain over 4K   ↑", "Full-context loss   ↓"], strict=True
    ):
        idx = report["metrics"].index(key)
        for arm, (name, color, marker) in STYLES.items():
            y = np.array(results["levels"][arm])[:, idx]
            ax.plot(range(4), y, marker=marker, color=color, label=name, lw=2, ms=6)
        ax.set_xticks(range(4), steps)
        ax.set_xlim(-0.17, 3.17)
        ax.set_title(title + "    ·    bits per byte", loc="left", pad=16, weight="bold", fontsize=13)
        ax.ticklabel_format(axis="y", useOffset=False)
    fig.legend(
        *axes[0, 0].get_legend_handles_labels(), loc="center left", bbox_to_anchor=(0.035, 0.856), frameon=False, ncol=3
    )
    for ax, arm in zip(axes[1], results["contrasts"], strict=True):
        name, color, marker = STYLES[arm]
        data = results["contrasts"][arm]["gain4"]
        effect, lo, hi = np.array(data["effect"]).T * 1000
        early = data["early"][0] * 1000
        ax.axvspan(1.5, 3.35, color="#f0f5fa", zorder=-1)
        ax.axhline(0, color=GRAY, lw=1)
        ax.plot([1.55, 3.32], [early, early], color=BLUE, lw=1.8, ls="--")
        for i, values in enumerate(data["per_seed"]):
            ax.scatter(
                np.arange(4) + 0.14 + 0.046 * i, np.array(values) * 1000, s=19, alpha=0.5, color=color, edgecolors="none"
            )
        ax.errorbar(range(4), effect, yerr=[effect - lo, hi - effect], fmt=marker, color=color, ms=7, lw=1.8, capsize=4)
        ax.set_title(name + "    ·    extra gain, mBPB", loc="left", pad=16, weight="bold", fontsize=13)
        ax.set_xlim(-0.35, 3.35)
        ax.set_xticks(range(4), steps)
        ax.set_xlabel("Extension updates", color=GRAY, labelpad=8)
    low, high = zip(*(ax.get_ylim() for ax in axes[1]), strict=True)
    for ax in axes[1]:
        ax.set_ylim(min(low), max(high))
    fig.text(
        0.045,
        0.067,
        "Bottom panels show gain relative to 16\u00d7 in thousandths of a bit per byte. "
        "Dashed lines predict the shaded budgets from 32 and 64 updates.",
        color=GRAY,
        fontsize=10,
    )
    fig.text(
        0.045,
        0.041,
        "Large markers average three paired data seeds. Dots show each seed. "
        "Whiskers give paired 95% document intervals conditional on these seeds.",
        color=GRAY,
        fontsize=10,
    )
    fig.savefig(args.output, dpi=150)
    speed_figure(report, args.output.with_name("equivalents.png"))


if __name__ == "__main__":
    main()
