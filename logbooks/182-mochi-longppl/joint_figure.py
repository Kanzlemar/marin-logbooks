# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0
"""Plot the held-width forecasts and conditional pilot speed intervals from joint.py."""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from .recipe_figure import ARMS, BLUE, INK, RUST

TEAL = "#007b71"
GRAY = "#637489"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    report = json.loads(args.report.read_text())
    plt.rcParams.update(
        {
            "font.size": 11,
            "text.color": INK,
            "axes.labelcolor": GRAY,
            "xtick.color": GRAY,
            "ytick.color": INK,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.spines.left": False,
            "axes.edgecolor": "#cad5df",
        }
    )
    fig, axes = plt.subplots(2, 2, figsize=(13.7, 9))
    fig.subplots_adjust(left=0.13, right=0.965, top=0.80, bottom=0.155, wspace=0.4, hspace=0.63)
    fig.text(0.048, 0.948, "Mochiko   /   Forecasting long-context extension", fontsize=21, weight="bold")
    fig.text(
        0.048,
        0.909,
        "D2048 retrospective test    •    Ordinary 16\u00d7 sampling    •    "
        "96 books and 63 code projects, weighted equally by domain",
        color=GRAY,
    )
    run = report["d2048"]["warm"]
    for col, (idx, title) in enumerate(((1, "Gain from 4K to full history"), (3, "Full-context loss"))):
        ax = axes[0, col]
        ax.set_title(title, loc="left", weight="bold", pad=14, color=INK)
        x = [32, 64, 128, *run["targets"]]
        actual = [1000 * report["curves"]["d2048"][str(t)][idx] for t in x]
        ax.axvspan(27, 128, color="#e9eff7", lw=0)
        ax.set_xscale("log", base=2)
        ax.set_xlim(27, 2150)
        ax.set_xticks(x, [str(t) for t in x])
        ax.set_ylabel("Thousandths of a bit per byte")
        ax.set_xlabel("Extension updates")
        ax.grid(axis="y", alpha=0.2)
        ax.plot(x, actual, "o-", color=TEAL, lw=2, ms=5, label="Measured")
        for method, color, label, mark in (("joint", BLUE, "Joint fit", "D"), ("local_log", RUST, "Pilot log fit", "^")):
            pred = np.array(run["predicted"][method])[:, idx] * 1000
            ax.plot(x[3:], pred, marker=mark, ls="--", color=color, lw=1.8, ms=5, label=label)
        ax.text(0.04, 0.90 if not col else 0.08, "Pilot", transform=ax.transAxes, color=GRAY)
    axes[0, 0].legend(loc="upper left", bbox_to_anchor=(0.44, 1.36), ncol=3, frameon=False)
    for ax, key, title in zip(axes[1], ("gain4", "gain64"), ("4K gain", "64K gain"), strict=True):
        ax.set_title(f"Token speedup at update 128   /   {title}", loc="left", weight="bold", pad=14, color=INK)
        ax.set_xlim(0.32, 1.99)
        ax.set_ylim(-0.55, 3.55)
        ax.axvline(1, color=GRAY, lw=1, ls="--")
        ax.set_yticks(range(4), list(ARMS.values())[::-1])
        ax.set_xticks(
            [0.5, 0.75, 1, 1.25, 1.5, 1.75],
            ["0.5\u00d7", "0.75\u00d7", "1\u00d7", "1.25\u00d7", "1.5\u00d7", "1.75\u00d7"],
        )
        ax.grid(axis="x", alpha=0.15)
        for i, arm in enumerate(reversed(ARMS)):
            row = report["recipe"][key]["arms"][arm]
            inv = row["observed_speed"]
            lo, hi = inv["conditional_interval"]
            ax.plot([lo, hi], [i - 0.08] * 2, color=TEAL, lw=2)
            ax.scatter(inv["point"], i - 0.08, color=TEAL, zorder=3, label="From observed gains" if not i else None)
            ax.scatter(
                row["predicted_speed"],
                i + 0.12,
                color=BLUE,
                marker="D",
                s=32,
                zorder=3,
                label="Predicted" if not i else None,
            )
    axes[1, 0].legend(loc="upper left", bbox_to_anchor=(0.48, -0.15), ncol=2, frameon=False)
    fig.text(
        0.048,
        0.049,
        "1\u00d7 is ordinary. Whiskers show paired 95% intervals among draws with a "
        "rising, bracketing ordinary curve (91\u201398% of draws).",
        color=GRAY,
        fontsize=10,
    )
    fig.text(
        0.048,
        0.024,
        "Speedups use log interpolation between saves and measure equivalent training tokens. "
        "They exclude wall time and training-seed uncertainty.",
        color=GRAY,
        fontsize=10,
    )
    fig.savefig(args.output, dpi=150)


if __name__ == "__main__":
    main()
