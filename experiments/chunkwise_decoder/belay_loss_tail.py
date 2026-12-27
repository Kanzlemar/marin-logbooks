# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Decompose paired Paloma NLL differences on aligned targets with equal domain weights."""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

HYBRID = "span64-sliding256-d512-s43"
DENSE = "dense-d512-s43"
SPEED = "dense-d384-s43"
READER = "dense-narrow-window256-d512-s43"


def load_arrays(directory, model, names, shapes):
    with np.load(directory / f"{model}.npz", allow_pickle=False) as archive:
        if set(archive.files) != set(names):
            raise ValueError(f"Domain mismatch for {model}")
        arrays = [archive[name] for name in names]
    if [a.shape for a in arrays] != shapes or any(not np.isfinite(a).all() for a in arrays):
        raise ValueError(f"Invalid coordinates or scores for {model}")
    return np.concatenate(arrays)


def decompose(delta, weights, recoveries):
    """Use fractional boundary weight to obtain exact macro-weighted tail sizes."""
    idx = np.argsort(-delta, kind="stable")
    ranked = delta[idx]
    mass = np.cumsum(weights[idx], dtype=np.float64)
    net = np.sum(weights * delta, dtype=np.float64)
    positive = np.sum(weights * np.maximum(delta, 0), dtype=np.float64)
    median = float(ranked[np.searchsorted(mass, 0.5)])
    tails = {}
    for frac in (0.01, 0.05, 0.10):
        count = np.searchsorted(mass, frac)
        chosen = idx[: count + 1]
        w = weights[chosen].copy()
        w[-1] = frac - (mass[count - 1] if count else 0)
        loss = np.dot(w, delta[chosen].astype(np.float64))
        tails[str(frac)] = dict(
            min_gap=float(ranked[count]),
            nats_per_all_tokens=loss,
            mean_gap=loss / frac,
            share_net=loss / net if net else None,
            share_positive=loss / positive if positive else None,
            other_tokens_mean=(net - loss) / (1 - frac),
            recovery={
                name: float(np.dot(w, gain[chosen].astype(np.float64)) / frac) for name, gain in recoveries.items()
            },
        )
    return dict(
        mean=net,
        median=median,
        fraction_hybrid_worse=weights[delta > 0].sum(),
        within_point_one=weights[np.abs(delta) <= 0.1].sum(),
        fraction_above_one=weights[delta > 1].sum(),
        fraction_below_minus_one=weights[delta < -1].sum(),
        positive=positive,
        negative=net - positive,
        tails=tails,
        recovery={name: float(np.dot(weights, gain.astype(np.float64))) for name, gain in recoveries.items()},
    )


def offset_stats(delta, row_weights, later):
    positions = np.arange(1, delta.shape[1] + 1)
    use = positions >= (64 if later else 1)
    # Every domain has the same column count, hence the global distribution of
    # offsets is identical in every domain despite their unequal row counts.
    means = np.average(delta, axis=0, weights=row_weights)
    ids = positions[use] % 64
    return (np.bincount(ids, weights=means[use], minlength=64) / np.bincount(ids, minlength=64)).tolist()


def make_plot(report, path):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.25), layout="constrained")
    colors = ["#155c87", "#c65120"]
    for (name, data), color in zip(report["comparisons"].items(), colors, strict=True):
        x = [1, 5, 10]
        y = [100 * data["tails"][str(v / 100)]["share_net"] for v in x]
        label = "Dense 512 · token-matched" if name == DENSE else "Dense 384 · speed-matched"
        axes[0].plot(x, y, "o-", color=color, label=label)
        axes[1].plot(range(64), data["later_offsets"], color=color, label=label, linewidth=1.4)
    axes[0].axhline(100, color="0.6", linestyle="--", linewidth=1)
    axes[0].set(
        xlabel="Worst targets by hybrid loss gap (%)",
        ylabel="Share of net gap (%)",
        xticks=[1, 5, 10],
        title="Concentration across targets",
    )
    axes[0].legend(frameon=False, fontsize=8)
    axes[1].axhline(0, color="0.6", linestyle="--", linewidth=1)
    axes[1].set(
        xlabel="Token offset after writer refresh",
        ylabel="Hybrid minus dense (nats/token)",
        title="After the opening block",
        xlim=(0, 63),
    )
    for ax in axes:
        ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(path, dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("plot", type=Path)
    parser.add_argument("--heads", action="store_true")
    args = parser.parse_args()
    with np.load(args.data / f"{HYBRID}.npz") as f:
        names = sorted(f.files)
        shapes = [f[n].shape for n in names]
    hybrid = load_arrays(args.data, HYBRID, names, shapes)
    rows = np.concatenate([np.full(shape[0], 1 / (len(names) * shape[0])) for shape in shapes])
    weights = np.repeat(rows / hybrid.shape[1], hybrid.shape[1])
    report = dict(domains=len(names), tokens=hybrid.size, comparisons={})
    recoveries = {}
    if args.heads:
        reader = load_arrays(args.data, READER, names, shapes)
        for family in ("writer", "reader"):
            for placement in ("middle", "last"):
                name = f"one-head-{family}-{placement}-d512-s43"
                heads = load_arrays(args.data, name, names, shapes)
                recoveries[name] = ((hybrid if family == "writer" else reader) - heads).ravel()
    for ref in (DENSE, SPEED):
        delta = hybrid - load_arrays(args.data, ref, names, shapes)
        data = decompose(delta.ravel(), weights, recoveries)
        data["all_offsets"] = offset_stats(delta, rows, False)
        data["later_offsets"] = offset_stats(delta, rows, True)
        positions = np.arange(1, delta.shape[1] + 1)
        # Split tail concentration by distance as well as reporting mean at each offset.
        for lo, hi in ((0, 8), (8, 16), (16, 32), (32, 64)):
            cols = (positions >= 64) & (positions % 64 >= lo) & (positions % 64 < hi)
            part = delta[:, cols]
            w = np.repeat(rows / cols.sum(), cols.sum())
            summary = decompose(part.ravel(), w, {})
            data.setdefault("later_bins", {})[f"{lo}-{hi - 1}"] = {k: summary[k] for k in ("mean", "median", "tails")}
        report["comparisons"][ref] = data
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False))
    make_plot(report, args.plot)


if __name__ == "__main__":
    main()
