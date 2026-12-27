# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Compare dense size gaps with the hybrid gap on identical Paloma targets."""

import argparse
import json
from pathlib import Path

import numpy as np

from experiments.chunkwise_decoder.belay_loss_tail import DENSE, HYBRID, SPEED, decompose, load_arrays

SMALL = "dense-d256-s43"
LARGE = "dense-d768-s43"


def top_decile(delta, threshold, weights):
    """Split the threshold tie proportionally for exactly 10% weighted mass."""
    higher = delta > threshold
    equal = delta == threshold
    fraction = np.clip((0.1 - weights[higher].sum()) / weights[equal].sum(), 0, 1)
    return higher.astype(np.float32) + equal.astype(np.float32) * fraction


def compare(directory):
    with np.load(directory / f"{HYBRID}.npz", allow_pickle=False) as archive:
        domains = sorted(archive.files)
        shapes = [archive[name].shape for name in domains]
    losses = {m: load_arrays(directory, m, domains, shapes).ravel() for m in (HYBRID, DENSE, SPEED, SMALL, LARGE)}
    weights = np.concatenate([np.full(r * c, 1.0 / (len(shapes) * r * c)) for r, c in shapes])
    results = {}
    membership = {}
    pairs = [(HYBRID, DENSE), (SMALL, DENSE), (HYBRID, SPEED), (SMALL, SPEED), (SPEED, LARGE)]
    for model, ref in pairs:
        delta = losses[model] - losses[ref]
        data = decompose(delta, weights, {})
        results[f"{model}/{ref}"] = data
        membership[model, ref] = top_decile(delta, data["tails"]["0.1"]["min_gap"], weights)

    overlaps = {}
    for hybrid_ref, small_ref in [(DENSE, DENSE), (SPEED, SPEED), (DENSE, SPEED)]:
        # A separate reference helps distinguish shared mistakes from the effect
        # of subtracting the same reference loss on every token.
        fraction = 10 * np.sum(weights * membership[HYBRID, hybrid_ref] * membership[SMALL, small_ref])
        overlaps[f"{hybrid_ref}/{small_ref}"] = fraction
    return dict(
        tokens=len(weights),
        domains=len(domains),
        model_nll={k: np.dot(weights, v.astype(np.float64)) for k, v in losses.items()},
        pairs=results,
        conditional_top_decile_overlap=overlaps,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.write_text(json.dumps(compare(args.data), indent=2, allow_nan=False))
