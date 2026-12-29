# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0
"""Compare measured D1280 medians against predictions anchored at D1280 4K."""

import argparse
import json
from pathlib import Path

from experiments.belay_training_costs.inputs import load_runs
from experiments.belay_training_costs.stage_costs import forward_flops_per_token

from .score import LENGTHS, measurements

RUNS = {"aug": "lc1-h235-d1280", "s7n": "s7n-d1280L16"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("attempts", type=Path)
    parser.add_argument("logs", type=Path)
    parser.add_argument("forecast", type=Path)
    args = parser.parse_args()
    data = measurements(args.attempts, args.logs, "pilot")
    prior = json.loads(args.forecast.read_text())
    runs = load_runs()
    for tag, key in RUNS.items():
        model = runs[key]
        cells = {p["length"]: p for p in prior if p["recipe"] == tag}
        for length in LENGTHS[1:]:
            timing_ratio = cells[length]["steady"] / cells[4096]["steady"]
            fixed = forward_flops_per_token(model, length) / model.logged_forward_flops
            transfer = fixed * cells[length]["steady"] / cells[length]["analytic"]
            print(tag, length, "predicted ratios", fixed, timing_ratio, transfer)
            if (tag + "1280", length) not in data:
                continue
            base = data[tag + "1280", 4096]
            trial = data[tag + "1280", length]
            assert base.forward == model.logged_forward_flops
            assert trial.forward == forward_flops_per_token(model, length)
            measured = trial.median / base.median
            print(
                tag,
                length,
                "observed",
                measured,
                "errors",
                fixed / measured - 1,
                timing_ratio / measured - 1,
                transfer / measured - 1,
            )


if __name__ == "__main__":
    main()
