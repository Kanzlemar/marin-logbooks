# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Project the best measured width at each matched compute budget."""

import argparse
import json
from collections import defaultdict
from itertools import product
from pathlib import Path

import numpy as np

from experiments.chunkwise_decoder.belay_fit import TARGET_FLOPS, fit_pair, read_endpoints

BUDGETS = (5e16, 2e17, 8e17, 3.2e18)
BUDGET_TOLERANCE = 0.01


def matched_budget(measured: float, budgets: tuple[float, ...]) -> float:
    budget = min(budgets, key=lambda value: abs(measured / value - 1))
    if abs(measured / budget - 1) > BUDGET_TOLERANCE:
        raise ValueError(f"No configured budget within 1% of {measured:.5g} FLOPs")
    return budget


def read_grid(paths: list[Path], budgets: tuple[float, ...]) -> dict:
    grid = defaultdict(lambda: defaultdict(lambda: defaultdict(dict)))
    for row in read_endpoints(paths):
        measured = row["estimated_flops"]
        budget = matched_budget(measured, budgets)
        runs = grid[row["variant"]][budget][row["width"]]
        if row["seed"] in runs:
            raise ValueError(f"Duplicate endpoint for {row['variant']}, d{row['width']}, {budget:g}, s{row['seed']}")
        runs[row["seed"]] = measured, row["paloma_macro_nll"]
    return dict(grid)


def best_width(runs: dict, widths: list[int], seeds: list[int]) -> dict:
    scores = {str(width): np.asarray([runs[width][seed] for seed in seeds]).mean(axis=0) for width in widths}
    best = min(scores, key=lambda width: scores[width][1])
    return {
        "width": int(best),
        "flops": float(scores[best][0]),
        "paloma_macro_nll": float(scores[best][1]),
        "measured_width_losses": {width: float(point[1]) for width, point in scores.items()},
    }


def compare_grid(
    grid: dict,
    reference: str,
    budgets: tuple[float, ...],
    floors: list[float],
    target: float,
    fixed_exponents: tuple[float, ...] = (),
    width_selection: str = "shared",
) -> dict:
    results = {}
    control = grid[reference]
    for name, candidate in grid.items():
        points = []
        for budget in sorted(control.keys() & candidate.keys()):
            x, y = control[budget], candidate[budget]
            if width_selection == "shared":
                widths = sorted(width for width in x.keys() & y.keys() if x[width].keys() & y[width].keys())
                if not widths:
                    continue
                reference_widths = candidate_widths = widths
                width_choices = {"paired_widths": widths}
            else:
                reference_widths, candidate_widths = sorted(x), sorted(y)
                width_choices = {"reference_widths": reference_widths, "candidate_widths": candidate_widths}
            all_seed_sets = [set(x[w]) for w in reference_widths] + [set(y[w]) for w in candidate_widths]
            seeds = sorted(set.intersection(*all_seed_sets))
            if not seeds:
                raise ValueError(f"No seed is shared across the selected widths for {name} at {budget:g} FLOPs")
            points.append(
                {
                    "budget": budget,
                    **width_choices,
                    "paired_seeds": seeds,
                    "reference": best_width(x, reference_widths, seeds),
                    "candidate": best_width(y, candidate_widths, seeds),
                }
            )
        result = {"points": points, "fits": []}
        covered = {point["budget"] for point in points}
        if len(covered) < 4 or not set(budgets) <= covered:
            result["missing_budgets"] = sorted(set(budgets) - covered)
        else:
            left = np.asarray(
                [(point["reference"]["flops"], point["reference"]["paloma_macro_nll"]) for point in points]
            )
            right = np.asarray(
                [(point["candidate"]["flops"], point["candidate"]["paloma_macro_nll"]) for point in points]
            )
            result["fits"] = [
                fit_pair(left, right, floor, target, exponent)
                for floor, exponent in product(floors, (None, *fixed_exponents))
            ]
            result["extrapolation_factor"] = target / points[-1]["budget"]
        results[name] = result
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("metrics", nargs="+", type=Path)
    parser.add_argument("--reference", default="dense")
    parser.add_argument("--budgets", type=float, nargs="+", default=BUDGETS)
    parser.add_argument("--floors", type=float, nargs="+", default=[1.2, 1.0, 1.4])
    parser.add_argument("--fixed-exponents", type=float, nargs="*", default=[])
    parser.add_argument(
        "--width-selection",
        choices=("shared", "observed"),
        default="shared",
        help="Choose among common widths or among all measured widths for each model",
    )
    parser.add_argument("--target-flops", type=float, default=TARGET_FLOPS)
    args = parser.parse_args()
    budgets = tuple(args.budgets)
    if len(set(budgets)) < 4 or min(budgets) <= 0:
        parser.error("Provide at least four distinct positive compute budgets")
    if any(not (0 < exponent < 1) for exponent in args.fixed_exponents):
        parser.error("Fixed exponents must be between 0 and 1")
    grid = read_grid(args.metrics, budgets)
    results = compare_grid(
        grid, args.reference, budgets, args.floors, args.target_flops, tuple(args.fixed_exponents), args.width_selection
    )
    report = {
        "target_flops": args.target_flops,
        "reference": args.reference,
        "width_selection": args.width_selection,
        "variants": results,
    }
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
