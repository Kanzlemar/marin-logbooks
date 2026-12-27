# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Fit capacity and token effects separately on paired fixed-FLOP endpoints."""

import argparse
import json
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares

from experiments.chunkwise_decoder.belay_envelope import BUDGETS, matched_budget
from experiments.chunkwise_decoder.belay_fit import TARGET_FLOPS, read_endpoints

REFERENCE_SIZE = 1e8
REFERENCE_TOKENS = 1e9
MIN_CELLS = 7
MIN_HOLDOUT_CELLS = 5
EXPONENT_BOUNDS = (0.02, 1.0)


@dataclass(frozen=True)
class CapacityTokenFit:
    floor: float
    log_capacity_coefficient: float
    log_token_coefficient: float
    capacity_exponent: float
    token_exponent: float
    jacobian_condition: float

    def loss(self, sizes: np.ndarray, tokens: np.ndarray) -> np.ndarray:
        capacity = self.log_capacity_coefficient - self.capacity_exponent * np.log(sizes / REFERENCE_SIZE)
        data = self.log_token_coefficient - self.token_exponent * np.log(tokens / REFERENCE_TOKENS)
        return self.floor + np.exp(np.logaddexp(capacity, data))

    def optimum(self, flops: float) -> tuple[float, float, float]:
        alpha, beta = self.capacity_exponent, self.token_exponent
        scale = np.log(flops / (6 * REFERENCE_SIZE * REFERENCE_TOKENS))
        log_size = (
            self.log_capacity_coefficient + np.log(alpha) - self.log_token_coefficient - np.log(beta) + beta * scale
        ) / (alpha + beta)
        size = float(REFERENCE_SIZE * np.exp(log_size))
        tokens = flops / (6 * size)
        return size, tokens, float(self.loss(np.asarray(size), np.asarray(tokens)))


def fit(points: np.ndarray, floor: float) -> CapacityTokenFit:
    sizes, tokens, observed = points.T
    if np.any(observed <= floor):
        raise ValueError(f"The loss floor {floor} is at or above a measured loss")
    capacity = np.log(sizes / REFERENCE_SIZE)
    data = np.log(tokens / REFERENCE_TOKENS)
    target = np.log(observed - floor)
    low, high = EXPONENT_BOUNDS

    def residual(params: np.ndarray) -> np.ndarray:
        log_a, log_b, alpha, beta = params
        return np.logaddexp(log_a - alpha * capacity, log_b - beta * data) - target

    initial = float(np.log(np.median(observed - floor) / 2))
    bounds = ([-12, -12, low, low], [8, 8, high, high])
    trials = [
        least_squares(residual, [initial, initial, alpha, beta], bounds=bounds, x_scale="jac", max_nfev=3000)
        for alpha, beta in ((0.15, 0.15), (0.4, 0.15), (0.15, 0.4), (0.4, 0.4))
    ]
    result = min((trial for trial in trials if trial.success), key=lambda trial: trial.cost, default=None)
    if result is None:
        raise ValueError("The capacity and token exponent fit did not converge")
    condition = np.linalg.cond(result.jac)
    return CapacityTokenFit(floor, *map(float, result.x), float(condition))


def diagnostics(points: np.ndarray, budgets: np.ndarray, floors: list[float], target_flops: float) -> list[dict]:
    results = []
    training = budgets < budgets.max()
    for floor in floors:
        model = fit(points, floor)
        capacity, tokens, prediction = model.optimum(target_flops)
        rmse = float(np.sqrt(np.mean((model.loss(points[:, 0], points[:, 1]) - points[:, 2]) ** 2)))
        low, high = EXPONENT_BOUNDS
        result = {
            "floor": floor,
            "predicted_loss": prediction,
            "effective_size_at_optimum": capacity,
            "tokens_at_optimum": tokens,
            "effective_size_ratio_to_largest_observed": capacity / float(points[:, 0].max()),
            "token_ratio_to_largest_observed": tokens / float(points[:, 1].max()),
            "capacity_exponent": model.capacity_exponent,
            "token_exponent": model.token_exponent,
            "exponent_near_bound": any(
                min(exponent - low, high - exponent) < 1e-3
                for exponent in (model.capacity_exponent, model.token_exponent)
            ),
            "jacobian_condition": model.jacobian_condition if np.isfinite(model.jacobian_condition) else None,
            "observed_rmse_nats": rmse,
        }
        if training.sum() >= MIN_HOLDOUT_CELLS:
            smaller = fit(points[training], floor)
            holdout = points[~training]
            result["highest_budget_errors_nats"] = (holdout[:, 2] - smaller.loss(holdout[:, 0], holdout[:, 1])).tolist()
        results.append(result)
    return results


def paired_cells(endpoints: list[dict], budgets: tuple[float, ...], reference: str) -> dict:
    runs = defaultdict(dict)
    for row in endpoints:
        flops, tokens = row["estimated_flops"], row["seen_tokens"]
        identity = matched_budget(flops, budgets), row["width"], row["seed"]
        table = runs[row["variant"]]
        if identity in table:
            raise ValueError(f"Duplicate fixed-FLOP endpoint for {row['variant']}, {identity}")
        table[identity] = flops / (6 * tokens), tokens, row["paloma_macro_nll"]
    baseline = runs[reference]
    comparisons = {}
    for variant, current in runs.items():
        shared = sorted(baseline.keys() & current.keys())
        cells = defaultdict(list)
        for budget, width, seed in shared:
            cells[budget, width].append(seed)
        rows = []
        for (budget, width), seeds in cells.items():
            left = [baseline[budget, width, seed] for seed in seeds]
            right = [current[budget, width, seed] for seed in seeds]
            rows.append(
                {
                    "budget": budget,
                    "width": width,
                    "seeds": seeds,
                    "reference": np.asarray(left).mean(axis=0).tolist(),
                    "candidate": np.asarray(right).mean(axis=0).tolist(),
                }
            )
        comparisons[variant] = rows
    return comparisons


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("metrics", nargs="+", type=Path)
    parser.add_argument("--reference", default="dense")
    parser.add_argument("--budgets", nargs="+", type=float, default=BUDGETS)
    parser.add_argument("--floors", nargs="+", type=float, default=[1.2, 1.0, 1.4])
    parser.add_argument("--target-flops", type=float, default=TARGET_FLOPS)
    args = parser.parse_args()
    budgets = tuple(args.budgets)
    if len(set(budgets)) < 4 or min(budgets) <= 0 or args.target_flops <= 0:
        parser.error("Provide four or more distinct positive compute budgets and a positive target")
    cells = paired_cells(read_endpoints(args.metrics), budgets, args.reference)
    result = {}
    for variant, rows in cells.items():
        entry = result[variant] = {"cells": rows}
        matched = {row["budget"] for row in rows}
        if len(rows) < MIN_CELLS or not set(budgets) <= matched:
            entry["missing_budgets"] = sorted(set(budgets) - matched)
            entry["minimum_cells"] = MIN_CELLS
            continue
        compute = np.asarray([row["budget"] for row in rows])
        for side in ("reference", "candidate"):
            data = np.asarray([row[side] for row in rows])
            entry[side] = diagnostics(data, compute, args.floors, args.target_flops)
    print(json.dumps({"reference": args.reference, "target_flops": args.target_flops, "variants": result}, indent=2))


if __name__ == "__main__":
    main()
