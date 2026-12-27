# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Project fixed-FLOP scratch ladders to 1e24 FLOPs with floor sensitivity."""

import argparse
import json
from collections import defaultdict
from itertools import product
from pathlib import Path

import numpy as np

TARGET_FLOPS = 1e24
MIN_WIDTHS = 4
MIN_FLOP_RATIO = 16
MAX_PAIRED_FLOP_GAP = 0.02


def read_endpoints(paths: list[Path]) -> list[dict]:
    endpoints = []
    common_eval = None
    for path in paths:
        with path.open() as stream:
            rows = [json.loads(line) for line in stream if line.strip()]
        ends = [row for row in rows if row.get("event") == "evaluation" and row.get("terminal")]
        if len(ends) != 1:
            raise ValueError(f"Expected one terminal result in {path}, found {len(ends)}")
        row = ends[0]
        if row.get("budget_mode") != "flops":
            raise ValueError(f"Expected a fixed-FLOP endpoint in {path}")
        comparable_eval = row["evaluation_fingerprint"], row["paloma_targets"], sorted(row["paloma_domain_nll"])
        if common_eval is None:
            common_eval = comparable_eval
        if comparable_eval != common_eval:
            raise ValueError(f"The validation sample size or domain set differs in {path}")
        endpoints.append(row)
    return endpoints


def ladder_points(endpoints: list[dict]) -> dict:
    ladders = defaultdict(dict)
    for row in endpoints:
        identity = row["width"], row["seed"]
        variant = row["variant"]
        if identity in ladders[variant]:
            raise ValueError(f"Duplicate ladder point {variant}, {identity}. Select the fixed-FLOP run for each seed.")
        ladders[variant][identity] = (row["estimated_flops"], row["paloma_macro_nll"])
    return dict(ladders)


def estimate(
    points: np.ndarray, floor: float, target: float, fixed_exponent: float | None = None
) -> tuple[float, float]:
    if np.any(points[:, 1] <= floor):
        raise ValueError(f"The loss floor {floor} is at or above a measured loss")
    compute = np.log(points[:, 0] / target)
    log_loss = np.log(points[:, 1] - floor)
    if fixed_exponent is None:
        slope, offset = np.polyfit(compute, log_loss, 1)
    else:
        slope = -fixed_exponent
        offset = np.mean(log_loss - slope * compute)
    return float(floor + np.exp(offset)), float(-slope)


def fit_pair(x: np.ndarray, y: np.ndarray, floor: float, target: float, fixed_exponent: float | None = None) -> dict:
    ref_loss, ref_exp = estimate(x, floor, target, fixed_exponent)
    new_loss, new_exp = estimate(y, floor, target, fixed_exponent)
    held_out, _ = estimate(y[:-1], floor, y[-1, 0], fixed_exponent)
    reference_held_out, _ = estimate(x[:-1], floor, x[-1, 0], fixed_exponent)
    candidate_before_highest, _ = estimate(y[:-1], floor, target, fixed_exponent)
    reference_before_highest, _ = estimate(x[:-1], floor, target, fixed_exponent)
    return {
        "floor": floor,
        "fixed_exponent": fixed_exponent,
        "projected_candidate": new_loss,
        "projected_reference": ref_loss,
        "delta": new_loss - ref_loss,
        "candidate_exponent": new_exp,
        "reference_exponent": ref_exp,
        "highest_rung_candidate_residual": float(y[-1, 1] - held_out),
        "highest_rung_reference_residual": float(x[-1, 1] - reference_held_out),
        "projection_change_from_highest_rung": {
            "candidate": new_loss - candidate_before_highest,
            "reference": ref_loss - reference_before_highest,
            "delta": (new_loss - ref_loss) - (candidate_before_highest - reference_before_highest),
        },
        "decreasing_fits": min(new_exp, ref_exp) > 0,
    }


def restrict_cohort(ladders: dict, variants: list[str]) -> dict:
    """Keep only width and seed pairs measured for every requested variant."""
    observed = {variant: ladders.get(variant, {}) for variant in variants}
    shared = set.intersection(*(set(runs) for runs in observed.values()))
    return {variant: {key: runs[key] for key in shared} for variant, runs in observed.items()}


def compare(
    ladders: dict,
    reference: str,
    floors: list[float],
    target: float,
    samples: int,
    fixed_exponents: tuple[float, ...] = (),
) -> dict:
    baseline = ladders[reference]
    output = {}
    rng = np.random.default_rng(41)
    for name, candidate in ladders.items():
        widths = sorted({width for width, _ in baseline.keys() & candidate.keys()})
        if len(widths) < MIN_WIDTHS:
            output[name] = {"paired_widths": widths, "reason": f"need {MIN_WIDTHS} common widths"}
            continue
        groups = [[seed for w, seed in sorted(baseline.keys() & candidate.keys()) if w == width] for width in widths]
        left = [
            np.asarray([baseline[width, seed] for seed in seeds]) for width, seeds in zip(widths, groups, strict=True)
        ]
        right = [
            np.asarray([candidate[width, seed] for seed in seeds]) for width, seeds in zip(widths, groups, strict=True)
        ]
        if any(
            np.any(np.abs(a[:, 0] - b[:, 0]) > MAX_PAIRED_FLOP_GAP * (a[:, 0] + b[:, 0]) / 2)
            for a, b in zip(left, right, strict=True)
        ):
            output[name] = {"paired_widths": widths, "reason": "paired runs differ by more than 2% in training FLOPs"}
            continue
        x = np.stack([group.mean(axis=0) for group in left])
        y = np.stack([group.mean(axis=0) for group in right])
        if (
            not np.all(np.diff(x[:, 0]) > 0)
            or not np.all(np.diff(y[:, 0]) > 0)
            or min(x[-1, 0] / x[0, 0], y[-1, 0] / y[0, 0]) < MIN_FLOP_RATIO
        ):
            output[name] = {"paired_widths": widths, "reason": f"need at least a {MIN_FLOP_RATIO}-fold FLOP range"}
            continue
        labeled = {
            "paired_widths": widths,
            "paired_seeds_by_width": groups,
            "candidate_rungs": y.tolist(),
            "reference_rungs": x.tolist(),
            "extrapolation_factor": float(target / y[-1, 0]),
            "fits": [],
        }
        resampled = []
        if samples and min(map(len, groups)) > 1:
            for _ in range(samples):
                indices = [rng.integers(0, len(seeds), len(seeds)) for seeds in groups]
                bx = np.stack([group[ix].mean(axis=0) for group, ix in zip(left, indices, strict=True)])
                by = np.stack([group[ix].mean(axis=0) for group, ix in zip(right, indices, strict=True)])
                resampled.append((bx, by))
        for floor, exponent in product(floors, (None, *fixed_exponents)):
            fit = fit_pair(x, y, floor, target, exponent)
            if resampled:
                differences = [
                    estimate(by, floor, target, exponent)[0] - estimate(bx, floor, target, exponent)[0]
                    for bx, by in resampled
                ]
                fit["paired_seed_delta_95"] = np.quantile(differences, [0.025, 0.975]).tolist()
            labeled["fits"].append(fit)
        output[name] = labeled
    return output


def add_domain_sensitivity(
    endpoints: list[dict], comparisons: dict, reference: str, target: float, samples: int
) -> None:
    """Resample the held-out domain mix jointly across variants, widths, and matched seeds."""
    domains = sorted(endpoints[0]["paloma_domain_nll"])
    scores = {
        (row["variant"], row["width"], row["seed"]): [row["paloma_domain_nll"][domain] for domain in domains]
        for row in endpoints
    }
    weights = np.random.default_rng(491).multinomial(len(domains), np.full(len(domains), 1 / len(domains)), size=samples)
    weights = weights.T / len(domains)

    for variant, comparison in comparisons.items():
        if not comparison.get("fits"):
            continue
        identities = list(zip(comparison["paired_widths"], comparison["paired_seeds_by_width"], strict=True))

        baseline, candidate = (
            np.asarray([np.mean([scores[name, width, seed] for seed in seeds], axis=0) for width, seeds in identities])
            @ weights
            for name in (reference, variant)
        )
        baseline_flops = np.asarray(comparison["reference_rungs"])[:, 0]
        candidate_flops = np.asarray(comparison["candidate_rungs"])[:, 0]
        for fit in comparison["fits"]:
            floor, exponent = fit["floor"], fit["fixed_exponent"]
            valid = (baseline > floor).all(axis=0) & (candidate > floor).all(axis=0)
            differences = []
            for x, y in zip(baseline[:, valid].T, candidate[:, valid].T, strict=True):
                left = estimate(np.column_stack((baseline_flops, x)), floor, target, exponent)[0]
                right = estimate(np.column_stack((candidate_flops, y)), floor, target, exponent)[0]
                differences.append(right - left)
            fit["domain_mix_samples"] = len(differences)
            if differences:
                fit["domain_mix_delta_range_95"] = np.quantile(differences, [0.025, 0.975]).tolist()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("metrics", nargs="+", type=Path)
    parser.add_argument("--reference", default="dense")
    parser.add_argument("--cohort", nargs="+", help="Compare these candidates on widths and seeds shared by all")
    parser.add_argument("--floors", type=float, nargs="+", default=[1.2, 1.0, 1.4])
    parser.add_argument("--fixed-exponents", type=float, nargs="+", default=(), help="Also test shared scaling slopes")
    parser.add_argument("--target-flops", type=float, default=TARGET_FLOPS)
    parser.add_argument("--bootstrap", type=int, default=1000)
    parser.add_argument("--domain-bootstrap", type=int, default=0, help="Resample the evaluation domain mix")
    args = parser.parse_args()
    if any(not np.isfinite(exponent) or exponent <= 0 for exponent in args.fixed_exponents):
        parser.error("Fixed exponents must be finite and positive")
    if args.domain_bootstrap < 0:
        parser.error("Domain bootstrap count must be nonnegative")
    endpoints = read_endpoints(args.metrics)
    ladders = ladder_points(endpoints)
    cohort = list(dict.fromkeys((args.reference, *args.cohort))) if args.cohort else None
    if cohort:
        ladders = restrict_cohort(ladders, cohort)
    results = compare(
        ladders, args.reference, args.floors, args.target_flops, args.bootstrap, tuple(args.fixed_exponents)
    )
    if args.domain_bootstrap:
        add_domain_sensitivity(endpoints, results, args.reference, args.target_flops, args.domain_bootstrap)
    report = {"target_flops": args.target_flops, "reference": args.reference, "cohort": cohort, "variants": results}
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
