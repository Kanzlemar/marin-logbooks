# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Export regional primary scores and compare the two sealed December matrices."""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from evalrecords.records import RunStatus, read_record, record_path
from evalrecords.rollout_results import benchmark_scores, metric_trial_reduction
from finestore.reader import ReadView
from rigging.filesystem.s3_compat import configure_coreweave_s3
from rigging.filesystem.storage_path import StoragePath

BOOTSTRAPS = 10000
BATCH = 100
FAMILIES = 23


def read_scores(prefix: str, runs: dict) -> dict:
    if len(runs) != FAMILIES or len(set(runs.values())) != FAMILIES:
        raise ValueError("Require distinct records for all 23 December families")
    exported = {}
    for family, run_id in sorted(runs.items()):
        record = read_record(record_path(prefix, run_id))
        if record.status != RunStatus.SUCCEEDED or record.evaluation.name != family:
            raise ValueError(f"Unsealed or wrong family: {family} {run_id}")
        (score,) = benchmark_scores(ReadView(record.results_path), include_trials=True).values()
        primary = score.protocol.primary_metric
        reducer, best_of = metric_trial_reduction(score.protocol, primary)
        rows = score.primary_trials
        if not rows or primary not in score.metrics:
            raise ValueError(f"No scored primary trials for {family}")
        exported[family] = {
            "run": run_id,
            "record": str(record_path(prefix, run_id)),
            "results": record.results_path,
            "official": score.metrics[primary],
            "reduction": [primary, str(reducer), best_of],
            "rows": [[*key, value, weight] for key, (value, weight) in sorted(rows.items())],
        }
        print(f"EXPORTED {family} {len(rows)} {run_id}", flush=True)
    return exported


def by_trial(rows: list, *, source_only: bool) -> dict:
    result = {
        (("" if source_only else dataset), item, trial): (value, weight) for dataset, item, trial, value, weight in rows
    }
    if len(result) != len(rows):
        raise ValueError("Dataset normalization would conflate multiple trial IDs")
    return result


def paired_items(candidate: dict, control: dict) -> np.ndarray:
    if candidate["reduction"] != control["reduction"]:
        raise ValueError("The primary scoring rules differ")
    a = by_trial(candidate["rows"], source_only=False)
    b = by_trial(control["rows"], source_only=False)
    if {key[0] for key in a} != {key[0] for key in b}:
        a = by_trial(candidate["rows"], source_only=True)
        b = by_trial(control["rows"], source_only=True)
    clusters = defaultdict(list)
    for key in sorted(a.keys() & b.keys()):
        value, weight = a[key]
        base, base_weight = b[key]
        if not np.isclose(weight, base_weight, rtol=1e-12, atol=0):
            raise ValueError(f"Different weights for a shared trial: {key}")
        clusters[key[:2]].append((value, base, weight))
    best_of = candidate["reduction"][2]
    observations = []
    for trials in clusters.values():
        if best_of is None:
            observations.append((sum((a - b) * w for a, b, w in trials), sum(w for _, _, w in trials)))
        elif len(trials) == best_of:
            weight = trials[0][2]
            observations.append(((max(a for a, _, _ in trials) - max(b for _, b, _ in trials)) * weight, weight))
    available = max(len({key[:2] for key in rows}) for rows in (a, b))
    if not observations or len(observations) / available < 0.98:
        raise ValueError(f"Insufficient paired coverage: {len(observations)} of {available}")
    return np.asarray(observations)


def paired_bootstrap(observations: np.ndarray, rng: np.random.Generator) -> tuple[float, np.ndarray]:
    n = len(observations)
    delta, weight = observations.sum(axis=0)
    draws = []
    for start in range(0, BOOTSTRAPS, BATCH):
        count = min(BATCH, BOOTSTRAPS - start)
        totals = observations[rng.integers(n, size=(count, n))].sum(axis=1)
        draws.extend(totals[:, 0] / totals[:, 1])
    return float(delta / weight), np.asarray(draws)


def compare(candidate: dict, control: dict) -> dict:
    if set(candidate) != set(control) or len(control) != FAMILIES:
        raise ValueError("Candidate and card must cover the same 23 families")
    rng = np.random.default_rng(20261228)
    rows, samples = {}, []
    for family, baseline in sorted(control.items()):
        variant = candidate[family]
        observations = paired_items(variant, baseline)
        delta, draws = paired_bootstrap(observations, rng)
        low, high = np.quantile(draws, [0.025, 0.975])
        rows[family] = {
            "m1-d": variant["official"],
            "v0.2": baseline["official"],
            "paired_items": len(observations),
            "delta": delta,
            "interval": [float(low), float(high)],
            "disposition": "win" if low > 0 else "loss" if high < 0 else "tie",
        }
        samples.append(draws)
    aggregate = np.mean(samples, axis=0)
    return {
        "benchmarks": rows,
        "counts": {key: sum(row["disposition"] == key for row in rows.values()) for key in ("win", "loss", "tie")},
        "macro_delta": sum(row["delta"] for row in rows.values()) / FAMILIES,
        "macro_interval": np.quantile(aggregate, [0.025, 0.975]).tolist(),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    export = commands.add_parser("export")
    export.add_argument("prefix")
    export.add_argument("runs")
    export.add_argument("output")
    report = commands.add_parser("compare")
    report.add_argument("candidate")
    report.add_argument("control")
    report.add_argument("output")
    args = parser.parse_args()
    configure_coreweave_s3()
    if args.command == "export":
        result = read_scores(args.prefix, json.loads(Path(args.runs).read_text()))
    else:
        result = compare(
            json.loads(StoragePath(args.candidate).read_text()), json.loads(StoragePath(args.control).read_text())
        )
    StoragePath(args.output).write_text(json.dumps(result, separators=(",", ":")) + "\n")


if __name__ == "__main__":
    main()
