# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Pair reasoning cost with correctness, including unsuccessful attempts."""

import json
from collections import defaultdict
from pathlib import Path

import click
from tokenizers import Tokenizer

from experiments.post_training.capabilities172 import compact, compact_tasks, dispatch_comparison, progress, travel_eval
from experiments.post_training.capabilities172 import transfer_eval as evaluation
from experiments.post_training.hierarchy163.edit_report import _interval


def paired_cost(left: list[progress.Outcome], right: list[progress.Outcome], cost: dict[str, tuple[int, int]]) -> dict:
    """Keep all costs in the primary comparison and separate cases both models solve."""
    result = dispatch_comparison.paired_results(left, right)
    a, b = progress.by_case(left), progress.by_case(right)
    keys = sorted(a)
    common = [key for key in keys if a[key].correct and b[key].correct]
    result["both_correct"] = len(common)
    for label, cases in (("all", keys), ("both_correct", common)):
        result[f"{label}_trace_tokens"] = [sum(cost[k][i] for k in cases) for i in (0, 1)]
        result[f"{label}_completion_tokens"] = [sum(model[k].response_tokens for k in cases) for model in (a, b)]
    result["mean_trace_delta_interval_95"] = _interval([(a[k].stratum, cost[k][1] - cost[k][0]) for k in keys])
    return result


def paired_questions(left: dict, right: dict, tokenizer: Tokenizer) -> dict:
    groups = defaultdict(list)
    costs = {}
    for p in compact_tasks.problems("eval"):
        a, b = left[p.id], right[p.id]
        lengths = [len(tokenizer.encode(row["reasoning_content"], add_special_tokens=False).ids) for row in (a, b)]
        costs[p.id] = (lengths[0], lengths[1])
        pair = compact.outcome(p, a), compact.outcome(p, b)
        groups[p.family].append(pair)
        groups["all"].append(pair)
    return {name: paired_cost([a for a, _ in items], [b for _, b in items], costs) for name, items in groups.items()}


def paired_travel(left: dict, right: dict) -> dict:
    """Resample entire trips within edit operation, preserving all five service counts."""
    trials = compact.travel_trials()
    a, b = [travel_eval.groups(trials, rows) for rows in (left, right)]
    report = {key: travel_eval.compare(a[key], b[key]) for key in a}
    shifts = defaultdict(int)
    strata = {}
    for key in a:
        x, y = [progress.by_case(model[key]["whole"]) for model in (a, b)]
        for case, item in x.items():
            strata[case] = item.stratum
            shifts[case] += int(y[case].correct) - int(item.correct)
    interval = _interval([(strata[k], shifts[k]) for k in sorted(shifts)])
    return {
        "cells": report,
        "gain": sum(shifts.values()) / (len(shifts) * len(a)),
        "interval_95": [v / len(a) for v in interval],
    }


def read(spec: tuple[Path, str, str]) -> dict:
    directory, endpoint, receipt = spec
    binding = evaluation.model(None if receipt == "release" else Path(receipt))
    return {panel.name: compact.complete(directory, panel, binding, endpoint) for panel in compact.eval_panels()}


@click.command()
@click.option("--left", type=(Path, str, str), required=True)
@click.option("--right", type=(Path, str, str))
@click.option("--tokenizer", type=click.Path(exists=True, path_type=Path), required=True)
def main(left: tuple[Path, str, str], right: tuple[Path, str, str] | None, tokenizer: Path) -> None:
    """Compare two policies or compare cap and brevity interventions on one policy."""
    codec = Tokenizer.from_file(str(tokenizer))
    a = read(left)
    if right is None:
        report = {k: paired_questions(a["cap4096"], a[k], codec) for k in ("cap256", "cap1024", "brief")}
    else:
        b = read(right)
        report = {k: paired_questions(a[k], b[k], codec) for k in a if k != "travel"}
        report["travel"] = paired_travel(a["travel"], b["travel"])
    click.echo(json.dumps(report, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
