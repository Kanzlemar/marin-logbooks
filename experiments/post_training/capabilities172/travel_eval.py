# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Measure active service count and recovery of the one changed travel preference."""

import json
from collections import defaultdict
from dataclasses import replace
from pathlib import Path

import click

from experiments.post_training.capabilities172 import constraint_load as travel
from experiments.post_training.capabilities172 import dispatch_comparison, progress, state_eval
from experiments.post_training.capabilities172 import transfer_client as client
from experiments.post_training.capabilities172 import transfer_eval as evaluation
from experiments.post_training.capabilities172 import transfer_report as report

LIMITS = {"standard": 2048, "extended": 4096, "direct": 128}


def panel(trials: list[travel.Trial], condition: str) -> evaluation.Panel:
    """Use the same shuffled conversations across every intervention."""
    tasks = [t.task for t in trials]
    if condition == "direct":
        tasks = [client.DirectTask(t.id, t.messages) for t in tasks]
    return evaluation._panel("travel", client.Budget(LIMITS[condition], 4096, 8192), tasks)


def outcomes(trial: travel.Trial, row: dict) -> dict[str, progress.Outcome]:
    """Report exact solution, pivot selection, and preservation of all other fields."""
    answer = "" if row["flags"]["unclosed_think"] else row["answer"].strip()
    expected = trial.target.split(",")
    foil = trial.foil.split(",")
    (pivot,) = [i for i, (a, b) in enumerate(zip(expected, foil, strict=True)) if a != b]
    fields = [field.strip() for field in answer.split(",")]
    valid = len(fields) == len(expected)
    correct = travel.score(trial, answer)
    whole = report._outcome(row, trial.case, trial.operation, correct, fields == foil)
    complete = valid and whole.finish == "stop"
    pivot_ok = complete and fields[pivot] == expected[pivot]
    other_ok = complete and all(fields[i] == value for i, value in enumerate(expected) if i != pivot)
    return {
        "whole": whole,
        "pivot": replace(whole, correct=pivot_ok, distractor=complete and fields[pivot] == foil[pivot]),
        "others": replace(whole, correct=other_ok, distractor=False),
    }


def groups(trials: list[travel.Trial], rows: dict) -> dict[str, dict[str, list[progress.Outcome]]]:
    """Count each trip once, requiring both variants even when an answer is truncated."""
    if len(rows) != len(trials) or set(rows) != {t.task.id for t in trials}:
        raise ValueError("Incomplete travel panel")
    cells = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    for trial in trials:
        key = f"{trial.count}/{trial.turns}/{trial.gap}/{trial.mode}"
        for metric, value in outcomes(trial, rows[trial.task.id]).items():
            cells[key][metric][str(trial.variant)].append(value)
    result = {}
    for key, metrics in cells.items():
        if set(metrics["whole"]) != {"0", "1"}:
            raise ValueError(f"Missing counterfactual in {key}")
        result[key] = {m: progress.all_pass(v) for m, v in metrics.items()}
    return result


def contrasts() -> list[tuple[str, str]]:
    """Prespecify comparisons within trips, keeping the other factors fixed."""
    main = "4/short/history"
    pairs = [(f"1/{main}", f"{n}/{main}") for n in (2, 4, 8, 16)]
    for n in (1, 2, 4, 8, 16):
        pairs.extend((f"{n}/{control}", f"{n}/{main}") for control in ("1/short/flat", "4/short/oracle"))
    for n in (2, 16):
        pairs.extend([(f"{n}/2/short/history", f"{n}/8/short/history"), (f"{n}/4/near/history", f"{n}/4/far/history")])
    return pairs


def compare(left: dict, right: dict) -> dict:
    """Pair joint results by trip with bootstrap strata for edit operation."""
    return {metric: dispatch_comparison.paired_results(items, right[metric]) for metric, items in left.items()}


def read(
    trials: list[travel.Trial], directory: Path, endpoint: str, receipt: str, condition: str, mode: str, workers: int
) -> dict:
    """Bind each file to its model, endpoint and generation budget."""
    binding = evaluation.model(None if receipt == "release" else Path(receipt))
    return state_eval.collect_or_load(
        directory / condition, [panel(trials, condition)], binding, endpoint, workers, mode
    )


@click.command()
@click.argument("directory", type=click.Path(path_type=Path))
@click.option("--endpoint", required=True)
@click.option("--receipt", required=True, help="Use release for the pinned original, or supply the audited manifest.")
@click.option("--condition", type=click.Choice(list(LIMITS)), required=True)
@click.option("--mode", type=click.Choice(["preview", "collect", "report"]), required=True)
@click.option("--workers", type=click.IntRange(1, 96), default=48)
@click.option("--reference", type=(Path, str, str, str), metavar="DIRECTORY ENDPOINT RECEIPT CONDITION")
def main(
    directory: Path,
    endpoint: str,
    receipt: str,
    condition: str,
    mode: str,
    workers: int,
    reference: tuple[Path, str, str, str] | None,
) -> None:
    """Collect and compare complete sets of private first answers."""
    if reference and mode != "report":
        raise click.UsageError("Use --reference only in report mode")
    trials = travel.trials()
    rows = read(trials, directory, endpoint, receipt, condition, mode, workers)
    if mode != "report":
        return
    cells = groups(trials, rows)
    output = {
        "cells": {k: {m: progress.counts(v) for m, v in metrics.items()} for k, metrics in cells.items()},
        "paired": {f"{a} to {b}": compare(cells[a], cells[b]) for a, b in contrasts()},
    }
    if reference:
        prior = groups(trials, read(trials, *reference, "report", workers))
        output["reference_to_current"] = {k: compare(prior[k], cells[k]) for k in cells}
    click.echo(json.dumps(output, sort_keys=True))


if __name__ == "__main__":
    main()
