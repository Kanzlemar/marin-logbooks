# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Compare complete dispatch panels, counting cutoff transitions on paired variants."""

import json
from collections import Counter, defaultdict
from pathlib import Path

import click

from experiments.post_training.capabilities172 import constraint_distance as distance
from experiments.post_training.capabilities172 import progress, state_eval
from experiments.post_training.capabilities172 import transfer_eval as evaluation


def paired_results(left: list[progress.Outcome], right: list[progress.Outcome]) -> dict:
    """Distinguish incomplete pairs from completed mistakes in each direction."""
    a, b = progress.by_case(left), progress.by_case(right)
    result = progress.paired(left, right)
    del result["lost_to_length"]
    result["gains_from_incomplete"] = sum(a[k].finish != "stop" and b[k].correct for k in a)
    result["losses_to_incomplete"] = sum(a[k].correct and b[k].finish != "stop" for k in a)
    return result


def censor(row: dict, cap: int) -> dict:
    """Apply a shorter cap to a fixed trace without inferring what a new decode would do."""
    if row["usage"]["completion_tokens"] <= cap:
        return row
    return dict(row, finish_reason="length", answer="", usage=dict(row["usage"], completion_tokens=cap))


def read(
    directory: Path, endpoint: str, receipt: str, condition: str, cap: int | None = None
) -> dict[str, list[progress.Outcome]]:
    """Check the exact model, settings and request hashes before pairing first replies."""
    binding = evaluation.model(None if receipt == "release" else Path(receipt))
    trials = distance.trials()
    plan = distance.dispatch_panel(trials, condition)
    path = directory if condition == "standard" else directory / condition
    rows = state_eval.collect_or_load(path, [plan], binding, endpoint, 1, "report")
    if cap is not None:
        if cap > plan.budget.max_completion_tokens:
            raise ValueError("Cannot reconstruct tokens beyond the original cap")
        rows = {key: censor(row, cap) for key, row in rows.items()}
    finish = Counter(row["finish_reason"] for row in rows.values())
    if finish.keys() - {"length", "stop"}:
        raise ValueError(f"Unexpected finish reasons {finish}")
    groups = defaultdict(lambda: defaultdict(list))
    for trial in trials:
        _, variant, mode, gap = trial.task.id.split("/")
        groups[f"{mode}/{gap}"][variant].append(distance.score(trial, rows[trial.task.id]))
    return {k: progress.all_pass(v) for k, v in groups.items()}


@click.command()
@click.option("--left", type=(Path, str, str, str), required=True, metavar="DIRECTORY ENDPOINT RECEIPT CONDITION")
@click.option("--right", type=(Path, str, str, str), required=True, metavar="DIRECTORY ENDPOINT RECEIPT CONDITION")
@click.option("--right-cap", type=click.IntRange(min=1), help="Censor the right traces at this earlier limit.")
def main(left: tuple[Path, str, str, str], right: tuple[Path, str, str, str], right_cap: int | None) -> None:
    """Compare budgets within a model or trained models at the same budget."""
    a, b = read(*left), read(*right, cap=right_cap)
    click.echo(json.dumps({key: paired_results(a[key], b[key]) for key in a}, sort_keys=True))


if __name__ == "__main__":
    main()
