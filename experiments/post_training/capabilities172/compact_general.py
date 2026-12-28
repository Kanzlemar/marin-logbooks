# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Reasoning length on ordinary GSM8K questions and unseen algorithmic tasks."""

import asyncio
import itertools
import json
import random
from collections import defaultdict
from pathlib import Path

import click
from tokenizers import Tokenizer

from experiments.post_training.capabilities172 import (
    compact,
    compact_comparison,
    compact_tasks,
    gsm_transfer,
    progress,
    transfer_report,
)
from experiments.post_training.capabilities172 import transfer_client as client
from experiments.post_training.capabilities172 import transfer_eval as evaluation

CUES = {
    "plain": "",
    "brief": compact.CUE,
    "scratchpad": (
        "Use a compact scratchpad for internal reasoning. Keep just the key equations or state changes. "
        "Skip restating the problem and repeated checks. Give your usual final answer."
    ),
}
PER_FAMILY = 96


def best_value(items: list[tuple[int, int]], capacity: int) -> int:
    """Enumerate subsets of distinct items to obtain an exact optimum."""
    return max(
        sum(value for _, value in subset)
        for size in range(len(items) + 1)
        for subset in itertools.combinations(items, size)
        if sum(weight for weight, _ in subset) <= capacity
    )


def order_count(edges: list[tuple[str, str]], apart: tuple[str, str]) -> int:
    """Count linear orders satisfying precedence and one separation constraint."""
    return sum(
        abs(order.index(apart[0]) - order.index(apart[1])) > 1 and all(order.index(a) < order.index(b) for a, b in edges)
        for order in itertools.permutations("ABCDEF")
    )


def algorithmic(seed: str = "compact-general-27") -> list[compact_tasks.Problem]:
    """Vary the size and values of three exact tasks with no practice templates."""
    problems = []
    for i in range(PER_FAMILY):
        rng = random.Random(f"{seed}/{i}")
        items = list(zip(rng.sample(range(3, 18), 6 + i % 3), rng.sample(range(7, 44), 6 + i % 3), strict=True))
        capacity = sum(w for w, _ in items) // 3
        question = (
            f"Your backpack holds at most {capacity} kg. The available items as (kg, value) pairs are {items}. "
            "You may take each item at most once and cannot split it. What is the maximum total value?"
        )
        problems.append(_integer("packing", i, question, best_value(items, capacity)))
        xs = rng.sample(range(1, 24), 7 + i % 4)
        a, b = rng.sample(range(1, 10), 2)
        code = (
            f"a, b = {a}, {b}\nfor x in {xs}:\n"
            "    if (a + x) % 3 == 0:\n        a, b = b + x, a // 2\n"
            "    else:\n        a, b = a + b, (b + x) % 17\nprint(10 * a + b)"
        )
        for x in xs:
            if (a + x) % 3 == 0:
                a, b = b + x, a // 2
            else:
                a, b = a + b, (b + x) % 17
        problems.append(_integer("loop", i, f"What does this Python code print?\n```python\n{code}\n```", 10 * a + b))
        order = rng.sample("ABCDEF", 6)
        edges = rng.sample(list(itertools.combinations(order, 2)), 4 + i % 3)
        apart = rng.choice([(a, b) for a, b in itertools.combinations(order, 2) if order.index(b) - order.index(a) > 1])
        rules = ". ".join(f"{a} comes before {b}" for a, b in edges)
        question = (
            f"Arrange A, B, C, D, E and F in a line, each exactly once. {rules}. "
            f"{apart[0]} and {apart[1]} cannot be adjacent. How many distinct arrangements satisfy all these rules?"
        )
        problems.append(_integer("ordering", i, question, order_count(edges, apart)))
    return problems


def _integer(family: str, i: int, question: str, target: int) -> compact_tasks.Problem:
    message = {"role": "user", "content": question + "\nReply with only the integer in decimal digits."}
    return compact_tasks.Problem(f"general-{family}-{i:03}", family, (message,), str(target))


def panel(cases: list[gsm_transfer.GsmCase], problems: list[compact_tasks.Problem], condition: str) -> evaluation.Panel:
    """Leave GSM8K in its original form and vary only the cue across conditions."""
    prompts = [(case.case_id, case.question) for case in cases] + [(p.id, p.messages[0]["content"]) for p in problems]
    cue = CUES[condition]
    tasks = [client.Task(key, ({"role": "user", "content": cue + "\n" + q if cue else q},)) for key, q in prompts]
    return evaluation._panel(f"general-{condition}", evaluation.LONG_BUDGET, tasks)


def scores(
    cases: list[gsm_transfer.GsmCase], problems: list[compact_tasks.Problem], rows: dict
) -> list[progress.Outcome]:
    """Use the established flexible GSM8K grader and exact integers on synthetic tasks."""
    outcomes = [compact.outcome(p, rows[p.id]) for p in problems]
    for case in cases:
        row = rows[case.case_id]
        grade = gsm_transfer.grade(case, row["answer"], row["finish_reason"])
        success = bool(grade["native_flexible_correct"]) and not row["flags"]["unclosed_think"]
        outcomes.append(transfer_report._outcome(row, case.case_id, "gsm8k", success))
    return outcomes


def compare(left: list[progress.Outcome], right: list[progress.Outcome], costs: dict[str, tuple[int, int]]) -> dict:
    """Pair by problem within domain and report the entire panel separately."""
    groups = defaultdict(list)
    if progress.by_case(left).keys() != progress.by_case(right).keys():
        raise ValueError("Missing policy outcomes")
    b = progress.by_case(right)
    for item in left:
        groups[item.stratum].append(item)
    groups["all"] = left
    result = {}
    for domain, items in groups.items():
        other = [b[i.case_id] for i in items]
        result[domain] = {
            "counts": [progress.counts(items), progress.counts(other)],
            **compact_comparison.paired_cost(items, other, costs),
        }
    return result


@click.command()
@click.option("--left", type=(Path, str, str), required=True, metavar="DIRECTORY ENDPOINT RECEIPT")
@click.option("--right", type=(Path, str, str), metavar="DIRECTORY ENDPOINT RECEIPT")
@click.option("--gsm", type=click.Path(exists=True, path_type=Path), required=True)
@click.option("--tokenizer", type=click.Path(exists=True, path_type=Path), required=True)
@click.option("--mode", type=click.Choice(["preview", "collect", "report"]), required=True)
def main(
    left: tuple[Path, str, str], right: tuple[Path, str, str] | None, gsm: Path, tokenizer: Path, mode: str
) -> None:
    """Collect private responses for one policy or compare existing responses."""
    if right and mode != "report":
        raise click.UsageError("Use --right only for reporting")
    cases, problems = evaluation.gsm_cases(gsm), algorithmic()
    codec = Tokenizer.from_file(str(tokenizer))
    plan = [panel(cases, problems, name) for name in CUES]
    results = []
    for directory, endpoint, receipt in ([left, right] if right else [left]):
        binding = evaluation.model(None if receipt == "release" else Path(receipt))
        if mode == "preview":
            for p in plan:
                click.echo(f"{p.name} {len(p.tasks)} {client._panel_identity(p.tasks, binding, p.budget, endpoint)}")
            return
        if mode == "collect":
            directory.mkdir(mode=0o700, parents=True, exist_ok=True)
            if directory.stat().st_mode & 0o077:
                raise ValueError("Use a private directory")
            asyncio.run(
                evaluation.run(plan, binding, endpoint, directory, 80, reasoning=client.ReasoningStorage.PRIVATE)
            )
        policy = {}
        for name, p in zip(CUES, plan, strict=True):
            rows = compact.complete(directory, p, binding, endpoint)
            lengths = {
                k: len(codec.encode(v["reasoning_content"], add_special_tokens=False).ids) for k, v in rows.items()
            }
            policy[name] = (scores(cases, problems, rows), lengths)
        results.append(policy)
    report = {}
    for name in CUES:
        if not right and name == "plain":
            continue
        a, x = results[0][name if right else "plain"]
        b, y = results[-1][name]
        report[name] = compare(a, b, {k: (v, y[k]) for k, v in x.items()})
    click.echo(json.dumps(report, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
