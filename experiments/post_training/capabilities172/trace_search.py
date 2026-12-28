# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Practice compact enumeration and dominance pruning on synthetic search problems."""

import itertools
import random

Example = tuple[str, str, str]


def _frontier(states: list[tuple[int, int]], cost: int, gain: int, budget: int) -> list[tuple[int, int]]:
    """Update the undominated cost/gain states for a single optional action."""
    options = states + [(c + cost, g + gain) for c, g in states if c + cost <= budget]
    best = []
    for c, g in sorted(options, key=lambda pair: (pair[0], -pair[1])):
        if not best or best[-1][1] < g:
            best.append((c, g))
    return best


def _projects(rng: random.Random, index: int) -> Example:
    n = rng.choice([5, 7, 9])
    costs = rng.sample(range(2, 20), n)
    gains = rng.sample(range(4, 52), n)
    projects = list(zip(costs, gains, strict=True))
    budget = rng.randint(max(costs), max(max(costs), sum(costs) // 2))
    if index % 2:
        question = (
            f"A team has {budget} hours for optional projects. Each (hours, points) pair is one project: "
            f"{projects}. Each project can be completed once or skipped. What is the largest score?"
        )
    else:
        question = (
            f"With a budget of {budget} credits, select any subset of these indivisible upgrades "
            f"given as (price, benefit): {projects}. Find the maximum total benefit."
        )
    lines = [
        "Keep only nondominated (cost,gain) pairs. Start at (0,0). For each option, merge the old "
        f"list with its shifted copy up to cost {budget}. Drop any gain already reached at lower or equal cost."
    ]
    states = [(0, 0)]
    for cost, gain in projects:
        states = _frontier(states, cost, gain, budget)
        pairs = " ".join(f"{c}:{g}" for c, g in states)
        lines.append(f"+({cost},{gain}) -> {pairs}")
    answer = str(states[-1][1])
    lines.append(f"Best gain {answer} at cost {states[-1][0]}.")
    return question + " Give only the integer.", "\n".join(lines), answer


def _orders(rng: random.Random, index: int) -> Example:
    n = rng.choice([5, 7])
    labels = sorted(rng.sample("GHJKLMNPQRSTUVWX", n))
    order = rng.sample(labels, n)
    edges = rng.sample(list(itertools.combinations(order, 2)), rng.randint(n - 1, n + 2))
    a, b = rng.choice([(x, y) for x, y in itertools.combinations(order, 2) if order.index(y) - order.index(x) > 1])
    if index % 2:
        rules = ", ".join(f"{x} before {y}" for x, y in edges)
        question = (
            f"Schedule the talks {', '.join(labels)} once each in a single track. Require {rules}. "
            f"{a} and {b} must not be consecutive. How many schedules are possible?"
        )
    else:
        rules = ", ".join(f"{y} after {x}" for x, y in edges)
        question = (
            f"Place the books {', '.join(labels)} on a shelf, one copy apiece. From left to right, "
            f"put {rules}. Books {a} and {b} must have a gap of at least one book. Count the valid orders."
        )
    parents = {v: {u for u, w in edges if w == v} for v in labels}

    def visit(prefix: str) -> list[str]:
        if len(prefix) == n:
            return [prefix]
        choices = [v for v in labels if v not in prefix and parents[v].issubset(prefix) and {v, prefix[-1:]} != {a, b}]
        return [full for v in choices for full in visit(prefix + v)]

    lines = [
        f"Extend each prefix only by unused letters whose prerequisites are met. Skip {a}{b} and {b}{a}.",
        "Prerequisites: " + ", ".join(f"{v} needs {''.join(sorted(parents[v]))}" for v in labels if parents[v]),
    ]
    counts = []
    for v in labels:
        if not parents[v]:
            solutions = visit(v)
            counts.append(len(solutions))
            lines.append(f"Start {v}: {' '.join(solutions) or 'none'} ({len(solutions)}).")
    answer = str(sum(counts))
    lines.append("Total " + "+".join(map(str, counts)) + "=" + answer + ".")
    return question + " Give only the integer.", "\n".join(lines), answer


def examples(per_family: int) -> list[Example]:
    """Build a balanced set with compact, independently reproducible worked solutions."""
    rng = random.Random("search28-examples")
    rows = []
    seen = set()
    for i in range(per_family):
        for generate in (_projects, _orders):
            while True:
                item = generate(rng, i)
                if item[0] not in seen and len(item[1]) <= 1300:
                    break
            seen.add(item[0])
            rows.append(item)
    return rows
