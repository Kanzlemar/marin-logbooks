# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Practice compact enumeration and dominance pruning on synthetic search problems."""

import itertools
import random
from collections import Counter
from enum import StrEnum
from fractions import Fraction

Example = tuple[str, str, str]


def _frontier(states: list[tuple[int, int]], cost: int, gain: int, budget: int) -> list[tuple[int, int]]:
    """Update the undominated cost/gain states for a single optional action."""
    options = states + [(c + cost, g + gain) for c, g in states if c + cost <= budget]
    best = []
    for c, g in sorted(options, key=lambda pair: (pair[0], -pair[1])):
        if not best or best[-1][1] < g:
            best.append((c, g))
    return best


class Packing(StrEnum):
    FRONTIER = "frontier"
    RATIO = "ratio"


def bounded_projects(projects: list[tuple[int, int]], budget: int) -> tuple[str, str]:
    """Seed the incumbent with a feasible solution, then certify or improve it by fractional bounds."""
    ranked = sorted(projects, key=lambda pair: Fraction(pair[1], pair[0]), reverse=True)
    lines = ["Rank by gain/cost: " + ", ".join(f"{g}/{c}={g/c:.2f}" for c, g in ranked)]
    chosen = []
    remaining = budget
    for cost, gain in ranked:
        if cost <= remaining:
            chosen.append((cost, gain))
            remaining -= cost
    best = sum(g for _, g in chosen)

    def sums(items: list[tuple[int, int]]) -> str:
        costs = "+".join(str(c) for c, _ in items) or "0"
        gains = "+".join(str(g) for _, g in items) or "0"
        return f"cost {costs}={sum(c for c, _ in items)}, gain {gains}={sum(g for _, g in items)}"

    lines.append(f"Take what fits within {budget}: {sums(chosen)}.")
    lines.append("Check by branching in rank order (1 take, 0 skip). Bound by filling fractionally and rounding down.")

    def check(start: int, room: int, score: int, path: str) -> None:
        nonlocal best, chosen
        if score > best:
            best = score
            chosen = [pair for pair, flag in zip(ranked[:start], path, strict=True) if flag == "1"]
            lines.append(f"{path} improves to {best}.")
        upper = score
        space = room
        for cost, gain in ranked[start:]:
            if cost > space:
                upper += space * gain // cost
                break
            space -= cost
            upper += gain
        if upper <= best:
            lines.append(f"{path or 'All'} <= {upper}")
            return
        cost, gain = ranked[start]
        if cost <= room:
            check(start + 1, room - cost, score + gain, path + "1")
        check(start + 1, room, score, path + "0")

    check(0, budget, 0, "")
    lines.append(f"Best: {sums(chosen)}.")
    return "\n".join(lines), str(best)


def _projects(rng: random.Random, index: int, method: Packing) -> Example:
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
    if method == Packing.RATIO:
        working, answer = bounded_projects(projects, budget)
        return question + " Give only the integer.", working, answer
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


class Counting(StrEnum):
    LIST = "list"
    LAYERS = "layers"


def prefix_layers(parents: dict[str, set[str]], a: str, b: str) -> tuple[str, str]:
    """Count equivalent prefixes by their used set and any temporary exclusion."""
    lines = [
        "Count prefixes by sorted used set. !X blocks X on the next step only. Merge equal states by adding counts.",
        "Needs: " + ", ".join(f"{v}<-{''.join(sorted(req))}" for v, req in parents.items() if req),
        f"Add any unused letter with all needs met and no block. Separate {a} and {b}.",
    ]
    opposite = {a: b, b: a}
    states = Counter({("", ""): 1})
    for depth in range(1, len(parents) + 1):
        layer: Counter[tuple[str, str]] = Counter()
        for (used, block), count in states.items():
            for v, required in parents.items():
                if v in used or v == block or not required.issubset(used):
                    continue
                neighbor = opposite.get(v, "")
                new_block = "" if neighbor in used else neighbor
                layer["".join(sorted(used + v)), new_block] += count
        states = layer
        entries = [f"{used}{'!' + block if block else ''}:{n}" for (used, block), n in sorted(states.items())]
        lines.append(f"{depth}: " + (" ".join(entries) or "none"))
    answer = str(states.total())
    lines.append(f"Total {answer}.")
    return "\n".join(lines), answer


def _orders(rng: random.Random, index: int, method: Counting) -> Example:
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

    if method == Counting.LAYERS:
        working, answer = prefix_layers(parents, a, b)
        return question + " Give only the integer.", working, answer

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


def examples(per_family: int, method: Counting = Counting.LIST, packing: Packing = Packing.FRONTIER) -> list[Example]:
    """Build a balanced set with compact, independently reproducible worked solutions."""
    rng = random.Random("search28-examples")
    rows = []
    seen = set()
    for i in range(per_family):
        while True:
            state = rng.getstate()
            project = _projects(rng, i, Packing.FRONTIER)
            if project[0] not in seen and len(project[1]) <= 1300:
                break
        if packing == Packing.RATIO:
            rng.setstate(state)
            project = _projects(rng, i, packing)
        seen.add(project[0])
        rows.append(project)
        # Apply the original length filter to the list format for both arms.
        while True:
            state = rng.getstate()
            item = _orders(rng, i, Counting.LIST)
            if item[0] not in seen and len(item[1]) <= 1300:
                break
        if method == Counting.LAYERS:
            rng.setstate(state)
            item = _orders(rng, i, method)
        seen.add(item[0])
        rows.append(item)
    return rows
