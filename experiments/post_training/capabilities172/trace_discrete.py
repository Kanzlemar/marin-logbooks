# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Synthetic discrete reasoning examples with short, explicit calculations."""

import itertools
import math
import random


def _grid(rng: random.Random, expansion: int) -> tuple[str, str, str]:
    width, height = rng.randint(5, 30 + expansion), rng.randint(5, 30 + expansion)
    x, y = rng.randrange(1, width), rng.randrange(1, height)
    total = math.comb(width + height, width)
    before = math.comb(x + y, x)
    after = math.comb(width + height - x - y, width - x)
    answer = total - before * after
    question = (
        f"On a {width} by {height} grid, start at (0,0) and end at ({width},{height}). "
        f"Each step goes one unit right or up. How many paths avoid the vertex ({x},{y})? "
        "Reply with only the integer."
    )
    reasoning = (
        f"Count all monotone paths, then remove those passing through the forbidden vertex. "
        f"All paths choose {width} right steps among {width + height}: C({width + height},{width})={total}. "
        f"Paths to the vertex: C({x + y},{x})={before}; paths from it to the end: "
        f"C({width + height - x - y},{width - x})={after}. These choices combine independently, "
        f"so the forbidden count is {before}*{after}={before * after}. "
        f"Subtracting gives {total}-{before * after}={answer} valid paths."
    )
    return question, reasoning, str(answer)


def _dice(rng: random.Random, expansion: int) -> tuple[str, str, str]:
    sides = rng.randint(5, 30 + expansion)
    target = rng.randint(sides + 2, 3 * sides - 2)
    pair_sum = target - sides
    pairs = sum(1 for a in range(1, sides) for b in range(1, sides) if a + b == pair_sum)
    single = int(1 <= target - 2 * sides < sides)
    triple = int(target == 3 * sides)
    answer = 3 * pairs + 3 * single + triple
    question = (
        f"Three distinguishable dice each have faces 1 through {sides}. How many outcomes sum to "
        f"{target} and contain at least one {sides}? Reply with only the integer."
    )
    reasoning = (
        f"Split by the exact number of dice showing {sides}, so the cases do not overlap. "
        f"For exactly one, choose its position in 3 ways; the other two are ordered faces "
        f"in 1..{sides - 1} summing to {pair_sum}, giving {pairs} pairs and 3*{pairs} outcomes. "
        f"For exactly two, choose the remaining position in 3 ways; its required face is "
        f"{target - 2 * sides}, giving {single} choice. All three contribute {triple}. "
        f"Total: 3*{pairs}+3*{single}+{triple}={answer}."
    )
    return question, reasoning, str(answer)


def _cycle(rng: random.Random, expansion: int) -> tuple[str, str, str]:
    n = rng.randint(8, 50 + expansion)
    k = rng.randint(2, n // 2)
    linear = math.comb(n - k + 1, k)
    wrap = math.comb(n - k - 1, k - 2)
    answer = linear - wrap
    question = (
        f"There are {n} labeled vertices on a cycle. How many sets of exactly {k} vertices "
        "contain no adjacent vertices, including across the closing edge? Reply with only the integer."
    )
    reasoning = (
        f"First cut the cycle into a line. To choose {k} nonadjacent positions from {n}, "
        f"remove the required gaps between chosen positions; the count is C({n - k + 1},{k})={linear}. "
        f"The only invalid line selections use both endpoints. Fix them, exclude their neighbors, "
        f"and choose {k - 2} nonadjacent positions from the remaining {n - 4} positions: "
        f"C({n - k - 1},{k - 2})={wrap}. These are exactly the closing-edge violations. "
        f"Thus {linear}-{wrap}={answer} sets remain."
    )
    return question, reasoning, str(answer)


def _subsets(rng: random.Random, expansion: int) -> tuple[str, str, str]:
    values = rng.sample(range(2, 22 + expansion), 6)
    target = rng.randint(12, 45 + expansion)
    left, right = values[:3], values[3:]

    def sums(group: list[int]) -> list[int]:
        return sorted(sum(c) for size in range(4) for c in itertools.combinations(group, size))

    a, b = sums(left), sums(right)
    matches = [b.count(target - value) for value in a]
    answer = sum(matches)
    question = (
        f"Six distinct labeled cards have values {values}. How many subsets have total {target}? "
        "The empty subset is allowed. Reply with only the integer."
    )
    reasoning = (
        f"Split the cards into {left} and {right}. List subset sums with multiplicity, "
        f"including 0 for choosing nothing: left {a}; right {b}. Every full subset has one "
        f"unique left choice and one unique right choice. For each left entry, count right entries "
        f"equal to {target} minus it. In the displayed left order the counts are {matches}. "
        f"Equal sums are retained separately because they can come from different subsets. "
        f"Adding the match counts gives {answer} subsets."
    )
    return question, reasoning, str(answer)


def _coins(rng: random.Random, expansion: int) -> tuple[str, str, str]:
    denominations = [1, *sorted(rng.sample(range(3, 13 + expansion), 2))]
    target = rng.randint(15, 32 + expansion)
    dp = [0]
    for amount in range(1, target + 1):
        dp.append(1 + min(dp[amount - coin] for coin in denominations if coin <= amount))
    answer = dp[target]
    question = (
        f"You have unlimited coins of denominations {denominations}. What is the fewest coins "
        f"needed to make exactly {target}? Reply with only the integer."
    )
    reasoning = (
        f"Let D(t) be the minimum coins for exact amount t, with D(0)=0. The last coin must "
        f"be one of {denominations}, so D(t)=1+min D(t-c) over available c<=t. "
        f"Filling in increasing order for t=0..{target} gives D={dp}. "
        f"Each entry is attainable by appending its minimizing coin, and every solution has "
        f"one of these possible last coins, so the recurrence proves optimality. "
        f"The final entry is D({target})={answer}."
    )
    return question, reasoning, str(answer)


def examples(count: int) -> list[tuple[str, str, str]]:
    """Return a deterministic prefix of distinct generated question/solution/answer triples."""
    generators = (_grid, _dice, _cycle, _subsets, _coins)
    rng = random.Random(172_2026)
    seen = set()
    result = []
    expansion = 0
    retries = 0
    while len(result) < count:
        item = generators[len(result) % len(generators)](rng, expansion)
        if item[0] in seen:
            retries += 1
            if retries == 100:
                expansion += 1
                retries = 0
            continue
        seen.add(item[0])
        result.append(item)
        retries = 0
    return result
