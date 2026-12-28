# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import ast
import itertools
import re
from functools import lru_cache

from experiments.post_training.capabilities172.trace_discrete import examples


def count_cycle(n: int, k: int) -> int:
    # Enumerate inclusion choices recursively, caching only identical remaining states.
    @lru_cache(None)
    def visit(pos, remaining, previous, first):
        if pos == n:
            return int(remaining == 0 and not (previous and first))
        if remaining < 0:
            return 0
        return visit(pos + 1, remaining, False, first) + (
            visit(pos + 1, remaining - 1, True, first or pos == 0) if not previous else 0
        )

    return visit(0, k, False, False)


def test_generated_answers_against_independent_enumeration():
    rows = examples(600)
    assert rows == examples(600)
    assert len({question for question, _, _ in rows}) == 600
    for question, reasoning, answer in rows:
        assert answer.isdecimal()
        assert reasoning
        if question.startswith("On a "):
            numbers = list(map(int, re.findall(r"\d+", question)))
            width, height, x, y = numbers[0], numbers[1], numbers[-2], numbers[-1]
            paths = {(0, 0): 1}
            for i in range(width + 1):
                for j in range(height + 1):
                    if (i, j) == (0, 0):
                        continue
                    paths[i, j] = 0 if (i, j) == (x, y) else paths.get((i - 1, j), 0) + paths.get((i, j - 1), 0)
            expected = paths[width, height]
        elif question.startswith("Three distinguishable"):
            _, sides, target, _ = map(int, re.findall(r"\d+", question))
            expected = sum(
                sum(roll) == target and sides in roll for roll in itertools.product(range(1, sides + 1), repeat=3)
            )
        elif question.startswith("There are"):
            n, k = map(int, re.findall(r"\d+", question))

            expected = count_cycle(n, k)
        elif question.startswith("Six distinct"):
            values = ast.literal_eval(re.findall(r"\[[^]]+\]", question)[0])
            target = int(re.findall(r"total (\d+)", question)[0])
            expected = sum(
                sum(v for v, included in zip(values, mask, strict=True) if included) == target
                for mask in itertools.product((False, True), repeat=6)
            )
        else:
            coins = ast.literal_eval(re.findall(r"\[[^]]+\]", question)[0])
            target = int(re.findall(r"exactly (\d+)", question)[0])
            expected = min(
                a + b + c
                for a in range(target + 1)
                for b in range(target // coins[1] + 1)
                for c in range(target // coins[2] + 1)
                if a * coins[0] + b * coins[1] + c * coins[2] == target
            )
        assert int(answer) == expected, question
