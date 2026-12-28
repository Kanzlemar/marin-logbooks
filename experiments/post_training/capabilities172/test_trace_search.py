# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import ast
import itertools
import re

from experiments.post_training.capabilities172 import compact_general, trace_search


def test_practice_search_against_exhaustive_candidates():
    rows = trace_search.examples(256)
    assert len({q for q, _, _ in rows}) == 512
    for q, reason, answer in rows:
        if "[" in q:
            options = ast.literal_eval(re.findall(r"\[.*?\]", q)[0])
            budget = int(re.findall(r"\d+", q)[0])
            assert compact_general.best_value(options, budget) == int(answer)
            continue
        labels = re.findall(r"(?:talks|books) ([A-Z](?:, [A-Z])+)", q)[0].split(", ")
        rules = [
            (x, y) if direction == "before" else (y, x)
            for x, direction, y in re.findall(r"([A-Z]) (before|after) ([A-Z])", q)
        ]
        a, b = re.findall(r"([A-Z]) and ([A-Z]) must", q)[0]
        expected = {
            "".join(p)
            for p in itertools.permutations(labels)
            if abs(p.index(a) - p.index(b)) > 1 and all(p.index(x) < p.index(y) for x, y in rules)
        }
        assert len(expected) == int(answer)
        assert set(re.findall(rf"\b[A-Z]{{{len(labels)}}}\b", reason)) == expected
