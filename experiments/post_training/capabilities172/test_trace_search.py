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


def test_layers_keep_the_exhaustively_checked_questions_and_totals():
    listed = trace_search.examples(256)
    layers = trace_search.examples(256, trace_search.Counting.LAYERS)
    assert [(q, a) for q, _, a in listed] == [(q, a) for q, _, a in layers]
    assert layers[::2] == listed[::2]


def test_prefix_merging_retains_a_one_step_block_then_releases_it():
    working, total = trace_search.prefix_layers({"A": set(), "B": set(), "C": set(), "D": {"C"}}, "A", "B")
    assert "2: AC:1 AC!B:1 BC:1 BC!A:1 CD:1" in working
    assert "3: ABC:2 ACD:2 ACD!B:1 BCD:2 BCD!A:1" in working
    assert total == "6"


def test_branching_beats_greedy_and_matches_exhaustive_totals():
    working, total = trace_search.bounded_projects([(10, 60), (20, 100), (30, 120)], 50)
    assert "gain 60+100=160" in working
    assert "gain 100+120=220" in working
    assert total == "220"
    baseline = trace_search.examples(256, trace_search.Counting.LAYERS)
    ratio = trace_search.examples(256, trace_search.Counting.LAYERS, trace_search.Packing.RATIO)
    assert baseline[1::2] == ratio[1::2]
    for (question, _, answer), (original, _, _) in zip(ratio[::2], baseline[::2], strict=True):
        assert question == original
        options = ast.literal_eval(re.findall(r"\[.*?\]", question)[0])
        budget = int(re.findall(r"\d+", question)[0])
        assert compact_general.best_value(options, budget) == int(answer)
