# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

from collections import Counter

import numpy as np
import pytest

from .design import BATCH, CONFIRM, K, S, graph, schedule
from .panels import COMPOSITIONS, EVAL, KEYS, N_TRAIN, SKILLS, example, panels
from .probe import probes
from .studio import studio


def test_curricula_pair_examples_and_balance_every_uniform_update():
    order = (2, 5, 1, 4, 0, 3)
    uniform = schedule(S, CONFIRM, mixed=True)
    forward = schedule(order, CONFIRM)
    reverse = schedule(order[::-1], CONFIRM)
    for a, b, c in zip(forward, reverse, uniform, strict=True):
        np.testing.assert_array_equal(np.sort(a.ravel()), np.arange(N_TRAIN * K))
        for i in S:
            assert np.all((c // N_TRAIN == i).sum(1) == BATCH // K)
            ids = a[a // N_TRAIN == i]
            np.testing.assert_array_equal(ids, b[b // N_TRAIN == i])
            np.testing.assert_array_equal(ids, c[c // N_TRAIN == i])


def test_transfer_cycle_discards_weakest_edge():
    gains = np.zeros((4, K, K))
    gains[:, 0, 1] = 0.05
    gains[:, 1, 2] = 0.08
    gains[:, 2, 0] = 0.04
    gains[:, 2, 3] = [0.30, 0.01, -0.01, -0.01]
    order, edges = graph(gains)
    assert order.index(0) < order.index(1) < order.index(2)
    assert set(edges) == {(0, 1), (1, 2)}


@pytest.mark.parametrize(
    "render,namespace,splits", [(example, "interferometer-v1", EVAL), (studio, "studio-v1", (*EVAL, "practice"))]
)
def test_panels_exclude_compositions_and_balance_underlying_actions(render, namespace, splits):
    groups = panels(render, namespace, splits)
    seen = set()
    for name, tasks in groups.items():
        split, family = name.split("/")
        if split != "test":
            assert family in SKILLS
        counts = Counter()
        for task in tasks:
            prompt = tuple((turn["role"], turn["content"]) for turn in task.messages())
            assert prompt not in seen
            seen.add(prompt)
            counts["".join(sorted(task.answer))] += 1
        assert counts == {n + a: len(tasks) // 16 for n in KEYS[4:] for a in KEYS[:4]}
    assert all(f"test/{family}" in groups for family in COMPOSITIONS)


def test_override_probe_preserves_unlocked_field_for_identical_requests():
    groups = probes()
    for bank, gain, control, result, bank_result, gain_result in zip(*groups.values(), strict=True):
        assert bank.turns == gain.turns == control.turns
        assert bank_result.turns == gain_result.turns
        assert bank.answer == bank_result.answer
        assert gain.answer == gain_result.answer
        assert bank.answer[0] != control.answer[0] and gain.answer[1] != control.answer[1]
        assert gain.answer[0] + bank.answer[1] == control.answer == result.answer
