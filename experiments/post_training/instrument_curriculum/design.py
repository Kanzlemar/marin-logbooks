# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Order selection and paired curriculum schedules."""

from itertools import combinations, permutations

import numpy as np

from .panels import KEYS, N_TRAIN, SKILLS

BATCH = 24
GROUP = 8
RATE = 0.001
DISCOVERY = tuple(range(310, 318))
CONFIRM = tuple(range(870, 882))
K = len(SKILLS)
S = tuple(range(K))
ACTIONS = len(KEYS)


def schedule(order: tuple[int, ...], seeds: tuple[int, ...], mixed: bool = False) -> np.ndarray:
    """Pair the within-skill permutations across arms and stratify uniform batches."""
    schedules = []
    for seed in seeds:
        parts = [np.random.default_rng([seed, i]).permutation(N_TRAIN) + i * N_TRAIN for i in order]
        if mixed:
            batches = np.stack(parts, axis=1).reshape(-1, BATCH)
        else:
            batches = np.concatenate(parts).reshape(-1, BATCH)
        schedules.append(batches)
    return np.stack(schedules)


def graph(gains: np.ndarray):
    """Choose a total order by maximum asymmetric positive transfer."""
    mean = gains.mean(0)
    weights = mean.clip(min=0)

    def utility(order):
        return sum(weights[i, j] for i, j in combinations(order, 2))

    order = max(permutations(S), key=utility)
    edges = [
        (i, j)
        for i, j in combinations(order, 2)
        if mean[i, j] >= 0.02 and mean[i, j] - mean[j, i] >= 0.02 and (gains[:, i, j] > gains[:, j, i]).mean() >= 0.75
    ]
    return order, edges
