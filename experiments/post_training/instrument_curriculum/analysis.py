# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Paired seed and within-family item bootstrap for the instrument experiments."""

import json
import sys
from itertools import combinations, permutations
from pathlib import Path

import numpy as np

from .design import CONFIRM, K, S, graph
from .panels import COMPOSITIONS, CONTROLS, N_EVAL, SKILLS

ARMS = ("first", "reverse", "uniform")
JOINT = slice(K, K + len(COMPOSITIONS))
DRAWS = 5000


def interval(delta: np.ndarray, alpha: float = 0.05) -> np.ndarray:
    """Resample paired seeds and independent items within each fixed family."""
    n, families, items = delta.shape
    rng = np.random.default_rng(2573)
    means = []
    for _ in range(DRAWS // 100):
        seeds = rng.multinomial(n, np.full(n, 1 / n), size=100)
        seed_means = (seeds @ delta.reshape(n, -1)).reshape(100, families, items) / n
        samples = rng.integers(items, size=seed_means.shape)
        means.extend(np.take_along_axis(seed_means, samples, axis=2).mean((1, 2)))
    low, high = np.quantile(means, [alpha / 2, 1 - alpha / 2])
    return np.array([delta.mean(), low, high]) * 100


def load(path: Path):
    with np.load(path) as data:
        return {name: value.astype(float) for name, value in data.items()}


def summarize(directory: Path):
    prediction = json.loads((directory / "prediction.json").read_text())
    discovery = load(directory / "screen.npz")
    pairs = load(directory / "pairs.npz")
    test = load(directory / "test.npz")
    original = test["base"]
    transfer = np.stack([test[f"single{i}"][:, :K] for i in S], axis=1) - original[:K]
    gains = discovery["screen"].mean(-1) - discovery["base"].mean(-1)
    order, edges = graph(gains)
    assert list(order) == prediction["order"] and [list(e) for e in edges] == prediction["edges"]
    print("Order", [SKILLS[i] for i in order])
    print("Development gains (pp)", gains.mean(0) * 100)
    print("New family gains (pp)", transfer.mean((0, 3)) * 100)
    if "practice" in test:
        practice = np.stack([test[f"learn{i}"] for i in S], axis=1)
        print("Practice baseline", test["practice"].mean(-1) * 100)
        print("Practice gains", (practice - test["practice"]).mean((0, 3)) * 100)
    differences = np.zeros((K, K))
    print("Pair order advantage, both skills, proposed edges marked *")
    for i, j in combinations(order, 2):
        forward = pairs[f"p{i}{j}"][:, [i, j]]
        backward = pairs[f"p{j}{i}"][:, [i, j]]
        delta = forward - backward
        differences[i, j], differences[j, i] = delta.mean(), -delta.mean()
        proposed = (i, j) in edges
        print(
            "*" if proposed else "-", SKILLS[i], SKILLS[j], interval(delta), "seed wins", (delta.mean((1, 2)) > 0).sum()
        )
        if proposed:
            print(
                "  multiplicity adjusted",
                interval(delta, 0.05 / len(edges)),
                "new target transfer",
                interval(transfer[:, i, j : j + 1]),
            )
            if f"early{i}{j}" in pairs:
                others = np.mean([pairs[f"early{k}{j}"] for k in S if k not in (i, j)], axis=0)
                early = pairs[f"early{i}{j}"] - others
                print("  acquisition vs other sources", interval(early[:, None, :], 0.05 / len(edges)))

    def utility(seq):
        return np.mean([differences[i, j] for i, j in combinations(seq, 2)])

    print(
        "Wins, mean and fraction of orders as good",
        sum(differences[i, j] > 0 for i, j in combinations(order, 2)),
        utility(order) * 100,
        np.mean([utility(seq) >= utility(order) - 1e-10 for seq in permutations(S)]),
    )
    print("Tasks", SKILLS + COMPOSITIONS + CONTROLS)
    print("Start", original.mean(-1) * 100, "composition", original[JOINT].mean() * 100)
    expected = (12, len(CONFIRM), len(original), N_EVAL)
    for name in ARMS:
        arm = test[name]
        assert arm.shape == expected and test[name + "_reward"].shape == (192, len(CONFIRM))
        print(name, "composed curve", arm[:, :, JOINT].mean((1, 2, 3)) * 100)
        print("seed final", arm[-1, :, JOINT].mean((1, 2)) * 100)
        print("half", arm[5].mean((0, 2)) * 100)
        print("full", arm[-1].mean((0, 2)) * 100)
        print("final retention vs start", (arm[-1] - original).mean((0, 2))[[*S, -2, -1]] * 100)
        print(
            "decline from best checkpoint, primitives",
            (arm[:, :, :K].mean((1, 3)).max(0) - arm[-1, :, :K].mean((0, 2))) * 100,
        )
        if "practice" in test:
            print("practice", test[name + "_practice"].mean((0, 2)) * 100)
    # Vary the composition mix as well as the seeds in the half-budget comparison.
    rng = np.random.default_rng(319)
    for t in (5, 11):
        delta = (test["first"][t, :, JOINT] - test["uniform"][-1, :, JOINT]).mean(-1)
        seeds, families = delta.shape
        draws = delta[rng.integers(seeds, size=(20000, seeds, 1)), rng.integers(families, size=(20000, 1, families))]
        print("family bootstrap vs uniform final", t + 1, np.quantile(draws.mean((1, 2)), [0.025, 0.975]) * 100)
    for left, right in combinations(ARMS, 2):
        for t, u in [(5, 5), (5, 11), (11, 11)]:
            delta = test[left][t, :, JOINT] - test[right][u, :, JOINT]
            print(left, t + 1, "minus", right, u + 1, interval(delta), "wins", (delta.mean((1, 2)) > 0).sum())
    for i, name in enumerate(SKILLS + COMPOSITIONS + CONTROLS):
        if name not in COMPOSITIONS:
            print(name, "retention first vs start", interval(test["first"][-1, :, i : i + 1] - original[i : i + 1]))


if __name__ == "__main__":
    np.set_printoptions(precision=2, suppress=True)
    summarize(Path(sys.argv[1]))
