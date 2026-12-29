# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Check the selected result-to-conflict prediction on independent patch bay cases."""

import sys
from pathlib import Path

import numpy as np

from .analysis import interval
from .design import S
from .panels import SKILLS
from .probe import FAMILIES
from .trial import Study

SEEDS = tuple(range(940, 952))


def check(directory: Path):
    study = Study(directory / "states.pt", 0.05, directory / "probe.pt")
    source, target = SKILLS.index("result"), SKILLS.index("conflict")
    scores = {}
    for i in S:
        sequence = (i, target) if i != target else (target, source)
        scores[SKILLS[i]], _ = study.train(sequence, "course", SEEDS, "probe", checkpoints=8)
    np.savez_compressed(directory / "probe.npz", **scores)
    forward = scores["result"].astype(float)
    backward = scores["conflict"].astype(float)
    alternatives = np.mean([scores[SKILLS[i]][4] for i in S if i not in (source, target)], axis=0)
    early = forward[4] - alternatives
    delta = forward[-1] - backward[-1]
    print(FAMILIES)
    print("forward", forward[-1].mean((0, 2)) * 100, "reverse", backward[-1].mean((0, 2)) * 100)
    for i, family in enumerate(FAMILIES):
        print(family, "early", interval(early[:, i : i + 1]), "pair", interval(delta[:, i : i + 1]))
    print("early overrides", interval(early[:, :2].mean(1, keepdims=True)))
    print("pair average", interval((delta[:, :2].mean(1, keepdims=True) + delta[:, 3:4]) / 2))
    print("composition", interval(delta[:, 4:].mean(1, keepdims=True)))


if __name__ == "__main__":
    check(Path(sys.argv[1]))
