# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Measure optimization stability on the original discovery partition only."""

import sys
from pathlib import Path

import numpy as np

from .design import DISCOVERY, S
from .trial import Study


def calibrate(cache: Path):
    for ridge, rates in [(None, (0.00005, 0.0002, 0.001)), (1.0, (0.001, 0.003)), (0.05, (0.001, 0.003, 0.01))]:
        study = Study(cache, ridge)
        for rate in rates:
            own, rewards = [], []
            for i in S:
                scores, reward = study.train((i,), "screen", DISCOVERY, "development", rate=rate)
                own.append(scores[0, :, i].mean())
                rewards.append(reward[-8:].mean() - reward[:8].mean())
            uniform, _ = study.train(S, "screen", DISCOVERY, "development", mixed=True, rate=rate)
            print(
                ridge,
                rate,
                "own",
                np.round(own, 3),
                np.mean(own),
                "reward changes",
                np.round(rewards, 3),
                "uniform",
                uniform.mean(),
                uniform.mean((0, 1, 3)),
                flush=True,
            )


if __name__ == "__main__":
    calibrate(Path(sys.argv[1]))
