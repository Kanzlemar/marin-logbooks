# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import numpy as np
import pytest

from experiments.post_training.capabilities172.release_rank import panel, ranks


def cell(model: str, task: str, score: float) -> dict[str, str]:
    return dict(
        model=model, benchmark=task, score=str(score), adjusted_sem="0", sem="0", trial_count="100", source="fixture"
    )


def test_tied_tasks_get_midrank_after_aligning_models():
    data = [
        cell("A", "math", 0.5),
        cell("B", "code", 0.8),
        cell("B", "math", 0.5),
        cell("A", "code", 0.6),
    ]
    inputs = panel(data, ["math", "code"])
    # Both rank 1.5 on math. B wins code.
    assert ranks(list(inputs.values()), np.array([22.0, 23.0])) == [1.75, 1.25]


@pytest.mark.parametrize("tasks", [["math"], ["math", "math"], ["math", "extra"]])
def test_incomplete_or_repeated_tasks_cannot_replace_the_release(tasks):
    with pytest.raises(ValueError, match=r"Benchmark mismatch|duplicate cell"):
        panel([cell("A", task, 0.6) for task in tasks], ["math", "code"])
