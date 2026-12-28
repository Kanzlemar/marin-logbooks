# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import numpy as np

from .seed_curves import effects, speed


def test_speed_uses_adjacent_brackets_without_extrapolating():
    curve = np.array([0.01, 0.02, 0.04, 0.03])
    np.testing.assert_allclose(speed(curve, 0.03, 1), np.sqrt(2))
    np.testing.assert_allclose(speed(curve, 0.03, 2), np.sqrt(0.5))
    assert speed(curve, 0.05, 2) is None
    assert speed(curve, 0.02, 3) is None


def test_effects_pair_seeds_before_measuring_early_transfer():
    baseline = np.zeros((3, 4, 5, 5))
    baseline[..., 1] = np.array([1, 2, 3, 4])[None, :, None]
    treatment = baseline.copy()
    treatment[:, :, :, 1] += np.array([[1, 1, 2, 2], [1, 1, 1, 1], [1, 1, 0, 0]])[:, :, None]
    answer = effects(baseline, treatment)["gain4"]
    assert answer["early_speed"] == 2
    assert answer["late_minus_early"][0] == 0
    assert answer["mae_difference"][0] == -1
    assert answer["equivalent_speed"][:2] == [2, 2]
    assert answer["equivalent_speed"][-1] is None
