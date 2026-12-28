# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import numpy as np

from .joint import backtest, equivalent_speed


def test_inverse_root_donors_recover_larger_width_with_new_intercept():
    def curve(steps, offset, scale):
        panel = {}
        for t in steps:
            short = offset + scale / np.sqrt(t)
            gain = 0.1 - 0.2 * scale / np.sqrt(t)
            panel[t] = np.tile([short, gain, gain / 2, short - gain, short - gain / 2], (4, 1))
        return panel

    # The coefficient in fractional time is constant across widths.
    donors = {
        d: curve([2, 8, 32, 64], intercept, np.sqrt(budget))
        for d, intercept, budget in [("d768", 3, 95), ("d1024", 6, 254)]
    }
    target = curve([16, 32, 64, 128, 512], 9, np.sqrt(754))
    result = backtest(donors, "d1536", target, [16, 32, 64])
    np.testing.assert_allclose(result["predicted"]["joint"], [target[t][0] for t in (128, 512)], atol=1e-12)


def test_equivalent_speed_refuses_reversals_and_extrapolation():
    gains = np.array([[1, 2, 1, 1], [3, 1, 3, 3], [7, 7, 7, 7]])
    result = equivalent_speed(gains, np.array([2, 0, 5, -2]))
    np.testing.assert_allclose(result["point"], np.sqrt(2))
    assert result["supported_fraction"] == 1 / 3
    assert result["conditional_interval"] == [0.5, 0.5]
