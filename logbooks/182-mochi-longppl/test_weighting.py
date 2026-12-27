# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import numpy as np
import pytest

from .weighting import METHODS, aggregate, balanced, choose, report, simultaneous_bands, token_weights


def test_selection_requires_both_conditions_under_one_selector():
    x = np.array([[[10, 3], [1, 0]], [[4, 2], [3, 1]], [[9, 1], [12, 2]]], dtype=float)
    values = dict(zip(METHODS, token_weights(x), strict=True))
    np.testing.assert_array_equal(values["hard"], [0, 0, 1])
    np.testing.assert_allclose(values["linear"], [5, 2, 5])
    np.testing.assert_allclose(values["confidence"], [1, 2 / np.e, 5 / np.e])
    assert values["T1"][1] == pytest.approx(0.5 / (1 + np.exp(-1)))


def test_equal_source_weights_and_effective_counts():
    def doc(n, loss):
        return np.tile([[4.0, 0.0], [3.0, 0.0], [8.0, loss]], (n, 1, 1))

    b = aggregate("book", [doc(1, 0.0), doc(1, 2.0)])
    c = aggregate("code", [doc(4, 3.0)])
    combined = balanced([b, c])
    np.testing.assert_allclose(combined.loss[0], 2)
    np.testing.assert_allclose(1 / combined.token_concentration, 16 / 3)
    np.testing.assert_allclose(1 / combined.document_concentration, 8 / 3)


def test_held_out_donor_is_excluded_when_picking_the_recipe():
    donors = np.zeros((len(METHODS), 3, 5))
    donors[0, :, 1] = [-10.0, 1.0, 1.0]
    donors[1:, :, 1] = -1.0
    decision = choose(donors)
    assert decision["folds"]["d768"][0] == 10.0
    assert decision["choice"] == "T0.1"


def test_native_and_fixed_regret_can_disagree():
    x = np.tile([0.0, 1.0, 2.0, 3.0, -4.0], (12, 1))
    out = report(x, x, -x)
    assert out["native"]["regret"]["value"] == 0
    assert out["fixed"]["regret"]["value"] == 7
    assert out["spearman"]["value"] == pytest.approx(1)


def test_joint_bands_preserve_perfect_dependence():
    effects = np.array([[1.0], [-1], [1], [3]])
    critical, low, high = simultaneous_bands(np.column_stack((effects, -2 * effects)))
    assert critical == pytest.approx(1.0)
    np.testing.assert_allclose(low, [-1, -6])
    np.testing.assert_allclose(high, [3, 2])
