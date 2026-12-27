# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import numpy as np

from .common import common_draws, contrasts


def test_third_model_can_disqualify_an_otherwise_matched_target():
    tokens = np.array(
        [
            [[2.5, 0.5], [2, 1], [2.2, 2]],
            [[3, 0], [3, 0], [3.6, 1]],
            [[2, 2], [2, 2], [1.9, 2]],
        ]
    )
    count, docs, draws = common_draws("book", [tokens], 0.5)
    assert (count, docs) == (1, 1)
    np.testing.assert_allclose(contrasts(draws)["q397_minus_mochi"][0], [0.5, -0.5])
    np.testing.assert_allclose(contrasts(draws)["q397_minus_q35"][0], [0.3, -1.5])
