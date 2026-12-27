# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import json

import numpy as np
import pytest

from .difficulty import bootstrap, summarize


def test_symmetric_matches_use_only_short_loss_and_include_the_cutoffs():
    doc = np.array(
        [
            [[2, 5], [2.5, 1]],
            [[4, 1], [4, 4]],
            [[2, 1], [1.99, 0]],
            [[3, 1], [2.49, 0]],
            [[0, 0], [0.5, 0.5]],
        ]
    )
    scores = summarize([bootstrap("book", [doc])])
    assert scores["matched_hard"]["tokens"] == 2
    assert scores["tight_hard"]["tokens"] == 1
    assert scores["loose_hard"]["tokens"] == 3
    assert scores["matched_easy"]["tokens"] == 1
    assert scores["q0_m1"]["tokens"] == 1
    assert scores["q3_m2"]["tokens"] == 1
    assert scores["q4_m4"]["tokens"] == 1
    assert sum(v["tokens"] for k, v in scores.items() if k.startswith("q")) == len(doc)
    gap = scores["matched_hard"]["qwen_minus_mochi"]
    assert gap["full_nats"]["value"] == pytest.approx(0.5)
    assert gap["gain_nats"]["value"] == pytest.approx(-0.75)
    assert gap["full_below_cutoff"]["value"] == pytest.approx(0)


def test_pairing_and_equal_domain_weighting_with_sparse_support():
    # Each source has a constant gap despite large level changes across documents.
    a = np.array([[[4, 0], [4, 2]]])
    b = np.array([[[8, 5], [8, 7]]])
    books = bootstrap("book", [a, np.repeat(b, 10, axis=0)])
    code = bootstrap("code", [a[:, ::-1], np.ones((3, 2, 2))])
    out = summarize([books, code])
    json.dumps(out, allow_nan=False)
    assert out["matched_hard"]["tokens"] == 12
    assert out["matched_hard"]["documents"] == 3
    assert out["matched_hard"]["qwen"]["full_nats"]["value"] == pytest.approx((50 / 11 + 2) / 2)
    delta = out["matched_hard"]["qwen_minus_mochi"]["gain_nats"]
    assert delta["low"] == pytest.approx(0)
    assert delta["high"] == pytest.approx(0)
    assert 0 < delta["valid_draws"] < out["aligned"]["qwen"]["gain_nats"]["valid_draws"]
    assert out["matched_easy"]["tokens"] == 3
    assert out["matched_easy"]["qwen"]["gain_nats"] is None
