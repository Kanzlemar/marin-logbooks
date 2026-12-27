# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from .extension import Save, trajectories


def test_gain_removes_short_loss_changes_and_pairs_bootstrap_draws_by_width():
    file = Save("d768", 0, Path("book"), Path("code"))
    later = replace(file, update=95)
    hero = replace(file, size="d6144")
    endpoints = [file, later, hero, replace(hero, update=3240)]
    parent = np.array([[4.0, 3.0], [12, 10], [2, 1.25]])
    # Both levels improve on the ladder. Hero gains only through worse short loss.
    draws = np.stack((parent, parent - [0.25, 0.5], parent * 2, parent * 2 + [0.125, 0]), axis=1)
    out = trajectories(endpoints, draws)
    ladder = out["d768"]["updates"][95]["change"]
    assert ladder["short_bpb"]["value"] == pytest.approx(-0.25)
    assert ladder["full_bpb"]["value"] == pytest.approx(-0.5)
    assert ladder["gain_bpb"]["low"] == pytest.approx(0.25)
    assert ladder["gain_bpb"]["high"] == pytest.approx(0.25)
    hero_change = out["d6144"]["updates"][3240]["change"]
    assert hero_change["full_bpb"]["value"] == pytest.approx(0)
    assert hero_change["gain_bpb"]["value"] == pytest.approx(0.125)
