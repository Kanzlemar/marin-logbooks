# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Focused unit tests for Phase 2 Variant C choice bank construction."""

from __future__ import annotations

import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import build_phase2_choices as b2


def test_make_near_miss_actions_perturbs_tool_call() -> None:
    gold_msg = {
        "role": "assistant",
        "content": "",
        "tool_calls": [
            {
                "id": "call_1",
                "type": "function",
                "function": {"name": "bash", "arguments": json.dumps({"command": "cat src/app.py"})},
            }
        ],
    }
    gold_canon = '<tool_call>\n{"name": "bash", "arguments": {"command": "cat src/app.py"}}\n</tool_call>'
    same_trace = [
        {
            "canonical_text": '<tool_call>\n{"name": "bash", "arguments": {"command": "pytest tests/test_app.py"}}\n</tool_call>',
            "action_msg": {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": "call_2",
                        "type": "function",
                        "function": {"name": "bash", "arguments": json.dumps({"command": "pytest tests/test_app.py"})},
                    }
                ],
            },
            "tool_names": ("bash",),
        }
    ]
    nms = b2.make_near_miss_actions(
        gold_msg,
        gold_canon,
        same_trace,
        {"bash": same_trace},
        ["src/app.py", "src/utils.py"],
        ["10", "42"],
        random.Random(42),
        max_near_misses=3,
    )
    assert len(nms) >= 1
    assert all(c != gold_canon for c, _ in nms)
    assert all(m["tool_calls"][0]["function"]["name"] == "bash" for _, m in nms)


def test_make_near_miss_actions_perturbs_final_answer_number() -> None:
    gold_msg = {"role": "assistant", "content": "The answer is 42.", "tool_calls": []}
    nms = b2.make_near_miss_actions(
        gold_msg,
        "The answer is 42.",
        [],
        {},
        [],
        ["17", "99"],
        random.Random(7),
        max_near_misses=2,
    )
    assert len(nms) == 1
    assert nms[0][0] in ("The answer is 17.", "The answer is 99.")


def test_scoring_rules_scale_invariance() -> None:
    import numpy as np
    import analyze_phase2_variants as a2

    lls_a = np.array([-10.0, -20.0, -30.0, -40.0])
    lls_b = lls_a * 0.5  # Model B has 2x lower NLL/byte scale (like Mochi vs Snowball)
    nbytes = np.array([100.0, 100.0, 100.0, 100.0])

    # Scale-invariant metrics must be IDENTICAL across 2x NLL scaling.
    for metric in ("acc_norm", "winrate_norm", "mrr_norm", "zbits_norm", "zmargin_norm"):
        va = a2.score_single_question_metric(lls_a, nbytes, 0, metric)
        vb = a2.score_single_question_metric(lls_b, nbytes, 0, metric)
        assert abs(va - vb) < 1e-6, f"{metric} not scale invariant: {va} vs {vb}"

    # Uncalibrated bits_norm_raw is NOT scale invariant (explains v1 cross-family bug).
    raw_a = a2.score_single_question_metric(lls_a, nbytes, 0, "bits_norm_raw")
    raw_b = a2.score_single_question_metric(lls_b, nbytes, 0, "bits_norm_raw")
    assert abs(raw_a - raw_b) > 0.01


def test_score_phase2_choices_imports_and_trunc_select() -> None:
    import score_phase2_choices as s2

    q = {
        "gold_index": 2,
        "choice_tiers": ["easy_domain", "near_miss", "gold", "same_trace", "hard_domain", "near_miss", "easy_domain"],
        "choice_tier_ranks": [0, 0, 0, 0, 0, 1, 1],
    }
    idxs = s2.select_trunc_indices(q, k_trunc=6)
    assert len(idxs) == 6
    assert 2 in idxs


