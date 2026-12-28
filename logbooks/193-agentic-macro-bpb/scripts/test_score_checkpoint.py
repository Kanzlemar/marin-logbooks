# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Focused unit tests for score_checkpoint NLL summation, choice bits, and macro aggregation."""

from __future__ import annotations

import math

import pytest

from score_checkpoint import DOMAINS, aggregate_metrics, sum_span_nll


def test_sum_span_nll_exact() -> None:
    toks = [128000, 10, 20, 30, 40, 128009]
    plp = [
        None,
        {"10": {"logprob": -1.0}},
        {"20": {"logprob": -0.5}},
        {"30": {"logprob": -2.0}},
        {"40": {"logprob": -0.25}},
        {"128009": {"logprob": -0.1}},
    ]
    nll, cnt = sum_span_nll(plp, toks, [[3, 6]])
    assert cnt == 3
    assert math.isclose(nll, 2.35, rel_tol=1e-9)

    # Span starting at 0 must skip BOS (index 0) cleanly.
    nll0, cnt0 = sum_span_nll(plp, toks, [[0, 2]])
    assert cnt0 == 1
    assert math.isclose(nll0, 1.0, rel_tol=1e-9)


def test_aggregate_metrics_equal_weight_macro() -> None:
    traces = []
    choices = []
    ln2 = math.log(2.0)
    for idx, d in enumerate(DOMAINS):
        # Pass trace with whole BPB = 0.5 + 0.1*idx, fail trace with whole BPB = 0.7 + 0.1*idx.
        bpb_pass = 0.5 + 0.1 * idx
        bpb_fail = 0.7 + 0.1 * idx
        for passed, bpb in ((True, bpb_pass), (False, bpb_fail)):
            traces.append(
                {
                    "trace_id": f"{d}:{passed}",
                    "domain": d,
                    "passed": passed,
                    "grade": 1.0 if passed else 0.0,
                    "has_thinking": True,
                    "n_tokens": 100,
                    "scored_tokens": 150,
                    "assistant_nll": bpb * ln2 * 100,
                    "assistant_tokens": 50,
                    "assistant_bytes": 100,
                    "assistant_bpb": bpb,
                    "decisive_nll": (bpb - 0.1) * ln2 * 20,
                    "decisive_tokens": 10,
                    "decisive_bytes": 20,
                    "decisive_bpb": bpb - 0.1,
                    "decisive_nothink_nll": (bpb + 0.1) * ln2 * 20,
                    "decisive_nothink_tokens": 10,
                    "decisive_nothink_bytes": 20,
                    "decisive_nothink_bpb": bpb + 0.1,
                    "tool_call_nll": 1.0,
                    "tool_call_tokens": 5,
                    "tool_call_bytes": 10,
                    "final_answer_nll": 1.0,
                    "final_answer_tokens": 5,
                    "final_answer_bytes": 10,
                    "thinking_nll": 1.0,
                    "thinking_tokens": 20,
                    "thinking_bytes": 40,
                }
            )
        choices.append(
            {
                "question_id": f"{d}:q0",
                "domain": d,
                "gold_index": 0,
                "num_choices": 6,
                "choice_bits": 1.0 + 0.1 * idx,
                "choice_bits_norm": 0.9 + 0.1 * idx,
                "acc": 1 if idx < 3 else 0,
                "acc_norm": 1,
                "gold_ll": -5.0,
                "gold_bpb": 0.8,
                "scored_tokens": 200,
            }
        )

    agg = aggregate_metrics(traces, choices)
    # Fail minus success gap should be exactly +0.2 in every domain -> macro +0.2.
    assert agg["macro"]["fail_minus_success_whole_bpb"] == pytest.approx(0.2, abs=1e-9)
    assert agg["macro"]["fail_minus_success_decisive_bpb"] == pytest.approx(0.2, abs=1e-9)
    assert agg["macro"]["action_choice_acc"] == pytest.approx(0.5, abs=1e-9)
    assert agg["macro"]["action_choice_bits"] == pytest.approx(1.25, abs=1e-9)
