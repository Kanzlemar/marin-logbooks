# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import gzip

import pytest

from experiments.post_training.capabilities172.release_meter import Usage, count_output, snapshot, window


def test_original_ids_charge_delimiters_only_to_generation():
    # Two reasoning spans separated by visible output, plus a final stop token.
    ids = [128002, 23, 24, 128003, 8, 128002, 55, 128003, 6, 128009]
    assert count_output(ids, "stop") == Usage(10, 3, 1, 1, 0, 0, 0)
    assert count_output(ids[:7], "length") == Usage(7, 3, 1, 1, 1, 0, 1)
    assert count_output([8, 6, 128009], "stop") == Usage(3, 0, 1, 0, 0, 0, 0)


def test_repeated_delimiters_cannot_hide_a_trace():
    assert count_output([128002, 23, 128002, 8, 128003], "stop").malformed == 1
    assert count_output([7, 128003, 8], "stop").malformed == 1


def test_multiengine_window_excludes_warmup_and_detects_lost_completions():
    raw = b"""
vllm:generation_tokens_total{engine="0"} 42.0
vllm:generation_tokens_total{engine="1"} 15.0
ih172_generated_total 57.0
ih172_reasoning_total 20.0
ih172_requests_total 7.0
ih172_with_reasoning_total 4.0
ih172_unclosed_total 2.0
ih172_malformed_total 0.0
ih172_cutoffs_total 2.0
"""
    end = snapshot(gzip.compress(raw))
    start = dict(native=40, generated=40, reasoning=12, requests=5, with_reasoning=3, unclosed=1, malformed=0, cutoffs=1)
    record = {"inference_metrics": {"generation_tokens": 17}}
    assert window(start, end, record) == Usage(17, 8, 2, 1, 1, 0, 1)
    with pytest.raises(ValueError, match="Incomplete"):
        window(start, dict(end, generated=54), record)
    with pytest.raises(ValueError, match="campaign record"):
        window(start, dict(end, native=58), record)
    with pytest.raises(ValueError, match="Ambiguous"):
        window(start, dict(end, malformed=1), record)
    with pytest.raises(ValueError, match="Missing counters"):
        snapshot(raw.replace(b"ih172_reasoning_total", b"unrelated_total"))
