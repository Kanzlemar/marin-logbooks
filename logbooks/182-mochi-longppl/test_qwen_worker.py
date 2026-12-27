# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

from types import SimpleNamespace

import pytest

from .qwen_worker import decode


def test_prompt_scoring_reads_the_gold_path_even_when_greedy_disagrees():
    output = SimpleNamespace(
        prompt_token_ids=[5, 4, 2],
        prompt_logprobs=[None, None, {2: SimpleNamespace(logprob=-3.5), 1: SimpleNamespace(logprob=-0.2)}],
        outputs=[SimpleNamespace(logprobs=[{5: SimpleNamespace(logprob=-0.8)}], token_ids=[5])],
    )
    scores, greedy = decode(output, [5, 4], [2, 5])
    assert scores == [-3.5, -0.8]
    assert greedy == [1, 5]
    with pytest.raises(ValueError, match="different tokens"):
        decode(output, [4, 5], [2, 5])
