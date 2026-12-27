# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import asyncio

import pytest
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace

from experiments.post_training.capabilities172 import compact, compact_comparison, compact_tasks, progress
from experiments.post_training.capabilities172 import transfer_client as client


def test_private_collection_preserves_traces_and_refuses_mixed_resume(tmp_path):
    binding = client.Binding.released_base()
    tasks = [client.Task("p", ({"role": "user", "content": "2+3"},))]
    path = tmp_path / "draws.jsonl"

    async def respond(route, body):
        if route == "/models":
            return {"data": [{"id": binding.api_model}]}
        return {
            "choices": [{"message": {"content": "5", "reasoning": "sample trace"}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 16, "completion_tokens": 7},
        }

    args = (tasks, binding, compact.SAMPLE_BUDGET, "endpoint", path, respond)
    tmp_path.chmod(0o755)
    with pytest.raises(ValueError, match="private"):
        asyncio.run(client.run(*args, reasoning=client.ReasoningStorage.PRIVATE))
    tmp_path.chmod(0o700)
    rows = asyncio.run(client.run(*args, reasoning=client.ReasoningStorage.PRIVATE))
    assert rows["p"]["reasoning_content"] == "sample trace"
    assert path.stat().st_mode & 0o077 == 0
    with pytest.raises(ValueError, match="retention"):
        asyncio.run(client.run(*args))


def test_only_completed_correct_traces_are_ranked_by_token_count():
    tokenizer = Tokenizer(WordLevel({"[UNK]": 0}, unk_token="[UNK]"))
    tokenizer.pre_tokenizer = Whitespace()
    problem = compact_tasks.Problem("p", "math", ({"role": "user", "content": "2+3"},), "5")
    rows: dict[str, dict] = {}
    for index, (trace, answer, finish) in enumerate(
        [
            ("mistake", "4", "stop"),
            ("cut", "5", "length"),
            ("", "5", "stop"),
            ("<|eot_id|>", "5", "stop"),
            ("a b c", "5", "stop"),
            ("longword plus", "5", "stop"),
        ]
    ):
        key = compact.sampled_task(problem, index).id
        rows[key] = {
            "reasoning_content": trace,
            "answer": answer,
            "finish_reason": finish,
            "flags": {"unclosed_think": False},
            "usage": {"prompt_tokens": 16, "completion_tokens": 8},
        }
    options = compact.candidates(problem, rows, tokenizer)
    assert [item.trace for item in options] == ["a b c", "longword plus"]
    assert compact.choices(problem, options)["short"].trace == "longword plus"
    rows["p/5"]["flags"]["unclosed_think"] = True
    assert [item.trace for item in compact.candidates(problem, rows, tokenizer)] == ["a b c"]


def test_balanced_selection_redistributes_when_a_family_has_no_verified_draws():
    problems = compact_tasks.problems("train")[:16]
    pool = {p.id: [compact.Candidate(p.id, "example", 1)] if p.family != "state" else [] for p in problems}
    selected = compact.select(problems, pool, 9)
    assert len({p.id for p in selected}) == 9
    assert sorted(p.family for p in selected) == ["arithmetic"] * 3 + ["hard_math"] * 3 + ["instruction"] * 3
    with pytest.raises(ValueError, match="12 prompts"):
        compact.select(problems, pool, 13)


def test_paired_cost_includes_failures_and_identifies_false_savings():
    common = progress.Outcome("a", "easy", True, False, "stop", 12, 47)
    prior = progress.Outcome("b", "easy", True, False, "stop", 12, 91)
    cutoff = progress.Outcome("b", "easy", False, False, "length", 12, 33)
    result = compact_comparison.paired_cost([common, prior], [cutoff, common], {"a": (40, 40), "b": (82, 32)})
    assert result["losses_to_incomplete"] == 1
    assert result["all_trace_tokens"] == [122, 72]
    assert result["both_correct_trace_tokens"] == [40, 40]
    assert result["both_correct_completion_tokens"] == [47, 47]
