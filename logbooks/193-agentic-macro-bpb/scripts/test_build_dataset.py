# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Focused unit tests for build_dataset rendering, span alignment, and action-choice construction."""

from __future__ import annotations

import random

from transformers import AutoTokenizer

from build_dataset import (
    TOKENIZER_REPO,
    TOKENIZER_REVISION,
    build_action_choices,
    normalize_messages,
    render_marin_conversation,
    tokenize_with_spans,
)


def _sample_trace() -> list[dict]:
    return [
        {"role": "user", "content": "Fix the bug in /app/calc.py where add(2, 2) returns 5."},
        {
            "role": "assistant",
            "reasoning": "Let me read /app/calc.py first to inspect the implementation.",
            "content": "Checking the file.",
            "tool_calls": [
                {"id": "c1", "function": {"name": "read", "arguments": '{"path": "/app/calc.py"}'}}
            ],
        },
        {"role": "tool", "tool_call_id": "c1", "content": "def add(a, b):\n    return a + b + 1\n"},
        {
            "role": "assistant",
            "reasoning": "There is an extra + 1. Let me edit /app/calc.py.",
            "content": "",
            "tool_calls": [
                {
                    "id": "c2",
                    "function": {"name": "edit", "arguments": '{"path": "/app/calc.py", "old": "a + b + 1", "new": "a + b"}'},
                }
            ],
        },
        {"role": "tool", "tool_call_id": "c2", "content": "Edited successfully."},
        {
            "role": "assistant",
            "reasoning": "Run pytest to verify.",
            "content": "",
            "tool_calls": [
                {"id": "c3", "function": {"name": "bash", "arguments": '{"command": "pytest /app/test_calc.py"}'}}
            ],
        },
        {"role": "tool", "tool_call_id": "c3", "content": "1 passed in 0.02s"},
        {
            "role": "assistant",
            "reasoning": "Tests pass, I can report the fix now.",
            "content": "Fixed add() in /app/calc.py by removing the spurious + 1.",
            "tool_calls": [],
        },
    ]


def test_render_and_token_span_alignment() -> None:
    tok = AutoTokenizer.from_pretrained(TOKENIZER_REPO, revision=TOKENIZER_REVISION)
    msgs = normalize_messages(_sample_trace())
    full_text, cspans, dps = render_marin_conversation(msgs, include_thinking=True, enable_thinking_header=True)
    input_ids, tspans, byte_counts = tokenize_with_spans(tok, full_text, cspans)

    assert len(tspans["assistant"]) == 4
    assert len(tspans["thinking"]) == 4
    assert len(tspans["tool_call"]) == 3
    assert len(tspans["final_answer"]) == 1
    assert len(tspans["decisive"]) == 4
    assert len(dps) == 4

    # Verify decoded decisive spans contain the exact tool calls / final answer and zero thinking tokens.
    decoded_decisive = [tok.decode(input_ids[s:e]) for s, e in tspans["decisive"]]
    assert "<tool_call>" in decoded_decisive[0] and "/app/calc.py" in decoded_decisive[0]
    assert "<|start_think|>" not in "".join(decoded_decisive)
    assert "Fixed add()" in decoded_decisive[-1]
    assert decoded_decisive[-1].endswith("<|eot_id|>")
    assert byte_counts["assistant"] > byte_counts["decisive"] > 0

    # Verify no-think rendering strips thinking completely and preserves all 4 decisive spans.
    nt_text, nt_cspans, nt_dps = render_marin_conversation(msgs, include_thinking=False, enable_thinking_header=False)
    nt_ids, nt_tspans, _ = tokenize_with_spans(tok, nt_text, nt_cspans)
    assert "<|start_think|>" not in nt_text
    assert len(nt_ids) < len(input_ids)
    assert len(nt_tspans["decisive"]) == 4
    assert len(nt_dps) == 4


def test_action_choice_construction() -> None:
    tok = AutoTokenizer.from_pretrained(TOKENIZER_REPO, revision=TOKENIZER_REVISION)
    passed_recs = []
    for i in range(6):
        raw = _sample_trace()
        raw[0]["content"] = f"Fix bug #{i} in /app/mod_{i}.py"
        raw[1]["tool_calls"][0]["function"]["arguments"] = f'{{"path": "/app/mod_{i}.py"}}'
        raw[3]["tool_calls"][0]["function"]["arguments"] = f'{{"path": "/app/mod_{i}.py", "old": "x+{i}", "new": "x"}}'
        raw[5]["tool_calls"][0]["function"]["arguments"] = f'{{"command": "pytest /app/test_mod_{i}.py"}}'
        msgs = normalize_messages(raw)
        nt_text, _, nt_dps = render_marin_conversation(msgs, include_thinking=False, enable_thinking_header=False)
        passed_recs.append({"pool_task_key": f"task_{i}", "nothink_text": nt_text, "nothink_decision_points": nt_dps})

    qs = build_action_choices("swe_repair", passed_recs, tok, random.Random(42), max_questions=4, num_wrong=5)
    assert len(qs) == 4
    for q in qs:
        assert len(q["choice_ids"]) == 6
        assert 0 <= q["gold_index"] < 6
        assert q["choice_sources"][q["gold_index"]] == "gold"
        assert "same_trace" in q["choice_sources"]
        assert "hard_neg_domain" in q["choice_sources"]
        # Prefix must end right at assistant header with no thinking leakage.
        prefix_decoded = tok.decode(q["prefix_ids"])
        assert prefix_decoded.endswith("<|start_header_id|>assistant<|end_header_id|>\n")
        assert "<|start_think|>" not in prefix_decoded
