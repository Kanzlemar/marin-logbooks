# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

from experiments.post_training.capabilities172 import (
    compact_general,
    gsm_transfer,
    trace_calibration,
    trace_eval,
    trace_math,
)
from experiments.post_training.capabilities172 import transfer_client as client


def test_demonstrations_keep_grading_blind_and_preserve_the_question():
    case = gsm_transfer.GsmCase("row", 12, "What is 1234 + 4444?", "5678")
    plain = compact_general.panel([case], [], "plain")
    worked = trace_eval.prompted(plain, "worked")
    request = client._request(worked.tasks[0], client.Binding.released_base(), worked.budget)
    assert "5678" not in str(request)
    system, question = request["messages"]
    assert system["role"] == "system"
    assert question == {"role": "user", "content": case.question}
    assert request["chat_template_kwargs"]["enable_thinking"]
    assert request["max_tokens"] == plain.budget.max_completion_tokens
    assert len(plain.tasks[0].messages) == 1


def test_confirmation_uses_next_ranked_block_and_keeps_separate_records():
    source = [gsm_transfer.GsmCase(str(i), i, f"problem {i}", "0") for i in range(650)]
    cases, problems, second = trace_eval.confirmation_panel(source)
    first = gsm_transfer.select_cases(source)
    assert {c.case_id for c in cases}.isdisjoint(c.case_id for c in first)
    assert sorted(first + cases, key=lambda c: c.source_index) == gsm_transfer.select_cases(source, count=512)
    assert len(problems) == 288
    assert trace_eval.prompted(second, "worked").name == "confirmation-worked"
    assert len(second.tasks) == 544


def test_demonstration_turns_keep_prior_reasoning_separate():
    case = gsm_transfer.GsmCase("row", 7, "What is 1234 + 4444?", "5678")
    panel = trace_eval.prompted(compact_general.panel([case], [], "plain"), "turns")
    request = client._request(panel.tasks[0], client.Binding.released_base(), panel.budget)
    messages = request["messages"]
    assert messages[-1] == {"role": "user", "content": case.question}
    assert "5678" not in str(request)
    assert [m["role"] for m in messages[:-1]] == ["user", "assistant"] * 5
    assert all(m["reasoning_content"] for m in messages[1::2])


def test_soft_preference_keeps_release_prompt_and_limits_but_cannot_resume_plain():
    case = gsm_transfer.GsmCase("row", 7, "A question", "0")
    original = compact_general.panel([case], [], "plain")
    biased = trace_eval.prompted(original, "close4")
    model = client.Binding.released_base()
    request = client._request(biased.tasks[0], model, biased.budget)
    assert request.pop("logit_bias") == {"128003": 4.0}
    assert request == client._request(original.tasks[0], model, original.budget)
    assert client._panel_identity(biased.tasks, model, biased.budget, "endpoint") != client._panel_identity(
        original.tasks, model, original.budget, "endpoint"
    )


def test_calibration_uses_new_questions_without_reusing_panel_items():
    prior = compact_general.algorithmic() + compact_general.algorithmic("trace28-confirm")
    seen = {p.messages[0]["content"] for p in prior}
    seen.update(q for q, _, _ in trace_math.examples(512))
    probe = trace_calibration.practice()
    assert all(p.messages[0]["content"] not in seen for p in probe)
    assert len({p.messages[0]["content"] for p in probe}) == 16
    assert all(p.target.isdecimal() for p in probe)


def test_frequency_penalty_preserves_thinking_and_distinguishes_saved_replies():
    original = compact_general.panel([gsm_transfer.GsmCase("row", 2, "What is 3+3?", "6")], [], "plain")
    model = client.Binding.released_base()
    penalized = trace_eval.prompted(original, "frequency")
    payload = client._request(penalized.tasks[0], model, penalized.budget)
    assert payload.pop("frequency_penalty") == 0.03
    assert payload == client._request(original.tasks[0], model, original.budget)
    assert client._panel_identity(penalized.tasks, model, penalized.budget, "server") != client._panel_identity(
        original.tasks, model, original.budget, "server"
    )
