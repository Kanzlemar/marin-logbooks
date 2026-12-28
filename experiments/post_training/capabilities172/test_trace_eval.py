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


def test_adaptive_requests_follow_text_even_when_identifiers_suggest_different_domains():
    questions = [
        gsm_transfer.GsmCase("general-loop-123", 7, "How many seats remain?", "5"),
        gsm_transfer.GsmCase("gsm-0", 8, "Count the subsets. Give only an integer.", "11"),
        gsm_transfer.GsmCase("general-packing-234", 9, "Return only an integer.\n```python\nprint(13)\n```", "13"),
    ]
    original = compact_general.panel(questions, [], "plain")
    panel = trace_eval.prompted(original, "adaptive")
    model = client.Binding.released_base()
    requests = {t.id: client._request(t, model, panel.budget) for t in panel.tasks}
    assert [t.id for t in panel.tasks] == [t.id for t in original.tasks]
    assert "logit_bias" not in requests["general-loop-123"]
    assert requests["gsm-0"]["frequency_penalty"] == 0.06
    assert requests["gsm-0"]["logit_bias"] == {"12849": 4.0}
    code = requests["general-packing-234"]
    assert code["messages"][0]["role"] == "system"
    assert code["messages"][-1]["content"] == questions[-1].question
    assert "logit_bias" not in code


def test_replication_uses_next_two_blocks_and_fresh_algorithmic_prompts():
    source = [gsm_transfer.GsmCase(str(i), i, f"question {i}", "0") for i in range(1200)]
    cases, problems, panel = trace_eval.replication_panel(source)
    earlier = gsm_transfer.select_cases(source, count=512)
    assert sorted(earlier + cases, key=lambda c: c.source_index) == gsm_transfer.select_cases(source, count=1024)
    assert {family: sum(p.family == family for p in problems) for family in ("loop", "packing", "ordering")} == {
        "loop": 192,
        "packing": 192,
        "ordering": 192,
    }
    assert trace_eval.prompted(panel, "checked").name == "replication-checked"


def test_repeat_changes_only_the_frequency_penalty_for_integer_requests():
    case = gsm_transfer.GsmCase("row", 1, "Count the subsets. Give only an integer.", "11")
    panel = compact_general.panel([case], [], "plain")
    checked, tables = [
        client._request(trace_eval.prompted(panel, policy).tasks[0], client.Binding.released_base(), panel.budget)
        for policy in ("checked", "tables")
    ]
    assert checked.pop("frequency_penalty") == 0.06
    assert tables == checked


def test_combined_requests_match_the_frozen_source_settings():
    cases = [
        gsm_transfer.GsmCase(str(i), i, q, "0")
        for i, q in enumerate(
            ["A route of 9 miles takes 3 hours. Find the speed.", "Give only the integer.", "```python\nprint(0)\n```"]
        )
    ]
    plain = compact_general.panel(cases, [], "plain")
    policy = trace_eval.prompted(plain, "combined")
    for i, source in enumerate(("unitcheck", "economy", "doublecheck")):
        assert policy.tasks[i] == trace_eval.prompted(plain, source).tasks[i]
    assert policy.tasks[0] != plain.tasks[0]
    assert policy.tasks[2] != trace_eval.prompted(plain, "unitcheck").tasks[2]


def test_model_routing_uses_only_text_and_preserves_code_and_search_requests():
    cases = [
        gsm_transfer.GsmCase(key, i, q, "0")
        for i, (key, q) in enumerate(
            [
                ("general-loop-1", "A train travels 10 miles in two hours. What is its speed?"),
                ("prose", "Give only the integer."),
                ("general-packing-2", "```python\nprint(12)\n```"),
            ]
        )
    ]
    plain = compact_general.panel(cases, [], "plain")
    routed = trace_eval.specialist_requests(trace_eval.prompted(plain, "routed"))
    assert routed.tasks == trace_eval.prompted(plain, "combined").tasks[1:]
    assert routed.budget == plain.budget
