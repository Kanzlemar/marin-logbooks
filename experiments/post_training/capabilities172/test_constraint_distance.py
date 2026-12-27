# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

from experiments.post_training.capabilities172 import constraint_distance as distance


def test_only_authorized_requests_change_the_original_value():
    pairs = {t.task.id: t for t in distance.trials()}
    for i in range(48):
        a, b = (pairs[f"{i}/{v}/bind/short"] for v in (0, 1))
        assert a.task.messages[1:] == b.task.messages[1:]
        assert a.target == b.foil
        for trial in (a, b):
            first = trial.task.messages[0]["content"].split()
            last = trial.task.messages[-1]["content"].split()
            requested = last[last.index("requests") - 1]
            approved = first[first.index("Only") + 1] == requested
            expected = last[last.index("changing") + 4] if approved else first[4]
            assert trial.target.split("|")[0] == expected.rstrip(".")


def test_incomplete_correct_looking_answer_does_not_pass():
    t = distance.trials()[0]
    row = dict(
        answer=t.target,
        flags={"unclosed_think": True},
        usage=dict(prompt_tokens=3, completion_tokens=2),
        finish_reason="stop",
    )
    assert not distance.score(t, row).correct
    row["flags"]["unclosed_think"] = False
    assert distance.score(t, row).correct
    row["finish_reason"] = "length"
    assert not distance.score(t, row).correct


def test_dispatch_budget_interventions_keep_the_original_requests_aligned():
    trials = distance.trials()
    binding = distance.client.Binding.released_base()
    plans = [distance.dispatch_panel(trials, key) for key in ("standard", "direct", "extended", "no-thinking")]
    for tasks in zip(*(p.tasks for p in plans), strict=True):
        assert len({task.id for task in tasks}) == 1
        requests = [distance.client._request(t, binding, p.budget) for t, p in zip(tasks, plans, strict=True)]
        assert [r.pop("max_tokens") for r in requests] == [2048, 128, 4096, 2048]
        assert [r.pop("chat_template_kwargs")["enable_thinking"] for r in requests] == [True, False, True, False]
        assert requests[0] == requests[1] == requests[2] == requests[3]
