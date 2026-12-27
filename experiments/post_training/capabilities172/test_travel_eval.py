# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

from experiments.post_training.capabilities172 import constraint_load, travel_eval


def _row(answer: str, finish: str = "stop") -> dict:
    return dict(
        answer=answer,
        flags={"unclosed_think": False},
        usage={"prompt_tokens": 100, "completion_tokens": 31},
        finish_reason=finish,
    )


def test_repeating_previous_trip_preserves_other_fields_but_fails_the_changed_preference():
    pair = constraint_load.trials()[:2]
    rows = {t.task.id: _row(pair[0].target) for t in pair}
    (cell,) = travel_eval.groups(pair, rows).values()
    assert cell["others"][0].correct
    assert not cell["pivot"][0].correct and cell["pivot"][0].distractor
    assert not cell["whole"][0].correct


def test_cutoff_and_wrong_number_of_fields_do_not_get_partial_credit():
    trial = constraint_load.trials()[0]
    for row in (_row(trial.target, "length"), _row(trial.target + ",00")):
        assert not any(o.correct for o in travel_eval.outcomes(trial, row).values())
