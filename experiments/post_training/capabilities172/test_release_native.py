# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import pytest

from .release_meter import END_THINK, START_THINK
from .release_native import TURN_END, Sample, select, selection, spans


def test_only_the_final_answer_reaches_the_grader():
    tokens = [START_THINK, 5, 6, END_THINK, 7, TURN_END]
    assert spans(tokens, "algebra") == ([5, 6], [7])
    assert spans(tokens, "gsm") is None
    assert spans([5, 6, 7, TURN_END], "gsm") == ([], [5, 6, 7])
    assert spans([END_THINK, 7, TURN_END], "gsm") is None
    assert spans(tokens[:-1], "algebra") is None
    assert spans(tokens[:-1] + tokens, "algebra") is None


def test_short_replies_cannot_fill_another_quartiles_deficit():
    rows = [Sample(i, False, 16 - i, 0, "usable", {"i": i}) for i in range(16)]
    rows[3] = Sample(3, True, 2, 0, "incorrect", None)
    chosen, counts = select(rows[::-1], 4)
    assert counts == [3, 4, 4, 4]
    assert [x.question_length for x in chosen[:4]] == [2, 1, 0, 7]
    assert [x.question_length for x in select(rows, 1)[0]] == [2, 7, 11, 15]


@pytest.mark.parametrize("extra,accepted", [(0, True), (1, False)])
def test_one_token_above_the_combined_budget_withholds_all_examples(extra, accepted):
    groups = {
        "algebra": [Sample(i, True, 180, 160, "usable", {"i": i}) for i in range(192)],
        "gsm": [Sample(i, False, 114 + (extra if i == 0 else 0), 0, "usable", {"i": i}) for i in range(96)],
    }
    rows, stats = selection(groups)
    assert stats["generated"] == 45504 + extra
    assert len(rows) == (288 if accepted else 0)
