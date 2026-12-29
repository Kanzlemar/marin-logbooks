# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import numpy as np
import pytest
from p1_audit import too_easy_signal
from p1_quality import verify_export_entries
from p1_within_family import answer_key, comparable_pairs, select


def test_same_208_problem_is_withheld_and_template_refills_are_capped() -> None:
    rows = [
        {
            "family": "imo-answerbench",
            "prompt": "How many subsets of 1 to 10 have sum divisible by 5?",
            "answer": answer_key(r"\boxed{208}"),
            "template": "subset-sum",
        },
        {
            "family": "imo-answerbench",
            "prompt": "Count subsets of {1,…,10} whose elements sum to a multiple of five.",
            "answer": answer_key("208"),
            "template": "subset-sum",
        },
        {
            "family": "imo-answerbench",
            "prompt": "Count subsets of 1 to 12 modulo 3.",
            "answer": "128",
            "template": "subset-sum",
        },
        {
            "family": "imo-answerbench",
            "prompt": "Count subsets of 1 to 15 modulo 5.",
            "answer": "460",
            "template": "subset-sum",
        },
    ]
    vectors = np.asarray([[1.0, 0.0], [0.99, 0.141067], [0.8, 0.6], [0.8, 0.6]])
    pairs = comparable_pairs(rows, vectors)
    pair = next(item for item in pairs if (item["left"], item["right"]) == (0, 1))
    assert pair["answer_overlap"]
    accepted, withheld = select(rows, [{**pair, "verdict": "DUPLICATE"}])
    assert accepted == [0, 2]
    assert withheld == {1: "duplicate", 3: "template_cap"}
    screened = {"retained": {"first": "v1", "third": "v1"}}
    verify_export_entries([{"family": "imo-answerbench", "workpiece": "first", "final_digest": "v1"}], screened)
    with pytest.raises(ValueError, match="duplicate"):
        verify_export_entries([{"family": "imo-answerbench", "workpiece": "second", "final_digest": "v1"}], screened)


def test_family_difficulty_alarm_excludes_unmeasured_trials() -> None:
    assert too_easy_signal({"TOO_EASY": 3, "IN_BAND": 2, "UNMEASURED": 8})
    assert not too_easy_signal({"TOO_EASY": 3, "IN_BAND": 2, "TOO_HARD": 1})
    assert not too_easy_signal({"UNMEASURED": 8})
