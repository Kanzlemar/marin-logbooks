# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

from experiments.post_training.capabilities172 import dispatch_comparison, progress


def test_missing_one_variant_is_a_paired_cutoff_not_a_completed_error():
    def joint(first: list[str]) -> list[progress.Outcome]:
        def score(i: int, state: str) -> progress.Outcome:
            finish = "length" if state == "cutoff" else "stop"
            return progress.Outcome(str(i), "dispatch", state == "pass", False, finish, 10, 4)

        return progress.all_pass(
            {
                "original": [score(i, state) for i, state in enumerate(first)],
                "counterfactual": [score(i, "pass") for i in range(len(first))],
            }
        )

    change = dispatch_comparison.paired_results(joint(["pass", "pass", "cutoff"]), joint(["cutoff", "wrong", "pass"]))
    assert (change["wins"], change["losses"]) == (1, 2)
    assert change["losses_to_incomplete"] == change["gains_from_incomplete"] == 1


def test_late_correct_response_is_censored_without_mutating_the_source():
    row = {"usage": {"prompt_tokens": 4, "completion_tokens": 7}, "answer": "432", "finish_reason": "stop"}
    early = dispatch_comparison.censor(row, 6)
    assert early["finish_reason"] == "length" and not early["answer"]
    assert early["usage"]["completion_tokens"] == 6
    assert dispatch_comparison.censor(row, 7)["answer"] == "432"
    assert row["usage"]["completion_tokens"] == 7
