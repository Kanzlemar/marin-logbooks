# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import pytest

from .release_direct import Assessment, paired_coverage, split_solution, target_for


def test_algebra_keeps_work_and_separates_nested_fraction():
    work = "Subtract six from each side, leaving 2x = 1. Divide both sides by two."
    box = r"\boxed{\frac{1}{2}}"
    outcome, reply = split_solution(work + "\nFinal answer: " + r"\[" + box + r"\]", r"\frac{1}{2}", "algebra")
    assert outcome == "usable"
    assert reply == {"role": "assistant", "reasoning_content": work, "content": box}


def test_direct_mode_preserves_the_original_box_and_grades_only_the_final_number():
    reference = "Buy 15 at 3 each. Spend 45.\nThe answer is 45."
    target = target_for("gsm", reference)
    direct = r"The total cost is $15 \times 3 = 45$. Therefore $\boxed{45}$."
    assert split_solution(direct, target, "gsm")[1] == {"role": "assistant", "content": direct}
    assert split_solution(direct.replace("{45}", "{15}"), target, "gsm") == ("incorrect", None)


@pytest.mark.parametrize("text", [r"\boxed{3} or \boxed{4}", r"\boxed{3} but actually 4", r"\boxed{3", "3"])
def test_ambiguous_or_absent_final_box_rejected(text):
    assert split_solution(text, "3", "gsm") == ("format", None)


def test_bare_correct_answer_cannot_supply_a_derivation():
    assert split_solution(r"Answer: \boxed{3}", "3", "algebra") == ("short_prefix", None)


def test_coverage_distinguishes_changed_membership_from_net_gain():
    accepted = Assessment(12, "usable", {"messages": []}, 117)
    rejected = Assessment(12, "marker")
    before = [accepted, rejected, rejected, accepted]
    shorter = Assessment(12, "usable", {"messages": []}, 49)
    after = [rejected, accepted, accepted, shorter]
    assert paired_coverage(before, after) == {
        "gained": 2,
        "lost": 1,
        "joint": 1,
        "joint_before_tokens": 117,
        "joint_after_tokens": 49,
    }
    with pytest.raises(ValueError, match="Question lengths"):
        paired_coverage([accepted], [Assessment(13, "marker")])
