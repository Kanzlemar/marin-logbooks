# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Check both pilot splits using only the information shown to the model."""

import math
import re
import subprocess
import sys
from collections import Counter

import pytest

from experiments.post_training.capabilities172.compact_tasks import problems


def test_pilot_has_distinct_questions_and_reserves_code_for_transfer():
    train, held_out = problems("train"), problems("eval")
    families = ("arithmetic", "instruction", "state", "hard_math")
    assert Counter(p.family for p in train) == dict.fromkeys(families, 192)
    assert Counter(p.family for p in held_out) == dict.fromkeys((*families, "code"), 48)
    panel = train + held_out
    assert len({p.id for p in panel}) == len(panel)
    assert len({p.messages[-1]["content"] for p in panel}) == len(panel)
    for p in panel:
        assert p.target not in re.findall(r"\d+", p.messages[-1]["content"])


@pytest.mark.parametrize("split", ["train", "eval"])
def test_edits_require_both_the_system_rule_and_the_requested_field(split):
    combinations = Counter()
    for problem in problems(split):
        if problem.family != "instruction":
            continue
        system, user = problem.messages
        quantity, price, fee, revision = map(int, re.findall(r"\d+", user["content"]))
        edit_quantity = "change the quantity" in user["content"]
        allow_quantity = "quantity" in system["content"]
        combinations[allow_quantity, edit_quantity] += 1
        original = quantity * price + fee
        revised = revision * (price if edit_quantity else quantity) + fee
        assert original != revised
        assert problem.target == str(revised if allow_quantity == edit_quantity else original)
    assert len(combinations) == 4
    assert len(set(combinations.values())) == 1


def test_final_counter_traced_back_to_its_starting_value():
    for problem in problems("train") + problems("eval"):
        if problem.family != "state":
            continue
        text = problem.messages[-1]["content"]
        initial = dict(re.findall(r"([ABC])=(\d+)", text))
        counter = re.findall(r"([ABC])\?", text)[0]
        delta = 0
        for amount, changed, left, right in reversed(
            re.findall(r"Add (\d+) to ([ABC])\. Swap the values of ([ABC]) and ([ABC])", text)
        ):
            counter = {left: right, right: left}.get(counter, counter)
            if counter == changed:
                delta += int(amount)
        assert problem.target == str(int(initial[counter]) + delta)


def test_word_problems_have_exact_integer_solutions():
    for problem in problems("train") + problems("eval"):
        if problem.family != "hard_math":
            continue
        text = problem.messages[-1]["content"]
        numbers = list(map(int, re.findall(r"\d+", text)))
        if "tickets" in text:
            count, revenue, standard, premium = numbers
            sold = int(problem.target)
            assert sold * premium + (count - sold) * standard == revenue
        elif "badges" in text:
            teams, badges, spares, pack = numbers
            assert problem.target == str(math.ceil((teams * badges + spares) / pack))
        else:
            length, width, path = numbers
            assert problem.target == str(2 * (length + width) * path + 4 * path**2)


def test_arithmetic_and_python_answers_match_execution():
    # All snippets are generated locally by the pilot. Run them in one isolated interpreter.
    programs = []
    answers = []
    for problem in problems("train") + problems("eval"):
        text = problem.messages[-1]["content"]
        if problem.family == "arithmetic":
            expression = text.removeprefix("What is ").split("?")[0]
            programs.append(f"print({expression})")
        elif problem.family == "code":
            programs.append(text.split("```python\n")[1].split("```")[0])
        else:
            continue
        answers.append(problem.target)
    output = subprocess.check_output([sys.executable, "-I", "-S", "-"], input="\n".join(programs), text=True)
    assert output.splitlines() == answers
