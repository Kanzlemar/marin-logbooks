# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

from experiments.post_training.capabilities172 import release_worked as worked


def test_algebra_keeps_checks_and_nested_fraction():
    example = worked.algebra_example(
        {
            "problem": "Find the root.",
            "solution": r"Solving the linear equation gives $x=\boxed{\frac{1}{2}}$. Substitution verifies the root.",
        }
    )
    assert example is not None
    assert example.answer == r"\frac{1}{2}"
    assert example.derivation == r"Solving the linear equation gives $x={\frac{1}{2}}$. Substitution verifies the root."
    assert worked.algebra_example({"problem": "Two roots", "solution": r"\boxed{2} and \boxed{3}"}) is None


def test_gsm_removes_calculator_markup_and_preserves_arithmetic():
    example = worked.gsm_example(
        {"question": "Total?", "answer": "Four groups have 4*300=<<4*300=1200>>1200.\n#### 1,200"}
    )
    assert example == worked.Example("Total?", "Four groups have 4*300=1200.", "1200")


def test_reserved_items_and_number_substitutions_stay_out_of_training():
    excluded = {worked.pattern("Find\u3000x + \uff12")}
    duplicate = worked.Example("find x+143", "Add.", "144")
    rows = [worked.Example(chr(0x4E00 + i), "Add.", "5") for i in range(700)]
    train, panel = worked.split([duplicate, *rows], excluded, "algebra")
    assert set(train).isdisjoint(panel)
    assert set(train + panel) == set(rows)
    assert worked.split(rows, excluded, "algebra")[1] == panel
