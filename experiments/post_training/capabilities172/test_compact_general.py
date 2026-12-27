# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

from experiments.post_training.capabilities172 import compact_general as general
from experiments.post_training.capabilities172 import gsm_transfer


def test_packing_skips_the_most_valuable_individual_item():
    assert general.best_value([(7, 15), (5, 11), (4, 10)], 9) == 21


def test_counting_nonadjacent_orders():
    # In the fixed A-E chain F can only appear after B, C, D or E.
    assert general.order_count(list(zip("ABCD", "BCDE", strict=True)), ("A", "F")) == 4


def test_unprompted_math_and_synthetic_tasks_share_no_answer_hints():
    case = gsm_transfer.GsmCase("example", 9, "How many legs do three cats have?", "12")
    problems = general.algorithmic()
    plain, brief = [
        {task.id: task.messages[0]["content"] for task in general.panel([case], problems, condition).tasks}
        for condition in ("plain", "brief")
    ]
    assert plain[case.case_id] == case.question
    assert len(set(plain.values())) == len(problems) + 1
    assert plain.keys() == brief.keys()
    for key, prompt in plain.items():
        assert brief[key].endswith("\n" + prompt)
    for problem in problems:
        if problem.family == "loop":
            code = plain[problem.id].split("```python\n")[1].split("\nprint")[0]
            namespace = {}
            # Only locally generated deterministic Python is executed.
            exec(code, {"__builtins__": {}}, namespace)
            assert isinstance(namespace["a"], int) and isinstance(namespace["b"], int)
            assert int(problem.target) == 10 * namespace["a"] + namespace["b"]
