# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import re

from experiments.post_training.capabilities172.trace_math import examples


def test_generated_word_problems_have_correct_answers():
    rows = examples(1024)
    assert rows == examples(1024)
    assert len({question for question, _, _ in rows}) == len(rows)
    for question, reasoning, final in rows:
        numbers = [int(n) for n in re.findall(r"\d+", question)]
        if question.startswith("A garden"):
            rows_count, per_row, eaten = numbers
            expected = (rows_count - eaten) * per_row
        elif question.startswith("A cyclist"):
            minutes, speed, walking = numbers
            expected = minutes * speed + walking
        elif question.startswith("A library"):
            initial, received, classrooms = numbers
            expected = (initial + received) // classrooms
        elif question.startswith("A maker"):
            length, price, coupon = numbers
            expected = length * price - coupon
        elif question.startswith("A tank"):
            buckets, capacity, removed, returned = numbers
            expected = (buckets - removed) * capacity + returned
        else:
            distance, covered, speed = numbers
            expected = (distance - covered) // speed
        assert int(re.findall(r"\d+", final)[0]) == expected
        assert str(expected) in reasoning
        assert len(re.findall(r"\d+", final)) == 1
        if "only a number" in question:
            assert final == str(expected)
