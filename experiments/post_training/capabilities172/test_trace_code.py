# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import contextlib
import io

from experiments.post_training.capabilities172.trace_code import examples, worked_programs


def test_generated_outputs_match_python_execution():
    rows = examples(1024) + worked_programs(256)
    assert rows == examples(1024) + worked_programs(256)
    assert len({question for question, _, _ in rows}) == len(rows)
    for question, reasoning, answer in rows:
        code = question.split("```python\n", 1)[1].split("\n```", 1)[0]
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            exec(code, {})
        assert output.getvalue().rstrip("\n") == answer
        assert answer in reasoning
