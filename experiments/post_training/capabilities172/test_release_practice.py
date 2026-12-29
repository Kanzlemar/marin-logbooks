# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import json
from pathlib import Path

import pytest
from rigging.filesystem.conditional_object import ConditionalWriteError
from rigging.filesystem.storage_path import StoragePath

from . import practice_report, release_practice
from .release_meter import END_THINK, START_THINK, count_output


def test_first_response_cannot_be_replaced(tmp_path: Path):
    path = StoragePath(str(tmp_path / "reply.json"))
    release_practice.write_once(path, {"answer": 4})
    with pytest.raises(ConditionalWriteError):
        release_practice.write_once(path, {"answer": 9})
    assert json.loads(path.read_bytes()) == {"answer": 4}


def test_ambiguous_reasoning_still_charges_all_generated_tokens():
    normal = count_output([START_THINK, 5, END_THINK, 8], "stop")
    bad = count_output([END_THINK, 12], "stop")
    left = [practice_report.Result(True, False, 1, normal), practice_report.Result(False, False, 4, bad)]
    right = [practice_report.Result(True, False, 1, normal), practice_report.Result(True, False, 4, normal)]
    result = practice_report.paired(left, right)
    assert result["release"]["generated"] == 6 and result["release"]["reasoning"] is None
    assert result["gained"] == 1 and result["joint_release"]["reasoning"] == 1
    assert result["worked"]["generated"] == 8


def test_unaccounted_request_invalidates_the_panel():
    first = count_output([START_THINK, 5, 6], "length")
    before = dict(native=1, generated=1, requests=1, cutoffs=1, reasoning=0, with_reasoning=0, unclosed=1, malformed=0)
    after = dict(native=7, generated=4, requests=2, cutoffs=2, reasoning=2, with_reasoning=1, unclosed=2, malformed=0)
    with pytest.raises(ValueError, match="native"):
        release_practice.verify_counts(before, after, [first])


def test_request_excludes_target_and_matches_mode():
    record = {"family": "algebra", "question": "Solve for x.", "target": "secret_target"}
    request = release_practice.request_options(record, 0)
    assert "secret_target" not in json.dumps(request)
    assert request["chat_template_kwargs"]["enable_thinking"]
    assert not release_practice.request_options(dict(record, family="gsm"), 128)["chat_template_kwargs"][
        "enable_thinking"
    ]


def test_teacher_uses_direct_mode_and_never_sends_reference():
    item = {"family": "algebra", "question": "Solve for x.", "target": "private_reference"}
    sample = release_practice.teacher_options(item, 0)
    practice = release_practice.request_options(item, 0)
    assert sample["messages"] == practice["messages"]
    assert "private_reference" not in json.dumps(sample)
    assert not sample["chat_template_kwargs"]["enable_thinking"]
    assert practice["chat_template_kwargs"]["enable_thinking"]
    assert sample["seed"] != practice["seed"]
    with pytest.raises(ValueError, match="Unexpected training payload"):
        release_practice.check_training_questions([item])


@pytest.mark.parametrize("family", ["gsm", "algebra"])
def test_equations_change_only_the_instruction(family):
    item = {"family": family, "question": "Find 5 times 4.", "target": "hidden_label"}
    direct = release_practice.teacher_options(item, 7)
    equations = release_practice.equation_options(item, 7)
    assert release_practice.request_hash(direct) != release_practice.request_hash(equations)
    assert "hidden_label" not in json.dumps(equations)
    (message,) = equations.pop("messages")
    assert message["content"].startswith(item["question"] + "\n")
    assert message["content"].count(r"\boxed") == 1
    direct.pop("messages")
    assert equations == direct


def test_greedy_training_controls_stay_out_of_the_evaluation():
    item = {"family": "algebra", "question": "Find 3 squared."}
    training = release_practice.greedy_options(item, 8)
    assert training.pop("logit_bias") == {str(START_THINK): -100, str(END_THINK): -100}
    assert training["temperature"] == 0
    training["temperature"] = 1.0
    assert training == release_practice.equation_options(item, 8)
    evaluation = release_practice.request_options(item, 8)
    assert evaluation["temperature"] == 1 and "logit_bias" not in evaluation
    assert evaluation["chat_template_kwargs"]["enable_thinking"]


@pytest.mark.parametrize("family", ["gsm", "algebra"])
def test_terse_collection_keeps_greedy_parameters_and_omits_references(family):
    item = {"family": family, "question": "Find 5 times 4.", "target": "hidden_label"}
    greedy = release_practice.greedy_options(item, 10)
    terse = release_practice.terse_options(item, 10)
    assert release_practice.request_hash(terse) != release_practice.request_hash(greedy)
    assert "hidden_label" not in json.dumps(terse)
    (message,) = terse.pop("messages")
    assert message["content"].startswith(item["question"] + "\n")
    greedy.pop("messages")
    assert greedy == terse


@pytest.mark.parametrize("family", ["algebra", "gsm"])
def test_native_training_samples_retain_evaluation_format_without_reusing_evaluation_requests(family):
    item = {"family": family, "question": "How many hours are in a week?", "target": "private_reference"}
    sample = release_practice.native_options(item, 5)
    evaluation = release_practice.request_options(item, 5)
    assert "private_reference" not in json.dumps(sample)
    assert sample["seed"] != evaluation["seed"]
    assert sample["seed"] != release_practice.teacher_options(item, 5)["seed"]
    assert sample["max_tokens"] < evaluation["max_tokens"]
    assert sample == {**evaluation, "seed": sample["seed"], "max_tokens": sample["max_tokens"]}


@pytest.mark.parametrize("family", ["algebra", "gsm"])
def test_examples_are_teacher_only_and_keep_the_last_question_unchanged(family):
    item = {"family": family, "question": "How many days are in a week?", "target": "hidden_label"}
    request = release_practice.examples_options(item, 17)
    single = release_practice.native_options(item, 17)
    assert "hidden_label" not in json.dumps(request)
    assert request["seed"] != single["seed"]
    assert request["messages"][-1:] == single["messages"] == release_practice.request_options(item, 17)["messages"]
    prefix = request["messages"][:-1]
    assert [m["role"] for m in prefix] == ["user", "assistant"] * 3
    for reply in prefix[1::2]:
        assert bool(reply.get("reasoning_content")) == (family == "algebra")
        assert reply["content"].count(r"\boxed{") == 1
