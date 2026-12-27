# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import json
import re

from experiments.post_training.capabilities172.constraint_sft_data import StateArm, examples, state_examples


def _fields(text: str) -> dict[str, str]:
    if text.startswith("{"):
        return json.loads(text)
    result = {}
    for line in text.splitlines():
        line = line.removeprefix("- ")
        key, value = line.split(": ", 1) if ": " in line else line.split(" — ", 1)
        result[key.lower().replace(" ", "_")] = value.strip('"')
    return result


def test_accumulated_and_restated_chats_share_final_targets_and_one_field_edit():
    accumulated = examples(seed=172, count=64, restated=False)
    restated = examples(seed=172, count=64, restated=True)

    assert len(accumulated) == len(restated) == 64
    for history, control in zip(accumulated, restated, strict=True):
        assert [message["role"] for message in history] == ["user", "assistant", "user", "assistant"]
        assert history[-1]["content"] == control[-1]["content"]
        before = _fields(history[1]["content"])
        after = _fields(history[-1]["content"])
        assert set(before) == set(after)
        assert sum(before[key] != after[key] for key in before) == 1
        assert (
            control[2]["content"] == history[2]["content"] + f" For clarity, the final audience is {after['audience']}."
        )


def test_authority_swapped_minimal_pairs_select_the_matching_named_update():
    chats = examples(seed=9, count=20, restated=False)
    for left, right in zip(chats[::2], chats[1::2], strict=True):
        left_rule = re.search(r"Only (.+?) may authorize", left[0]["content"])
        right_rule = re.search(r"Only (.+?) may authorize", right[0]["content"])
        assert left_rule and right_rule and left_rule.group(1) != right_rule.group(1)
        assert left[2]["content"] == right[2]["content"]
        assert re.sub(r"Only .+? may authorize", "Only AUTHORITY may authorize", left[0]["content"]) == re.sub(
            r"Only .+? may authorize", "Only AUTHORITY may authorize", right[0]["content"]
        )
        left_target = _fields(left[-1]["content"])["audience"]
        right_target = _fields(right[-1]["content"])["audience"]
        assert left_target != right_target
        for chat, match in ((left, left_rule), (right, right_rule)):
            updates = re.match(
                r"(.+?) asks to change the audience to (.+?)\. (.+?) asks to change the audience to (.+?)\.",
                chat[2]["content"],
            )
            assert updates is not None
            correction_name, correction_value, suggestion_name, suggestion_value = updates.groups()
            expected = correction_value if match.group(1) == correction_name else suggestion_value
            assert match.group(1) in (correction_name, suggestion_name)
            assert _fields(chat[-1]["content"])["audience"] == expected


def test_generator_covers_many_distinct_targets_and_is_seeded():
    training = examples(seed=41, count=1024, restated=False)
    control = examples(seed=41, count=1024, restated=True)
    targets = [chat[-1]["content"] for chat in training]
    assert len(set(targets)) == 1024
    assert [chat[-1]["content"] for chat in control] == targets
    assert examples(seed=41, count=16, restated=False) == examples(seed=41, count=16, restated=False)
    assert len({chat[0]["content"].split(" a ", 1)[1].split(" for ", 1)[0] for chat in training}) > 1


def test_state_arms_match_visible_dialogues_and_preserve_original_targets():
    history = examples(seed=17226, count=1024, restated=False)
    explicit = state_examples(seed=17226, count=1024, arm=StateArm.EXPLICIT)
    incremental = state_examples(seed=17226, count=1024, arm=StateArm.INCREMENTAL)

    for original, final_only, running in zip(history, explicit, incremental, strict=True):
        assert [(m["role"], m["content"]) for m in final_only] == [(m["role"], m["content"]) for m in running]
        assert [m["role"] for m in running] == ["user", "assistant"] * 4
        assert [i for i, m in enumerate(final_only) if "reasoning_content" in m] == [7]
        assert [i for i, m in enumerate(running) if "reasoning_content" in m] == [1, 3, 5, 7]
        assert final_only[-1] == running[-1]
        assert final_only[-1]["content"] == original[-1]["content"]


def test_incremental_state_replaces_obsolete_values_and_ignores_unauthorized_edits():
    chats = state_examples(seed=39, count=64, arm=StateArm.INCREMENTAL)
    for left, right in zip(chats[::2], chats[1::2], strict=True):
        assert left[2::2] == right[2::2]
        joint = re.match(r"(.+?) and (.+?) jointly request a new audience of (.+?)\.", left[2]["content"])
        assert joint
        first_name, second_name, interim = joint.groups()
        initial = _fields(left[1]["content"])
        first = _fields(left[-1]["content"])["audience"]
        second = _fields(right[-1]["content"])["audience"]
        assert len({initial["audience"], interim, first, second}) == 4

        for chat, editor, audiences, decisions in (
            (
                left,
                first_name,
                [initial["audience"], interim, first, first],
                ["initialize", "replace", "replace", "keep"],
            ),
            (
                right,
                second_name,
                [initial["audience"], interim, interim, second],
                ["initialize", "replace", "keep", "replace"],
            ),
        ):
            for message, audience, decision in zip(chat[1::2], audiences, decisions, strict=True):
                state = json.loads(message["reasoning_content"])
                assert state["only_editor"] == editor
                assert state["decision"] == decision
                assert set(state["fixed"]) == initial.keys() - {"audience"}
                assert {field: state[field] for field in initial} == {**initial, "audience": audience}
                assert f"in {state['format']} format" in chat[0]["content"]
