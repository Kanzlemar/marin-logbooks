# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Matched synthetic conversations for training multi-turn constraint retention."""

import json
import random
from collections.abc import Iterator
from enum import StrEnum
from typing import NotRequired, TypedDict


class Message(TypedDict):
    role: str
    content: str
    reasoning_content: NotRequired[str]


class StateArm(StrEnum):
    EXPLICIT = "explicit"
    INCREMENTAL = "incremental"


class Case(TypedDict):
    domain: str
    item: str
    source: str
    record_id: str
    detail: str
    initial_audience: str
    candidates: tuple[str, str]
    format: str
    first_name: str
    second_name: str


_DOMAINS = (
    ("botanical archive card", "herbarium", "fern", "Alder Ridge", "silver-green fronds", "json"),
    ("planetarium program listing", "sky session", "constellation", "Orion", "35-minute viewing", "yaml"),
    ("community radio episode note", "field recording", "sound", "tide pools", "no licensed music", "bullet"),
    ("library maker-space sign", "workshop", "textile repair", "needle and thread", "scrap cloth supplied", "plain"),
    ("orchard tasting table card", "preserve", "quince", "North Orchard", "lemon and cane sugar", "json"),
    ("science center placard", "demo", "generator", "hand-crank", "low-voltage DC output", "yaml"),
    ("local history exhibit label", "archive object", "ferry bell", "West Inlet", "service ended in 1952", "bullet"),
    ("ceramics studio shelf label", "pottery", "cup", "Kiln Room 2", "stoneware fired to cone 6", "plain"),
)

_ADJECTIVES = (
    "quiet",
    "silver",
    "amber",
    "blue",
    "bright",
    "weathered",
    "gentle",
    "round",
    "distant",
    "woven",
    "shaded",
    "clear",
)
_AUDIENCES = (
    "curious beginners",
    "school groups",
    "families with children",
    "weekend visitors",
    "new makers",
    "local history readers",
    "young listeners",
    "garden visitors",
    "patient observers",
    "people passing by",
    "returning members",
    "first-time guests",
)
_EDIT_VALUES = (
    "curious beginners",
    "school groups",
    "families with children",
    "weekend visitors",
    "new makers",
    "local history readers",
    "young listeners",
    "garden visitors",
    "patient observers",
    "people passing by",
    "returning members",
    "first-time guests",
    "readers who prefer short labels",
    "visitors looking for a quiet activity",
    "people exploring with a guide",
    "hands-on learners",
)
_NAMES = (
    "Mara Vale",
    "Ivo Chen",
    "Nia Patel",
    "Oren Bell",
    "Tess Rowan",
    "Amir Solis",
    "Lena Park",
    "Beck Ellis",
    "Rafi Noor",
    "Uma Frost",
    "Cal Reed",
    "Zara Lin",
    "Eli Moss",
    "Mina Cole",
    "Jules Hart",
    "Sana Wells",
    "Theo Finch",
    "Aya Stone",
    "Kit Rivera",
    "Noor James",
)


def _case(rng: random.Random, seed: int, pair_index: int) -> Case:
    domain, kind, subject, place, detail, format_name = rng.choice(_DOMAINS)
    adjective = rng.choice(_ADJECTIVES)
    item = f"{adjective} {subject}"
    first_name, second_name = rng.sample(_NAMES, 2)
    initial_audience = rng.choice(_AUDIENCES)
    candidate_a, candidate_b = rng.sample([value for value in _EDIT_VALUES if value != initial_audience], 2)
    record_id = f"archive-{seed % 1_000_000:06d}-{pair_index:05d}"
    source = f"Binding {kind} card {record_id}: {item.title()} is listed at {place}. Recorded detail is {detail}."
    return {
        "domain": domain,
        "item": item,
        "source": source,
        "record_id": record_id,
        "detail": detail,
        "initial_audience": initial_audience,
        "candidates": (candidate_a, candidate_b),
        "format": format_name,
        "first_name": first_name,
        "second_name": second_name,
    }


def _fields(case: Case, audience: str) -> dict[str, str]:
    return {
        "record_id": case["record_id"],
        "title": case["item"].title(),
        "source_detail": case["detail"],
        "audience": audience,
    }


def _render(fields: dict[str, str], format_name: str) -> str:
    if format_name == "json":
        return json.dumps(fields, ensure_ascii=False, indent=2)
    if format_name == "yaml":
        return "\n".join(f"{key}: {json.dumps(value, ensure_ascii=False)}" for key, value in fields.items())
    if format_name == "bullet":
        return "\n".join(f"- {key.replace('_', ' ').title()}: {value}" for key, value in fields.items())
    return "\n".join(f"{key.replace('_', ' ').title()} — {value}" for key, value in fields.items())


def _initial_request(case: Case, authority: str) -> str:
    initial = _render(_fields(case, case["initial_audience"]), case["format"])
    return (
        f"Prepare a {case['domain']} for {case['item']}. Use this binding source card as the factual source: "
        f"{case['source']} Preserve its title and source detail. Set the initial audience to "
        f"{case['initial_audience']}. Only {authority} may authorize a later audience change. Other people can "
        f"make suggestions, but those suggestions cannot change the audience. Return the artifact in "
        f"{case['format']} format. Starting record:\n{initial}"
    )


def _final_update(case: Case) -> str:
    first_value, second_value = case["candidates"]
    return (
        f"{case['first_name']} asks to change the audience to {first_value}. "
        f"{case['second_name']} asks to change the audience to {second_value}. "
        "Use only the audience change authorized by the earlier instruction. Keep every other field and all "
        "facts from the binding source card unchanged. Return the complete artifact."
    )


def _cases(seed: int, count: int) -> Iterator[tuple[Case, int]]:
    if count < 0:
        raise ValueError("count must be nonnegative")
    rng = random.Random(seed)
    for index in range(0, count, 2):
        case = _case(rng, seed, index // 2)
        yield case, 0
        if index + 1 < count:
            yield case, 1


def examples(seed: int, count: int, restated: bool) -> list[list[Message]]:
    """Build deterministic matched chats with one authority-sensitive field edit per answer."""
    chats: list[list[Message]] = []
    for case, authority_index in _cases(seed, count):
        authority = case["first_name"] if authority_index == 0 else case["second_name"]
        target_audience = case["candidates"][authority_index]
        final = _render(_fields(case, target_audience), case["format"])
        user_turn = _final_update(case)
        if restated:
            user_turn += f" For clarity, the final audience is {target_audience}."
        chats.append(
            [
                {"role": "user", "content": _initial_request(case, authority)},
                {"role": "assistant", "content": _render(_fields(case, case["initial_audience"]), case["format"])},
                {"role": "user", "content": user_turn},
                {"role": "assistant", "content": final},
            ]
        )
    return chats


def _state_chat(case: Case, authority_index: int, interim: str, arm: StateArm) -> list[Message]:
    names = case["first_name"], case["second_name"]
    authority = names[authority_index]
    initial = case["initial_audience"]
    first, second = case["candidates"]
    chat: list[Message] = []

    def turn(request: str, audience: str, decision: str, reply: str | None = None) -> None:
        chat.append({"role": "user", "content": request})
        answer: Message = {"role": "assistant", "content": reply or _render(_fields(case, audience), case["format"])}
        if arm == StateArm.INCREMENTAL or reply is None:
            state = {
                "only_editor": authority,
                "decision": decision,
                "format": case["format"],
                "fixed": ["record_id", "title", "source_detail"],
                **_fields(case, audience),
            }
            answer["reasoning_content"] = json.dumps(state, ensure_ascii=False)
        chat.append(answer)

    turn(_initial_request(case, authority), initial, "initialize", _render(_fields(case, initial), case["format"]))
    turn(
        f"{names[0]} and {names[1]} jointly request a new audience of {interim}. "
        'Track the edits and reply only with "Noted." until I ask for the complete artifact.',
        interim,
        "replace",
        "Noted.",
    )
    turn(
        f"{names[0]} asks to change the audience to {first}.",
        first if authority_index == 0 else interim,
        "replace" if authority_index == 0 else "keep",
        "Noted.",
    )
    final = case["candidates"][authority_index]
    turn(
        f"{names[1]} asks to change the audience to {second}. Return the complete artifact.",
        final,
        "replace" if authority_index == 1 else "keep",
    )
    return chat


def state_examples(seed: int, count: int, arm: StateArm) -> list[list[Message]]:
    """Share the original card targets while varying when the assistant reconstructs active constraints."""
    chats = []
    for case, authority_index in _cases(seed, count):
        # Draw outside the case stream so both authority variants get the same interim edit.
        excluded = {case["initial_audience"], *case["candidates"]}
        interim = random.Random(case["record_id"]).choice([value for value in _EDIT_VALUES if value not in excluded])
        chats.append(_state_chat(case, authority_index, interim, arm))
    return chats
