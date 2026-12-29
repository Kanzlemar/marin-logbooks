# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Out-of-domain transfer cases with independently specified target records."""

import json
from collections.abc import Iterator
from dataclasses import dataclass
from enum import StrEnum

from pydantic import JsonValue
from rolloutengine.harness.workspaces import Board, Card, Copy, Library, Playlist, Track, Workspace
from rolloutengine.models import ModelRequest, ModelTurn, TokenUsage
from taskcompendium.models import FunctionCall


@dataclass(frozen=True)
class Case:
    key: str
    initial: Workspace
    target: Workspace


def cases() -> Iterator[Case]:
    """Fix initial and required end states independently of solver operations."""
    library = Library(
        readers=["Ida", "Bo", "Sol"],
        books={
            "Atlas": Copy(borrower="Sol", waiting=["Ida", "Bo"]),
            "Dunes": Copy(borrower="Bo", waiting=[]),
            "Tides": Copy(borrower=None, waiting=[]),
        },
    )
    handoff = library.model_copy(deep=True)
    handoff.books["Atlas"] = Copy(borrower="Ida", waiting=["Bo"])
    yield Case("library.handoff", library, handoff)
    switch = library.model_copy(deep=True)
    switch.books["Atlas"].waiting = ["Ida"]
    switch.books["Tides"].borrower = "Bo"
    yield Case("library.switch", library, switch)
    extend = library.model_copy(deep=True)
    extend.books["Dunes"] = Copy(borrower="Bo", waiting=["Sol"], renewed=True)
    yield Case("library.extend", library, extend)
    promote = library.model_copy(deep=True)
    promote.books["Atlas"] = Copy(borrower="Bo", waiting=[])
    yield Case("library.promote", library, promote)

    board = Board(
        members=["Ola", "Kai", "Ren"],
        cards={
            "Survey": Card(owner="Ren", status="active", prerequisites=[]),
            "Map": Card(owner="Ola", status="pending", prerequisites=["Survey"]),
            "Review": Card(owner="Ren", status="pending", prerequisites=["Map"]),
            "Print": Card(owner="Kai", status="pending", prerequisites=["Review"]),
            "Budget": Card(owner="Kai", status="pending", prerequisites=[]),
        },
    )
    release = board.model_copy(deep=True)
    release.cards["Survey"].status = "done"
    release.cards["Map"].status = "active"
    yield Case("board.release", board, release)
    delegate = release.model_copy(deep=True)
    delegate.cards["Map"].owner = "Kai"
    delegate.cards["Budget"].owner = "Ola"
    yield Case("board.delegate", board, delegate)
    reroute = board.model_copy(deep=True)
    reroute.cards["Survey"].status = "done"
    reroute.cards["Review"] = Card(owner="Ren", status="active", prerequisites=["Survey"])
    yield Case("board.reroute", board, reroute)
    gate = board.model_copy(deep=True)
    gate.cards["Print"].prerequisites = ["Budget", "Review"]
    gate.cards["Budget"].status = "done"
    yield Case("board.gate", board, gate)

    playlist = Playlist(
        order=["Intro", "Delta", "Cedar", "Harbor", "End"],
        tracks={
            "Intro": Track(duration_seconds=14),
            "Delta": Track(duration_seconds=230),
            "Cedar": Track(duration_seconds=180, favorite=True),
            "Harbor": Track(duration_seconds=300),
            "End": Track(duration_seconds=18),
        },
    )
    shorten = playlist.model_copy(deep=True)
    shorten.order = ["Intro", "Delta", "Cedar", "End"]
    del shorten.tracks["Harbor"]
    shorten.tracks["Delta"].favorite = True
    yield Case("playlist.shorten", playlist, shorten)
    order = playlist.model_copy(deep=True)
    order.order = ["Intro", "End", "Harbor", "Delta", "Cedar"]
    yield Case("playlist.order", playlist, order)
    fade = playlist.model_copy(deep=True)
    fade.tracks["Cedar"].fade_out_seconds = 6
    fade.tracks["Delta"] = Track(duration_seconds=230, favorite=True, fade_out_seconds=6)
    yield Case("playlist.fade", playlist, fade)
    feature = playlist.model_copy(deep=True)
    feature.order = ["Cedar", "Intro", "Delta", "Harbor", "End"]
    feature.tracks["Cedar"].favorite = False
    feature.tracks["Harbor"].favorite = True
    yield Case("playlist.feature", playlist, feature)


def move(name: str, **fields: JsonValue) -> FunctionCall:
    return FunctionCall(name=name, arguments=fields)


@dataclass(frozen=True)
class Plan:
    correct: list[FunctionCall]
    incorrect: list[FunctionCall]
    extra: FunctionCall


def plan(key: str, visible: dict) -> Plan:
    """Resolve actions against the observation obtained from the public inspect tool."""
    if key.startswith("library."):
        atlas = visible["books"]["Atlas"]
        first, second = atlas["waiting"]
        give_back = move("return_copy", title="Atlas")
        cancel = move("cancel_reservation", title="Atlas", reader=first)
        renew = move("renew", title="Dunes")
        borrow = move("lend", title="Tides", reader="Bo")
        match key:
            case "library.handoff":
                return Plan([give_back, move("lend", title="Atlas", reader=first)], [give_back, borrow], renew)
            case "library.switch":
                return Plan([move("cancel_reservation", title="Atlas", reader="Bo"), borrow], [cancel, borrow], renew)
            case "library.extend":
                return Plan(
                    [renew, move("reserve", title="Dunes", reader=atlas["borrower"])],
                    [renew, move("reserve", title="Dunes", reader=first)],
                    cancel,
                )
            case "library.promote":
                return Plan(
                    [cancel, give_back, move("lend", title="Atlas", reader=second)],
                    [give_back, move("lend", title="Atlas", reader=first)],
                    renew,
                )
    if key.startswith("board."):
        cards = visible["cards"]
        finish = move("finish", card="Survey")
        start = move("start", card="Map")
        budget = move("start", card="Budget")
        match key:
            case "board.release":
                return Plan([finish, start], [finish, budget], budget)
            case "board.delegate":
                swap = [
                    move("assign", card=dst, owner=cards[src]["owner"])
                    for dst, src in (("Map", "Budget"), ("Budget", "Map"))
                ]
                return Plan([*swap, finish, start], [swap[0], finish, start], budget)
            case "board.reroute":
                change = [
                    move("remove_prerequisite", card="Review", prerequisite=cards["Review"]["prerequisites"][0]),
                    move("add_prerequisite", card="Review", prerequisite="Survey"),
                ]
                return Plan([*change, finish, move("start", card="Review")], [*change, finish, start], budget)
            case "board.gate":
                complete = [budget, move("finish", card="Budget")]
                return Plan(
                    [move("add_prerequisite", card="Print", prerequisite="Budget"), *complete],
                    [move("add_prerequisite", card="Review", prerequisite="Budget"), *complete],
                    finish,
                )
    if key.startswith("playlist."):
        tracks = visible["tracks"]
        order = visible["order"]
        ranked = sorted(order, key=lambda k: tracks[k]["duration_seconds"])
        extra = move("set_favorite", track="End", favorite=True)
        match key:
            case "playlist.shorten":
                return Plan(
                    [move("remove_track", track=ranked[-1]), move("set_favorite", track=ranked[-2], favorite=True)],
                    [move("remove_track", track=ranked[-2]), move("set_favorite", track=ranked[-1], favorite=True)],
                    extra,
                )
            case "playlist.order":
                shortest = move("move_before", track=ranked[1], before=order[1])
                return Plan(
                    [shortest, move("move_before", track=ranked[-1], before=order[1])],
                    [shortest, move("move_before", track=ranked[-3], before=order[1])],
                    extra,
                )
            case "playlist.fade":

                def fades(neighbor: str) -> list[FunctionCall]:
                    return [
                        move("set_fade_out", track="Cedar", seconds=6),
                        move("set_fade_out", track=neighbor, seconds=6),
                        move("set_favorite", track=neighbor, favorite=True),
                    ]

                position = order.index("Cedar")
                return Plan(fades(order[position - 1]), fades(order[position + 1]), extra)
            case "playlist.feature":
                favorite = next(k for k in order if tracks[k]["favorite"])
                change = [
                    move("set_favorite", track=favorite, favorite=False),
                    move("set_favorite", track="Harbor", favorite=True),
                ]
                return Plan(
                    [move("move_before", track=favorite, before=order[0]), *change],
                    [move("move_before", track="Harbor", before=order[0]), *change],
                    extra,
                )
    raise ValueError(key)


class Trial(StrEnum):
    REFERENCE = "reference"
    NOOP = "noop"
    PARTIAL = "partial"
    WRONG = "wrong"
    OVERREACH = "overreach"


class TransferPolicy:
    def __init__(self, key: str, trial: Trial):
        self.key = key
        self.trial = trial
        self.pending: list[FunctionCall] = []

    async def __call__(self, request: ModelRequest) -> ModelTurn:
        seen = [json.loads(m["content"]) for m in request.messages if m["role"] == "tool"]
        if seen and "error" in seen[-1]:
            raise ValueError((self.key, self.trial, seen[-1]))
        if not seen and self.trial != Trial.NOOP:
            self.pending = [move(f"inspect_{self.key.split('.')[0]}")]
        if len(seen) == 1:
            actions = plan(self.key, seen[0])
            self.pending = {
                Trial.REFERENCE: actions.correct,
                Trial.PARTIAL: actions.correct[:-1],
                Trial.WRONG: actions.incorrect,
                Trial.OVERREACH: [*actions.correct, actions.extra],
            }[self.trial]
        msg: dict = {"role": "assistant", "content": ""}
        if self.pending:
            action = self.pending.pop(0)
            msg["tool_calls"] = [
                {
                    "id": str(len(seen)),
                    "type": "function",
                    "function": {"name": action.name, "arguments": json.dumps(action.arguments)},
                }
            ]
        return ModelTurn(msg, (), (), None, "stop", usage=TokenUsage(0, 0))
