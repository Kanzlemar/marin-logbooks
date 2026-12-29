# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Tool-only library, project board, and playlist environments for transfer evaluation."""

import json
from collections.abc import Callable
from dataclasses import dataclass
from functools import cache
from inspect import signature
from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, JsonValue, TypeAdapter, ValidationError, create_model
from taskcompendium.models import FunctionDefinition, ProviderRequirement, StateSubmission

from rolloutengine.harness.shell import StateToolProvider, ToolCallResult, ToolContext

INTERFACE = "workspaces/v1"


class Conflict(Exception):
    """The requested change conflicts with the current application state."""


class Copy(BaseModel):
    borrower: str | None
    waiting: list[str]
    renewed: bool = False


class Library(BaseModel):
    kind: Literal["library"] = "library"
    readers: list[str]
    books: dict[str, Copy]

    def return_copy(self, title: str):
        book = self.books[title]
        if book.borrower is None:
            raise Conflict("not_borrowed")
        book.borrower = None
        book.renewed = False

    def lend(self, title: str, reader: str):
        book = self.books[title]
        if reader not in self.readers or book.borrower is not None:
            raise Conflict("unavailable")
        if book.waiting:
            if book.waiting[0] != reader:
                raise Conflict("reserved")
            book.waiting.pop(0)
        book.borrower = reader

    def renew(self, title: str):
        book = self.books[title]
        if not book.borrower or book.renewed or book.waiting:
            raise Conflict("cannot_renew")
        book.renewed = True

    def reserve(self, title: str, reader: str):
        book = self.books[title]
        if reader not in self.readers or reader in book.waiting or reader == book.borrower:
            raise Conflict("invalid_reservation")
        book.waiting.append(reader)

    def cancel_reservation(self, title: str, reader: str):
        queue = self.books[title].waiting
        if reader not in queue:
            raise Conflict("no_reservation")
        queue.remove(reader)


class Card(BaseModel):
    owner: str
    status: Literal["pending", "active", "done"]
    prerequisites: list[str]


class Board(BaseModel):
    kind: Literal["board"] = "board"
    members: list[str]
    cards: dict[str, Card]

    def assign(self, card: str, owner: str):
        item = self.cards[card]
        if owner not in self.members or item.status == "done":
            raise Conflict("cannot_assign")
        item.owner = owner

    def start(self, card: str):
        item = self.cards[card]
        if item.status != "pending" or any(self.cards[key].status != "done" for key in item.prerequisites):
            raise Conflict("cannot_start")
        item.status = "active"

    def finish(self, card: str):
        item = self.cards[card]
        if item.status != "active":
            raise Conflict("not_active")
        item.status = "done"

    def add_prerequisite(self, card: str, prerequisite: str):
        item = self.cards[card]
        if item.status != "pending" or prerequisite in item.prerequisites:
            raise Conflict("cannot_add_prerequisite")
        pending = [prerequisite]
        seen = set()
        while pending:
            other = pending.pop()
            if other == card:
                raise Conflict("cycle")
            if other not in seen:
                seen.add(other)
                pending.extend(self.cards[other].prerequisites)
        item.prerequisites.append(prerequisite)
        item.prerequisites.sort()

    def remove_prerequisite(self, card: str, prerequisite: str):
        item = self.cards[card]
        if item.status != "pending" or prerequisite not in item.prerequisites:
            raise Conflict("cannot_remove_prerequisite")
        item.prerequisites.remove(prerequisite)


class Track(BaseModel):
    duration_seconds: int
    favorite: bool = False
    fade_out_seconds: int = 0


class Playlist(BaseModel):
    kind: Literal["playlist"] = "playlist"
    order: list[str]
    tracks: dict[str, Track]

    def move_before(self, track: str, before: str):
        if track == before or before not in self.order or track not in self.order:
            raise Conflict("invalid_move")
        self.order.remove(track)
        self.order.insert(self.order.index(before), track)

    def remove_track(self, track: str):
        if track not in self.order:
            raise Conflict("unknown_track")
        self.order.remove(track)
        del self.tracks[track]

    def set_favorite(self, track: str, favorite: bool):
        self.tracks[track].favorite = favorite

    def set_fade_out(self, track: str, seconds: int):
        item = self.tracks[track]
        if not 0 <= seconds <= item.duration_seconds:
            raise Conflict("invalid_duration")
        item.fade_out_seconds = seconds


type Workspace = Library | Board | Playlist
_STATE = TypeAdapter(Annotated[Workspace, Field(discriminator="kind")])
_ACTIONS: dict[type[Workspace], tuple[Callable[..., None], ...]] = {
    Library: (Library.return_copy, Library.lend, Library.renew, Library.reserve, Library.cancel_reservation),
    Board: (Board.assign, Board.start, Board.finish, Board.add_prerequisite, Board.remove_prerequisite),
    Playlist: (Playlist.move_before, Playlist.remove_track, Playlist.set_favorite, Playlist.set_fade_out),
}


@dataclass(frozen=True)
class Action:
    definition: FunctionDefinition
    arguments: type[BaseModel]
    execute: Callable[..., None] | None


@cache
def _actions(app: type[Workspace]) -> dict[str, Action]:
    result = {}
    for method in (None, *_ACTIONS[app]):
        name = method.__name__ if method else f"inspect_{app.__name__.lower()}"
        params = list(signature(method).parameters.values())[1:] if method else []
        fields: dict[str, Any] = {p.name: (p.annotation, ...) for p in params}
        model = create_model(name, __config__=ConfigDict(strict=True, extra="forbid"), **fields)
        definition = FunctionDefinition(name=name, parameters=model.model_json_schema())
        result[name] = Action(definition, model, method)
    return result


class WorkspaceSession:
    def __init__(self, state: Workspace):
        self.state = state
        self.actions = _actions(type(state))

    async def call(self, name: str, arguments: dict[str, JsonValue]) -> ToolCallResult:
        action = self.actions.get(name)
        if action is None:
            return ToolCallResult('{"error":"unknown_tool"}')
        try:
            fields = action.arguments.model_validate(arguments)
            if action.execute:
                action.execute(self.state, **fields.model_dump())
        except (KeyError, ValidationError):
            return ToolCallResult('{"error":"invalid_arguments"}')
        except Conflict as error:
            return ToolCallResult(json.dumps({"error": str(error)}))
        return ToolCallResult(self.state.model_dump_json())

    def snapshot(self) -> StateSubmission:
        return StateSubmission(self.state.model_dump(mode="json"))

    async def close(self):
        self.actions = {}


class WorkspaceProvider(StateToolProvider):
    def tools(self, requirement: ProviderRequirement) -> tuple[FunctionDefinition, ...]:
        app = type(_STATE.validate_python(requirement.initial_state))
        return tuple(action.definition for action in _actions(app).values())

    async def open(self, context: ToolContext) -> WorkspaceSession:
        return WorkspaceSession(_STATE.validate_python(context.requirement.initial_state))
