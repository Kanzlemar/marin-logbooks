# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Attempt-local host tools. Only named application operations can change the ledgers."""

import json
from collections.abc import Callable
from dataclasses import dataclass
from functools import cache
from inspect import signature

from pydantic import BaseModel, ConfigDict, JsonValue
from taskcompendium.models import FunctionDefinition, ProviderRequirement, StateSubmission

from rolloutengine.harness.shell import StateToolProvider, ToolCallResult, ToolContext

from .attendance import ATTENDANCE, GROUPS, Record, Rejected
from .services import SERVICES

INTERFACE = "festival/v3"
MAX_QUANTITY = 1_000_000


class Ledgers(BaseModel):
    """A fresh copy is parsed from the task for every attempt."""

    model_config = ConfigDict(extra="forbid", strict=True)
    attendance: dict[str, dict[str, Record]]
    services: dict[str, Record]


@dataclass(frozen=True)
class Operation:
    app: str
    definition: FunctionDefinition
    quantities: tuple[str, ...]
    minimum: int
    execute: Callable[..., Record] | None


@cache
def operations(apps: tuple[str, ...]) -> dict[str, Operation]:
    """Derive schemas and dispatch from the same allowlist of named functions."""
    table = {}
    for app in apps:
        grouped = app in ATTENDANCE
        actions = ATTENDANCE[app].actions if grouped else SERVICES[app].actions
        for action in (None, *actions):
            name = f"inspect_{app}" if action is None else action.__name__
            fields = () if action is None else tuple(signature(action).parameters)[1:]
            props: dict[str, JsonValue] = {}
            if grouped:
                props["group"] = {"type": "string", "enum": list(GROUPS)}
            minimum = 0 if name == "charter_coaches" else 1
            for key in fields:
                props[key] = {"type": "integer", "minimum": minimum, "maximum": MAX_QUANTITY}
            schema: dict[str, JsonValue] = {
                "type": "object",
                "properties": props,
                "required": list[JsonValue](props),
                "additionalProperties": False,
            }
            definition = FunctionDefinition(name=name, parameters=schema)
            if name in table:
                raise ValueError(f"Duplicate tool {name}")
            table[name] = Operation(app, definition, fields, minimum, action)
    return table


class FestivalSession:
    def __init__(self, state: Ledgers):
        self.state = state
        self.tools = operations((*state.attendance, *state.services))
        self.fulfilled: set[str] = set()

    def transact(self, name: str, arguments: dict[str, JsonValue]) -> Record:
        operation = self.tools.get(name)
        if operation is None:
            raise Rejected("unknown_tool")
        app = operation.app
        numbers = arguments.copy()
        if app in self.state.attendance:
            group = numbers.pop("group", None)
            if not isinstance(group, str) or group not in GROUPS:
                raise Rejected("unknown_group")
            records = self.state.attendance[app]
            key = group
        else:
            records = self.state.services
            key = app
        if numbers.keys() != set(operation.quantities) or any(
            type(value) is not int or not operation.minimum <= value <= MAX_QUANTITY for value in numbers.values()
        ):
            raise Rejected("invalid_arguments")
        if operation.execute is not None:
            if name in self.fulfilled:
                raise Rejected("already_fulfilled")
            records[key] = operation.execute(records[key], **numbers)
            if app in self.state.services:
                self.fulfilled.add(name)
        return records[key]

    async def call(self, name: str, arguments: dict[str, JsonValue]) -> ToolCallResult:
        try:
            return ToolCallResult(json.dumps(self.transact(name, arguments)))
        except Rejected as error:
            return ToolCallResult(json.dumps({"error": str(error)}))

    def snapshot(self) -> StateSubmission:
        return StateSubmission(self.state.model_dump(mode="json"))

    async def close(self) -> None:
        self.state.attendance.clear()
        self.state.services.clear()


class FestivalProvider(StateToolProvider):
    def tools(self, requirement: ProviderRequirement) -> tuple[FunctionDefinition, ...]:
        state = Ledgers.model_validate(requirement.initial_state)
        return tuple(tool.definition for tool in operations((*state.attendance, *state.services)).values())

    async def open(self, context: ToolContext) -> FestivalSession:
        return FestivalSession(Ledgers.model_validate(context.requirement.initial_state))
