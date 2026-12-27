# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Paired travel requests with independently varied active services, turns and distance."""

import random
from dataclasses import dataclass

from experiments.post_training.capabilities172 import transfer_client as client
from experiments.post_training.capabilities172.constraint_distance import archive

_SERVICES = {
    "train": ("local", "express"),
    "transfer": ("boat", "car"),
    "departure": ("day", "night"),
    "ticket": ("standard", "premium"),
    "bed": ("queen", "king"),
    "view": ("city", "sea"),
    "breakfast": ("full", "light"),
    "drink": ("tea", "coffee"),
    "pickup": ("airport", "hotel"),
    "deck": ("upper", "lower"),
    "bag": ("small", "large"),
    "dinner": ("early", "late"),
    "pillow": ("soft", "firm"),
    "floor": ("high", "low"),
    "seat": ("front", "back"),
    "parking": ("covered", "open"),
}
_OPERATIONS = ("addition", "replacement", "withdrawal", "exception", "conditional")
_PRIMARY = (("flat", 1, "short"), ("history", 4, "short"), ("state", 4, "short"), ("oracle", 4, "short"))
_CONTROLS = (("history", 2, "short"), ("history", 8, "short"), ("history", 4, "near"), ("history", 4, "far"))
_INTRO = (
    "Track my travel add-ons independently. Book means select the listed option. "
    "Skip means leave the entire service unbooked, even though a sample option is shown."
)
_CODES = "Use the two-digit code for each final selection and 00 for each unbooked service."
_STATE = "Use the lowercase option name for each final selection and none for each unbooked service."


@dataclass(frozen=True)
class Trial:
    """One independent chat. The foil answers its paired early counterfactual."""

    task: client.Task
    case: str
    count: int
    turns: int
    gap: str
    mode: str
    variant: int
    operation: str
    target: str
    foil: str


def _messages(lines: list[str], query: str, turns: int) -> tuple[dict[str, str], ...]:
    """Split the same ordered instructions across user turns, including the final query."""
    if turns == 1:
        return ({"role": "user", "content": "\n".join([*lines, query])},)
    messages = []
    start = 0
    for turn in range(1, turns):
        stop = len(lines) * turn // (turns - 1)
        messages.append({"role": "user", "content": "\n".join(lines[start:stop])})
        messages.append({"role": "assistant", "content": "Understood."})
        start = stop
    messages.append({"role": "user", "content": query})
    return tuple(messages)


@dataclass(frozen=True)
class _Request:
    opening: str
    changes: tuple[str, ...]
    final: str


def _edits(operation: str, service: str, choices: tuple[str, str], variant: int) -> _Request:
    """Return the opening request, subsequent edits shared by the pair and final value."""
    first, second = choices
    opening = f"Book {service} = {choices[variant]}"
    switch = f"Switch {service} to the other option."
    if operation == "addition":
        return _Request(opening, (), choices[variant])
    if operation == "replacement":
        return _Request(opening, (switch,), choices[1 - variant])
    if operation == "withdrawal":
        cancel = f"I withdraw the switch for {service}. Keep the original selection."
        return _Request(opening, (switch, cancel), choices[variant])

    fare = ("blue", "green")[variant]
    opening = f"My fare is {fare}.\nBook {service} = {first}"
    if operation == "exception":
        change = f"Change {service} to {second} except on the green fare."
        return _Request(opening, (change,), (second, first)[variant])
    if operation == "conditional":
        change = f"Change {service} to {second} only on the green fare."
        return _Request(opening, (change,), (first, second)[variant])
    raise ValueError(operation)


def _case(case: str, operation: str) -> list[Trial]:
    rng = random.Random(f"travel-172/{case}")
    codes = iter(rng.sample(range(10, 100), 2 * len(_SERVICES)))
    inventory = {service: {option: str(next(codes)) for option in options} for service, options in _SERVICES.items()}
    table = "\n".join(
        service + " | " + " | ".join(f"{name} {code}" for name, code in options.items())
        for service, options in inventory.items()
    )
    pivot, *others = rng.sample(list(inventory), len(inventory))
    choices = _SERVICES[pivot]
    if rng.randrange(2):
        choices = (choices[1], choices[0])
    edits = [_edits(operation, pivot, choices, variant) for variant in range(2)]
    samples = {key: rng.choice(_SERVICES[key]) for key in others}
    priority = rng.sample(others, len(others))
    padding = archive(rng)

    result = []
    for count in (1, 2, 4, 8, 16):
        active = set(priority[: count - 1])
        lines = [f"{'Book' if key in active else 'Skip'} {key} = {samples[key]}" for key in others]
        booked = {key: samples[key] for key in active}
        states = [{pivot: request.final, **booked} for request in edits]
        names = [",".join(state.get(key, "none") for key in inventory) for state in states]
        answers = [
            ",".join(opts[state[key]] if key in state else "00" for key, opts in inventory.items()) for state in states
        ]

        cells = _PRIMARY + _CONTROLS if count in (2, 16) else _PRIMARY
        for mode, turns, gap in cells:
            for variant, request in enumerate(edits):
                opening, changes = request.opening, request.changes
                lead = {"short": opening, "near": padding + "\n" + opening, "far": opening + "\n" + padding}[gap]
                updates = [_INTRO, lead, *lines[:7], *changes[:1], *lines[7:], *changes[1:]]
                query = ""
                if mode == "oracle":
                    state = states[variant]
                    resolved = [f"{key} = {state.get(key, 'none')}" for key in (pivot, *others)]
                    query = "Confirmed final selections (none means unbooked)\n" + "\n".join(resolved) + "\n"
                query += f"Inventory\n{table}\nReturn only 16 comma-separated entries in inventory row order. "
                query += _STATE if mode == "state" else _CODES
                targets = names if mode == "state" else answers
                key = f"{case}/{variant}/{count}/{turns}/{gap}/{mode}"
                task = client.Task(key, _messages(updates, query, turns))
                result.append(
                    Trial(
                        task, case, count, turns, gap, mode, variant, operation, targets[variant], targets[1 - variant]
                    )
                )
    return result


def trials() -> list[Trial]:
    """Cross 30 paired trips with five loads and sparse turn and distance controls."""
    return [trial for i, operation in enumerate(_OPERATIONS * 6) for trial in _case(f"trip-{i:02d}", operation)]


def score(trial: Trial, answer: str) -> bool:
    """Require every slot in order, allowing whitespace around each entry."""
    return [entry.strip() for entry in answer.split(",")] == trial.target.split(",")
