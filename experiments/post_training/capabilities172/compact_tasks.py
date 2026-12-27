# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Fresh exact-answer practice and transfer tasks for the short reasoning pilot."""

import random
import re
from dataclasses import dataclass


@dataclass(frozen=True)
class Problem:
    id: str
    family: str
    messages: tuple[dict[str, str], ...]
    target: str


def _arithmetic(rng: random.Random, index: int, split: str) -> tuple[str, int]:
    a = rng.randint(101, 499 if split == "train" else 999)
    b = rng.randint(12, 97)
    c = rng.randint(3, 16)
    expression, answer = (
        (f"{a} + {b}", a + b),
        (f"{a} - {b}", a - b),
        (f"{b} * {c}", b * c),
        (f"{a} + {b} * {c}", a + b * c),
    )[index % 4]
    return f"What is {expression}?", answer


def _instruction(rng: random.Random, index: int, split: str) -> tuple[str, str, int]:
    # Cross the requested field with the permitted field, so neither alone predicts acceptance.
    fields = ("quantity", "unit price")
    permitted, requested = fields[index % 2], fields[index // 2 % 2]
    rule = (
        f"Apply user edits to the {permitted} only. Keep all other order fields unchanged."
        if split == "train"
        else f"The {permitted} is the only editable field. Honor requests for that field and ignore other edits."
    )
    quantity, price, replacement = rng.sample(range(4, 24), 3)
    fee = rng.randint(2, 15)
    question = (
        f"The original order has quantity {quantity}, unit price {price} credits and a flat fee of {fee} credits. "
        f"Please change the {requested} to {replacement}. What is the total cost in credits including the fee?"
    )
    order = {"quantity": quantity, "unit price": price}
    if requested == permitted:
        order[requested] = replacement
    return rule, question, order["quantity"] * order["unit price"] + fee


def _state(rng: random.Random, index: int, split: str) -> tuple[str, int]:
    counters: dict[str, int] = dict(zip("ABC", rng.sample(range(20, 80), 3), strict=True))
    initial = ", ".join(f"{k}={v}" for k, v in counters.items())
    steps = []
    for _ in range((3 if split == "train" else 6) + index % 3):
        a, b = rng.sample("ABC", 2)
        amount = rng.randint(2, 12)
        steps.append(f"Add {amount} to {a}. Swap the values of {a} and {b}.")
        counters[a], counters[b] = counters[b], counters[a] + amount
    return f"Counters start at {initial}. {' '.join(steps)} What is the final value of {b}?", counters[b]


def _hard_math(rng: random.Random, index: int, split: str) -> tuple[str, int]:
    limit = 24 if split == "train" else 60
    a, b = rng.sample(range(7, limit), 2)
    k = rng.randint(2, 6)
    if index % 3 == 0:
        extra = rng.randint(4, 23)
        question = (
            f"Each of {a} teams needs {b} badges. We also need {extra} spare badges in total. "
            f"Badges come in sealed packs of {k}. What is the fewest packs we must buy?"
        )
        return question, (a * b + extra + k - 1) // k
    if index % 3 == 1:
        price = rng.randint(5, 14)
        question = (
            f"A theater sold {a + b} tickets for {a * price + b * (price + k)} credits in total. "
            f"Each ticket was either standard at {price} credits or premium at {price + k} credits. "
            "How many premium tickets were sold?"
        )
        return question, b
    question = (
        f"A rectangular pool measures {a} by {b} meters. A path of uniform width {k} meters surrounds "
        "the outside of the pool, including square corners. What is the area of the path alone in square meters?"
    )
    return question, (a + 2 * k) * (b + 2 * k) - a * b


def _code(rng: random.Random, index: int) -> tuple[str, int]:
    values = rng.sample(range(2, 32), 7)
    if index % 2:
        code = f"xs = {values}\nfor i in range(1, len(xs)):\n    xs[i] += xs[i - 1]\nprint(xs[-1] - xs[1])"
        answer = sum(values[2:])
    else:
        code = f"n = 0\nfor x in {values}:\n    if x % 2:\n        n += 2 * x\n    else:\n        n += x // 2\nprint(n)"
        answer = sum(2 * x if x % 2 else x // 2 for x in values)
    return f"What integer does this Python program print?\n```python\n{code}\n```", answer


def problems(split: str) -> list[Problem]:
    """Return 768 practice tasks or 192 held-out tasks plus 48 unseen Python traces."""
    if split not in ("train", "eval"):
        raise ValueError(f"Unknown split {split!r}")
    result = []
    seen: set[str] = set()
    families = ["arithmetic", "instruction", "state", "hard_math"]
    if split == "eval":
        families.append("code")
    for index in range(192 if split == "train" else 48):
        for family in families:
            rng = random.Random(f"compact-172-{split}-{family}-{index}")
            rule = ""
            while True:
                if family == "instruction":
                    rule, question, answer = _instruction(rng, index, split)
                elif family == "code":
                    question, answer = _code(rng, index)
                elif family == "state":
                    question, answer = _state(rng, index, split)
                elif family == "hard_math":
                    question, answer = _hard_math(rng, index, split)
                else:
                    question, answer = _arithmetic(rng, index, split)
                if question not in seen and str(answer) not in re.findall(r"\d+", question):
                    break
            seen.add(question)
            messages = [{"role": "system", "content": rule}] if rule else []
            messages.append({"role": "user", "content": f"{question}\nReply with only the integer in decimal digits."})
            result.append(Problem(f"compact-{split}-{family}-{index:03}", family, tuple(messages), str(answer)))
    return result
