# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Deterministic word problems with concise worked solutions for practice."""


def examples(count: int) -> list[tuple[str, str, str]]:
    """Return distinct questions, worked solutions, and short visible answers."""
    if count < 0:
        raise ValueError("count must be nonnegative")
    result = []
    for i in range(count):
        a, b, c = 10 + i // 6, 2 + i % 5, 3 + i % 4
        family = i % 6
        if family == 0:
            total, used = a * b, c * b
            answer = total - used
            question = (
                f"A garden has {a} rows with {b} seedlings per row. Birds eat {c} full rows. "
                "How many seedlings remain?"
            )
            reasoning = (
                f"Starting seedlings: {a} * {b} = {total}. "
                f"Eaten seedlings: {c} * {b} = {used}. "
                f"Remaining seedlings: {total} - {used} = {answer}."
            )
            unit = "seedlings"
        elif family == 1:
            distance = a * b
            answer = distance + c
            question = (
                f"A cyclist rides for {a} minutes at {b} meters per minute, then walks another "
                f"{c} meters. How many meters does the cyclist travel altogether?"
            )
            reasoning = (
                f"Cycling distance: {a} * {b} = {distance} meters. "
                f"Add the walking distance: {distance} + {c} = {answer} meters. "
                "Both parts count toward the total."
            )
            unit = "meters"
        elif family == 2:
            start = a * b
            answer = (start + c * b) // b
            question = (
                f"A library has {start} bookmarks and receives {c * b} more bookmarks. "
                f"It divides them equally among {b} classrooms. How many bookmarks does each classroom get?"
            )
            reasoning = (
                f"Total bookmarks: {start} + {c * b} = {start + c * b}. "
                f"Equal shares: {start + c * b} / {b} = {answer}. "
                "Each classroom receives one share."
            )
            unit = "bookmarks"
        elif family == 3:
            cost = a * b
            answer = cost - c
            question = (
                f"A maker buys {a} meters of ribbon at {b} dollars per meter. "
                f"A coupon reduces the whole bill by {c} dollars. How many dollars are paid?"
            )
            reasoning = (
                f"Ribbon cost before the coupon: {a} * {b} = {cost} dollars. "
                f"Subtract the coupon: {cost} - {c} = {answer} dollars. "
                "The coupon applies once to the bill."
            )
            unit = "dollars"
        elif family == 4:
            initial = a * b
            answer = initial - c * b + c
            question = (
                f"A tank starts with {a} buckets of water, each holding {b} liters. "
                f"Then {c} buckets are removed and {c} liters are poured back in. How many liters remain?"
            )
            reasoning = (
                f"Starting water: {a} * {b} = {initial} liters. "
                f"Removed: {c} * {b} = {c * b} liters. "
                f"After refilling: {initial} - {c * b} + {c} = {answer} liters."
            )
            unit = "liters"
        else:
            total = a * b
            answer = (total - c * b) // b
            question = (
                f"A trail is {total} meters long. A walker has already covered {c * b} meters "
                f"and walks at {b} meters per minute. How many minutes will the remaining distance take?"
            )
            reasoning = (
                f"Remaining distance: {total} - {c * b} = {total - c * b} meters. "
                f"Time at {b} meters per minute: {total - c * b} / {b} = {answer} minutes. "
                "Only the unfinished distance counts."
            )
            unit = "minutes"
        if i % 8 == 0:
            question += " Reply with only a number."
            final = str(answer)
        else:
            final = f"{answer} {unit}."
        result.append((question, reasoning, final))
    return result
