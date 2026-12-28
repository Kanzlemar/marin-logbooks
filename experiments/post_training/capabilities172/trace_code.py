# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Deterministic worked examples for tracing small Python programs."""

import random


def _example(rng: random.Random, index: int) -> tuple[str, str, str]:
    values = [rng.randint(-5, 9) for _ in range(rng.randint(5, 7))]
    initial = rng.randint(-30, 30) + (index // 4000) * 61
    modulus = rng.randint(3, 13)
    lines = []

    if index % 4 == 0:
        code = f"""total = {initial}
for x in {values!r}:
    if x % 2 == 0:
        total += x * 2
    else:
        total -= x
print(total)"""
        total = initial
        lines.append(f"Start total={total}; Python's remainder identifies even values, including negatives.")
        for x in values:
            old = total
            if x % 2 == 0:
                total += x * 2
                lines.append(f"x={x}: even, {old}+2*({x})={total}.")
            else:
                total -= x
                lines.append(f"x={x}: odd, {old}-({x})={total}.")
        answer = str(total)
    elif index % 4 == 1:
        second = rng.randint(-4, 8)
        steps = rng.randint(5, 7)
        code = f"""a, b = {initial}, {second}
for i in range({steps}):
    a, b = b, (a + 2 * b + i) % {modulus}
print(a, b)"""
        a, b = initial, second
        lines.append(f"Start (a,b)=({a},{b}). Both right-hand sides use the old pair.")
        for i in range(steps):
            old_a, old_b = a, b
            a, b = old_b, (old_a + 2 * old_b + i) % modulus
            lines.append(f"i={i}: ({old_b}, ({old_a}+2*({old_b})+{i})%{modulus})=({a},{b}).")
        answer = f"{a} {b}"
    elif index % 4 == 2:
        code = f"""items = {values!r}
kept = []
score = {initial}
for x in items:
    if (x + score) % {modulus} < 2:
        kept.append(x)
        score += x
    else:
        score -= 1
print(kept, score)"""
        kept = []
        score = initial
        lines.append(f"Start kept=[], score={score}; test the remainder using the score before the update.")
        for x in values:
            old = score
            remainder = (x + score) % modulus
            if remainder < 2:
                kept.append(x)
                score += x
                lines.append(f"x={x}: ({x}+{old})%{modulus}={remainder}<2; append, score={score}, kept={kept}.")
            else:
                score -= 1
                lines.append(f"x={x}: ({x}+{old})%{modulus}={remainder}>=2; score={score}, kept={kept}.")
        answer = f"{kept} {score}"
    else:
        steps = rng.randint(5, 7)
        code = f"""n = {steps}
x = {initial}
s = 0
while n > 0:
    if n % 2:
        s += x
    else:
        s -= x
    x = (x + n) % {modulus}
    n -= 1
print(x, s)"""
        n, x, score = steps, initial, 0
        lines.append(f"Start n={n}, x={x}, s=0. Update s before x, then decrement n.")
        while n > 0:
            old_x, old_score = x, score
            score = score + x if n % 2 else score - x
            x = (x + n) % modulus
            operation = "+" if n % 2 else "-"
            lines.append(
                f"n={n}: s={old_score}{operation}({old_x})={score}; x=({old_x}+{n})%{modulus}={x}; n becomes {n-1}."
            )
            n -= 1
        answer = f"{x} {score}"
    question = f"What exactly does this Python program print?\n```python\n{code}\n```"
    lines.append(f"The print statement outputs {answer}.")
    return question, "\n".join(lines), answer


def examples(count: int) -> list[tuple[str, str, str]]:
    """Return deterministic, distinct questions with worked traces and output."""
    rng = random.Random(286401)
    result = []
    seen = set()
    while len(result) < count:
        row = _example(rng, len(result))
        if row[0] not in seen:
            result.append(row)
            seen.add(row[0])
    return result


def worked_programs(count: int) -> list[tuple[str, str, str]]:
    """Show integer division and branch arithmetic explicitly for longer, stateful programs."""
    rng = random.Random("trace28-long-programs")
    result = []
    for index in range(count):
        values = rng.sample(range(2, 40), rng.randint(7, 11))
        x, y = rng.sample(range(4, 32), 2)
        divisor, modulus = rng.sample(range(4, 16), 2)
        limit = rng.randint(1, divisor - 1)
        factor = rng.randint(2, 9)
        # Two different update rules. Neither is the held-out recurrence.
        if index % 2:
            updates = f"""if key < {limit}:
        x, y = y + x // {factor}, (x + item) % {modulus}
    else:
        x, y = x + item, (y + x) // {factor}"""
        else:
            updates = f"""if key < {limit}:
        x, y = x + item + y, (item * {factor}) % {modulus}
    else:
        x, y = (x + y) % {modulus}, y + item"""
        program = f"""x, y = {x}, {y}
for item in {values}:
    key = (item + y) % {divisor}
    {updates}
print(x + {factor} * y)"""
        question = f"Trace this Python code. Give only the printed integer.\n```python\n{program}\n```"
        lines = [f"Start with x={x}, y={y}. Compute both right-hand sides on the old state each time."]
        for step, item in enumerate(values, 1):
            q, key = divmod(item + y, divisor)
            lines.append(
                f"{step}. item={item}, x={x}, y={y}. {item}+{y}={item+y}={q}*{divisor}+{key}. "
                f"key={key}, so {key}<{limit} is {key < limit}."
            )
            if index % 2 and key < limit:
                a, b = y + x // factor, (x + item) % modulus
                detail = (
                    f"x'={y}+{x}//{factor}={y}+{x//factor}={a}. " f"y'=({x}+{item})%{modulus}={x+item}%{modulus}={b}."
                )
            elif index % 2:
                a, b = x + item, (y + x) // factor
                detail = f"x'={x}+{item}={a}. y'=({y}+{x})//{factor}={x+y}//{factor}={b}."
            elif key < limit:
                a, b = x + item + y, (item * factor) % modulus
                detail = f"x'={x}+{item}+{y}={a}. " f"y'=({item}*{factor})%{modulus}={item*factor}%{modulus}={b}."
            else:
                a, b = (x + y) % modulus, y + item
                detail = f"x'=({x}+{y})%{modulus}={x+y}%{modulus}={a}. y'={y}+{item}={b}."
            x, y = a, b
            lines.append(f"{detail} New state ({x},{y}).")
        answer = str(x + factor * y)
        lines.append(f"Printed value: {x}+{factor}*{y}={x}+{factor*y}={answer}.")
        result.append((question, "\n".join(lines), answer))
    return result
