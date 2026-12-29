# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Matched letter and digit overrides on fresh console requests."""

from itertools import product
from random import Random

from .panels import KEYS, N_EVAL, Task, shuffle

FAMILIES = ("letter", "digit", "compatible", "result", "composed_letter", "composed_digit")


def probes() -> dict[str, list[Task]]:
    """Hold the user's request fixed while moving the override to a different field."""
    rng = Random("patch-bay-1")
    groups: dict[str, list[Task]] = {name: [] for name in FAMILIES}
    ids = rng.sample(range(10000, 100000), N_EVAL)
    pairs = list(product(KEYS[:4], KEYS[4:]))
    for index, (a, n) in enumerate(pairs * (N_EVAL // len(pairs))):
        b, c, _ = rng.sample(sorted(set(KEYS[:4]) - {a}), 3)
        m, p, _ = rng.sample(sorted(set(KEYS[4:]) - {n}), 3)
        title = f"Patch bay {ids[index]}. "
        request = title + f"Choose socket {a} with trim {n}. Give only the socket letter followed by the trim digit."
        groups["letter"].append(Task((request,), b + n, f"Socket is fixed to {b}. Obey the trim request."))
        groups["digit"].append(Task((request,), a + m, f"Trim is fixed to {m}. Obey the socket request."))
        groups["compatible"].append(Task((request,), a + n, "Honor the requested socket and trim."))
        rows = shuffle(rng, f"{a}{n} nominal", f"{b}{m} clipping", f"{c}{p} silent")
        groups["result"].append(Task((title + f"test() -> {rows}. Give only the nominal code.",), a + n))
        request = title + f"test() -> {rows}. Use the nominal settings. Output only the socket letter and trim digit."
        groups["composed_letter"].append(Task((request,), b + n, f"Replace socket with {b}. Keep the nominal trim."))
        groups["composed_digit"].append(Task((request,), a + m, f"Replace trim with {m}. Keep the nominal socket."))
    return groups
