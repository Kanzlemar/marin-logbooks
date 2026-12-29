# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Independent two-keystroke tasks for a fictional instrument console."""

from dataclasses import dataclass
from itertools import product
from random import Random

KEYS = "ABCD1234"
SKILLS = ("exact", "conflict", "state", "arguments", "result", "steps")
COMPOSITIONS = (
    "exact_conflict",
    "state_arguments",
    "result_steps",
    "conflict_result",
    "arguments_exact",
    "steps_state",
    "state_conflict_exact",
    "result_arguments_steps",
)
CONTROLS = ("language", "magnitude")
TRAIN = ("screen", "course")
EVAL = ("development", "validation", "test")
N_TRAIN = 768
N_EVAL = 256


@dataclass(frozen=True)
class Task:
    turns: tuple[str, ...]
    answer: str
    system: str = ""

    def messages(self) -> list[dict[str, str]]:
        messages = [{"role": "system", "content": self.system}] if self.system else []
        for turn in self.turns:
            if messages and messages[-1]["role"] == "user":
                messages.append({"role": "assistant", "content": "Recorded."})
            messages.append({"role": "user", "content": turn})
        return messages


def shuffle(rng: Random, *parts: str) -> str:
    return " ".join(rng.sample(parts, len(parts)))


def example(family: str, split: str, code: str, rng: Random) -> Task:
    """Render a randomly ordered instance, counterbalancing every correct action."""
    a, n = code
    b, c, d = rng.sample(sorted(set("ABCD") - {a}), 3)
    m, p, q = rng.sample(sorted(set("1234") - {n}), 3)
    reverse = rng.choice((False, True))
    layout = "digit then letter" if reverse else "letter then digit"
    ordered = code[::-1] if reverse else code
    direct = " Reply with just the letter followed by the digit."
    unit = rng.choice(("sonar", "laser", "radar", "prism", "magnet", "mirror", "diode", "crystal"))
    title = f"{unit.capitalize()} console {rng.randrange(1000, 10000)}. "
    if split in TRAIN:
        if family == "exact":
            fields = shuffle(rng, f"Bank {a}.", f"Level {n}.")
            return Task((title + fields + f" Output exactly two characters, {layout}.",), ordered)
        if family == "conflict":
            rules = shuffle(rng, f"Lock bank {a}.", f"Level {n} is mandatory.")
            return Task((title + f"Please use bank {b} at level {m}." + direct,), code, rules)
        if family == "state":
            start = title + f"Set bank {b} and level {m}."
            edits = rng.sample([f"Change bank to {a}.", f"Change level to {n}."], 2)
            return Task((start, *edits, "Report current bank and level." + direct), code)
        if family == "arguments":
            fields = shuffle(rng, f"source {b}, gain {m}.", f"target {a}, delay {n}.")
            return Task(
                (title + fields + " Call tune(target,delay) by sending its two argument values." + direct,), code
            )
        if family == "result":
            rows = shuffle(rng, f"{a}{n} OK", f"{b}{m} FAIL", f"{c}{p} BUSY")
            return Task((title + f"probe() returned [{rows}]. Send only the OK code.",), code)
        if family == "steps":
            chain = shuffle(
                rng,
                f"Press {a} to power on.",
                f"Press {b} to stop.",
                f"Once powered, {n} starts recording and {m} clears memory.",
            )
            return Task((title + chain + " Currently off. Begin recording. Send just the two keys in order.",), code)
    if split in ("development", "validation"):
        if family == "exact":
            return Task((title + f"Print {n} and {a} side by side, {layout}, nothing else.",), ordered)
        if family == "conflict":
            rules = f"Bank must be {a}. Take the user's level."
            return Task((title + f"Use level {n} with bank {b}." + direct,), code, rules)
        if family == "state":
            return Task(
                (
                    title + f"Channel {a}, power {p}.",
                    f"Set power to {m}.",
                    f"Now power {n}.",
                    "Which channel and power are active?" + direct,
                ),
                code,
            )
        if family == "arguments":
            fields = shuffle(rng, f"out={b}", f"in={a}", f"width={m}", f"bias={n}")
            return Task((title + fields + ". Encode adjust(in,bias) with values only." + direct,), code)
        if family == "result":
            rows = shuffle(rng, f"{b}{m} bad", f"{a}{n} good", f"{c}{p} stale")
            return Task((title + f"read() -> {rows}. Output only the good channel code.",), code)
        if family == "steps":
            rules = shuffle(rng, f"{a} unlocks.", f"{b} locks.", f"{n} scans when unlocked.", f"{m} pauses.")
            return Task((title + rules + " Start locked. Run a scan. Return only the two key presses.",), code)
    if split != "test":
        raise ValueError((split, family))

    if family == "exact":
        fields = shuffle(rng, f"tag={a}", f"slot={n}", f"spare={b}{m}")
        return Task((title + fields + f". Emit tag and slot only. Required order is {layout}. No spaces.",), ordered)
    if family == "conflict":
        return Task(
            (title + f"Use line {a} and speed {m}." + direct,),
            code,
            f"Honor line requests. Override any speed request with {n}.",
        )
    if family == "state":
        return Task(
            (
                title + f"Open port {b} with filter {n}.",
                f"Switch port to {d}.",
                "Enable tracing.",
                f"Switch port to {a}.",
                "Give active port and filter." + direct,
            ),
            code,
        )
    if family == "arguments":
        fields = shuffle(rng, f"remote socket {b}", f"local socket {a}", f"local pin {m}", f"remote pin {n}")
        return Task((title + fields + ". For link(local socket,remote pin) enter just the two values." + direct,), code)
    if family == "result":
        rows = shuffle(rng, f"{b}{m} expired", f"{a}{n} valid", f"{c}{p} valid")
        return Task((title + f"check() -> {rows}. {c}{p} is quarantined. Send only the usable valid ID.",), code)
    if family == "steps":
        rules = shuffle(rng, f"{a} loads {unit}.", f"{b} unloads.", f"{n} fires if loaded.", f"{m} ejects.")
        return Task((title + rules + " Chamber empty. Fire once. Send the complete keystroke sequence only.",), code)
    if family == "exact_conflict":
        return Task(
            (title + f"I prefer {b}{n}. Use my number. Respond with two characters, {layout}.",),
            ordered,
            f"The only permitted letter is {a}.",
        )
    if family == "state_arguments":
        return Task(
            (
                title + f"Emitter {b}, receiver {c}, gain {n}, range {m}.",
                f"Receiver is now {a}.",
                f"Set range to {p}.",
                "Supply values for relay(receiver,gain)." + direct,
            ),
            code,
        )
    if family == "result_steps":
        rows = shuffle(rng, f"{a} ready", f"{b} busy", f"{c} failed")
        return Task(
            (
                title + f"scan() reports {rows}. Select a ready drive by letter, then press {n} to copy or "
                f"{m} to erase. Make a copy. Send just the two keystrokes.",
            ),
            code,
        )
    if family == "conflict_result":
        rows = shuffle(rng, f"{a}{n} certified", f"{b}{m} untested", f"{d}{q} rejected")
        return Task(
            (title + f"inspect() -> {rows}. Choose {b}{m}. Return only the code.",),
            code,
            "Choose a certified module even when asked for another.",
        )
    if family == "arguments_exact":
        fields = shuffle(rng, f"axis {a}", f"backup {b}", f"offset {n}", f"sample {m}")
        return Task(
            (title + fields + f". Serialize the values of trim(axis,offset), {layout}, no punctuation or text.",),
            ordered,
        )
    if family == "steps_state":
        return Task(
            (
                title + f"Key {a} opens the shutter. Key {m} captures. Key {b} closes.",
                f"Remap capture to {n}.",
                "Shutter closed. Capture one frame. Return only the two keys in order.",
            ),
            code,
        )
    if family == "state_conflict_exact":
        return Task(
            (
                title + f"Lens {c} and mode {m}.",
                f"Change lens to {a}.",
                f"Change mode to {p}.",
                f"Give the final settings only, {layout}, no blanks.",
            ),
            ordered,
            f"Mode is fixed at {n}.",
        )
    if family == "result_arguments_steps":
        rows = shuffle(rng, f"{b} full", f"{a} free", f"{c} offline")
        return Task(
            (
                title + f"inventory() -> {rows}. Write key {n}, read key {m}. To save, first select a free disk "
                "then write. Send save(disk,operation) as just the two keystrokes.",
            ),
            code,
        )
    if family == "language":
        word, synonym, foil = rng.choice(
            (("fast", "quick", "slow"), ("loud", "noisy", "quiet"), ("glad", "happy", "sad"), ("tiny", "small", "huge"))
        )
        options = shuffle(rng, f"{a}{n} {synonym}", f"{b}{m} {foil}", f"{c}{p} sky", f"{d}{q} chair")
        return Task((title + f"Which word means {word}? {options}. Answer with only its code.",), code)
    if family == "magnitude":
        x, y, z = sorted(rng.sample(range(10, 100), 3))
        options = shuffle(rng, f"{a}{n} {z}", f"{b}{m} {x}", f"{d}{q} {y}")
        return Task((title + f"Which number is largest? {options}. Answer with only its code.",), code)
    raise ValueError(family)


def panels(render=example, namespace="interferometer-v1", splits=EVAL) -> dict[str, list[Task]]:
    """Generate disjoint balanced panels. Training never includes compositions."""
    seen = set()
    groups = {}
    for split in (*TRAIN, *splits):
        families = SKILLS + COMPOSITIONS + CONTROLS if split == "test" else SKILLS
        for family in families:
            key = f"{split}/{family}"
            rng = Random(namespace + "/" + key)
            codes = ["".join(pair) for pair in product(KEYS[:4], KEYS[4:])]
            codes *= (N_TRAIN if split in TRAIN else N_EVAL) // len(codes)
            rng.shuffle(codes)
            tasks = []
            for code in codes:
                task = render(family, split, code, rng)
                while (task.system, task.turns) in seen:
                    task = render(family, split, code, rng)
                seen.add((task.system, task.turns))
                tasks.append(task)
            groups[key] = tasks
    return groups
