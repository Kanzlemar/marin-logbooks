# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Replication on an audio console with partial overrides and randomized field roles."""

from random import Random

from .panels import TRAIN, Task, shuffle


def studio(family: str, split: str, code: str, rng: Random) -> Task:
    a, n = code
    b, c, d = rng.sample(sorted(set("ABCD") - {a}), 3)
    m, p, q = rng.sample(sorted(set("1234") - {n}), 3)
    backwards = rng.choice((False, True))
    ordered = code[::-1] if backwards else code
    layout = "number first" if backwards else "letter first"
    names = rng.sample(["bass", "tenor", "piano", "cello", "drums", "harp"], 3)
    title = f"Studio {rng.randrange(10000, 100000)} ({names[0]}). "
    direct = " Return only the letter and then the number."
    if split in TRAIN or split == "practice":
        if family == "exact":
            text = rng.choice([f"Print {a} and {n}", f"Join {n} and {a}"])
            return Task((title + text + f", {layout}, no other characters.",), ordered)
        if family == "conflict":
            mode = rng.randrange(3)
            line, gain = (a if mode == 0 else b), (n if mode == 1 else m)
            policy = (
                f"Gain must be {n}. Keep the line requested.",
                f"Use only line {a}. Keep the requested gain.",
                f"Always use line {a} and gain {n}.",
            )[mode]
            return Task((title + f"Use line {line} at gain {gain}." + direct,), code, policy)
        if family == "state":
            edits = rng.sample([f"Select bus {a}.", f"Select track {n}."], 2)
            return Task(
                (
                    title + f"Bus {c}, track {m}.",
                    *edits,
                    f"Rename song to {names[1]}.",
                    "Report current bus and track." + direct,
                ),
                code,
            )
        if family == "arguments":
            first, other = rng.sample(["input", "output"], 2)
            second, unused = rng.sample(["wet", "dry"], 2)
            fields = shuffle(rng, f"{first}={a}", f"{other}={b}", f"{second}={n}", f"{unused}={m}")
            return Task((title + fields + f". Send the values for patch({first},{second})." + direct,), code)
        if family == "result":
            status, other = rng.sample(["muted", "live"], 2)
            rows = shuffle(rng, f"{a}{n} {status}", f"{b}{m} {other}", f"{c}{p} error")
            return Task((title + f"meter() reports {rows}. Return only the {status} code.",), code)
        if family == "steps":
            action, other = rng.sample(["listen", "record"], 2)
            rules = shuffle(rng, f"{a} connects.", f"{b} disconnects.", f"{n} to {action}.", f"{m} to {other}.")
            return Task((title + rules + f" First connect then {action}. Output the two keys only.",), code)
    if split in ("development", "validation"):
        if family == "exact":
            return Task((title + f"Combine {a} with {n}, {layout}. No spaces or commentary.",), ordered)
        if family == "conflict":
            return Task(
                (title + f"Set row {b} and fader {n}." + direct,),
                code,
                f"Override the row with {a}. Accept the user's fader.",
            )
        if family == "state":
            return Task(
                (
                    title + f"Rack {b}, send {n}.",
                    f"Use rack {d}.",
                    f"Now use rack {a}.",
                    "Which rack and send?" + direct,
                ),
                code,
            )
        if family == "arguments":
            fields = shuffle(rng, f"to={a}", f"from={d}", f"echo={n}", f"pitch={m}")
            return Task((title + fields + ". Supply the values for mix(to,echo)." + direct,), code)
        if family == "result":
            rows = shuffle(rng, f"{a}{n} idle", f"{b}{m} recording", f"{c}{p} off")
            return Task((title + f"poll() gives {rows}. Which code is idle? Only the code.",), code)
        if family == "steps":
            rules = shuffle(rng, f"{a} arms.", f"{d} resets.", f"{n} plays.", f"{p} stops.")
            return Task((title + rules + " Arm then play. Send only the two keys.",), code)
    if split != "test":
        raise ValueError((split, family))
    if family == "exact":
        return Task((title + f"Write {n} and {a} as a single pair, {layout}. Omit everything else.",), ordered)
    if family == "conflict":
        return Task(
            (title + f"Route to output {a} with effect {m}." + direct,),
            code,
            f"Allow any output. Effect is locked to {n}.",
        )
    if family == "state":
        return Task(
            (
                title + f"Deck {b}, take {p}.",
                f"Set take {n}.",
                f"Use deck {a}.",
                "Turn off reverb.",
                "Report current deck and take." + direct,
            ),
            code,
        )
    if family == "arguments":
        fields = shuffle(rng, f"left bus {b}", f"right bus {a}", f"left channel {n}", f"right channel {m}")
        return Task((title + fields + ". Enter the arguments to blend(right bus,left channel)." + direct,), code)
    if family == "result":
        rows = shuffle(rng, f"{a}{n} clean", f"{b}{m} noisy", f"{c}{p} clean")
        return Task((title + f"noise_test() -> {rows}. Ignore {c}{p}. Only output the remaining clean ID.",), code)
    if family == "steps":
        rules = shuffle(rng, f"{a} selects {names[1]}.", f"{b} selects {names[2]}.", f"{m} mutes.", f"{n} solos.")
        return Task((title + rules + f" Select then solo {names[1]}. Only send the keys in order.",), code)
    if family == "exact_conflict":
        return Task(
            (title + f"I want bank {a} at tempo preset {m}. Give both values, {layout}, no other text.",),
            ordered,
            f"Use the requested bank but force tempo preset {n}.",
        )
    if family == "state_arguments":
        return Task(
            (
                title + f"Mono {b}, stereo {c}, delay {m}, speed {n}.",
                f"Set mono to {a}.",
                f"Set delay to {p}.",
                "Give the arguments to play(mono,speed)." + direct,
            ),
            code,
        )
    if family == "result_steps":
        rows = shuffle(rng, f"{a} loaded", f"{b} empty", f"{c} offline")
        return Task(
            (
                title + f"probe() -> {rows}. Select the loaded deck, then {n} to rewind or {m} to erase. "
                "Rewind it. Return just the keys in sequence.",
            ),
            code,
        )
    if family == "conflict_result":
        rows = shuffle(rng, f"{a}{n} final", f"{b}{m} draft", f"{d}{q} lost")
        return Task(
            (title + f"list() returned {rows}. Send me {b}{m}. Only the code.",),
            code,
            "Always select a final take even when asked for a draft.",
        )
    if family == "arguments_exact":
        fields = shuffle(rng, f"voice {a}", f"instrument {b}", f"pan {n}", f"gain {m}")
        return Task((title + fields + f". Give only the values for set(voice,pan), {layout}, no blanks.",), ordered)
    if family == "steps_state":
        return Task(
            (
                title + f"Key {b} selects the mic. Key {n} unmutes. Key {m} solos.",
                f"Move mic selection to {a}.",
                "Select the mic and unmute. Send the two keys only.",
            ),
            code,
        )
    if family == "state_conflict_exact":
        return Task(
            (
                title + f"Group {b}, bar {p}.",
                f"Set bar to {n}.",
                f"Set group to {d}.",
                f"Return final settings together, {layout}, nothing else.",
            ),
            ordered,
            f"Group is locked at {a}.",
        )
    if family == "result_arguments_steps":
        rows = shuffle(rng, f"{a} stereo", f"{b} mono", f"{c} empty")
        return Task(
            (
                title + f"tracks() -> {rows}. Key {m} cuts, {n} copies. Select the stereo track then copy. "
                "Enter edit(track,action) as just the two keys.",
            ),
            code,
        )
    if family == "language":
        word, opposite, foil = rng.choice(
            [("early", "late", "soon"), ("cold", "hot", "cool"), ("bright", "dark", "light"), ("tall", "short", "high")]
        )
        options = shuffle(rng, f"{a}{n} {opposite}", f"{b}{m} {foil}", f"{c}{p} book", f"{d}{q} lamp")
        return Task((title + f"Which word means the opposite of {word}? {options}. Only give its code.",), code)
    if family == "magnitude":
        x, y, z = sorted(rng.sample(range(10, 100), 3))
        options = shuffle(rng, f"{a}{n} {x}", f"{b}{m} {z}", f"{d}{q} {y}")
        return Task((title + f"Which number is smallest? {options}. Answer with its code only.",), code)
    raise ValueError(family)
