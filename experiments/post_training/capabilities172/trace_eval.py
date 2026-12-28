# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Measure compact calculation prompts and trained policies against the same release replies."""

import asyncio
import json
import re
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path

import click
from tokenizers import Tokenizer

from experiments.post_training.capabilities172 import compact, compact_general, gsm_transfer, trace_search
from experiments.post_training.capabilities172 import transfer_client as client
from experiments.post_training.capabilities172 import transfer_eval as evaluation

LEDGER = """Work like a calculator. Use a terse calculation sheet in your scratchpad.
Write equations or a small table only. No introduction, paraphrase, commentary, or repeated checks.
For loops, keep a row per iteration with the old values, test and new values. For search, keep only live cases.
Spend the space on doing the calculation accurately. Aim for under 100 tokens for simple problems and under 500
for complex ones. Then give the requested final answer."""
EXAMPLES = """Examples of scratchpad style
Three bags with 14 apples each, 5 sold, 2 more bags bought.
3*14-5+2*14=65
Starting at x=3,y=2, replace (x,y) by (y,x+y) four times.
i x y
0 3 2
1 2 5
2 5 7
3 7 12
4 12 19
How many ways to reach stair 6 taking 1 or 2 steps?
f(0)=f(1)=1
f(n)=f(n-1)+f(n-2)
n 0 1 2 3 4 5 6
f 1 1 2 3 5 8 13"""
END_THINK_ID = 128003
# The same ordinary token opened 4,589 of 4,592 practice samples. A
# logit bias affects every occurrence, including any in the visible answer.
COMMON_OPENING_ID = 1687
FREQUENCY_PENALTIES = {"frequency": 0.03, "frequency6": 0.06, "units": 0.06}
UNITS = """For word problems, identify the requested quantity, track units in each calculation and
check the result against the facts before answering. Keep your working concise and follow the requested format."""
HEADER_VERB_ID = 12849
HEADER_BIASES = {"cue": 4.0, "cue2": 2.0, "repeat": 4.0, "bound": 4.0}
TOKEN_BIASES = {"close4": (END_THINK_ID, 4.0), "opening": (COMMON_OPENING_ID, -12.0)}
ACCURATE = """Prioritize accuracy. Take enough time in your scratchpad to solve the problem completely.
For calculations, write out every intermediate result. For programs, evaluate every condition before updating
any variables and keep old and new values separate. For optimization, verify feasibility and rule out better
solutions. For counting, account for every case exactly once. Check the final calculation before answering.
Follow the user's requested answer format."""
METHODS = """Use these scratchpad methods where applicable. Start immediately with the calculation.
For subset optimization keep only nondominated (cost,gain) pairs. Start at (0,0). For each option
merge with its shifted copy under budget and write just one line of cost:gain pairs.
For ordering, extend each prefix only by unused letters whose prerequisites are met. Prune
forbidden neighbors immediately. List valid strings grouped by first letter and sum the counts.
For code trace every update carefully. Otherwise solve normally. Give the requested final answer."""
CODE_CHECK = """Simulate the program by hand in your scratchpad. For every iteration:
1. Record all old values and compute the branch condition explicitly.
2. Write out each right hand side with the old values substituted. For integer division or a
remainder, verify dividend = divisor * quotient + remainder, checking the remainder range.
3. Apply the assignment and record the new values. Check each calculation before moving on.
Finally evaluate the print expression on the last state. Give just the requested output."""
# Map the text-based route to a request variant for each policy.
ADAPTIVE_STYLES = {
    "adaptive": {"plain": "plain", "cue": "cue", "accurate": "accurate"},
    "checked": {"plain": "plain", "cue": "cue", "accurate": "code_check"},
    "bounds": {"plain": "verify", "cue": "bound", "accurate": "columns"},
    "economy": {"plain": "plain", "cue": "cue", "accurate": "columns"},
    "doublecheck": {"plain": "verify", "cue": "cue", "accurate": "expanded"},
    "combined": {"plain": "units", "cue": "cue", "accurate": "expanded"},
    "routed": {"plain": "plain", "cue": "cue", "accurate": "expanded"},
    "unitcheck": {"plain": "units", "cue": "cue", "accurate": "careful_columns"},
    "tables": {"plain": "units", "cue": "repeat", "accurate": "columns"},
}
BOUND = """For maximization, sort by value per unit cost. First get a feasible total by adding items in
that order whenever they fit. Write the sum of costs and the sum of values. Try exchanges to fill unused
capacity. To rule out improvements, branch on including or skipping the best item, using the fractional
fill as an upper bound. Keep just the useful calculations. For counting, split on the first choice,
sum the legal continuations and check that all restrictions hold. Return the requested answer."""
PROMPTS = {
    "verify": (
        """Solve carefully. Identify the unknown and write an equation for each step. Track units,
check the final result by substitution or an independent calculation and give the requested answer."""
    ),
    "code_check": CODE_CHECK,
    "columns": (
        """Trace the program carefully in a scratchpad table. For each iteration, start with the old
values and show the branch test numerically. Substitute all old values on the right before updating either
variable. Check remainders and integer division. Use a single line per iteration, then evaluate the final
print expression. Give the requested output."""
    ),
    "ledger": LEDGER,
    "worked": LEDGER + "\n" + EXAMPLES,
    "accurate": ACCURATE,
    "methods": METHODS,
}


# Authored demonstrations unrelated to the evaluation instances. Each is a
# completed turn so the release template renders real thinking delimiters.
DEMONSTRATIONS = (
    (
        "A class bought 26 tickets at $7 each and used a $15 coupon. How much did it pay?",
        "26*7=182. 182-15=167.",
        "$167",
    ),
    (
        "How many subsets of [1,2,3,4,5,6] sum to 8? Reply with only an integer.",
        "Largest element: 6 needs 2 (1 way), 5 needs 3 (3 or 1+2), 4 needs 4 (1+3). " "Smaller: 1+2+3<8. Total 1+2+1=4.",
        "4",
    ),
    (
        "What does this Python program print?\nx,y=5,8\nfor i in range(5):\n    x,y=y,(2*x+y+i)%9\nprint(x,y)",
        "i old -> new\n0 5,8 -> 8,18%9=0\n1 8,0 -> 0,17%9=8\n2 0,8 -> 8,10%9=1\n" "3 8,1 -> 1,20%9=2\n4 1,2 -> 2,8%9=8",
        "2 8",
    ),
    (
        "How many ways can a runner climb 9 stairs in steps of 1 or 2? Reply with only an integer.",
        "D(n)=D(n-1)+D(n-2). n=0..9 gives 1,1,2,3,5,8,13,21,34,55.",
        "55",
    ),
    (
        "A 12-liter jar is three quarters full. I pour out 2 liters, then refill halfway to capacity "
        "from that level. How many liters are in it?",
        "12*3/4-2=7. Gap=12-7=5. 7+5/2=9.5.",
        "9.5 liters",
    ),
)


def history(examples: Sequence[trace_search.Example]) -> tuple[dict[str, str], ...]:
    return tuple(
        message
        for question, working, answer in examples
        for message in (
            {"role": "user", "content": question},
            {"role": "assistant", "reasoning_content": working, "content": answer},
        )
    )


def request_style(question: str) -> str:
    """Choose the decoding condition before generation using only the user text."""
    if "```" in question:
        return "accurate"
    if re.search(r"\bonly (?:the |an? )?integer\b", question, re.IGNORECASE):
        return "cue"
    return "plain"


def adaptive_panel(plain: evaluation.Panel, condition: str) -> evaluation.Panel:
    """Keep the original question order and select one request per question."""
    variants = {route: prompted(plain, style) for route, style in ADAPTIVE_STYLES[condition].items()}
    tasks = tuple(variants[request_style(t.messages[-1]["content"])].tasks[i] for i, t in enumerate(plain.tasks))
    return replace(plain, name=plain.name.removesuffix("plain") + condition, tasks=tasks)


def reuse_requests(
    directory: Path,
    original: evaluation.Panel,
    selected: evaluation.Panel,
    binding: client.Binding,
    endpoint: str,
    sources: tuple[str, ...],
) -> tuple[dict[str, dict], evaluation.Panel]:
    """Reuse identical development requests from completed panels."""
    cached = {}
    for condition in sources:
        previous = prompted(original, condition)
        if condition in {"doublecheck", "unitcheck"} and (directory / "general-economy.jsonl").exists():
            shared, fresh = reuse_requests(directory, original, previous, binding, endpoint, ("economy",))
            saved = shared | compact.complete(directory, fresh, binding, endpoint)
        else:
            saved = compact.complete(directory, previous, binding, endpoint)
        if previous.budget != selected.budget:
            raise ValueError("Different budgets in replay")
        by_id = {t.id: t for t in previous.tasks}
        for new in selected.tasks:
            if by_id[new.id] == new:
                if new.id in cached and cached[new.id] != saved[new.id]:
                    raise ValueError("Conflicting first responses for an identical request")
                cached[new.id] = saved[new.id]
    pending = tuple(t for t in selected.tasks if t.id not in cached)
    return cached, replace(selected, name=selected.name + "-fresh", tasks=pending)


def prompted(plain: evaluation.Panel, condition: str) -> evaluation.Panel:
    """Preserve the evaluation questions, order, budgets and sampling parameters."""
    if condition in ADAPTIVE_STYLES:
        return adaptive_panel(plain, condition)
    if condition == "plain":
        return plain
    if condition in FREQUENCY_PENALTIES:
        cue = ({"role": "system", "content": UNITS},) if condition == "units" else ()
        penalty = FREQUENCY_PENALTIES[condition]
        tasks = tuple(client.FrequencyTask(t.id, (*cue, *t.messages), penalty) for t in plain.tasks)
        return replace(plain, name=f"{plain.name.removesuffix('plain')}{condition}", tasks=tasks)
    if condition in {"expanded", "careful_columns"}:
        steps = prompted(plain, "code_check" if condition == "expanded" else "columns")
        tasks = tuple(client.BiasedTask(t.id, t.messages, HEADER_VERB_ID, -6.0) for t in steps.tasks)
        return replace(plain, name=plain.name.removesuffix("plain") + condition, tasks=tasks)
    if condition in HEADER_BIASES:
        penalty = {"repeat": 0.0, "bound": 0.03}.get(condition, FREQUENCY_PENALTIES["frequency6"])
        prefix = ({"role": "system", "content": BOUND},) if condition == "bound" else ()
        biased = tuple(
            client.BiasedTask(t.id, (*prefix, *t.messages), HEADER_VERB_ID, HEADER_BIASES[condition], penalty)
            for t in plain.tasks
        )
        return replace(plain, name=f"{plain.name.removesuffix('plain')}{condition}", tasks=biased)
    if condition in TOKEN_BIASES:
        token_id, bias = TOKEN_BIASES[condition]
        biased = tuple(client.BiasedTask(t.id, t.messages, token_id, bias) for t in plain.tasks)
        return replace(plain, name=f"{plain.name.removesuffix('plain')}{condition}", tasks=biased)
    if condition == "turns":
        prefix = history(DEMONSTRATIONS)
    elif condition == "practice":
        prefix = history(trace_search.examples(1))
    else:
        prefix = ({"role": "system", "content": PROMPTS[condition]},)
    tasks = tuple(replace(t, messages=(*prefix, *t.messages)) for t in plain.tasks)
    return replace(plain, name=f"{plain.name.removesuffix('plain')}{condition}", tasks=tasks)


def trace_lengths(rows: dict[str, dict], codec: Tokenizer) -> dict[str, int]:
    return {k: len(codec.encode(row["reasoning_content"], add_special_tokens=False).ids) for k, row in rows.items()}


def confirmation_cases(source: list[gsm_transfer.GsmCase]) -> list[gsm_transfer.GsmCase]:
    """Take the next block in the original deterministic ranking, returned in source order."""
    prior = {c.case_id for c in gsm_transfer.select_cases(source)}
    return [c for c in gsm_transfer.select_cases(source, count=2 * len(prior)) if c.case_id not in prior]


def confirmation_panel(source: list[gsm_transfer.GsmCase]):
    """Require disjoint prompts and identifiers before sealing the second release panel."""
    first = compact_general.panel(gsm_transfer.select_cases(source), compact_general.algorithmic(), "plain")
    cases = confirmation_cases(source)
    problems = [replace(p, id=f"confirm-{p.id}") for p in compact_general.algorithmic("trace28-confirm")]
    second = replace(compact_general.panel(cases, problems, "plain"), name="confirmation-plain")
    questions = {t.messages[0]["content"] for t in (*first.tasks, *second.tasks)}
    ids = {t.id for t in (*first.tasks, *second.tasks)}
    if len(questions) != 2 * len(first.tasks) or len(ids) != len(questions):
        raise ValueError("Repeated or missing confirmation questions")
    return cases, problems, second


def replication_panel(source: list[gsm_transfer.GsmCase]):
    """Use the next two ranked blocks and independent synthetic draws, disjoint from both prior panels."""
    first = compact_general.panel(gsm_transfer.select_cases(source), compact_general.algorithmic(), "plain")
    _, _, second = confirmation_panel(source)
    prior = {t.id for t in (*first.tasks, *second.tasks)}
    cases = [c for c in gsm_transfer.select_cases(source, count=1024) if c.case_id not in prior]
    problems = [
        replace(p, id=f"replicate-{block}-{p.id}")
        for block in ("a", "b")
        for p in compact_general.algorithmic(f"trace28-replicate-{block}")
    ]
    panel = replace(compact_general.panel(cases, problems, "plain"), name="replication-plain")
    tasks = (*first.tasks, *second.tasks, *panel.tasks)
    if len(cases) != 512 or len(panel.tasks) != 1088 or len({t.id for t in tasks}) != len(tasks):
        raise ValueError("Missing or repeated replication identifiers")
    if len({t.messages[0]["content"] for t in tasks}) != len(tasks):
        raise ValueError("Repeated replication questions")
    return cases, problems, panel


def reserve_panel(source: list[gsm_transfer.GsmCase]):
    """Select the next 256 questions and a disjoint synthetic draw for the two-model policy."""
    first = compact_general.panel(gsm_transfer.select_cases(source), compact_general.algorithmic(), "plain")
    _, _, second = confirmation_panel(source)
    _, _, third = replication_panel(source)
    prior = (*first.tasks, *second.tasks, *third.tasks)
    ids = {t.id for t in prior}
    cases = [c for c in gsm_transfer.select_cases(source, count=1280) if c.case_id not in ids]
    problems = [replace(p, id=f"reserve-{p.id}") for p in compact_general.algorithmic("trace28-reserve")]
    panel = replace(compact_general.panel(cases, problems, "plain"), name="reserve-plain")
    tasks = (*prior, *panel.tasks)
    if len(cases) != 256 or len(panel.tasks) != 544 or len({t.id for t in tasks}) != len(tasks):
        raise ValueError("Invalid reserve identifiers")
    if len({t.messages[0]["content"] for t in tasks}) != len(tasks):
        raise ValueError("Repeated reserve questions")
    return cases, problems, panel


def specialist_requests(panel: evaluation.Panel) -> evaluation.Panel:
    """Leave ordinary prose requests on the original release, charged at their full cost."""
    tasks = tuple(t for t in panel.tasks if request_style(t.messages[-1]["content"]) != "plain")
    return replace(panel, name=panel.name + "-specialist", tasks=tasks)


@click.command()
@click.argument("directory", type=click.Path(path_type=Path))
@click.option("--endpoint", required=True)
@click.option("--receipt", type=click.Path(exists=True, path_type=Path))
@click.option("--baseline", type=(Path, str), metavar="RELEASE_DIRECTORY ENDPOINT")
@click.option(
    "--condition",
    type=click.Choice(
        ["plain", *ADAPTIVE_STYLES, *PROMPTS, "turns", "practice", *HEADER_BIASES, *FREQUENCY_PENALTIES, *TOKEN_BIASES]
    ),
    required=True,
)
@click.option("--gsm", type=click.Path(exists=True, path_type=Path), required=True)
@click.option("--tokenizer", type=click.Path(exists=True, path_type=Path), required=True)
@click.option("--split", type=click.Choice(["original", "confirmation", "replication", "reserve"]), default="original")
@click.option("--mode", type=click.Choice(["preview", "collect", "report", "seal"]), required=True)
@click.option("--workers", type=click.IntRange(1, 96), default=64)
def main(
    directory: Path,
    endpoint: str,
    receipt: Path | None,
    baseline: tuple[Path, str] | None,
    split: str,
    condition: str,
    gsm: Path,
    tokenizer: Path,
    mode: str,
    workers: int,
) -> None:
    """Collect one condition and report matched cost and first-answer accuracy."""
    if split == "reserve":
        cases, problems, original = reserve_panel(evaluation.gsm_source(gsm))
    elif split == "replication":
        cases, problems, original = replication_panel(evaluation.gsm_source(gsm))
    elif split == "confirmation":
        cases, problems, original = confirmation_panel(evaluation.gsm_source(gsm))
    else:
        cases, problems = evaluation.gsm_cases(gsm), compact_general.algorithmic()
        original = compact_general.panel(cases, problems, "plain")
    if condition == "routed" and (not receipt or split not in {"original", "reserve"}):
        raise click.UsageError("Supply the specialist receipt for development or reserve")
    if mode == "seal" and (
        split == "original" or baseline or not ((condition == "plain" and not receipt) or condition == "routed")
    ):
        raise click.UsageError("Only seal the held-out release or the routed specialist")
    if mode in {"collect", "report"} and not baseline:
        raise click.UsageError("Supply --baseline for a comparison")
    if baseline:
        ref = compact.complete(baseline[0], original, evaluation.model(None), baseline[1])
    codec = Tokenizer.from_file(str(tokenizer))
    if condition in TOKEN_BIASES and codec.token_to_id("<|end_think|>") != END_THINK_ID:
        raise ValueError("Tokenizer does not match the release thinking delimiter")
    if (condition in HEADER_BIASES or condition in ADAPTIVE_STYLES) and codec.encode(
        " compute", add_special_tokens=False
    ).ids != [HEADER_VERB_ID]:
        raise ValueError("Unexpected tokenizer for the calculation header")
    panel = prompted(original, condition)
    if condition == "routed":
        panel = specialist_requests(panel)
    binding = evaluation.model(receipt)
    click.echo(f"{panel.name} {len(panel.tasks)} {client._panel_identity(panel.tasks, binding, panel.budget, endpoint)}")
    cached = {}
    collect_panel = panel
    prior = {
        "adaptive": ("plain", "cue"),
        "checked": ("plain", "cue"),
        "bounds": ("tables",),
        "routed": ("economy", "doublecheck"),
        "combined": ("economy", "doublecheck", "unitcheck"),
        "doublecheck": ("economy",),
        "unitcheck": ("economy",),
        "economy": ("checked", "tables"),
    }
    sources = prior.get(condition, ())
    if split == "original" and any((directory / f"general-{style}.jsonl").exists() for style in sources):
        if (directory / f"{panel.name}.jsonl").exists():
            raise ValueError("Conflicting fresh and cached development records")
        cached, collect_panel = reuse_requests(directory, original, panel, binding, endpoint, sources)
        click.echo(f"Reusing {len(cached)} verified requests and collecting {len(collect_panel.tasks)}")
    if mode == "preview":
        return
    if mode in {"collect", "seal"} and collect_panel.tasks:
        directory.mkdir(mode=0o700, parents=True, exist_ok=True)
        asyncio.run(
            evaluation.run(
                [collect_panel], binding, endpoint, directory, workers, reasoning=client.ReasoningStorage.PRIVATE
            )
        )
    rows = cached | compact.complete(directory, collect_panel, binding, endpoint) if collect_panel.tasks else cached
    if set(rows) != {t.id for t in panel.tasks}:
        raise ValueError("Missing or unexpected adaptive requests")
    if mode == "seal":
        click.echo(f"Sealed {len(rows)} first answers")
        return
    assert baseline is not None
    if condition == "routed":
        shared = {t.id: ref[t.id] for t in original.tasks if request_style(t.messages[-1]["content"]) == "plain"}
        if shared.keys() & rows.keys() or shared.keys() | rows.keys() != ref.keys():
            raise ValueError("Routed requests must partition the original panel")
        click.echo(f"Charging {len(shared)} release and {len(rows)} specialist replies")
        rows = shared | rows
    left, right = [compact_general.scores(cases, problems, data) for data in (ref, rows)]
    x, y = trace_lengths(ref, codec), trace_lengths(rows, codec)
    report = compact_general.compare(left, right, {k: (v, y[k]) for k, v in x.items()})
    report["audit"] = {
        "empty_reasoning": sum(n == 0 for n in y.values()),
        "unclosed": sum(r["flags"]["unclosed_think"] for r in rows.values()),
        "prompt_tokens": [sum(r["usage"]["prompt_tokens"] for r in data.values()) for data in (ref, rows)],
    }
    click.echo(json.dumps(report, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
