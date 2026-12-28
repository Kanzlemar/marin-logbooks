# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Measure compact calculation prompts and trained policies against the same release replies."""

import asyncio
import json
from dataclasses import replace
from pathlib import Path

import click
from tokenizers import Tokenizer

from experiments.post_training.capabilities172 import compact, compact_general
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
PROMPTS = {"plain": "", "ledger": LEDGER, "worked": LEDGER + "\n" + EXAMPLES}


def prompted(plain: evaluation.Panel, condition: str) -> evaluation.Panel:
    """Preserve the evaluation questions, order, budgets and sampling parameters."""
    prefix = PROMPTS[condition]
    if not prefix:
        return plain
    system = {"role": "system", "content": prefix}
    tasks = tuple(replace(t, messages=(system, *t.messages)) for t in plain.tasks)
    return replace(plain, name=f"general-{condition}", tasks=tasks)


def trace_lengths(rows: dict[str, dict], codec: Tokenizer) -> dict[str, int]:
    return {k: len(codec.encode(row["reasoning_content"], add_special_tokens=False).ids) for k, row in rows.items()}


@click.command()
@click.argument("directory", type=click.Path(path_type=Path))
@click.option("--endpoint", required=True)
@click.option("--receipt", type=click.Path(exists=True, path_type=Path))
@click.option("--baseline", type=(Path, str), required=True, metavar="RELEASE_DIRECTORY ENDPOINT")
@click.option("--condition", type=click.Choice(list(PROMPTS)), required=True)
@click.option("--gsm", type=click.Path(exists=True, path_type=Path), required=True)
@click.option("--tokenizer", type=click.Path(exists=True, path_type=Path), required=True)
@click.option("--mode", type=click.Choice(["preview", "collect", "report"]), required=True)
@click.option("--workers", type=click.IntRange(1, 96), default=64)
def main(
    directory: Path,
    endpoint: str,
    receipt: Path | None,
    baseline: tuple[Path, str],
    condition: str,
    gsm: Path,
    tokenizer: Path,
    mode: str,
    workers: int,
) -> None:
    """Collect one condition and report matched cost and first-answer accuracy."""
    cases, problems = evaluation.gsm_cases(gsm), compact_general.algorithmic()
    original = compact_general.panel(cases, problems, "plain")
    ref = compact.complete(baseline[0], original, evaluation.model(None), baseline[1])
    panel = prompted(original, condition)
    binding = evaluation.model(receipt)
    click.echo(f"{panel.name} {len(panel.tasks)} {client._panel_identity(panel.tasks, binding, panel.budget, endpoint)}")
    if mode == "preview":
        return
    if mode == "collect":
        directory.mkdir(mode=0o700, parents=True, exist_ok=True)
        asyncio.run(
            evaluation.run([panel], binding, endpoint, directory, workers, reasoning=client.ReasoningStorage.PRIVATE)
        )
    rows = compact.complete(directory, panel, binding, endpoint)
    codec = Tokenizer.from_file(str(tokenizer))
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
