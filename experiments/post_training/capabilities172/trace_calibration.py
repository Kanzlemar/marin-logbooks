# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Screen soft closing preferences for premature exits and broken final answers."""

import asyncio
import json
from pathlib import Path

import click
from tokenizers import Tokenizer

from experiments.post_training.capabilities172 import compact, compact_general, compact_tasks, trace_eval, trace_math
from experiments.post_training.capabilities172 import transfer_client as client
from experiments.post_training.capabilities172 import transfer_eval as evaluation

STRENGTHS = (0, 8, 12, 16)


def practice() -> list[compact_tasks.Problem]:
    """Use four fresh items per family, outside the development and confirmation panels."""
    problems = compact_general.algorithmic("trace28-calibration")[:12]
    for i, (q, _, answer) in enumerate(trace_math.examples(544)[512::8]):
        problems.append(
            compact_tasks.Problem(f"arithmetic-{i}", "arithmetic", ({"role": "user", "content": q},), answer)
        )
    return problems


def plan(problems: list[compact_tasks.Problem]) -> evaluation.Panel:
    tasks = [
        client.BiasedTask(f"bias-{bias}/{p.id}", p.messages, trace_eval.END_THINK_ID, float(bias))
        for bias in STRENGTHS
        for p in problems
    ]
    return evaluation.Panel("calibration", evaluation.LONG_BUDGET, tuple(tasks))


def report(problems: list[compact_tasks.Problem], rows: dict, codec: Tokenizer) -> list[dict]:
    """Count all tokens, including excess beyond separate reasoning and visible text encodings."""
    result = []
    for bias in STRENGTHS:
        for family in sorted({p.family for p in problems}):
            items = [p for p in problems if p.family == family]
            replies = [rows[f"bias-{bias}/{p.id}"] for p in items]
            lengths = [len(codec.encode(r["reasoning_content"], add_special_tokens=False).ids) for r in replies]
            answers = [len(codec.encode(r["answer"], add_special_tokens=False).ids) for r in replies]
            tokens = sum(r["usage"]["completion_tokens"] for r in replies)
            result.append(
                dict(
                    bias=bias,
                    family=family,
                    correct=sum(compact.outcome(p, r).correct for p, r in zip(items, replies, strict=True)),
                    stopped=sum(r["finish_reason"] == "stop" for r in replies),
                    empty=sum(not r["reasoning_content"].strip() for r in replies),
                    missing=sum(not r["answer"].strip() for r in replies),
                    trace=sum(lengths),
                    answer=sum(answers),
                    generated=tokens,
                    extra=tokens - sum(lengths) - sum(answers),
                )
            )
    return result


@click.command()
@click.argument("directory", type=click.Path(path_type=Path))
@click.option("--endpoint", required=True)
@click.option("--tokenizer", type=click.Path(exists=True, path_type=Path), required=True)
@click.option("--mode", type=click.Choice(["preview", "collect", "report"]), required=True)
def main(directory: Path, endpoint: str, tokenizer: Path, mode: str):
    codec = Tokenizer.from_file(str(tokenizer))
    if codec.token_to_id("<|end_think|>") != trace_eval.END_THINK_ID:
        raise ValueError("Invalid reasoning delimiter")
    problems = practice()
    panel = plan(problems)
    release = client.Binding.released_base()
    if mode == "preview":
        click.echo(client._panel_identity(panel.tasks, release, panel.budget, endpoint))
        return
    if mode == "collect":
        directory.mkdir(mode=0o700, parents=True, exist_ok=True)
        asyncio.run(evaluation.run([panel], release, endpoint, directory, 64, reasoning=client.ReasoningStorage.PRIVATE))
    rows = compact.complete(directory, panel, release, endpoint)
    click.echo(json.dumps(report(problems, rows, codec), allow_nan=False))


if __name__ == "__main__":
    main()
