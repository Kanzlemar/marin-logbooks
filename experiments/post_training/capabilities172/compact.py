# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Collect and compare private Snowball traces for matched rejection sampling."""

import asyncio
import hashlib
import json
import random
from collections import Counter, defaultdict
from dataclasses import dataclass, replace
from pathlib import Path
from statistics import median

import click
from tokenizers import Tokenizer

from experiments.post_training.capabilities172 import (
    compact_tasks,
    constraint_load,
    progress,
    transfer_report,
    travel_eval,
)
from experiments.post_training.capabilities172 import transfer_client as client
from experiments.post_training.capabilities172 import transfer_eval as evaluation

DRAWS = 6
TRAIN_COUNT = 512
CAPS = (256, 1024, 4096)
SAMPLE_BUDGET = client.Budget(1536, 384, 1920)
CUE = "Keep your reasoning brief. Do only the work needed to verify the answer."


def sampled_task(problem: compact_tasks.Problem, draw: int) -> client.SampledTask:
    key = f"{problem.id}/{draw}"
    seed = int.from_bytes(hashlib.sha256(key.encode()).digest()[:4], "big")
    return client.SampledTask(key, problem.messages, seed, 0.8)


def sample_panels() -> list[evaluation.Panel]:
    """Use the first 16 draws to verify trace capture before the remaining requests."""
    problems = compact_tasks.problems("train")
    tasks = [sampled_task(problem, draw) for draw in range(DRAWS) for problem in problems]
    first, rest = tasks[:16], tasks[16:]
    random.Random("compact-draws-27").shuffle(rest)
    return [
        evaluation.Panel("pilot", SAMPLE_BUDGET, tuple(first)),
        evaluation.Panel("samples", SAMPLE_BUDGET, tuple(rest)),
    ]


def travel_trials() -> list[constraint_load.Trial]:
    return [t for t in constraint_load.trials() if t.mode == "history" and t.gap == "short" and t.turns == 4]


def eval_panels() -> list[evaluation.Panel]:
    """Match first answers at each cap, a brevity cue and four-turn travel."""
    problems = compact_tasks.problems("eval")
    tasks = [client.Task(p.id, p.messages) for p in problems]
    plan = [evaluation._panel(f"cap{limit}", client.Budget(limit, 1024, limit + 1024), tasks.copy()) for limit in CAPS]
    prompted = [
        replace(t, messages=(*t.messages[:-1], {"role": "user", "content": CUE + "\n" + t.messages[-1]["content"]}))
        for t in tasks
    ]
    plan.append(evaluation._panel("brief", evaluation.LONG_BUDGET, prompted))
    plan.append(travel_eval.panel(travel_trials(), "standard"))
    return plan


def complete(directory: Path, panel: evaluation.Panel, binding: client.Binding, endpoint: str) -> dict[str, dict]:
    rows = client.load_rows(directory / f"{panel.name}.jsonl", panel.tasks, binding, panel.budget, endpoint)
    if len(rows) != len(panel.tasks) or any("reasoning_content" not in r for r in rows.values()):
        raise ValueError(f"Incomplete trace panel {panel.name}")
    return rows


def outcome(problem: compact_tasks.Problem, row: dict) -> progress.Outcome:
    correct = not row["flags"]["unclosed_think"] and row["answer"].strip() == problem.target
    return transfer_report._outcome(row, problem.id, problem.family, correct)


@dataclass(frozen=True)
class Candidate:
    task_id: str
    trace: str
    tokens: int


def candidates(problem: compact_tasks.Problem, rows: dict[str, dict], tokenizer: Tokenizer) -> list[Candidate]:
    """Filter on exact visible answer, normal completion and usable reasoning."""
    options = []
    for draw in range(DRAWS):
        key = sampled_task(problem, draw).id
        row = rows[key]
        trace = row["reasoning_content"]
        if not outcome(problem, row).correct or not trace.strip():
            continue
        if any(marker in trace for marker in ("<|", "<think>", "</think>")):
            continue
        tokens = len(tokenizer.encode(trace, add_special_tokens=False).ids)
        if tokens + row["usage"]["prompt_tokens"] + 16 <= 2048:
            options.append(Candidate(key, trace, tokens))
    return options


def select(
    problems: list[compact_tasks.Problem], pool: dict[str, list[Candidate]], count: int
) -> list[compact_tasks.Problem]:
    """Sample within family independently of trace length and fill scarce strata round-robin."""
    groups = defaultdict(list)
    for problem in problems:
        if pool[problem.id]:
            groups[problem.family].append(problem)
    rng = random.Random("compact-27-prompts")
    for group in groups.values():
        rng.shuffle(group)
    ordered = []
    while any(groups.values()):
        for name in sorted(groups):
            if groups[name]:
                ordered.append(groups[name].pop())
    if len(ordered) < count:
        raise ValueError(f"Only {len(ordered)} prompts with verified targets for {count} rows")
    selected = ordered[:count]
    rng.shuffle(selected)
    return selected


def choices(problem: compact_tasks.Problem, options: list[Candidate]) -> dict[str, Candidate]:
    shuffled = options.copy()
    random.Random(f"compact-27-choice/{problem.id}").shuffle(shuffled)
    return {"short": min(shuffled, key=lambda c: c.tokens), "random": shuffled[0]}


def training_rows(directory: Path, rows: dict[str, dict], tokenizer: Tokenizer) -> dict:
    problems = compact_tasks.problems("train")
    pool = {p.id: candidates(p, rows, tokenizer) for p in problems}
    selected = select(problems, pool, TRAIN_COUNT)
    lengths = defaultdict(list)
    artifacts = defaultdict(list)
    for problem in selected:
        for arm, item in choices(problem, pool[problem.id]).items():
            reply = {"role": "assistant", "reasoning_content": item.trace, "content": problem.target}
            artifacts[arm].append(json.dumps({"messages": [*problem.messages, reply]}, ensure_ascii=False) + "\n")
            lengths[arm].append(item.tokens)
    stats: dict[str, object] = {
        "verified_draws_per_prompt": dict(Counter(len(v) for v in pool.values())),
        "selected": dict(Counter(p.family for p in selected)),
        "tokens": {arm: sum(values) for arm, values in lengths.items()},
        "median": {arm: median(values) for arm, values in lengths.items()},
        "multiple": sum(len(pool[p.id]) >= 2 for p in selected),
    }
    for arm, records in artifacts.items():
        data = "".join(records).encode()
        path = directory / f"{arm}.jsonl"
        if path.exists():
            if path.read_bytes() != data:
                raise ValueError(f"Existing {arm} training data differs")
        else:
            with path.open("xb") as stream:
                stream.write(data)
        stats[arm] = hashlib.sha256(data).hexdigest()
    return stats


def summarize(rows: dict[str, dict], tokenizer: Tokenizer) -> dict:
    groups = defaultdict(list)
    for problem in compact_tasks.problems("eval"):
        row = rows[problem.id]
        result = outcome(problem, row)
        length = len(tokenizer.encode(row["reasoning_content"], add_special_tokens=False).ids)
        groups[problem.family].append((result, length))
        groups["all"].append((result, length))
    result_by_family = {}
    for family, items in groups.items():
        counts = progress.counts([x for x, _ in items])
        counts["trace_tokens"] = sum(n for _, n in items)
        counts["median_trace"] = median(n for _, n in items)
        counts["missing_trace"] = sum(n == 0 for _, n in items)
        counts["correct_trace_tokens"] = sum(n for x, n in items if x.correct)
        result_by_family[family] = counts
    return result_by_family


@click.command()
@click.argument("directory", type=click.Path(path_type=Path))
@click.option("--endpoint", required=True)
@click.option("--receipt", type=click.Path(exists=True, path_type=Path))
@click.option("--stage", type=click.Choice(["sample", "eval"]), required=True)
@click.option("--mode", type=click.Choice(["preview", "collect", "report"]), required=True)
@click.option("--workers", type=click.IntRange(1, 96), default=80)
@click.option("--tokenizer", type=click.Path(exists=True, path_type=Path), required=True)
def main(
    directory: Path, endpoint: str, receipt: Path | None, stage: str, mode: str, workers: int, tokenizer: Path
) -> None:
    if stage == "sample" and receipt is not None:
        raise ValueError("Only sample from the pinned release")
    binding = evaluation.model(receipt)
    plan = sample_panels() if stage == "sample" else eval_panels()
    for panel in plan:
        click.echo(
            f"{panel.name} {len(panel.tasks)} {client._panel_identity(panel.tasks, binding, panel.budget, endpoint)}"
        )
    if mode == "preview":
        return
    directory.mkdir(mode=0o700, parents=True, exist_ok=True)
    if directory.stat().st_mode & 0o077:
        raise ValueError("Use a private directory")
    codec = Tokenizer.from_file(str(tokenizer))
    report = {}
    for panel in plan:
        if mode == "collect":
            asyncio.run(
                evaluation.run([panel], binding, endpoint, directory, workers, reasoning=client.ReasoningStorage.PRIVATE)
            )
        rows = complete(directory, panel, binding, endpoint)
        if panel.name == "pilot" and not any(r["reasoning_content"].strip() for r in rows.values()):
            raise ValueError("No parsed reasoning in pilot")
        if stage == "eval":
            if panel.name == "travel":
                groups = travel_eval.groups(travel_trials(), rows)
                report["travel"] = {k: progress.counts(v["whole"]) for k, v in groups.items()}
            else:
                report[panel.name] = summarize(rows, codec)
    if stage == "sample":
        draws = {k: v for panel in plan for k, v in complete(directory, panel, binding, endpoint).items()}
        report = training_rows(directory, draws, codec)
    click.echo(json.dumps(report, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
