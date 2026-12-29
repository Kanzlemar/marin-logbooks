# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Exercise every serialized task with a reference policy and negative controls on CPU."""

import argparse
import asyncio
import hashlib
import json
from collections.abc import Mapping
from concurrent.futures import ProcessPoolExecutor
from enum import StrEnum
from functools import partial
from itertools import batched
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
from rolloutengine.engine import RolloutEngine
from rolloutengine.models import ModelRequest, ModelTurn, TokenUsage, TraceMode
from taskcompendium.grading_result import Outcome
from taskcompendium.models import TaskSpec

from . import reference
from .corpus import TARGETS, UNSEEN, Split, Workflow, engine, rollout, transfer_task, workflows
from .language import generations
from .reference import Coverage
from .transfer import TransferPolicy, Trial, cases


class Control(StrEnum):
    REFERENCE = "reference"
    NOOP = "noop"
    PARTIAL = "partial"
    STALE = "stale"
    WRONG_RULE = "wrong_rule"
    WRONG_GROUP = "wrong_group"
    OVERREACH = "overreach"


def call(name: str, **arguments) -> dict:
    return {"type": "function", "function": {"name": name, "arguments": json.dumps(arguments)}}


class Policy:
    """Follow a structured goal using only the observations obtained so far."""

    def __init__(self, workflow: Workflow, control: Control):
        self.workflow = workflow
        self.control = control
        self.steps = 0

    def next_calls(self, request: ModelRequest) -> list[dict]:
        if self.control == Control.NOOP:
            return []
        goal = self.workflow.update
        orders = self.workflow.orders
        groups = ("East", "Central") if self.control == Control.WRONG_GROUP else TARGETS
        if self.control == Control.OVERREACH:
            groups = (*TARGETS, "Central")
        if self.steps == 0:
            return [call(f"inspect_{goal.app}", group=group) for group in groups]
        observations = [json.loads(message["content"]) for message in request.messages if message["role"] == "tool"]
        if any("error" in data for data in observations):
            raise ValueError((self.workflow, self.control, observations))
        if self.steps == 1:
            return [
                call(goal.action, group=group, **reference.attendance(goal.action, r).arguments)
                for group, r in zip(groups, observations, strict=True)
            ]
        if self.steps == 2:
            return [call(f"inspect_{order.app}") for order in orders]
        if self.steps == 3:
            previous = sum(r["headcount"] for r in observations[:2])
            east, west = observations[len(groups) : len(groups) + 2]
            rule = self.workflow.coverage
            if self.control == Control.WRONG_RULE:
                rule = Coverage.LARGER if rule == Coverage.COMBINED else Coverage.COMBINED
            demand = rule.demand(previous, east["headcount"], west["headcount"])
            if self.control == Control.STALE:
                if rule == Coverage.DELTA:
                    demand = demand[0], previous
                else:
                    demand = rule.demand(previous, observations[0]["headcount"], observations[1]["headcount"])
            actions = [
                call(goal.action, **reference.service(goal.action, n, r).arguments)
                for goal, n, r in zip(orders, demand, observations[-2:], strict=True)
            ]
            return actions[:1] if self.control == Control.PARTIAL or rule == Coverage.CASCADE else actions
        if (
            self.steps == 4
            and self.workflow.coverage == Coverage.CASCADE
            and self.control not in (Control.PARTIAL, Control.WRONG_RULE)
        ):
            delivered = reference.capacity(orders[0].action, observations[-1])
            second = orders[1].action
            return [call(second, **reference.service(second, delivered, observations[-2]).arguments)]
        return []

    async def __call__(self, request: ModelRequest) -> ModelTurn:
        calls = self.next_calls(request)
        message: dict = {"role": "assistant", "content": ""}
        if calls:
            message["tool_calls"] = [dict(item, id=f"{self.steps}-{i}") for i, item in enumerate(calls)]
        self.steps += 1
        return ModelTurn(message, (), (), None, "stop", usage=TokenUsage(0, 0))


async def check(runtime: RolloutEngine, workflow: Workflow, task: TaskSpec) -> None:
    spec = rollout(task, TraceMode.MESSAGES)
    for control in Control:
        result = await runtime.run_task(spec, Policy(workflow, control))
        if result.grade.status != Outcome.GRADED or result.grade.reward != float(control == Control.REFERENCE):
            raise ValueError((task.id, control, result.grade))


def validate_batch(batch: tuple[Workflow, ...], language: Mapping[str, str]) -> list[str]:
    """Exercise the serialized rows in one worker with fresh sessions for each control."""

    async def exercise() -> list[str]:
        runtime = engine()
        rows = []
        for workflow in batch:
            raw = workflow.task(language).model_dump_json()
            task = TaskSpec.model_validate_json(raw)
            if workflow.split in (Split.TRAIN, Split.FAMILY):
                names = {tool.name for tool in task.interaction_tools}
                if any(f"inspect_{app}" in names for app in UNSEEN):
                    raise ValueError(f"Held-out app available in {task.id}")
            await check(runtime, workflow, task)
            rows.append(raw)
        return rows

    return asyncio.run(exercise())


async def validate_transfer(language: Mapping[str, str]) -> list[str]:
    runtime = engine()
    rows = []
    for case in cases():
        raw = transfer_task(case, language[case.key]).model_dump_json()
        spec = rollout(TaskSpec.model_validate_json(raw), TraceMode.MESSAGES)
        for trial in Trial:
            result = await runtime.run_task(spec, TransferPolicy(case.key, trial))
            if result.grade.status != Outcome.GRADED or result.grade.reward != float(trial == Trial.REFERENCE):
                raise ValueError((case.key, trial, result.grade))
        rows.append(raw)
    return rows


def validate(path: Path, directory: Path, workers: int) -> None:
    language = {row.key: row.text for row in generations(path)}
    rows: dict[Split, list[str]] = {split: [] for split in Split}
    signatures = set()
    decisions = set()
    prompts = set()
    directory.mkdir(parents=True, exist_ok=False)
    outputs = {split: directory / f"{split}.parquet" for split in Split}
    with ProcessPoolExecutor(workers) as pool:
        batches = list(batched(workflows(), 32))
        for batch, results in zip(batches, pool.map(partial(validate_batch, language=language), batches), strict=True):
            for workflow, raw in zip(batch, results, strict=True):
                revision = json.loads(raw)["source"]["revision"]
                if workflow.signature in signatures or revision in prompts or workflow.decision in decisions:
                    raise ValueError(f"Duplicate workflow {workflow.identity}")
                decisions.add(workflow.decision)
                signatures.add(workflow.signature)
                prompts.add(revision)
                rows[workflow.split].append(raw)
                if len(prompts) % 500 == 0:
                    print(f"Validated {len(prompts)} workflows", flush=True)
    rows[Split.TRANSFER] = asyncio.run(validate_transfer(language))
    for raw in rows[Split.TRANSFER]:
        data = json.loads(raw)
        revision = data["source"]["revision"]
        if revision in prompts:
            raise ValueError(f"Duplicate prompt for {data['id']}")
        prompts.add(revision)
    for split, output in outputs.items():
        table = pa.table({"task_spec": rows[split]})
        pq.write_table(table, output, compression="zstd")
        if not pq.read_table(output).equals(table):
            raise ValueError(f"Stored tasks changed in {output}")
    summary = dict(
        counts={split: len(group) for split, group in rows.items()},
        workflows=sum(map(len, rows.values())),
        festival_signatures=len(signatures),
        festival_decisions=len(decisions),
        unique_prompts=len(prompts),
        controls=list(Control),
        transfer_controls=list(Trial),
        rollouts=len(Control) * len(signatures) + len(Trial) * len(rows[Split.TRANSFER]),
        language_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        files={output.name: hashlib.sha256(output.read_bytes()).hexdigest() for output in outputs.values()},
    )
    (directory / "validated.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(summary)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("language", type=Path)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    validate(args.language, args.directory, args.workers)


if __name__ == "__main__":
    main()
