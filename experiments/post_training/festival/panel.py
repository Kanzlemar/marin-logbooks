# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Fixed transfer panel shared by a baseline and subsequent checkpoints."""

import argparse
import json
from collections import defaultdict
from collections.abc import AsyncIterator, Iterable
from dataclasses import dataclass
from pathlib import Path

from rolloutengine.models import Model, TraceMode
from taskcompendium.grading_result import Outcome
from taskcompendium.identity import canonical_sha256
from taskcompendium.models import TaskSpec
from taskcompendium.pipeline.sampling import seeded_order, seeded_sample

from experiments.post_training.task_curation.selection import PanelFormat, ReleasedSource

from .corpus import VERSION, Split, engine, rollout, workflows
from .reference import Coverage
from .transfer import cases


def released_source(directory: Path, split: Split) -> ReleasedSource:
    """Bind the local selection reader to the validator's file digest and row count."""
    manifest = json.loads((directory / "validated.json").read_text())
    path = directory / f"{split}.parquet"
    return ReleasedSource(
        source_id=f"festival/{split}",
        family="festival",
        uri=str(path.resolve()),
        version=VERSION,
        rows=manifest["counts"][split],
        sha256=manifest["files"][path.name],
        format=PanelFormat.TASK_SPEC,
        agentic=True,
        license="unverified",
    )


def panel(directory: Path, per_group: int, seed: int) -> dict[str, list[TaskSpec]]:
    """Draw equal samples per transfer condition, keeping capacity chains visible."""
    if per_group < 1:
        raise ValueError("A transfer panel needs at least one case per group")
    expected = {w.identity: w.split for w in workflows() if w.split != Split.TRAIN}
    groups = defaultdict(list)
    for split in (Split.APPLICATION, Split.FAMILY, Split.BOTH):
        for task, _ in released_source(directory, split).records():
            if expected.pop(task.id) != split or task.labels["split"] != split:
                raise ValueError(f"Wrong split for {task.id}")
            group = split.value
            if split != Split.APPLICATION:
                rule = Coverage(task.labels["coverage"])
                group = f"{split}/{rule}"
            groups[group].append(task)
    if expected:
        raise ValueError(f"Missing {len(expected)} held-out tasks")
    result = {}
    for group, rows in sorted(groups.items()):
        count, sample = seeded_sample(rows, size=per_group, key=lambda task: seeded_order(task.id, seed))
        if count < per_group:
            raise ValueError(f"Only {count} cases in {group}")
        result[group] = sample
    # These unrelated applications have only a few deliberately authored
    # workflows each. Keep all of them, separate from the sampled cohorts.
    transfer = {f"{VERSION}.{case.key}": case.initial.kind for case in cases()}
    for task, _ in released_source(directory, Split.TRANSFER).records():
        app = transfer.pop(task.id)
        if task.labels != {"source_app": app, "split": Split.TRANSFER.value}:
            raise ValueError(f"Wrong transfer group for {task.id}")
        result.setdefault(f"transfer/{app}", []).append(task)
    if transfer:
        raise ValueError(f"Missing transfer tasks: {sorted(transfer)}")
    return result


@dataclass(frozen=True)
class Observation:
    group: str
    task_id: str
    task_digest: str
    reward: float
    stop_reason: str


async def evaluate(groups: dict[str, list[TaskSpec]], model: Model) -> AsyncIterator[Observation]:
    """Run one attempt per case, keeping infrastructure failures out of the denominator."""
    runtime = engine()
    for group, tasks in groups.items():
        for task in tasks:
            digest = canonical_sha256(task.model_dump(mode="json"))
            result = await runtime.run_task(rollout(task, TraceMode.MESSAGES), model)
            if result.grade.status != Outcome.GRADED or result.grade.reward is None:
                raise ValueError(f"Ungraded attempt for {task.id}: {result.grade.status}")
            yield Observation(group, task.id, digest, result.grade.reward, result.rollout.stop_reason)


@dataclass(frozen=True)
class PairedScore:
    cases: int
    baseline_passes: int
    candidate_passes: int
    gains: int
    regressions: int

    @property
    def delta(self) -> float:
        return (self.gains - self.regressions) / self.cases


def compare(
    groups: dict[str, list[TaskSpec]], baseline: Iterable[Observation], candidate: Iterable[Observation]
) -> dict[str, PairedScore]:
    """Compare two complete panels even if their workers finished in different orders."""
    expected = {
        task.id: (group, canonical_sha256(task.model_dump(mode="json")))
        for group, tasks in groups.items()
        for task in tasks
    }
    if not all(groups.values()) or not expected or len(expected) != sum(map(len, groups.values())):
        raise ValueError("The panel requires nonempty groups and globally unique task IDs")

    def passes(rows: Iterable[Observation]) -> set[str]:
        remaining = expected.copy()
        succeeded = set()
        for row in rows:
            if remaining.pop(row.task_id, None) != (row.group, row.task_digest):
                raise ValueError(f"Unexpected, repeated or changed case: {row.task_id}")
            if row.reward not in (0, 1):
                raise ValueError(f"Nonbinary grade for {row.task_id}")
            if row.reward == 1:
                succeeded.add(row.task_id)
        if remaining:
            raise ValueError(f"Missing results for {len(remaining)} cases")
        return succeeded

    before, after = passes(baseline), passes(candidate)
    scores = {}
    for group, tasks in groups.items():
        ids = {task.id for task in tasks}
        original, updated = ids & before, ids & after
        scores[group] = PairedScore(
            len(ids), len(original), len(updated), len(updated - original), len(original - updated)
        )
    return scores


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    parser.add_argument("--per-group", type=int, required=True)
    parser.add_argument("--seed", type=int, required=True)
    args = parser.parse_args()
    groups = panel(args.directory, args.per_group, args.seed)
    print(json.dumps({name: [task.id for task in cases] for name, cases in groups.items()}, indent=2))


if __name__ == "__main__":
    main()
