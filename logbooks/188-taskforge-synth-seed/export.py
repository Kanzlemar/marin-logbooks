# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Write an accepted Taskforge cohort for the existing Atlas TaskSpec converter."""

import argparse
import json
from collections.abc import Iterator
from dataclasses import replace
from itertools import batched

import pyarrow as pa
import pyarrow.parquet as pq
from overlap import FIRST_PARTY_LICENSE, repair_license, repair_overlap
from rigging.filesystem.atomic import atomic_rename
from rigging.filesystem.storage_path import StoragePath
from taskcompendium.grader import verifyit_package
from taskcompendium.models import TaskSpec, VerifyitGrader, judge_spec
from taskforge.model.workpiece import WORKPIECE, Terminal
from taskforge.stages.rules import passed

from experiments.post_training.task_curation.datasets.taskforge import HOSTED_COUNTERPARTS
from experiments.post_training.task_curation.prebuilt import TASK_SPEC_COLUMN

COUNTERPARTS = ("author", "solver", "adversary", "solve_review", "validation_judge", "qc_review", "rl_judge")
ADMITTED_L2 = {"INDEPENDENT"}
RELEASE_BATCH_ROWS = 64
RELEASE_SCHEMA = pa.schema(
    [
        (TASK_SPEC_COLUMN, pa.string()),
        ("family", pa.string()),
        ("benchmark", pa.string()),
        ("mode", pa.string()),
        ("roles_json", pa.string()),
        ("upstream_json", pa.string()),
        ("l2_verdict", pa.string()),
        ("license", pa.string()),
        ("ngram13_overlap", pa.float64()),
        ("ngram13_overlap_prompt", pa.float64()),
        ("counterpart_pass_rate", pa.float64()),
        ("difficulty_band", pa.string()),
        ("difficulty_trials", pa.int64()),
        ("solver_passes", pa.list_(pa.bool_())),
        ("controls_json", pa.string()),
        ("adversary_json", pa.string()),
        ("review_json", pa.string()),
        ("workpiece", pa.string()),
    ]
)


def record(entry: dict) -> dict:
    workpiece = WORKPIECE.validate_json(StoragePath(entry["workpiece"]).read_text())
    if workpiece.terminal != Terminal.ACCEPTED or workpiece.submission is None:
        raise ValueError(f"Taskforge did not accept {workpiece.id}")
    submission = workpiece.submission
    evidence = [item for item in workpiece.evidence if item.task_digest == submission.digest]
    if not evidence or not evidence[-1].controls or not all(control.met for control in evidence[-1].controls):
        raise ValueError(f"Missing passing control evidence for {workpiece.id}")
    if entry["l2_verdict"] not in ADMITTED_L2:
        raise ValueError(f"Missing independent L2 verdict for {workpiece.id}")
    roles = entry["roles"]
    if any(not roles[role]["revision"] for role in COUNTERPARTS):
        raise ValueError(f"Every role needs an immutable model revision for {workpiece.id}")
    author = roles["author"]["model"]
    counterpart = roles["solver"]["model"]
    if (
        not author
        or not counterpart
        or author == counterpart
        or any(roles[role]["model"] != counterpart for role in COUNTERPARTS[1:])
    ):
        raise ValueError(f"Roles violate the counterpart rule for {workpiece.id}")
    if entry["mode"] not in {"synth", "repair"}:
        raise ValueError(f"Unknown Taskforge release mode: {entry['mode']}")
    overlap_full = overlap_prompt = None
    license_id = FIRST_PARTY_LICENSE
    upstream = entry.get("upstream")
    if entry["mode"] == "repair":
        original = TaskSpec.model_validate_json(StoragePath(entry["original"]).read_text())
        overlap = repair_overlap(original, submission.task, frozenset(entry["repo_paths"]))
        overlap_full, overlap_prompt = overlap.full, overlap.prompt
        license_id = repair_license(upstream["license"], upstream["restricted"], overlap)
    persisted = WORKPIECE.dump_python(workpiece, mode="json")
    rounds = [item for item in persisted["evidence"] if item["task_digest"] == submission.digest]
    task = submission.task
    difficulty = workpiece.difficulty
    if difficulty is not None:
        labels = {
            **task.labels,
            "taskforge.counterpart_pass_rate": str(difficulty.counterpart_pass_rate),
            "taskforge.difficulty_band": difficulty.band.name,
            "taskforge.difficulty_trials": str(difficulty.measured_trials),
        }
        task = task.model_copy(update={"labels": labels})
    if (judge := judge_spec(task.grader)) is not None:
        if not isinstance(task.grader, VerifyitGrader) or task.grader.placement is not None:
            raise ValueError(f"Expected a host judge for {workpiece.id}")
        if author not in HOSTED_COUNTERPARTS or judge.model not in ("", counterpart):
            raise ValueError(f"Cannot bind the hosted counterpart for {workpiece.id}")
        hosted = HOSTED_COUNTERPARTS[author]
        package = verifyit_package(replace(judge, model=hosted))
        task = task.model_copy(update={"grader": package.grader})
        roles["rl_judge"]["endpoint_model"] = hosted
    return {
        TASK_SPEC_COLUMN: task.model_dump_json(),
        "family": entry["family"],
        "benchmark": entry["benchmark"],
        "mode": entry["mode"],
        "roles_json": json.dumps(roles, sort_keys=True),
        "upstream_json": json.dumps(upstream, sort_keys=True) if upstream else None,
        "l2_verdict": entry["l2_verdict"],
        "license": license_id,
        "ngram13_overlap": overlap_full,
        "ngram13_overlap_prompt": overlap_prompt,
        "counterpart_pass_rate": difficulty.counterpart_pass_rate if difficulty is not None else None,
        "difficulty_band": difficulty.band.name if difficulty is not None else None,
        "difficulty_trials": difficulty.measured_trials if difficulty is not None else None,
        "solver_passes": [
            trial.cause is None and trial.grade is not None and passed(trial.grade)
            for result in evidence
            for trial in result.solver
        ],
        "controls_json": json.dumps([item["controls"] for item in rounds], sort_keys=True),
        "adversary_json": json.dumps([item["adversary"] for item in rounds], sort_keys=True),
        "review_json": json.dumps(persisted["decisions"], sort_keys=True),
        "workpiece": entry["workpiece"],
    }


def records(index: str) -> Iterator[dict]:
    cohort: tuple[str, ...] | None = None
    with StoragePath(index).open("r") as stream:
        for line in stream:
            if not line.strip():
                continue
            entry = json.loads(line)
            author = entry["roles"]["author"]
            key = (entry["family"], entry["benchmark"], entry["mode"], author["model"], author["revision"])
            if cohort is None:
                cohort = key
            elif key != cohort:
                raise ValueError("One release must share family, benchmark, mode, and author model pin")
            yield record(entry)


def write_release(index: str, output: str) -> int:
    """Write validated TaskSpec rows and their evidence to one cohort Parquet."""
    return write_release_rows(records(index), output)


def write_release_rows(rows: Iterator[dict], output: str) -> int:
    """Write serialized TaskSpec rows with the release schema."""
    path = StoragePath(output)
    if path.exists():
        raise ValueError(f"Release already exists: {output}")
    if path.parent.key:
        path.parent.mkdirs()
    count = 0
    with atomic_rename(output) as temporary:
        with (
            StoragePath(temporary).open("wb") as stream,
            pq.ParquetWriter(stream, RELEASE_SCHEMA, compression="zstd") as writer,
        ):
            for batch in batched(rows, RELEASE_BATCH_ROWS):
                writer.write_table(pa.Table.from_pylist(batch, schema=RELEASE_SCHEMA))
                count += len(batch)
        if not count:
            raise ValueError(f"Release contains no rows: {output}")
    return count


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--index", required=True, help="JSONL index of accepted workpieces and their provenance")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    print(write_release(args.index, args.output))


if __name__ == "__main__":
    main()
