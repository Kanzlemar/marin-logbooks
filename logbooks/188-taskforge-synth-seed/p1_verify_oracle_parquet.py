# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Verify oracle promotion against the original pinned Taskforge controls."""

import argparse
import json
from collections import Counter
from hashlib import sha256

import pyarrow.parquet as pq
from rigging.filesystem.storage_path import StoragePath
from taskcompendium.grading import answer_submission
from taskcompendium.models import ConversationTrace, GradingAttempt, TaskSpec, TextMessage
from taskcompendium.pipeline.verification import answer_event
from taskcompendium.runtime.resources import resource_bytes
from taskforge.model.content_hash import digest
from taskforge.model.controls import ControlKind
from taskforge.model.workpiece import WORKPIECE
from taskforge.stages.rules import passed

from experiments.post_training.task_curation.prebuilt import TASK_SPEC_COLUMN


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("receipt", type=StoragePath)
    args = parser.parse_args()
    manifest = json.loads(args.receipt.read_text())
    checked = Counter()
    for cohort in manifest["cohorts"]:
        with StoragePath(cohort["parquet"]).open("rb") as stream:
            rows = pq.ParquetFile(stream).read(columns=[TASK_SPEC_COLUMN, "workpiece", "roles_json"]).to_pylist()
        if len(rows) != cohort["rows"]:
            raise ValueError("Candidate row count does not match its receipt")
        for row in rows:
            exported = TaskSpec.model_validate_json(row[TASK_SPEC_COLUMN])
            if exported.labels.get("oracle_absent") == "true":
                checked["absent"] += 1
                continue
            provenance = json.loads(exported.labels["taskforge.oracle_provenance"])
            source, pointer = provenance["control_run_id"].split("#", 1)
            _, _, evidence_index, _, position = pointer.split("/")
            if source != row["workpiece"]:
                raise ValueError("Oracle provenance identifies another workpiece")
            workpiece = WORKPIECE.validate_json(StoragePath(source).read_bytes())
            original = workpiece.submission
            assert original is not None
            result = workpiece.evidence[int(evidence_index)]
            selected = result.controls[int(position)]
            control = original.controls[selected.index]
            answer = resource_bytes(
                next(item for item in exported.resources.oracle if item.path == "solution/answer.txt")
            )
            role = json.loads(row["roles_json"])["author"]
            if (
                original.digest != provenance["submission_digest"]
                or result.task_digest != original.digest
                or digest((original.task.grader, original.task.resources.verifier)) != provenance["grader_digest"]
                or role != provenance["teacher"]
                or provenance["control_index"] != selected.index
                or sha256(answer).hexdigest() != provenance["oracle_answer_sha256"]
                or sha256(control.candidate.reply.encode()).hexdigest() != provenance["control_reply_sha256"]
                or control.kind is not ControlKind.POSITIVE
                or control.candidate.files
                or not selected.met
                or selected.cause is not None
                or selected.grade is None
                or not passed(selected.grade)
            ):
                raise ValueError("Oracle provenance does not match the pinned final control")
            actual = GradingAttempt(
                ConversationTrace(
                    events=(
                        *original.task.context.events,
                        TextMessage(role="assistant", content=control.candidate.reply),
                    )
                )
            )
            replay = GradingAttempt(
                ConversationTrace(events=(*original.task.context.events, answer_event(original.task, answer.decode())))
            )
            if answer_submission(original.task, replay) != answer_submission(original.task, actual):
                raise ValueError("The oracle does not reproduce the graded submission")
            checked["promoted"] += 1
    if sum(checked.values()) != manifest["rows"]:
        raise ValueError("Oracle check did not cover the staged rows")
    print("P1_ORACLE_ROUND_TRIP", dict(checked), flush=True)


if __name__ == "__main__":
    main()
