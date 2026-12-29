# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Repair incomplete canonical replies through the normal source-task driver."""

import argparse
import asyncio
import json
import os
from collections import Counter, defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory

from families import ADVERSARY_BYPASS_FAMILIES
from p0_driver import drive
from rigging.filesystem.storage_path import StoragePath
from taskforge.cohort_quality import final_quality
from taskforge.driver import CONTROLS_SUFFIX, TASK_SUFFIX, input_key
from taskforge.model.controls import CONTROLS
from taskforge.model.quality import QualityCheck, QualityStatus
from taskforge.model.workpiece import WORKPIECE, Terminal
from taskforge.stages.quality import oracle_check


def targets(index: StoragePath):
    for entry in json.loads(index.read_text()):
        original = WORKPIECE.validate_json(StoragePath(entry["workpiece"]).read_bytes())
        submission = original.submission
        if (
            original.terminal is not Terminal.ACCEPTED
            or submission is None
            or submission.digest != entry["final_digest"]
        ):
            raise ValueError("The accepted index does not match its original submission")
        quality = final_quality(original)
        if quality is None:
            raise ValueError("The original submission lacks digest-bound quality evidence")
        checks = {check.check: check.status for check in quality.checks}
        evidence = next(item for item in reversed(original.evidence) if item.task_digest == submission.digest)
        checks[QualityCheck.ORACLE] = oracle_check(submission, evidence.controls).status
        if checks[QualityCheck.ORACLE] is not QualityStatus.PASS or checks[QualityCheck.GRADER_REPLAY] is QualityStatus.FAIL:
            yield entry, submission, checks


def retry_targets(index: StoragePath, previous: StoragePath):
    originals = {entry["workpiece"]: entry for entry in json.loads(index.read_text())}
    for row in json.loads((previous / "repair-results.json").read_text()):
        if row["terminal"] == Terminal.ACCEPTED and row["oracle"] == QualityStatus.PASS:
            continue
        entry = originals[row["original_workpiece"]]
        repaired = WORKPIECE.validate_json(StoragePath(row["repaired_workpiece"]).read_bytes())
        submission = repaired.submission
        if submission is None or submission.digest != row["repaired_digest"]:
            raise ValueError("The previous repair changed after its readout")
        yield entry, submission, {QualityCheck.GRADER_REPLAY: row["grader_replay"]}


def verified_repairs(outputs: list[StoragePath]):
    verified = set()
    for output in outputs:
        for row in json.loads((output / "repair-results.json").read_text()):
            if (
                row["terminal"] == Terminal.ACCEPTED
                and row["oracle"] == QualityStatus.PASS
                and row["grader_replay"] == QualityStatus.PASS
                and row["prompt_unchanged"]
            ):
                verified.add((row["original_workpiece"], row["original_digest"]))
    return verified


def prepare(
    index: StoragePath, output: StoragePath, smoke: bool, retry: StoragePath | None, verified: set
) -> list[dict]:
    planned = defaultdict(list)
    candidates = targets(index) if retry is None else retry_targets(index, retry)
    for entry, submission, checks in candidates:
        if (entry["workpiece"], entry["final_digest"]) not in verified:
            planned[entry["family"], entry["author_role"]].append((entry, submission, checks))
    receipt = []
    for (family, role), records in sorted(planned.items()):
        records.sort(key=lambda item: item[2][QualityCheck.GRADER_REPLAY] is not QualityStatus.FAIL)
        for entry, submission, checks in records[:1] if smoke else records:
            source = output / "repair-inputs" / family / submission.task.id
            task_path = source.parent / (source.name + TASK_SUFFIX)
            task_path.write_text(submission.task.model_dump_json())
            (source.parent / (source.name + CONTROLS_SUFFIX)).write_bytes(CONTROLS.dump_json(submission.controls))
            receipt.append({
                **entry,
                "input": str(task_path),
                "failed_grader_probe": checks[QualityCheck.GRADER_REPLAY] == QualityStatus.FAIL,
            })
    (output / "repair-plan.json").write_text(json.dumps(receipt, sort_keys=True))
    print("P1_MATH_ORACLE_REPAIR_PLAN", len(receipt), dict(Counter(row["family"] for row in receipt)), flush=True)
    return receipt


def readout(output: StoragePath, wave: str, cohorts: dict, entries: list[dict]) -> None:
    outcomes = Counter()
    rows = []
    by_input = {entry["input"]: entry for entry in entries}
    for index, ((family, role, _), inputs) in enumerate(cohorts.items(), 1):
        for uri in inputs:
            path = output / f"{wave}-{family}-{role}-{index:02d}" / str(input_key(uri)) / "workpiece.json"
            repaired = WORKPIECE.validate_json(path.read_bytes())
            original_path = StoragePath(by_input[uri]["workpiece"])
            original = WORKPIECE.validate_json(original_path.read_bytes()).submission
            if original is None or original.digest != by_input[uri]["final_digest"]:
                raise ValueError("The original submission no longer matches the repair index")
            final = repaired.submission
            quality = final_quality(repaired)
            oracle = next((row.status for row in quality.checks if row.check is QualityCheck.ORACLE), None) if quality else None
            probes = next(
                (row.status for row in quality.checks if row.check is QualityCheck.GRADER_REPLAY), None
            ) if quality else None
            row = {
                "original_workpiece": str(original_path),
                "original_digest": original.digest,
                "repaired_workpiece": str(path),
                "repaired_digest": final.digest if final else None,
                "terminal": repaired.terminal,
                "oracle": oracle,
                "grader_replay": probes,
                "prompt_unchanged": final is not None and original.task.context == final.task.context,
                "difficulty": (
                    {"pass_rate": repaired.difficulty.counterpart_pass_rate, "band": repaired.difficulty.band.name}
                    if repaired.difficulty is not None
                    else None
                ),
            }
            rows.append(row)
            outcomes[str(repaired.terminal)] += 1
    (output / "repair-results.json").write_text(json.dumps(rows, sort_keys=True))
    print("P1_MATH_ORACLE_REPAIR_RESULTS", dict(outcomes), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=StoragePath)
    parser.add_argument("accepted_index", type=StoragePath)
    parser.add_argument("output", type=StoragePath)
    parser.add_argument("wave")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--smoke", action="store_true")
    mode.add_argument("--retry", type=StoragePath)
    parser.add_argument("--verified-repair", type=StoragePath, action="append", default=[])
    args = parser.parse_args()
    entries = prepare(
        args.accepted_index, args.output, args.smoke, args.retry, verified_repairs(args.verified_repair)
    )
    if not entries:
        return
    cohorts = defaultdict(list)
    for row in entries:
        cohorts[row["family"], row["author_role"], None].append(row["input"])
    os.environ["GLM_RELAY_JOB"] = "/serve/teacher-deepseek-west-188"
    with TemporaryDirectory(prefix="taskforge-188-math-oracle-") as directory:
        asyncio.run(drive(
            args.root, args.output, cohorts, Path(directory), "chat", False, False, None, False,
            stage="p1", wave=args.wave, chat_concurrency=4,
            adversary_bypass_families=ADVERSARY_BYPASS_FAMILIES, quality_checks=True,
        ))
    readout(args.output, args.wave, cohorts, entries)


if __name__ == "__main__":
    main()
