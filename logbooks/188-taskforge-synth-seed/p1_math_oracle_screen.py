# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Stage changed math submissions for the standard final holdout comparison."""

import argparse
import json
from collections import Counter

from p1_decon import prepare
from rigging.filesystem.storage_path import StoragePath
from taskforge.cohort_quality import final_quality
from taskforge.model.quality import QualityCheck, QualityStatus
from taskforge.model.workpiece import WORKPIECE, Terminal
from taskforge.stages.quality import oracle_check


def read(path: StoragePath):
    return json.loads(path.read_text())


def stage(original_index: StoragePath, repairs: list[StoragePath], output: StoragePath) -> StoragePath:
    originals = {row["workpiece"]: row for row in read(original_index)}
    attempts = {}
    for directory in repairs:
        for row in read(directory / "repair-results.json"):
            original = originals[row["original_workpiece"]]
            if original["final_digest"] != row["original_digest"]:
                raise ValueError("The math repair references a different original submission")
            attempts[row["original_workpiece"]] = row

    changed = []
    unchanged = []
    pending = []
    for path, original in originals.items():
        piece = WORKPIECE.validate_json(StoragePath(path).read_bytes())
        submission = piece.submission
        if submission is None or submission.digest != original["final_digest"] or piece.terminal is not Terminal.ACCEPTED:
            raise ValueError("The original math accepted index changed")
        if path in attempts:
            row = attempts[path]
            workpiece_path = StoragePath(row["repaired_workpiece"])
            repair = WORKPIECE.validate_json(workpiece_path.read_bytes())
            if repair.terminal != row["terminal"] or (
                repair.submission.digest if repair.submission else None
            ) != row["repaired_digest"]:
                raise ValueError("The math repair result changed before screening")
            quality = final_quality(repair)
            checks = {check.check: check.status for check in quality.checks} if quality else {}
            if (
                repair.terminal is Terminal.ACCEPTED
                and repair.submission is not None
                and repair.submission.task.context == submission.task.context
                and checks.get(QualityCheck.ORACLE) is QualityStatus.PASS
                and checks.get(QualityCheck.GRADER_REPLAY) is QualityStatus.PASS
            ):
                changed.append(
                    {
                        **original,
                        "original_workpiece": path,
                        "workpiece": str(workpiece_path),
                        "final_digest": repair.submission.digest,
                        "difficulty": row["difficulty"],
                    }
                )
            else:
                pending.append({"workpiece": path, "terminal": repair.terminal})
        else:
            quality = final_quality(piece)
            if quality is None:
                raise ValueError("The original math submission has no digest-bound quality receipt")
            evidence = next(item for item in reversed(piece.evidence) if item.task_digest == submission.digest)
            probe = next(check for check in quality.checks if check.check is QualityCheck.GRADER_REPLAY)
            oracle = oracle_check(submission, evidence.controls)
            if oracle.status is not QualityStatus.PASS or probe.status is QualityStatus.FAIL:
                raise ValueError("A math submission requiring canonical repair was omitted from the replay")
            unchanged.append(original)

    receipt = {
        "original_index": str(original_index),
        "repair_receipts": [str(directory / "repair-results.json") for directory in repairs],
        "changed_for_screening": len(changed),
        "unchanged_with_prior_screen": unchanged,
        "repair_pending": pending,
        "changed_difficulty": Counter((row["difficulty"] or {}).get("band", "UNMEASURED") for row in changed),
    }
    changed_index = output / "pre-release/accepted-index.json"
    changed_index.write_text(json.dumps(changed, sort_keys=True))
    (output / "pre-release/canonical-repair-audit.json").write_text(json.dumps(receipt, sort_keys=True))
    print(
        "P1_MATH_CANONICAL_INDEX",
        len(changed),
        len(unchanged),
        len(pending),
        dict(receipt["changed_difficulty"]),
        flush=True,
    )
    return changed_index


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("original_index", type=StoragePath)
    parser.add_argument("output", type=StoragePath)
    parser.add_argument("repairs", type=StoragePath, nargs="+")
    parser.add_argument("--references", type=StoragePath, required=True)
    args = parser.parse_args()
    changed_index = stage(args.original_index, args.repairs, args.output)
    prepare(changed_index, args.output / "pre-release/decon", args.references)


if __name__ == "__main__":
    main()
