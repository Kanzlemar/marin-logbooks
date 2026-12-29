# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Re-export all V3 math controls with shared grading contracts and replay them."""

import argparse
import asyncio
import os
from collections import Counter, defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory

from families import ADVERSARY_BYPASS_FAMILIES
from p0_driver import drive
from p1_decon import read, write
from p1_quality import quality_profile
from rigging.filesystem.storage_path import StoragePath
from taskcompendium.grader import verifyit_package
from taskcompendium.models import TextMessage, judge_spec
from taskforge.driver import CONTROLS_SUFFIX, TASK_SUFFIX
from taskforge.model.controls import CONTROLS
from taskforge.model.workpiece import WORKPIECE
from taskforge.stages.quality import canonical_reply, visible_checks, visible_text
from taskforge.stages.quality_contract import canonical_proof_spec, grader_contract_findings, uses_script
from taskforge.stages.quality_replay import scalar_reply
from verifyit.spec import MathSpec

MATH = ("imo-answerbench", "imo-proofbench")


def prepare(key: StoragePath, output: StoragePath) -> dict:
    cohorts = defaultdict(list)
    counts = Counter()
    baseline = defaultdict(Counter)
    for identifier, row in sorted(read(key).items()):
        family = row["family"]
        if family not in {*MATH, "physics-verified"}:
            continue
        piece = WORKPIECE.validate_json(StoragePath(row["workpiece"]).read_bytes())
        submission = piece.submission
        if submission is None or submission.digest != row["final_digest"]:
            raise ValueError("The V3 validation index changed")
        task = submission.task
        profile = quality_profile(family)
        baseline[family].update(
            finding.rule
            for check in visible_checks(task, visible_text(task), document_only=False, profile=profile)
            for finding in check.findings
        )
        baseline[family].update(
            finding.rule for finding in grader_contract_findings(task, profile, enforce_scripts=True)
        )
        if family not in MATH:
            continue
        reference = canonical_reply(task)
        grader = task.grader
        if family == "imo-proofbench":
            old_judge = judge_spec(task.grader)
            question = "\n".join(
                event.content for event in task.context.events if isinstance(event, TextMessage) and event.role == "user"
            )
            if old_judge is not None and reference:
                package = canonical_proof_spec(question, reference, old_judge.criteria)
                grader = verifyit_package(package).grader
        elif uses_script(task) and reference and (scalar := scalar_reply(reference)):
            grader = verifyit_package(MathSpec(scalar)).grader
        task = task.model_copy(update={"grader": grader})
        source = output / "replay-inputs" / family
        task_path = source / (identifier + TASK_SUFFIX)
        task_path.write_text(task.model_dump_json())
        (source / (identifier + CONTROLS_SUFFIX)).write_bytes(CONTROLS.dump_json(submission.controls))
        cohorts[family, row["author_role"], None].append(str(task_path))
        counts[family, "updated" if grader != submission.task.grader else "retained"] += 1

    if sum(count for (family, _), count in counts.items() if family == "imo-proofbench") != 46:
        raise ValueError("The re-export must cover all 46 V3 proof tasks")
    receipt = {
        "static_findings_by_family": baseline,
        "graders_by_family": {f"{family}/{state}": n for (family, state), n in counts.items()},
    }
    write(output / "reexport-receipt.json", receipt)
    print("P1_R1_BASELINE", receipt, flush=True)
    return cohorts


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=StoragePath)
    parser.add_argument("key", type=StoragePath)
    parser.add_argument("output", type=StoragePath)
    parser.add_argument("--prepare-only", action="store_true")
    args = parser.parse_args()
    cohorts = prepare(args.key, args.output)
    if args.prepare_only:
        return
    os.environ["GLM_RELAY_JOB"] = "/serve/teacher-deepseek-west-188"
    with TemporaryDirectory(prefix="taskforge-188-review-r1-") as directory:
        asyncio.run(
            drive(
                args.root,
                args.output,
                cohorts,
                Path(directory),
                "chat",
                False,
                False,
                None,
                False,
                stage="p1",
                wave="r1-math-replay-v1",
                chat_concurrency=2,
                adversary_bypass_families=ADVERSARY_BYPASS_FAMILIES,
                quality_checks=True,
            )
        )


if __name__ == "__main__":
    main()
