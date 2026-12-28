# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Replay one unchanged, held MRCR submission from each pilot author."""

import argparse
import asyncio
import json
import os
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from rigging.filesystem.storage_path import StoragePath
from taskforge.driver import WORKPIECE, input_key
from taskforge.model.controls import CONTROLS
from taskforge.model.review import AdversaryStatus
from taskforge.model.workpiece import Terminal
from taskforge.policy import GRADER_BASE_IMAGE

ROLES = ("deepseek", "mistral")


async def replay(root, output, work, role):
    (index,) = (root / f"p1/driver-inputs/chat/mrcr-chat-{role}-*/sample.json").glob()
    for row in json.loads(index.read_text())["sample"]:
        path = root / "p1/chat-v1" / index.parent.name / str(input_key(row["proposal"])) / "workpiece.json"
        original = WORKPIECE.validate_json(path.read_bytes())
        if original.terminal is not Terminal.HELD or original.submission is None or not original.evidence:
            continue
        before = original.evidence[-1]
        if before.task_digest == original.submission.digest and any(
            "Missing final claim" in search.reasons for search in before.adversary
        ):
            break
    else:
        raise ValueError(f"No matched held MRCR submission for {role}")

    source = output / "inputs" / role
    path = source / "mrcr.task.json"
    path.write_text(original.submission.task.model_dump_json())
    (source / "mrcr.controls.json").write_bytes(CONTROLS.dump_json(original.submission.controls))
    policy = json.loads(Path(__file__).with_name(f"{role}-author.json").read_text())
    policy.update(
        {
            "band.use": "measurement",
            "budget.max_modify_rounds": 0,
            "sandbox.agent_harness": "worker-pi",
            "sandbox.task_images": [GRADER_BASE_IMAGE],
            "adversary.roster": ["false_accept", "false_reject"],
        }
    )
    overlay = work / f"{role}.json"
    overlay.write_text(json.dumps(policy))
    destination = output / "runs" / role
    driver = await asyncio.create_subprocess_exec(
        sys.executable,
        "-m",
        "taskforge.driver",
        "run",
        "--arm",
        "S",
        "--inputs",
        str(path),
        "--output",
        str(destination),
        "--work-dir",
        str(work / role),
        "--policy",
        str(overlay),
        "--concurrency",
        "1",
        "--pool",
        "6",
    )
    if await driver.wait():
        raise RuntimeError(f"MRCR replay driver failed for {role}")
    replay_path = destination / str(input_key(str(path))) / "workpiece.json"
    result = WORKPIECE.validate_json(replay_path.read_bytes())
    if result.submission is None or result.submission.digest != original.submission.digest:
        raise RuntimeError(f"MRCR replay changed the input for {role}")
    after = result.evidence[-1]
    if any(
        item.status is AdversaryStatus.REPORTED and (len(item.findings) != 1 or not item.findings[0].defect)
        for item in after.adversary
    ):
        raise RuntimeError(f"MRCR replay used the wrong claim transport for {role}")
    return {
        "author": role,
        "input_digest": result.submission.digest,
        "before": original.terminal,
        "after": result.terminal,
        "workpiece": str(replay_path),
        "adversary_before": {item.name: item.status for item in before.adversary},
        "adversary_after": {item.name: item.status for item in after.adversary},
        "missing_claim_before": sum("Missing final claim" in item.reasons for item in before.adversary),
        "missing_claim_after": sum("Missing final claim" in item.reasons for item in after.adversary),
    }


async def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    root, output = StoragePath(args.root), StoragePath(args.output)
    os.environ["GLM_RELAY_JOB"] = "/serve/teacher-deepseek-west-188"
    with TemporaryDirectory(prefix="taskforge-188-mrcr-replay-") as directory:
        reports = await asyncio.gather(*(replay(root, output, Path(directory), role) for role in ROLES))
    (output / "receipt.json").write_text(json.dumps(reports, sort_keys=True, indent=2))
    print("P1_MRCR_REPLAY", json.dumps(reports, sort_keys=True), flush=True)


if __name__ == "__main__":
    asyncio.run(main())
