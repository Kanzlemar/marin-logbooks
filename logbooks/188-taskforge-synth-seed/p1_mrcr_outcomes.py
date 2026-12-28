# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Count MRCR validation outcomes and rewards without logging authored content."""

import json
import sys
from collections import Counter

from rigging.filesystem.storage_path import StoragePath
from taskforge.driver import WORKPIECE, input_key
from taskforge.report import reason_class


def main():
    root = StoragePath(sys.argv[1])
    runs = root / "p1/chat-v1"
    outcomes = Counter()
    reasons = Counter()
    controls = Counter()
    rewards = Counter()
    adversary = Counter()
    adversary_failure = Counter()
    claims = Counter()
    grader = Counter()
    for index in (root / "p1/driver-inputs/chat/mrcr-chat-*/sample.json").glob():
        for row in json.loads(index.read_text())["sample"]:
            path = runs / index.parent.name / str(input_key(row["proposal"])) / "workpiece.json"
            task = WORKPIECE.validate_json(path.read_bytes())
            outcomes[task.terminal or "active"] += 1
            if task.submission is not None:
                grader[task.submission.task.grader.kind] += 1
            if task.decisions:
                for reason in getattr(task.decisions[-1], "reasons", ()):
                    label = reason_class(reason)
                    reasons[label if label in {"false_reject", "false_accept", "Restart", "Hold"} else "other"] += 1
            if task.evidence:
                for result in task.evidence[-1].controls:
                    controls[f"met={result.met};cause={result.cause}"] += 1
                    if result.grade and result.grade.reward is not None:
                        rewards[f"{result.grade.reward:.2f}"] += 1
                for result in task.evidence[-1].adversary:
                    adversary[f"{result.name}:{result.status}"] += 1
                    for reason in result.reasons:
                        label = (
                            reason
                            if reason in {"Missing final claim", "Invalid final claim", "No submitted candidate"}
                            else "other"
                        )
                        adversary_failure[label] += 1
                    for finding in result.findings:
                        reward = finding.grade.reward if finding.grade else None
                        claims[
                            f"{finding.defect}:deserved={finding.deserved_reward}:actual={reward}:met={finding.met}"
                        ] += 1
    payload = {
        "outcomes": outcomes,
        "reasons": reasons,
        "grader": grader,
        "controls": controls,
        "control_rewards": rewards,
        "adversary": adversary,
        "adversary_failure": adversary_failure,
        "claims": claims,
    }
    (runs / "pre-release/mrcr-validation.json").write_text(json.dumps(payload, sort_keys=True, indent=2))
    print("P1_MRCR_OUTCOMES", json.dumps(payload, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
