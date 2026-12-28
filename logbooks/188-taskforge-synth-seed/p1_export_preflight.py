# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Check Taskforge judge compatibility for a sealed accepted-task index."""

import argparse
import json
from collections import Counter, defaultdict
from dataclasses import replace
from hashlib import sha256

from p1_release_index import AUTHOR_MODELS
from rigging.filesystem.storage_path import StoragePath
from taskcompendium.grader import verifyit_package
from taskcompendium.models import VerifyitGrader, judge_spec
from taskforge.model.workpiece import WORKPIECE, Terminal
from verifyit.grade import InvalidTask
from verifyit.judge_contract import validated_judge_spec

from experiments.post_training.task_curation.datasets.taskforge import HOSTED_COUNTERPARTS, SUPPORTED_JUDGE_RUBRICS


def main():
    parser = argparse.ArgumentParser(description="Check the supported judge contracts of P1 candidate tasks.")
    parser.add_argument("index", type=StoragePath)
    parser.add_argument("receipt", type=StoragePath)
    args = parser.parse_args()
    counts = defaultdict(Counter)
    unsupported = {}
    accepted_index = args.index.read_bytes()
    for entry in json.loads(accepted_index):
        workpiece = WORKPIECE.validate_json(StoragePath(entry["workpiece"]).read_bytes())
        if (
            workpiece.terminal is not Terminal.ACCEPTED
            or workpiece.submission is None
            or workpiece.submission.digest != entry["final_digest"]
        ):
            raise ValueError("The indexed accepted submission changed")
        grader = workpiece.submission.task.grader
        judge = judge_spec(grader)
        author = entry["author_role"]
        counterpart = AUTHOR_MODELS["mistral" if author == "deepseek" else "deepseek"]
        if judge is None:
            outcome = "no_host_judge"
        elif not isinstance(grader, VerifyitGrader) or grader.placement is not None:
            outcome = "unsupported_judge_placement"
        elif judge.rubric not in SUPPORTED_JUDGE_RUBRICS:
            outcome = "unsupported_rubric"
        elif judge.model not in ("", counterpart):
            outcome = "unexpected_validation_model"
        else:
            try:
                bound = replace(judge, model=HOSTED_COUNTERPARTS[AUTHOR_MODELS[author]])
                verifyit_package(bound)
                validated_judge_spec(bound)
            except InvalidTask:
                outcome = "invalid_contract"
            else:
                outcome = "host_judge"
        counts[entry["family"]][outcome] += 1
        if outcome not in ("no_host_judge", "host_judge"):
            placement = grader.placement
            unsupported[entry["workpiece"]] = {
                "family": entry["family"],
                "final_digest": entry["final_digest"],
                "reason": outcome,
                "grader_kind": grader.kind,
                "placement": placement.kind if placement else None,
                "rubric": judge.rubric,
            }
    totals = sum(counts.values(), Counter())
    receipt = {
        "accepted_index_sha256": sha256(accepted_index).hexdigest(),
        "families": counts,
        "totals": totals,
        "unsupported": unsupported,
    }
    args.receipt.write_text(json.dumps(receipt, sort_keys=True, indent=2))
    affected = Counter(
        (item["family"], item["grader_kind"], item["placement"], item["rubric"]) for item in unsupported.values()
    )
    print("P1_EXPORT_PREFLIGHT", dict(totals), dict(affected), flush=True)


if __name__ == "__main__":
    main()
