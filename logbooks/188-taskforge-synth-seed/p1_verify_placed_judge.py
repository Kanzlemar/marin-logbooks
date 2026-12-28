# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Round-trip the exact P1 judge-placement cases without restaging candidates."""

import argparse
import json
from collections import Counter
from hashlib import sha256

from p1_release_index import AUTHOR_MODELS
from rigging.filesystem.storage_path import StoragePath
from taskcompendium.models import GraderMachine, VerifyitGrader, judge_spec
from taskcompendium.pipeline.inputs import ConversionContext
from taskcompendium.pipeline.models import ImportRejection, RawRow
from taskforge.model.workpiece import WORKPIECE

from experiments.post_training.task_curation.datasets.taskforge import bind_hosted_judge, canonical_task
from experiments.post_training.task_curation.prebuilt import TASK_SPEC_COLUMN


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=StoragePath)
    args = parser.parse_args()
    root = args.root
    original = (root / "accepted-index.json").read_bytes()
    entries = {row["workpiece"]: row for row in json.loads(original)}
    preflight = json.loads((root / "judge-export-preflight-v3.json").read_bytes())
    if preflight["accepted_index_sha256"] != sha256(original).hexdigest():
        raise ValueError("Judge preflight and source index differ")
    context = ConversionContext(inputs={}, grader_environment=None)
    counts = Counter()
    for path, finding in preflight["unsupported"].items():
        entry = entries[path]
        workpiece = WORKPIECE.validate_json(StoragePath(path).read_bytes())
        submission = workpiece.submission
        if submission is None or submission.digest != finding["final_digest"]:
            raise ValueError("The verifier differs from its pinned P1 submission")
        task = submission.task
        if not isinstance(task.grader, VerifyitGrader) or not isinstance(task.grader.placement, GraderMachine):
            raise ValueError("Preflight contains a different grader contract")
        author = entry["author_role"]
        counterpart = "mistral" if author == "deepseek" else "deepseek"
        exported, hosted_model = bind_hosted_judge(task, AUTHOR_MODELS[author], AUTHOR_MODELS[counterpart])
        row = RawRow(task.id, task.source, {TASK_SPEC_COLUMN: exported.model_dump_json()})
        converted = canonical_task(row, context)
        if isinstance(converted, ImportRejection):
            raise ValueError(f"Placed judge conversion failed for {entry['family']}: {converted.reason}")
        restored = converted.task
        judge = judge_spec(restored.grader)
        if (
            not isinstance(restored.grader, VerifyitGrader)
            or restored.grader.placement != task.grader.placement
            or restored.resources != task.resources
            or judge is None
            or judge.model != hosted_model
        ):
            raise ValueError("Placed judge conversion did not retain its grader contract")
        counts[entry["family"]] += 1
    if counts.total() != 21:
        raise ValueError("The placed judge smoke must cover the 21 preflight cases")
    receipt = {"checked": counts.total(), "families": counts, "original_index_sha256": sha256(original).hexdigest()}
    (root / "placed-judge-converter-smoke-v1.json").write_text(json.dumps(receipt, sort_keys=True))
    print("P1_PLACED_JUDGE_CONVERTER", json.dumps(receipt, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
