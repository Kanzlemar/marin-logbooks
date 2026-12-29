# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Revalidate the pending proof task with an explicit grader verdict format."""

import asyncio
import json
import os
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from families import ADVERSARY_BYPASS_FAMILIES
from p0_driver import drive
from p1_math_oracle_repair import readout
from rigging.filesystem.storage_path import StoragePath
from taskcompendium.models import TaskSpec, VerifyitGrader, judge_spec
from taskforge.driver import CONTROLS_SUFFIX, TASK_SUFFIX
from taskforge.model.controls import CONTROLS
from taskforge.model.workpiece import WORKPIECE

root, accepted_index, repairs, output = (StoragePath(path) for path in sys.argv[1:])
originals = {row["workpiece"]: row for row in json.loads(accepted_index.read_text())}
(candidate,) = [row for row in json.loads(repairs.read_text()) if row["grader_replay"] == "unmeasured"]
entry = originals[candidate["original_workpiece"]]
piece = WORKPIECE.validate_json(StoragePath(candidate["repaired_workpiece"]).read_bytes())
submission = piece.submission
if submission is None or submission.digest != candidate["repaired_digest"]:
    raise ValueError("The pending grader changed after replay")
grader = submission.task.grader
if not isinstance(grader, VerifyitGrader) or judge_spec(grader) is None:
    raise ValueError("Expected an existing VerifyIt judge")
spec = judge_spec(grader)
if spec.rubric != "labels" or spec.label_scan != "literal":
    raise ValueError("Expected the failing literal verdict rubric")
labels = json.dumps(list(spec.label_scores), ensure_ascii=False)
if any("{" in label or "}" in label for label in spec.label_scores):
    labels = labels.replace("{", "{{").replace("}", "}}")
instruction = (
    "Score the proof under the existing rubric. "
    "Return a single JSON object with the key verdict and exactly one of these string values: "
    + labels
    + ". This response format takes precedence over any earlier formatting instructions. "
    "Return only the JSON object, with no Markdown, analysis, or additional fields."
)
parameters = {
    **grader.parameters,
    "system_prompt": spec.system_prompt + "\n\n" + instruction,
    "label_scan": "json",
    "label_field": "verdict",
}
new_grader = VerifyitGrader.model_validate({**grader.model_dump(), "parameters": parameters})
new_task = TaskSpec.model_validate({**submission.task.model_dump(), "grader": new_grader})
directory = output / "repair-inputs" / entry["family"]
task_path = directory / (new_task.id + TASK_SUFFIX)
task_path.write_text(new_task.model_dump_json())
(directory / (new_task.id + CONTROLS_SUFFIX)).write_bytes(CONTROLS.dump_json(submission.controls))
cohorts = {(entry["family"], entry["author_role"], None): [str(task_path)]}
wave = "numina-proofbench-judge-verdict-v1"
os.environ["GLM_RELAY_JOB"] = "/serve/teacher-deepseek-west-188"
with TemporaryDirectory() as directory:
    asyncio.run(drive(
        root, output, cohorts, Path(directory), "chat", False, False, None, False,
        stage="p1", wave=wave, chat_concurrency=1,
        adversary_bypass_families=ADVERSARY_BYPASS_FAMILIES, quality_checks=True,
    ))
readout(output, wave, cohorts, [{**entry, "input": str(task_path)}])
