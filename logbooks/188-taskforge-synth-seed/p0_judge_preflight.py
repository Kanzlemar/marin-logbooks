# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import json

from openai import APIError
from p0_compare_judges import hosted_judge, served_judge
from rigging.secrets import SecretResolutionError
from verifyit.grade import GradingInfraError
from verifyit.modes.grade_judge import grade_judge_candidate
from verifyit.spec import RUBRIC_LABELS, JudgeSpec


def main():
    spec = JudgeSpec(
        references=("The answer is 7.",),
        rubric=RUBRIC_LABELS,
        system_prompt="Grade whether the candidate matches the reference. Reply PASS or FAIL only.",
        prompt_template="Reference: {reference}\nCandidate: {candidate}",
        label_scores={"PASS": 1.0, "FAIL": 0.0},
        max_completion_tokens=2048,
    )
    for role, connect in (("served", served_judge), ("hosted", hosted_judge)):
        try:
            result = grade_judge_candidate(spec, "My calculation gives 7.", connection=connect())
        except SecretResolutionError:
            fields = {"result": "missing_runtime_binding"}
        except (GradingInfraError, APIError) as error:
            fields = {"result": type(error).__name__, "http_status": getattr(error, "status_code", None)}
        else:
            fields = {"reward": result.reward, "model": (result.detail or {}).get("model")}
        print("P0_JUDGE_PREFLIGHT", role, json.dumps(fields, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
