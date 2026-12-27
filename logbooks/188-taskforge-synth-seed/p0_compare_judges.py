# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import argparse
import asyncio
import json
import time

from iris.client.client import iris_ctx
from rigging.filesystem.storage_path import StoragePath
from rigging.secrets import get_secret, require_secret
from taskcompendium.grading import grade_remote_judge_answer
from taskcompendium.models import ConversationTrace, GradingAttempt, TextMessage, judge_spec
from taskforge.driver import input_key
from taskforge.model.workpiece import WORKPIECE
from verifyit.modes.grade_judge import JudgeConnection

SERVED = "teacher-mistral-5-flash-preview"
HOSTED = "mistralai/mistral-5-flash"
ROUTE = "/serve/teacher-mistral-west-188"
TARGET = 50


def controls(index, runs):
    for sample in sorted(index.glob("*-deepseek-*/sample.json"), key=str):
        for row in json.loads(sample.read_text())["sample"]:
            identity = input_key(row["proposal"])
            path = runs / sample.parent.name / str(identity) / "workpiece.json"
            if not path.exists():
                continue
            submission = WORKPIECE.validate_json(path.read_text()).submission
            if submission is None:
                continue
            task = submission.task
            judge = judge_spec(task.grader)
            if judge is None or judge.model or judge.api != "chat_completions":
                continue
            for number, control in enumerate(submission.controls):
                if control.candidate.reply.strip() and not control.candidate.files:
                    yield str(identity), task, number, control


async def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", required=True)
    parser.add_argument("--runs", required=True)
    args = parser.parse_args()
    root = StoragePath(args.root)
    runs = StoragePath(args.runs)
    address = iris_ctx().client.resolve_endpoint(ROUTE).rstrip("/").removesuffix("/v1") + "/v1"
    served = JudgeConnection(
        address, get_secret("GLM_API_KEY") or "unused", default_model=SERVED, extra_body={"reasoning_effort": "high"}
    )
    hosted = JudgeConnection(
        "https://openrouter.ai/api/v1",
        require_secret("OPENROUTER_API_KEY"),
        default_model=HOSTED,
        extra_body={"provider": {"only": ["mistral"], "allow_fallbacks": False}},
    )
    rows = []
    compared = 0
    for identity, task, number, control in controls(root / "p0/driver-inputs/chat", runs):
        conversation = ConversationTrace(
            events=(*task.context.events, TextMessage(role="assistant", content=control.candidate.reply))
        )
        attempt = GradingAttempt(conversation, {})
        started = time.monotonic()
        one, two = await asyncio.gather(
            asyncio.to_thread(grade_remote_judge_answer, task, attempt, served),
            asyncio.to_thread(grade_remote_judge_answer, task, attempt, hosted),
        )
        row = {
            "id": identity,
            "control": number,
            "expected": control.kind,
            "served_status": one.status,
            "hosted_status": two.status,
            "served_reward": one.reward,
            "hosted_reward": two.reward,
            "served_transport": bool((one.detail or {}).get("transport_attempts")),
            "hosted_transport": bool((two.detail or {}).get("transport_attempts")),
            "seconds": time.monotonic() - started,
        }
        rows.append(row)
        compared += (
            row["served_transport"] and row["hosted_transport"] and one.reward is not None and two.reward is not None
        )
        (runs / "judge-comparison.json").write_text(json.dumps(rows, sort_keys=True))
        if compared >= TARGET:
            break
    valid = [row for row in rows if row["served_reward"] is not None and row["hosted_reward"] is not None]
    remote = [row for row in valid if row["served_transport"] and row["hosted_transport"]]
    report = {
        "attempted": len(rows),
        "target": TARGET,
        "both_scored": len(valid),
        "both_remote": len(remote),
        "equal_remote_reward": sum(row["served_reward"] == row["hosted_reward"] for row in remote),
    }
    (runs / "judge-comparison-summary.json").write_text(json.dumps(report, sort_keys=True))
    print("P0_JUDGE_COMPARISON", json.dumps(report, sort_keys=True), flush=True)


if __name__ == "__main__":
    asyncio.run(main())
