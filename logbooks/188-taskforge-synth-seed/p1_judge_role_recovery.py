# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Replay math workpieces interrupted by VerifyIt's developer-role system prompt."""

import argparse
import asyncio
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

from families import ADVERSARY_BYPASS_FAMILIES
from iris.client.client import iris_ctx
from iris.cluster.types import JobName
from iris.resources.state import is_job_finished
from p0_driver import drive
from p1_driver import COUNT, groups
from p1_monitor import snapshot
from rigging.filesystem.storage_path import StoragePath
from taskforge.driver import input_key
from taskforge.model.workpiece import WORKPIECE, Terminal

FAMILIES = ("imo-answerbench", "imo-proofbench")
ROLE_ERROR = "ValueError: 'developer' is not a valid Role"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=StoragePath, required=True)
    parser.add_argument("--runs", type=StoragePath, required=True)
    parser.add_argument("--proposals", type=StoragePath, required=True)
    parser.add_argument("--wave", required=True)
    parser.add_argument("--original-job", type=JobName.from_wire, required=True)
    args = parser.parse_args()
    state = iris_ctx().client.job_state(args.original_job)
    if not is_job_finished(state):
        raise ValueError("Wait for the original wave to finish before enabling a scoped replay")
    cohorts, _ = groups(args.root, "chat", FAMILIES, qualified_proposals=args.proposals)
    terminal = {}
    snapshot(args.root, "chat", terminal, runs=args.runs, target=COUNT * len(FAMILIES))
    recovery = args.runs / "pre-release/judge-role-recovery"
    selected = {}
    for index, ((family, teacher, _), inputs) in enumerate(cohorts.items(), 1):
        cohort = f"{family}-{teacher}-{index:02d}"
        for rank, proposal in enumerate(inputs, 1):
            folder = args.runs / f"{args.wave}-{cohort}" / str(input_key(proposal))
            if terminal.get(str(folder / "status.json"), (None, None))[0] != Terminal.HELD:
                continue
            path = folder / "workpiece.json"
            raw = path.read_bytes()
            workpiece = WORKPIECE.validate_json(raw)
            prior = workpiece.decisions[-1]
            if not any(ROLE_ERROR in reason for reason in getattr(prior, "reasons", ())):
                continue
            backup = recovery / "before" / f"{cohort}-{rank:02d}"
            (backup / "original-workpiece.json").write_bytes(raw)
            (backup / "original-status.json").write_bytes((folder / "status.json").read_bytes())
            selected.setdefault(cohort, []).append((rank, str(path)))
    if not selected:
        raise ValueError("The original wave has no terminal developer-role failure to replay")
    (recovery / "plan.json").write_text(json.dumps(selected, sort_keys=True))
    os.environ["GLM_RELAY_JOB"] = "/serve/teacher-deepseek-west-188"
    with TemporaryDirectory(prefix="taskforge-188-judge-recovery-") as directory:
        for cohort, targets in selected.items():
            asyncio.run(
                drive(
                    args.root, args.runs, cohorts, Path(directory), "chat", False, True, cohort, False,
                    stage="p1", wave=args.wave, chat_concurrency=6,
                    adversary_bypass_families=ADVERSARY_BYPASS_FAMILIES, quality_checks=True,
                    preserve_driver_index=True, ranks=tuple(rank for rank, _ in targets),
                )
            )
    results = []
    for cohort, targets in selected.items():
        for rank, path in targets:
            workpiece = WORKPIECE.validate_json(StoragePath(path).read_bytes())
            results.append({"cohort": cohort, "rank": rank, "workpiece": path, "terminal": workpiece.terminal})
    (recovery / "results.json").write_text(json.dumps(results, sort_keys=True))
    print("P1_JUDGE_ROLE_RECOVERY", len(results), json.dumps([row["terminal"] for row in results]), flush=True)


if __name__ == "__main__":
    main()
