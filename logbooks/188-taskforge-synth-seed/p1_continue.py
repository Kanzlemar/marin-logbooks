# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Continue an owned P1b wave from its original checkpoints under COORD-0905."""

import argparse
import asyncio
import json
import os
import re
from collections import Counter, defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory

from families import ADVERSARY_BYPASS_FAMILIES
from iris.client.client import iris_ctx
from iris.cluster.types import JobName
from iris.resources.state import TERMINAL_JOB_STATES
from p0_driver import drive
from p1_driver import write_adversary_policy
from p1_monitor import snapshot
from rigging.filesystem.storage_path import StoragePath
from taskforge.driver import input_key

AUTHOR_ROLES = ("deepseek", "mistral")


def wave_groups(root, wave):
    manifest = root / "p1/driver-inputs/chat"
    groups = {}
    for order, author in enumerate(AUTHOR_ROLES, 1):
        cohort = f"{wave}-chat-{author}-{order:02d}"
        entries = json.loads((manifest / cohort / "sample.json").read_text())["sample"]
        if [entry["rank"] for entry in entries] != list(range(1, len(entries) + 1)):
            raise ValueError(f"Unexpected rank ordering in the original {cohort} manifest")
        proposals = [entry["proposal"] for entry in entries]
        if len(proposals) != len(set(proposals)):
            raise ValueError(f"Duplicate original proposal in {cohort}")
        groups["chat", author, None] = proposals
    return groups


def plan(root, wave, groups):
    runs = root / "p1/chat-v1"
    terminal = {}
    snapshot(root, "chat", terminal)
    counts = defaultdict(Counter)
    pending_cohorts = []
    for order, ((_, author, _), proposals) in enumerate(groups.items(), 1):
        cohort = f"{wave}-chat-{author}-{order:02d}"
        for proposal in proposals:
            key = input_key(proposal)
            family = key.parts[0]
            status = str(runs / cohort / str(key) / "status.json")
            outcome = terminal.get(status, ("nonterminal", None))[0]
            counts[family][outcome] += 1
            if outcome == "nonterminal":
                if family not in ADVERSARY_BYPASS_FAMILIES:
                    raise ValueError(f"The {wave} wave still has a binary-scored task pending: {family}")
                if cohort not in pending_cohorts:
                    pending_cohorts.append(cohort)
    return pending_cohorts, counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True)
    parser.add_argument("--wave", required=True)
    parser.add_argument("--original-job", required=True)
    parser.add_argument("--chat-concurrency", type=int, required=True)
    parser.add_argument("--plan", action="store_true")
    args = parser.parse_args()
    if args.chat_concurrency < 1 or not re.fullmatch(r"[a-z0-9-]+", args.wave):
        parser.error("Require a valid wave and positive concurrency")
    root = StoragePath(args.root)
    groups = wave_groups(root, args.wave)
    folder = root / "p1/policy-transition"
    original_plan = folder / f"{args.wave}-planned.json"
    if args.plan:
        pending, counts = plan(root, args.wave, groups)
        receipt = {"wave": args.wave, "original_job": args.original_job, "pending_cohorts": pending, "baseline": counts}
        original_plan.write_text(json.dumps(receipt, sort_keys=True, indent=2))
        print("P1_POLICY_CONTINUATION", json.dumps(receipt, sort_keys=True), flush=True)
        return
    receipt = json.loads(original_plan.read_text())
    if receipt["wave"] != args.wave or receipt["original_job"] != args.original_job:
        raise ValueError("The continuation does not match the sealed wave plan")
    pending = receipt["pending_cohorts"]
    if not pending:
        return
    state = iris_ctx().client.job_state(JobName.from_wire(args.original_job))
    if state not in TERMINAL_JOB_STATES:
        raise RuntimeError(f"The old wave must be terminal before resuming {args.original_job}")
    receipt["original_job_state"] = state
    (folder / f"{args.wave}-before-resume.json").write_text(json.dumps(receipt, sort_keys=True, indent=2))
    print("P1_POLICY_CONTINUATION", json.dumps(receipt, sort_keys=True), flush=True)
    write_adversary_policy(root)
    os.environ["GLM_RELAY_JOB"] = "/serve/teacher-deepseek-west-188"
    with TemporaryDirectory(prefix=f"taskforge-188-{args.wave}-resume-") as directory:
        asyncio.run(
            drive(
                root,
                root / "p1/chat-v1",
                groups,
                Path(directory),
                "chat",
                False,
                False,
                pending[0].removeprefix(f"{args.wave}-") if len(pending) == 1 else None,
                False,
                stage="p1",
                wave=args.wave,
                chat_concurrency=args.chat_concurrency,
                adversary_bypass_families=ADVERSARY_BYPASS_FAMILIES | {"chat"},
                preserve_driver_index=True,
            )
        )


if __name__ == "__main__":
    main()
