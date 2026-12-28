# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import argparse
import asyncio
import json
import os
import re
from collections import defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory

from families import ADVERSARY_BYPASS_FAMILIES, ALL_FAMILIES, CHAT_FAMILIES
from p0_driver import drive, setup_pi
from rigging.filesystem.storage_path import StoragePath

AGENTIC = ("tb2", "ot-tblite")
CHAT = tuple(family.name for family in CHAT_FAMILIES)
COUNT = 50


def write_adversary_policy(root):
    receipt = {
        "bypass_families": sorted(ADVERSARY_BYPASS_FAMILIES),
        "scoring": {family.name: family.scoring for family in ALL_FAMILIES},
        "setting": {"adversary.roster": []},
    }
    (root / "p1/adversary-policy-v1.json").write_text(json.dumps(receipt, indent=2, sort_keys=True))


def groups(root, phase, families):
    cohorts = defaultdict(list)
    for family in families:
        if phase == "agentic":
            samples = (root / "p1/agentic-seeds-v1" / family,)
        else:
            samples = (
                root / "p1/chat-final-v1" / family,
                root / "p1/chat-specialized-v1" / family,
                root / "p1/chat-supplement-v2" / family,
                root / "p1/chat-supplement-v1" / family,
                root / "p1/chat-briefs-v1" / family,
            )
        path = next((sample / "sample.json" for sample in samples if (sample / "sample.json").exists()), None)
        if path is None:
            raise ValueError(f"No admitted P1 manifest for {family}")
        rows = json.loads(path.read_text())["sample"]
        if len(rows) < COUNT or len({row["proposal"] for row in rows}) != len(rows):
            raise ValueError(f"P1 {family} needs {COUNT} distinct admitted proposals, got {len(rows)}")
        for rank, row in enumerate(rows[:COUNT]):
            image = None
            if phase == "agentic":
                resource = StoragePath(row["proposal"].removesuffix(".proposal.json") + ".resources") / "seed/env.json"
                image = json.loads(resource.read_text())["docker_image"]
            role = "deepseek" if rank % 2 == 0 else "mistral"
            cohort_family = (
                family
                if phase == "agentic" or family in ADVERSARY_BYPASS_FAMILIES | {"gpqa-diamond", "longbench-v2"}
                else "chat"
            )
            cohorts[cohort_family, role, image].append(row["proposal"])
    return cohorts


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--phase", choices=("agentic", "chat"), required=True)
    parser.add_argument("--families", nargs="+")
    parser.add_argument("--prepare", action="store_true")
    parser.add_argument("--chat-concurrency", type=int, default=12)
    parser.add_argument("--wave", help="Unique label for a subset of the phase families")
    args = parser.parse_args()
    if args.chat_concurrency < 1:
        parser.error("Chat concurrency must be positive")
    root = StoragePath(args.root)
    expected = AGENTIC if args.phase == "agentic" else CHAT
    families = tuple(args.families) if args.families else expected
    if len(set(families)) != len(families) or set(families) - set(expected):
        parser.error("Use distinct eligible family names")
    if args.families and (not args.wave or not re.fullmatch(r"[a-z0-9-]+", args.wave)):
        parser.error("A family subset needs a distinct lower-case --wave label")
    cohorts = groups(root, args.phase, families)
    write_adversary_policy(root)
    with TemporaryDirectory(prefix="taskforge-188-p1-") as directory:
        work = Path(directory)
        if args.phase == "agentic" and not args.prepare:
            setup_pi(work)
        os.environ["GLM_RELAY_JOB"] = "/serve/teacher-deepseek-west-188"
        asyncio.run(
            drive(
                root,
                StoragePath(args.output),
                cohorts,
                work,
                args.phase,
                args.prepare,
                False,
                None,
                False,
                stage="p1",
                wave=args.wave,
                chat_concurrency=args.chat_concurrency,
                adversary_bypass_families=ADVERSARY_BYPASS_FAMILIES,
            )
        )


if __name__ == "__main__":
    main()
