# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Prepare the P1 release worklist and blinded human-review inputs."""

import argparse
import json
import random
from collections import Counter, defaultdict
from hashlib import sha256

from rigging.filesystem.storage_path import StoragePath
from taskforge.driver import input_key
from taskforge.model.workpiece import WORKPIECE, Terminal

AUDIT_COUNT = 10


def write(path, record):
    path.write_text(json.dumps(record, sort_keys=True, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True)
    parser.add_argument("--runs", required=True)
    parser.add_argument("--phase", choices=("agentic", "chat"), required=True)
    parser.add_argument("--expected", type=int, required=True)
    args = parser.parse_args()
    root, runs = StoragePath(args.root), StoragePath(args.runs)
    outcomes = Counter()
    accepted = defaultdict(list)
    indexed = set()
    for index in sorted((root / f"p1/driver-inputs/{args.phase}/*/sample.json").glob(), key=str):
        cohort = index.parent.name
        role = "deepseek" if "-deepseek-" in cohort else "mistral"
        for row in json.loads(index.read_text())["sample"]:
            uri = row["proposal"]
            if uri in indexed:
                raise ValueError(f"Duplicate scheduled input: {uri}")
            indexed.add(uri)
            key = input_key(uri)
            family = key.parts[0]
            path = runs / cohort / str(key) / "workpiece.json"
            if not path.exists():
                outcomes["not_started"] += 1
                continue
            workpiece = WORKPIECE.validate_json(path.read_bytes())
            outcomes[workpiece.terminal or "in_progress"] += 1
            if workpiece.terminal is not Terminal.ACCEPTED:
                continue
            if workpiece.submission is None:
                raise ValueError(f"Accepted task has no final submission: {path}")
            task = workpiece.submission.task.model_dump(mode="json")
            accepted[family].append(
                (
                    task,
                    {
                        "workpiece": str(path),
                        "final_digest": workpiece.submission.digest,
                        "family": family,
                        "proposal": uri,
                        "author_role": role,
                    },
                )
            )
    if len(indexed) != args.expected or outcomes["not_started"] or outcomes["in_progress"]:
        raise ValueError(f"Audit expects {args.expected} completed slots; {len(indexed)} scheduled, {outcomes}")
    randomizer = random.Random(188)
    release = []
    audit_key = {}
    audit_counts = {}
    for family, pairs in sorted(accepted.items()):
        release.extend(entry for _, entry in pairs)
        review = randomizer.sample(pairs, min(AUDIT_COUNT, len(pairs)))
        audit_counts[family] = len(review)
        for task, entry in review:
            blind = sha256(f"{args.phase}:{entry['final_digest']}".encode()).hexdigest()[:16]
            task = {field: value for field, value in task.items() if field not in {"id", "source", "labels"}}
            write(runs / "human-audit" / family / f"{blind}.json", {"audit_id": blind, "task": task})
            audit_key[blind] = entry
    write(runs / "pre-release" / "accepted-index.json", release)
    write(runs / "pre-release" / "audit-key.json", audit_key)
    receipt = {"phase": args.phase, "outcomes": outcomes, "audit_sample_counts": audit_counts}
    write(runs / "human-audit" / "receipt.json", receipt)
    print("P1_AUDIT", json.dumps(receipt, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
