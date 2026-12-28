# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Prepare the P1 release worklist and blinded human-review inputs."""

import argparse
import json
import random
from collections import Counter, defaultdict
from hashlib import sha256

from p1_monitor import snapshot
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
    parser.add_argument(
        "--ready-only", action="store_true", help="Prepare packets for families whose 50 slots are terminal"
    )
    args = parser.parse_args()
    root, runs = StoragePath(args.root), StoragePath(args.runs)
    outcomes = Counter()
    accepted = defaultdict(list)
    scheduled = Counter()
    terminal_by_family = Counter()
    indexed = set()
    terminals = {}
    snapshot(root, args.phase, terminals)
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
            scheduled[family] += 1
            folder = runs / cohort / str(key)
            terminal = terminals.get(str(folder / "status.json"))
            if terminal is None:
                outcomes["nonterminal"] += 1
                continue
            outcomes[terminal[0]] += 1
            terminal_by_family[family] += 1
            if terminal[0] != Terminal.ACCEPTED:
                continue
            path = folder / "workpiece.json"
            workpiece = WORKPIECE.validate_json(path.read_bytes())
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
    if not args.ready_only and (len(indexed) != args.expected or outcomes["nonterminal"]):
        raise ValueError(f"Audit expects {args.expected} completed slots; {len(indexed)} scheduled, {outcomes}")
    ready = {family for family, count in scheduled.items() if count == terminal_by_family[family] == 50}
    release = []
    audit_key = {}
    audit_counts = {}
    for family in sorted(ready):
        pairs = accepted[family]
        release.extend(entry for _, entry in pairs)
        randomizer = random.Random(f"188:{args.phase}:{family}")
        review = randomizer.sample(pairs, min(AUDIT_COUNT, len(pairs)))
        audit_counts[family] = len(review)
        for task, entry in review:
            blind = sha256(f"{args.phase}:{entry['final_digest']}".encode()).hexdigest()[:16]
            task = {field: value for field, value in task.items() if field not in {"id", "source", "labels"}}
            write(runs / "human-audit" / family / f"{blind}.json", {"audit_id": blind, "task": task})
            audit_key[blind] = entry
    if not args.ready_only:
        write(runs / "pre-release" / "accepted-index.json", release)
    write(runs / "pre-release" / "audit-key.json", audit_key)
    receipt = {"phase": args.phase, "outcomes": outcomes, "audit_sample_counts": audit_counts}
    write(runs / "human-audit" / "receipt.json", receipt)
    print("P1_AUDIT", json.dumps(receipt, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
