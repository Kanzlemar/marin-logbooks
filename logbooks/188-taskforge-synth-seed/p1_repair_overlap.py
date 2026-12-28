# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Record overlap for the completed P1b PDBThink repair cohort."""

import argparse
import json
from dataclasses import asdict
from pathlib import Path
from statistics import median

from overlap import repair_overlap
from p1_release_index import read, restore_originals
from rigging.filesystem.storage_path import StoragePath
from taskforge.driver import input_key
from taskforge.model.workpiece import WORKPIECE, Terminal


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True)
    parser.add_argument("--runs", required=True)
    parser.add_argument("--pdb-catalog", type=Path, required=True)
    args = parser.parse_args()
    root, runs = StoragePath(args.root), StoragePath(args.runs)
    repairs = []
    scheduled = set()
    for index in (root / "p1/driver-inputs/chat/pdb-supergpqa-chat-*/sample.json").glob():
        for row in read(index)["sample"]:
            proposal = row["proposal"]
            key = input_key(proposal)
            if key.parts[0] != "pdbthink":
                continue
            if proposal in scheduled:
                raise ValueError(f"Duplicate PDBThink proposal: {proposal}")
            scheduled.add(proposal)
            path = runs / index.parent.name / str(key) / "workpiece.json"
            workpiece = WORKPIECE.validate_json(path.read_bytes())
            if workpiece.terminal is None:
                raise ValueError(f"PDBThink task is still active: {path}")
            if workpiece.terminal is not Terminal.ACCEPTED:
                continue
            if workpiece.submission is None:
                raise ValueError(f"Accepted task lacks its final submission: {path}")
            resource = StoragePath(proposal.removesuffix(".proposal.json") + ".resources/seed/distance.json")
            repairs.append((str(path), workpiece.submission, read(resource)))

    if len(scheduled) != 50 or not repairs:
        raise ValueError(
            f"Expected 50 completed PDBThink slots, found {len(scheduled)} slots and {len(repairs)} accepts"
        )
    source, originals = restore_originals(read(args.pdb_catalog), {seed["source_row"] for _, _, seed in repairs})
    records = []
    for path, submission, seed in repairs:
        overlap = repair_overlap(originals[seed["source_row"]], submission.task, frozenset())
        records.append(
            {
                "workpiece": path,
                "final_digest": submission.digest,
                "source_row": seed["source_row"],
                "source_group": seed["source_group"],
                **asdict(overlap),
            }
        )
    receipt = {
        "scheduled": len(scheduled),
        "accepted": len(records),
        "source": source["id"],
        "source_revision": source["dataset_revision"],
        "license": "apache-2.0",
        "threshold_applies": False,
    }
    for field in ("full", "prompt"):
        scores = [item[field] for item in records if item[field] is not None]
        receipt[field] = {
            "measured": len(scores),
            "min": min(scores, default=None),
            "median": median(scores) if scores else None,
            "max": max(scores, default=None),
        }
    output = runs / "pre-release/repair-overlap/pdbthink.json"
    output.write_text(json.dumps({**receipt, "repairs": records}, sort_keys=True, indent=2))
    print("P1_REPAIR_OVERLAP", json.dumps(receipt, sort_keys=True), str(output), flush=True)


if __name__ == "__main__":
    main()
