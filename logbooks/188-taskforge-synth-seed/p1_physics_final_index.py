# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Seal the private Physics-Verified repair index and its held-out evidence."""

import argparse
from collections import Counter
from hashlib import sha256

from p1_decon import CONTROL_COUNT, L1_RECEIPT, read, task_text, write
from rigging.filesystem.storage_path import StoragePath
from taskforge.driver import input_key
from taskforge.model.workpiece import WORKPIECE, Terminal


def seal(root: StoragePath, runs: StoragePath) -> None:
    output = runs / "pre-release"
    decon = output / "decon"
    accepted_path = output / "accepted-index.json"
    accepted = {row["workpiece"]: row for row in read(accepted_path)}
    seeds = {row["id"]: row for row in read(decon / "seed-screen-input.json")}
    l1 = read(decon / L1_RECEIPT)
    l2 = read(decon / "l2-verdicts.json")
    calibration = read(decon / "l2-receipt.json")
    pairs = read(decon / "pairs.json")
    flags = set(l1["flagged_seed_ids"])
    measured = {pair["seed"] for pair in pairs if pair["seed"] is not None}
    if (
        set(accepted) != set(seeds) or set(accepted) != set(l2) or set(accepted) != measured
        or not flags <= accepted.keys()
        or calibration["pairs"] != len(pairs)
        or any(
            calibration[key] != CONTROL_COUNT
            for key in ("known_positives", "screen_positive_hits", "verified_positive_hits")
        )
        or l1["families"]["physics-verified"]["submitted"] != len(accepted)
    ):
        raise ValueError("The physics holdout receipts do not cover the accepted index")

    rows = []
    for index in sorted((root / "p1/driver-inputs/chat/physics-abstract-v1-*/sample.json").glob(), key=str):
        for item in read(index)["sample"]:
            proposal = item["proposal"]
            path = runs / index.parent.name / str(input_key(proposal)) / "workpiece.json"
            piece = WORKPIECE.validate_json(path.read_bytes())
            submission = piece.submission
            difficulty = piece.difficulty
            row = {
                "workpiece": str(path),
                "proposal": proposal,
                "disposition": piece.terminal,
                "final_digest": submission.digest if submission is not None else None,
                "difficulty": None if difficulty is None else {
                    "counterpart_pass_rate": difficulty.counterpart_pass_rate,
                    "band": difficulty.band.name,
                    "measured_trials": difficulty.measured_trials,
                },
            }
            if piece.terminal is Terminal.ACCEPTED:
                prior = accepted[str(path)]
                if (
                    submission is None
                    or prior["final_digest"] != submission.digest
                    or prior["proposal"] != proposal
                    or seeds[str(path)]["text"] != task_text(submission.task)
                ):
                    raise ValueError("A physics submission changed after screening")
                row.update(l1_flag=str(path) in flags, l2=l2[str(path)], author_role=prior["author_role"])
            rows.append(row)

    outcomes = Counter(row["disposition"] for row in rows)
    if len({row["workpiece"] for row in rows}) != 50 or outcomes != {Terminal.ACCEPTED: 48, Terminal.HELD: 2}:
        raise ValueError("The physics repair wave did not reconcile to its terminal receipts")
    if {row["workpiece"] for row in rows if row["disposition"] is Terminal.ACCEPTED} != set(accepted):
        raise ValueError("The index misses an accepted physics workpiece")
    verdicts = Counter(item["verdict"] for item in l2.values())
    write(output / "final-review-index.json", {
        "pilot_review": "paused",
        "accepted_index_sha256": sha256(accepted_path.read_bytes()).hexdigest(),
        "l1_receipt": str(decon / L1_RECEIPT),
        "l2_receipt": str(decon / "l2-receipt.json"),
        "outcomes": outcomes,
        "rows": rows,
    })
    print("P1_PHYSICS_FINAL_INDEX", dict(outcomes), len(flags), dict(verdicts), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=StoragePath)
    parser.add_argument("runs", type=StoragePath)
    args = parser.parse_args()
    seal(args.root, args.runs)


if __name__ == "__main__":
    main()
