# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Seal the latest validation evidence for each in-place P1 repair."""

import argparse
import json
from collections import Counter
from dataclasses import asdict

from rigging.filesystem.storage_path import StoragePath
from taskforge.model.quality import QualityStatus
from taskforge.model.workpiece import WORKPIECE

REPLAYS = (
    "revalidation-chat-quality-v1",
    "revalidation-lcb-quality-v2",
    "revalidation-agentic-quality-v1",
    "revalidation-tb2-quality-v1",
    "revalidation-tb2-cue-v1",
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=StoragePath)
    args = parser.parse_args()
    records = {}
    for folder in REPLAYS:
        for entry in json.loads((args.root / folder / "receipt.json").read_bytes()):
            identity = entry["blinded_id"]
            prior = records.get(identity)
            if prior is not None and prior["original_digest"] != entry["original_digest"]:
                raise ValueError(f"Revalidation began from a different submission for {identity}")
            records[identity] = entry
    if len(records) != 13:
        raise ValueError(f"Expected 13 identified minor repairs, found {len(records)}")
    results = {}
    difficulty = Counter()
    outcomes = Counter()
    checks = Counter()
    for identity, entry in sorted(records.items()):
        path = StoragePath(entry["result"]).parent / "workpiece.json"
        workpiece = WORKPIECE.validate_json(path.read_bytes())
        evidence = workpiece.evidence[-1]
        if evidence.task_digest != entry["prepared_digest"] or evidence.quality is None:
            raise ValueError(f"Revalidation evidence is incomplete for {identity}")
        reported = {
            result.check.value: result.status.value for result in evidence.quality.checks
        }
        checks.update((check, status) for check, status in reported.items())
        status = entry["control_status"]
        quality_passed = QualityStatus.FAIL not in reported.values()
        outcomes["control_pass" if status == "PASS" else "control_failed"] += 1
        outcomes["quality_failed"] += not quality_passed
        measured = evidence.difficulty
        band = measured.band.name if measured is not None else "UNMEASURED"
        difficulty[band] += 1
        results[identity] = {
            **entry,
            "workpiece": str(path),
            "quality_statuses": reported,
            "difficulty": {**asdict(measured), "band": band} if measured is not None else None,
        }
    summary = {
        "cases": len(results),
        "outcomes": dict(outcomes),
        "difficulty": dict(difficulty),
        "checks": {f"{check}/{status}": count for (check, status), count in sorted(checks.items())},
    }
    (args.root / "minor-repair-validation-v1.json").write_text(
        json.dumps({"summary": summary, "cases": results}, sort_keys=True)
    )
    print("P1_MINOR_REPAIR_VALIDATION", json.dumps(summary, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
