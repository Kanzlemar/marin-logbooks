# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Freeze the P1 pilot accept set with ARC-AGI-2 quarantined for repair."""

import argparse
import json
from collections import Counter
from hashlib import sha256

from rigging.filesystem.storage_path import StoragePath

ARC_FAMILY = "arc-agi-2"


def write(root, name, value):
    data = json.dumps(value, sort_keys=True).encode()
    path = root / name
    path.write_bytes(data)
    if path.read_bytes() != data:
        raise ValueError("Stored pilot record differs from the verified payload")
    return sha256(data).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pre_release", type=StoragePath)
    args = parser.parse_args()
    root = args.pre_release
    source = root / "accepted-index.json"
    payload = source.read_bytes()
    entries = json.loads(payload)
    metrics = json.loads((root / "reconciled-metrics.json").read_bytes())
    original = sum((Counter(counts) for counts in metrics["outcomes_by_family"].values()), Counter())
    arc = Counter(metrics["outcomes_by_family"][ARC_FAMILY])
    if len(entries) != original["accepted"] or len({item["workpiece"] for item in entries}) != len(entries):
        raise ValueError("Generation accept index differs from reconciled metrics")
    retained = [item for item in entries if item["family"] != ARC_FAMILY]
    removed = [item for item in entries if item["family"] == ARC_FAMILY]
    if len(removed) != arc["accepted"] or arc.total() != 50:
        raise ValueError("Wrong ARC pilot population")
    output = root / "pilot-directive-1420"
    retained_hash = write(output, "accepted-index.json", retained)
    repair_hash = write(output, "repair-pending.json", removed)
    current = original.copy()
    current["accepted"] -= len(removed)
    current["repair_pending"] = len(removed)
    accepted_bands = Counter(metrics["accepted_difficulty"])
    arc_bands = Counter(metrics["difficulty_by_family_and_outcome"][ARC_FAMILY]["accepted"])
    accepted_bands.subtract(arc_bands)
    if current.total() != 850 or accepted_bands.total() != len(retained) or min(accepted_bands.values()) < 0:
        raise ValueError("The current counts do not reconcile after ARC quarantine")
    receipt = {
        "directive": "DIRECTIVE-1420",
        "pilot_status": "REPAIR-PENDING",
        "family": ARC_FAMILY,
        "original_generation_index_uri": str(source),
        "original_generation_index_sha256": sha256(payload).hexdigest(),
        "original_generation_outcomes": original,
        "arc_original_generation_outcomes": arc,
        "arc_original_accepted_difficulty": arc_bands,
        "current_pilot_outcomes": current,
        "current_accepted_difficulty": accepted_bands,
        "current_accepted_index_sha256": retained_hash,
        "repair_pending_index_sha256": repair_hash,
    }
    write(output, "receipt.json", receipt)
    print("P1_ARC_REPAIR_PENDING", json.dumps(receipt, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
