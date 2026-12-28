# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Freeze the P1 pilot accept set with the systematic spot-check defects quarantined."""

import argparse
import json
from collections import Counter
from hashlib import sha256

from rigging.filesystem.storage_path import StoragePath

REPAIR_FAMILIES = frozenset(
    {
        "arc-agi-2",
        "simpleqa-verified",
        "facts-grounding-v2",
        "longbench-v2",
        "genomeqa",
        "pdbthink",
        "mrcr",
        "multichallenge",
        "imo-answerbench",
        "imo-proofbench",
        "physics-verified",
        "frontierscience-research",
        "gpqa-diamond",
        "supergpqa-2500",
    }
)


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
    outcomes = metrics["outcomes_by_family"]
    repair_outcomes = {family: Counter(outcomes[family]) for family in sorted(REPAIR_FAMILIES)}
    if len(entries) != original["accepted"] or len({item["workpiece"] for item in entries}) != len(entries):
        raise ValueError("Generation accept index differs from reconciled metrics")
    retained = [item for item in entries if item["family"] not in REPAIR_FAMILIES]
    removed = [item for item in entries if item["family"] in REPAIR_FAMILIES]
    excluded_by_family = Counter(item["family"] for item in removed)
    if any(
        excluded_by_family[family] != counts["accepted"] or counts.total() != 50
        for family, counts in repair_outcomes.items()
    ):
        raise ValueError("A repair-pending population differs from its reconciled outcomes")
    output = root / "pilot-directive-1432"
    retained_hash = write(output, "accepted-index.json", retained)
    repair_hash = write(output, "repair-pending.json", removed)
    current = original.copy()
    current["accepted"] -= len(removed)
    current["repair_pending"] = len(removed)
    accepted_bands = Counter(metrics["accepted_difficulty"])
    for family in REPAIR_FAMILIES:
        accepted_bands.subtract(metrics["difficulty_by_family_and_outcome"][family]["accepted"])
    if current.total() != 850 or accepted_bands.total() != len(retained) or min(accepted_bands.values()) < 0:
        raise ValueError("The current counts do not reconcile after ARC quarantine")
    receipt = {
        "directive": "DIRECTIVE-1432",
        "pilot_status": "REPAIR-PENDING",
        "repair_families": sorted(REPAIR_FAMILIES),
        "original_generation_index_uri": str(source),
        "original_generation_index_sha256": sha256(payload).hexdigest(),
        "original_generation_outcomes": original,
        "original_generation_outcomes_for_repair_families": repair_outcomes,
        "num_repair_families": len(REPAIR_FAMILIES),
        "current_pilot_outcomes": current,
        "current_accepted_difficulty": accepted_bands,
        "current_accepted_index_sha256": retained_hash,
        "repair_pending_index_sha256": repair_hash,
    }
    write(output, "receipt.json", receipt)
    print("P1_SPOTCHECK_REPAIR_PENDING", json.dumps(receipt, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
