# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Retire only the sealed Lean variants listed in the published classification."""

import argparse
import json
import re

from lean_retirement_scores import OUTPUT, VARIANTS
from retire_knowledge_checkpoints import ROOT, snapshot
from rigging.filesystem.buckets import filesystem_for
from rigging.filesystem.storage_path import StoragePath

from experiments.weight_merging.snowball_v02.followup_report import EXPECTED, PROOFNET_FAMILY, proofnet_skips

AUDIT = f"{ROOT}/provenance/retire-lean-20261228"
ISSUE_COMMENT_PATTERN = r"https://github\.com/marin-community/marin-logbooks/issues/191#issuecomment-[1-9]\d*"


def published_targets(classifications: dict, skipped: dict) -> tuple[str, ...]:
    if set(classifications) != set(VARIANTS):
        raise ValueError("Expected a classification for all nine Lean variants")
    targets = []
    for variant in VARIANTS:
        entry = classifications[variant]
        total, wins = entry["delta_pp"], entry["wins"]
        expected = "negative" if total < 0 else "neutral" if wins == 0 and total < 1 else "keep"
        required = set(EXPECTED) - ({PROOFNET_FAMILY} if variant in skipped else set())
        if entry["classification"] != expected or set(entry["benchmark_deltas"]) != required:
            raise ValueError(f"Invalid retirement classification: {variant}")
        if expected != "keep":
            targets.append(variant)
    if "lean-serial-iso" in targets:
        targets.append("intermediate/lean-serial-iso")
    return tuple(targets)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("inventory", "delete"))
    parser.add_argument("published_classification")
    parser.add_argument("variants", nargs="*")
    args = parser.parse_args()
    if not re.fullmatch(ISSUE_COMMENT_PATTERN, args.published_classification):
        raise ValueError("Provide the published #191 classification comment URL")
    classification = json.loads(StoragePath(OUTPUT).read_text())
    skipped = proofnet_skips()
    if classification["proofnet_skips"] != skipped:
        raise ValueError("The ProofNet screening decisions changed after classification")
    targets = published_targets(classification["variants"], skipped)
    if tuple(args.variants) != targets:
        raise ValueError("Requested prefixes differ from the sealed and published retirement list")

    fs, root = filesystem_for(ROOT)
    bucket, _, _ = fs.split_path(root)
    inventory = StoragePath(f"{AUDIT}/inventory.json")
    receipt = StoragePath(f"{AUDIT}/receipt.json")
    current = {variant: snapshot(fs, f"{root}/{variant}", list_version_history=False) for variant in targets}
    if args.action == "inventory":
        if inventory.exists() or any(not entries for entries in current.values()):
            raise ValueError("Expected an initial, nonempty inventory for each retirement prefix")
        inventory.write_text(json.dumps({"comment": args.published_classification, "targets": current}, indent=2))
        for variant, entries in current.items():
            print(f"INVENTORY {variant} {len(entries)} {sum(item['bytes'] for item in entries.values())}", flush=True)
        return

    archived = json.loads(inventory.read_text())
    expected = archived["targets"]
    if tuple(expected) != targets or archived["comment"] != args.published_classification or receipt.exists():
        raise ValueError("Published classification and inventory must agree before deletion")
    if any(not entries.items() <= expected[variant].items() for variant, entries in current.items()):
        raise ValueError("A target changed after it was inventoried")

    deleted = {}
    for variant, entries in current.items():
        objects = [f"{bucket}/{key}" for key in entries]
        for start in range(0, len(objects), fs.deletion.batch_size):
            fs.deletion.delete(objects[start : start + fs.deletion.batch_size])
        relative = f"{root}/{variant}"
        if snapshot(fs, relative, list_version_history=False):
            raise RuntimeError(f"Live objects remain under {variant}")
        _, key, _ = fs.split_path(relative)
        versions = fs.call_s3("list_object_versions", Bucket=bucket, Prefix=f"{key}/", MaxKeys=1)
        if versions.get("Versions") or versions.get("DeleteMarkers") or versions.get("IsTruncated"):
            raise RuntimeError(f"Version history remains under {variant}")
        deleted[variant] = {
            "prefix": f"{ROOT}/{variant}/",
            "objects": len(expected[variant]),
            "bytes": sum(item["bytes"] for item in expected[variant].values()),
        }
        print(f"DELETED {json.dumps(deleted[variant])}", flush=True)
    receipt.write_text(json.dumps({"classification": args.published_classification, "deleted": deleted}, indent=2))
    print(f"TOTAL_BYTES {sum(row['bytes'] for row in deleted.values())}", flush=True)


if __name__ == "__main__":
    main()
