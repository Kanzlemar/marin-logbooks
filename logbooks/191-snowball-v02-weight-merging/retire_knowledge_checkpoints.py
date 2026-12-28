# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Inventory or retire the eight negative knowledge checkpoints and their serial stage."""

import argparse
import json

from rigging.filesystem.buckets import filesystem_for
from rigging.filesystem.storage_path import StoragePath

ROOT = "s3://marin-rno2a/marin/checkpoints/snowball/v02-merge-20261226"
TARGETS = (
    "m1-a",
    "m1-e",
    "m1-f",
    "m1-g",
    "m1-adaptive-100",
    "m1-adaptive-125",
    "m1-adaptive-08",
    "m1-serial-iso",
    "intermediate/m1-serial-iso",
)
AUDIT = f"{ROOT}/provenance/retire-knowledge-20261228"
CLASSIFICATION = "https://github.com/marin-community/marin-logbooks/issues/191#issuecomment-8148876590"


def snapshot(fs, root: str, *, list_version_history: bool) -> dict:
    bucket, key, _ = fs.split_path(root)
    result = fs.call_s3("list_objects_v2", Bucket=bucket, Prefix=f"{key}/")
    if result.get("IsTruncated"):
        raise ValueError(f"Unexpectedly large checkpoint inventory: {root}")
    objects = result.get("Contents", [])
    if list_version_history:
        version_listing = fs.call_s3("list_object_versions", Bucket=bucket, Prefix=f"{key}/")
        versions = version_listing.get("Versions", [])
        if (
            version_listing.get("IsTruncated")
            or version_listing.get("DeleteMarkers")
            or any(item["VersionId"] != "null" or not item["IsLatest"] for item in versions)
            or len(versions) != len(objects)
        ):
            raise ValueError(f"Version history requires separate verification: {root}")
    if any(not item["Key"].startswith(f"{key}/") for item in objects):
        raise ValueError(f"Inventory escaped checkpoint prefix: {root}")
    return {str(item["Key"]): {"bytes": int(item["Size"]), "etag": str(item["ETag"])} for item in objects}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("inventory", "delete"))
    args = parser.parse_args()
    fs, root = filesystem_for(ROOT)
    bucket, _, _ = fs.split_path(root)
    try:
        versioning = fs.call_s3("get_bucket_versioning", Bucket=bucket).get("Status", "Disabled")
    except OSError as error:
        if "AccessDenied" not in str(error):
            raise
        versioning = "Unverified"
    if versioning not in ("Disabled", "Suspended", "Unverified"):
        raise ValueError(f"Bucket versioning is {versioning}; verify physical reclamation before deleting")
    print(f"VERSIONING {versioning}", flush=True)
    history = versioning == "Suspended"
    inventories = {relative: snapshot(fs, f"{root}/{relative}", list_version_history=history) for relative in TARGETS}
    plans = StoragePath(f"{AUDIT}/inventory.json")
    receipt = StoragePath(f"{AUDIT}/receipt.json")
    if args.action == "inventory":
        if plans.exists():
            raise ValueError("Checkpoint retirement inventory exists")
        if any(not entries for entries in inventories.values()):
            raise ValueError("A target has no objects. Verify paths before deleting.")
        plans.write_text(json.dumps({"classification": CLASSIFICATION, "targets": inventories}, indent=2))
        for relative, entries in inventories.items():
            print(f"INVENTORY {relative} {len(entries)} {sum(item['bytes'] for item in entries.values())}", flush=True)
        fs.invalidate_cache()
        top_level = fs.ls(root, detail=False, refresh=True)
        print(f"CAMPAIGN_PREFIXES {json.dumps(top_level)}", flush=True)
        return

    archived = json.loads(plans.read_text())
    expected = archived["targets"]
    if tuple(expected) != TARGETS or archived["classification"] != CLASSIFICATION or receipt.exists():
        raise ValueError("Published classification or receipt does not authorize this deletion")
    if any(not current.items() <= expected[relative].items() for relative, current in inventories.items()):
        raise ValueError("A target changed after it was inventoried")
    completed = {}
    for relative, entries in inventories.items():
        paths = [f"{bucket}/{key}" for key in entries]
        for start in range(0, len(paths), fs.deletion.batch_size):
            fs.deletion.delete(paths[start : start + fs.deletion.batch_size])
        if snapshot(fs, f"{root}/{relative}", list_version_history=history):
            raise RuntimeError(f"Objects remain under {relative}")
        original = expected[relative]
        completed[relative] = {
            "prefix": f"{ROOT}/{relative}/",
            "objects": len(original),
            "bytes": sum(item["bytes"] for item in original.values()),
        }
        print(f"DELETED {json.dumps(completed[relative])}", flush=True)
    receipt.write_text(
        json.dumps({"classification": CLASSIFICATION, "versioning": versioning, "deleted": completed}, indent=2)
    )
    print(f"TOTAL_BYTES {sum(item['bytes'] for item in completed.values())}", flush=True)


if __name__ == "__main__":
    main()
