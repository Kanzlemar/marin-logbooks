# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Inventory regional source contracts for the P1 seed qualification pass."""

import argparse
import json
from collections import Counter
from hashlib import sha256

from rigging.filesystem.storage_path import StoragePath

MARIN = StoragePath("s3://marin-us-east-02a/marin")
LCE = MARIN / "lcemix/mix/2026.12.23-r4"
SFT = StoragePath(
    "s3://marin-us-east-08a/marin/users/benfeuer/exp3-data-mix/2026.11.25-v10-1-balanced-toolconv/release-v10.1"
)


def describe(name, path):
    payload = path.read_bytes()
    value = json.loads(payload)
    if not isinstance(value, dict):
        raise ValueError(f"Unexpected metadata shape for {name}")
    item = {"uri": str(path), "sha256": sha256(payload).hexdigest(), "fields": sorted(value)}
    print("P1_SEED_INVENTORY_MANIFEST", name, json.dumps(item), flush=True)
    return value, item


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=StoragePath)
    args = parser.parse_args()
    lce, lce_manifest = describe("lce-r4", LCE / "data-262k.json")
    length, lce_length = describe("lce-r4-length", LCE / "length_stats.json")
    by_group = Counter()
    caches = set()
    for component in lce["components"].values():
        child = component.get("child", component)
        group = next((tag for tag in child.get("tags", []) if tag.startswith("lce:")), "unclassified")
        by_group[group] += 1
        if cache := child.get("cache_dir"):
            caches.add(cache)
    print("P1_SEED_INVENTORY_LCE", len(lce["components"]), len(caches), json.dumps(by_group), flush=True)
    artifacts = {}
    for name, prefix in (
        ("lce-release", LCE),
        ("v10.1-release", SFT),
        ("numina-raw", MARIN / "raw/numinamath-1.5"),
        ("numina-normalized", MARIN / "normalized/numinamath-1.5"),
    ):
        paths = sorted(str(path) for path in (prefix / "*").glob())
        artifacts[name] = paths[:30]
        print("P1_SEED_INVENTORY_PATHS", name, len(paths), json.dumps(paths[:12]), flush=True)
    receipt = {
        "lce": {
            "manifest": lce_manifest,
            "length_stats": lce_length,
            "components": by_group,
            "cache_count": len(caches),
        },
        "lce_length_statistics_root_fields": sorted(length),
        "inventories": artifacts,
    }
    args.output.write_text(json.dumps(receipt, sort_keys=True))


if __name__ == "__main__":
    main()
