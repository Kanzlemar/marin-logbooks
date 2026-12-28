# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Locate unpacked and provenance-bearing SFT inputs before prompt extraction."""

import argparse
import json

from rigging.filesystem.storage_path import StoragePath

ROOT = StoragePath("s3://marin-us-east-08a/marin/users/benfeuer/exp3-data-mix")
EDITIONS = ("2026.11.22-v9-overthinking", "2026.11.23-v10-overthinking", "2026.11.25-v10-1-balanced-toolconv")


def read(path):
    return json.loads(path.read_bytes())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=StoragePath)
    args = parser.parse_args()
    receipt = {}
    for edition in EDITIONS:
        root = ROOT / edition
        children = sorted(str(child) for child in (root / "*").glob())
        candidates = list((root / "release*/manifest.json").glob())
        current = root / "manifest.json"
        if current.exists():
            candidates.append(current)
        manifests = sorted(set(candidates), key=str)
        report = {"children": children, "manifests": {}}
        for path in manifests:
            manifest = read(path)
            inventory = manifest.get("inventory", {})
            artifacts = manifest.get("artifacts", {})
            entry = {
                "manifest_fields": sorted(manifest),
                "inventory_fields": sorted(inventory) if isinstance(inventory, dict) else [],
                "artifacts": artifacts,
            }
            report["manifests"][str(path)] = entry
            print("P1_SFT_SEED_MANIFEST", edition, str(path), json.dumps(entry, sort_keys=True)[:4800], flush=True)
        print("P1_SFT_SEED_CHILDREN", edition, json.dumps(children)[:4800], flush=True)
        receipt[edition] = report
    args.output.write_text(json.dumps(receipt, sort_keys=True))


if __name__ == "__main__":
    main()
