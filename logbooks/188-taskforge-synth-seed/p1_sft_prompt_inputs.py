# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Inspect prompt-only and raw-normalized SFT inputs, keeping their pinned source provenance."""

import argparse
import json

from p1_sft_seed_inventory import ROOT
from rigging.filesystem.storage_path import StoragePath

RELEASES = {
    "v9": ("2026.11.22-v9-overthinking", "release-v9"),
    "v10": ("2026.11.23-v10-overthinking", "release-v10"),
}


def read(path):
    return json.loads(path.read_bytes())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=StoragePath)
    args = parser.parse_args()
    receipt = {}
    for version, (episode, release) in RELEASES.items():
        root = ROOT / episode
        manifest = read(root / release / "manifest.json")
        inventory_path = StoragePath(manifest["inventory"]["uri"])
        inventory = read(inventory_path)
        safe = {
            "inventory_uri": str(inventory_path),
            "inventory_fields": sorted(inventory) if isinstance(inventory, dict) else type(inventory).__name__,
            "prefixes": {},
        }
        for label in ("rl-prompts-v1", "inputs", "artifact-graph"):
            children = sorted(str(path) for path in (root / f"{label}/*").glob())
            safe["prefixes"][label] = children
            print("P1_SFT_RAW_PATHS", version, label, len(children), json.dumps(children[:8]), flush=True)
        for key in ("sources", "components", "inventory", "datasets"):
            value = inventory.get(key) if isinstance(inventory, dict) else None
            if not isinstance(value, (list, dict)) or not value:
                continue
            first = value[0] if isinstance(value, list) else next(iter(value.values()))
            fields = sorted(first) if isinstance(first, dict) else type(first).__name__
            print("P1_SFT_RAW_FIELDS", version, key, len(value), fields, flush=True)
        receipt[version] = safe
    args.output.write_text(json.dumps(receipt, sort_keys=True))


if __name__ == "__main__":
    main()
