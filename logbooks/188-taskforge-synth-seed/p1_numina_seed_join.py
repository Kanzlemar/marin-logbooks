# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Validate the staged cohort and bind it to the existing L2 reducer's input."""

import json
import sys

from rigging.filesystem.storage_path import StoragePath


def main() -> None:
    root = StoragePath(sys.argv[1])
    raw = (root / "seed-selection.json").read_bytes()
    records = json.loads(raw)
    seeds = {item["id"] for item in records}
    pairs = json.loads((root / "pairs.json").read_bytes())
    covered = {pair["seed"] for pair in pairs if not pair["known_positive"]}
    if len(seeds) != 160 or len(records) != 160 or covered != seeds:
        raise ValueError("Numina L2 comparisons do not cover the signed selection")
    (root / "seed-screen-input.json").write_bytes(raw)
    print("P1_NUMINA_L2_SEED_JOIN", len(records), len(pairs), flush=True)


if __name__ == "__main__":
    main()
