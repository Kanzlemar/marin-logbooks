# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Screen the licensed physics seed sample against the sealed T6 references."""

import argparse
import json

from p1_numina_seed_screen import read, screen_rows, screen_sample
from p1_physics_domains import DOMAINS, PRIMARY_DOMAIN
from rigging.filesystem.storage_path import StoragePath

FAMILY = "physics-verified"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("capacity", type=StoragePath)
    parser.add_argument("references", type=StoragePath)
    parser.add_argument("output", type=StoragePath)
    parser.add_argument("--resume-lexical", action="store_true")
    args = parser.parse_args()
    capacity = read(args.capacity / "capacity.json")
    samples = read(args.capacity / "sample.json")
    represented = {PRIMARY_DOMAIN[row["primary_category"]] for row in samples}
    if capacity["distinct_capacity"] < 50_000 or represented != DOMAINS.keys():
        raise ValueError("The physics seed sample needs the minimum capacity and all six benchmark domains")
    seeds = screen_rows(FAMILY, samples)
    receipt = screen_sample(seeds, args.references, args.output, resume_lexical=args.resume_lexical)
    print("P1_PHYSICS_SAMPLE_SCREEN", json.dumps(receipt, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
