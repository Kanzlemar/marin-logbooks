# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Stage the pinned Snowball merge inputs directly from the Hub into Reno S3."""

import argparse

from levanter.model_cache import cache_hf_model
from rigging.filesystem.s3_compat import configure_coreweave_s3
from rigging.filesystem.storage_path import prefix_join

INPUTS = {
    "v02": ("open-athena/Marin-Snowball-67B-A2B-v0.2", "b6bec6aa5681a117ac511ed92538df652684c877"),
    "1005": ("open-athena/Grug-67B-A2B-Datakit-SFT-262K-2026.10.05", "ac60d9401820953943f5a56e06f36e13c86b12d6"),
    "arm-a": ("open-athena/Marin-Snowball-67B-A2B-v0.2-SFT", "d8bb05e65575df3270af16e842b883a6ec445ed7"),
    "lean0921": ("open-athena/Grug-67B-A2B-Datakit-SFT-262K-2026.09.21", "fe666478454e79fe6027a0bab0388d9abd68f51a"),
    "lean785": ("open-athena/Grug-67B-A2B-Lean-Snowball-Arm3-Both-step785", "32372570d03acc131d9c38e90566f398844225c3"),
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", help="Fresh campaign checkpoint prefix in marin-rno2a")
    args = parser.parse_args()
    configure_coreweave_s3()
    for leaf, (repository, revision) in INPUTS.items():
        cache_hf_model(prefix_join(args.root, f"inputs/{leaf}"), repository, revision=revision)


if __name__ == "__main__":
    main()
