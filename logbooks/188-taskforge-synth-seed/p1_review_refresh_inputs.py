# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Stage the final in-place repair digests for a fresh pilot holdout screen."""

import argparse
from collections import Counter

from p1_decon import prepare, read, write
from rigging.filesystem.storage_path import StoragePath
from taskforge.model.workpiece import WORKPIECE


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=StoragePath)
    parser.add_argument("out", type=StoragePath)
    args = parser.parse_args()
    p1 = args.root / "p1"
    result = p1 / "repair-directive-1432/minor-repair-validation-v1.json"
    original = read(p1 / "human-audit/review-unblinding-key-v1.json")
    results = read(result)["cases"]
    if len(results) != 13:
        raise ValueError("The minor repair rollup must have 13 cases")
    rows = []
    for case, entry in sorted(results.items()):
        prior = original[case]
        piece = WORKPIECE.validate_json(StoragePath(entry["workpiece"]).read_bytes())
        if (
            entry["family"] != prior["family"]
            or prior["final_digest"] != entry["original_digest"]
            or piece.submission is None
            or piece.submission.digest != entry["prepared_digest"]
            or piece.evidence[-1].task_digest != entry["prepared_digest"]
            or entry["control_status"] != "PASS"
            or "fail" in {status.lower() for status in entry["quality_statuses"].values()}
        ):
            raise ValueError("The final repaired digest or validation result does not match its rollup")
        rows.append(
            {
                **prior,
                "workpiece": entry["workpiece"],
                "final_digest": entry["prepared_digest"],
                "control_receipt": entry["result"],
                "rollup_receipt": str(result),
            }
        )
    output = args.out / "pre-release"
    index = output / "accepted-index.json"
    write(index, rows)
    print("P1_REFRESH_MINOR_COUNTS", dict(Counter(row["family"] for row in rows)), flush=True)

    # Keep the source inventory to manifest names and approved pilot prefixes.
    math = sorted(str(path) for path in (p1 / "*/pre-release/canonical-repair-audit.json").glob())
    print("P1_REFRESH_MATH_MANIFESTS", math, flush=True)
    prepare(index, output / "decon", args.root / "t6/writer-references-v1")


if __name__ == "__main__":
    main()
