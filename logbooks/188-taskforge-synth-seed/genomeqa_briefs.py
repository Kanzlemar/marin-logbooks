# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Build quantitative tasks from qualified benign reference annotation records."""

import argparse

from p1_seeds import REPAIR_OUTPUT, authoring_record, qualified_seed_rows
from p1_specialized import admit
from rigging.filesystem.storage_path import StoragePath


def records(rows):
    for row in rows:
        accession = row["accession"]
        intervals = row["annotated_intervals"]
        if not accession or not intervals or any(start < 1 or end < start for start, end in intervals):
            continue
        yield {
            **authoring_record(row),
            "reference_accession": accession,
            "reference_organism": row["organism"],
            "annotated_intervals": intervals,
            "reference_data": row["text"],
            "operation": row["category"],
        }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed-manifest", type=StoragePath, required=True)
    parser.add_argument("--output", type=StoragePath, default=REPAIR_OUTPUT)
    args = parser.parse_args()
    admit(
        "genomeqa",
        records(qualified_seed_rows(args.seed_manifest, "genomeqa")),
        "Build a question about the fixed reference intervals and the recorded annotation operation. "
        "Use only benign reference analytics, such as coordinate conversion, strand interpretation, "
        "annotation ordering or comparing properties of the supplied intervals. "
        "Execute an independent calculation to obtain the key. Use near-miss options that reflect realistic "
        "mistakes on both sides of a numeric key where appropriate, and honor the recorded option position. "
        "Do not provide any instruction to engineer a sequence.",
        output=args.output,
    )


if __name__ == "__main__":
    main()
