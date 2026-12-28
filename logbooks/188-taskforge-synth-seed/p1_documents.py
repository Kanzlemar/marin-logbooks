# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Build grounded families from qualified natural document records."""

import argparse

from p1_seeds import REPAIR_OUTPUT, authoring_record, qualified_seed_rows
from p1_specialized import admit
from rigging.filesystem.storage_path import StoragePath

DOCUMENT_INSTRUCTIONS = {
    "facts-grounding-v2": (
        "Ask for synthesis grounded only in the supplied document. Put relevant evidence into a substantive "
        "JudgeSpec rubric. Require an actual supported response to the question. A source dump and a response "
        "that includes an unsupported claim must earn zero. A correct claim with a warranted hedge earns credit."
    ),
    "longbench-v2": (
        "Write one four-choice, document-only question that combines evidence from distant sections of the "
        "supplied long document. Keep the whole selected context. The key should require inference across sections. "
        "Use plausible alternatives of comparable length and do not lift a key or distractor verbatim from the text."
    ),
}


def document_records(rows: list[dict]):
    """Retain document-level evidence for authoring and exact source decontamination."""
    for row in rows:
        yield {
            **authoring_record(row),
            "document": row["text"],
            "document_tokens": row["token_count"],
        }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("family", choices=tuple(DOCUMENT_INSTRUCTIONS))
    parser.add_argument("--seed-manifest", type=StoragePath, required=True)
    args = parser.parse_args()
    rows = qualified_seed_rows(args.seed_manifest, args.family)
    if args.family == "longbench-v2" and any(row["token_count"] < 32_768 for row in rows):
        raise ValueError("Each LongBench document must cover at least 32,768 source tokens")
    admit(args.family, document_records(rows), DOCUMENT_INSTRUCTIONS[args.family], output=REPAIR_OUTPUT)


if __name__ == "__main__":
    main()
