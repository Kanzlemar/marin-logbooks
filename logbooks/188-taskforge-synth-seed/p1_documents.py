# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Build grounded families from qualified natural document records."""

import argparse

from p1_seeds import REPAIR_OUTPUT, authoring_record, qualified_seed_rows
from p1_specialized import admit
from rigging.filesystem.storage_path import StoragePath

DOCUMENT_INSTRUCTIONS = {
    "facts-grounding-v2": (
        "Write a natural request of the designated request type in the evidence packet. Ground the reply in "
        "the supplied document. Put the relevant support in a substantive JudgeSpec rubric. Require a direct "
        "response to the request. A source dump or unsupported claim must earn zero. A correct claim with a "
        "warranted hedge earns credit."
    ),
    "longbench-v2": (
        "Write one four-choice, context-grounded question in the designated context stratum in the evidence "
        "packet. Keep the whole selected context. Require inference across distant parts of that context, such "
        "as examples, turns, files or source records. Use plausible alternatives of comparable length and "
        "express every option independently of the source's wording."
    ),
}
REQUEST_TYPES = {
    "facts-grounding-v2": frozenset({
        "fact finding", "find and summarize", "effect analysis", "explanation", "comparison",
        "pros and cons", "summarize and format", "summarize", "rewrite",
    }),
    "longbench-v2": frozenset({
        "single-document QA", "multi-document QA", "in-context learning",
        "dialogue history", "code repository", "structured data",
    }),
}


def document_records(rows: list[dict], family: str):
    """Retain document-level evidence for authoring and exact source decontamination."""
    for row in rows:
        if row.get("task_type") not in REQUEST_TYPES[family]:
            raise ValueError(f"Seed {row['seed_id']} has no benchmark request type for {family}")
        yield {
            **authoring_record(row),
            "document": row["text"],
            "document_tokens": row["token_count"],
            "task_type": row["task_type"],
        }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("family", choices=tuple(DOCUMENT_INSTRUCTIONS))
    parser.add_argument("--seed-manifest", type=StoragePath, required=True)
    parser.add_argument("--output", type=StoragePath, default=REPAIR_OUTPUT)
    args = parser.parse_args()
    rows = qualified_seed_rows(args.seed_manifest, args.family)
    if args.family == "longbench-v2" and any(row["token_count"] < 32_768 for row in rows):
        raise ValueError("Each LongBench document must cover at least 32,768 source tokens")
    admit(args.family, document_records(rows, args.family), DOCUMENT_INSTRUCTIONS[args.family], output=args.output)


if __name__ == "__main__":
    main()
