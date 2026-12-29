# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Prepare held-out comparisons and seal the screened long-document shortlist."""

import argparse
import json
from collections import Counter
from hashlib import sha256

from p1_decon import CONTROL_COUNT, L1_RECEIPT, prepare_pairs, read, write
from rigging.filesystem.storage_path import StoragePath


def prepare(lexical: StoragePath, references: StoragePath, output: StoragePath) -> None:
    source = (lexical / "seed-screen-input.json").read_bytes()
    seeds = json.loads(source)
    matches = read(lexical / "seed-retrieval-tfidf.json")
    lexical_receipt = read(lexical / "receipt.json")
    if lexical_receipt["sampled"] != len(seeds) or len({row["id"] for row in seeds}) != len(seeds):
        raise ValueError("The screened long-document shortlist changed")
    if any(not row["matches"] for row in matches):
        raise ValueError("The long-document comparison needs a held-out match for each excerpt")
    (output / "seed-screen-input.json").write_bytes(source)
    prepare_pairs(seeds, matches, output, references)


def seal(lexical: StoragePath, comparison: StoragePath) -> None:
    source = (lexical / "seed-screen-input.json").read_bytes()
    if source != (comparison / "seed-screen-input.json").read_bytes():
        raise ValueError("L1 and L2 must cover the same long-document excerpts")
    seeds = json.loads(source)
    l1 = read(lexical / L1_RECEIPT)
    receipt = read(comparison / "l2-receipt.json")
    verdicts = read(comparison / "l2-verdicts.json")
    pairs = read(comparison / "pairs.json")
    ids = {row["id"] for row in seeds}
    flags = set(l1["flagged_seed_ids"])
    if (
        set(verdicts) != ids
        or {pair["seed"] for pair in pairs if pair["seed"] is not None} != ids
        or receipt["pairs"] != len(pairs)
        or any(
            receipt[key] != CONTROL_COUNT
            for key in ("known_positives", "screen_positive_hits", "verified_positive_hits")
        )
        or l1["families"]["long-document"]["submitted"] != len(seeds)
        or not flags <= ids
    ):
        raise ValueError("Long-document holdout receipts are incomplete")
    rows = [
        {
            "id": row["id"],
            "source": row["source"],
            "target_tokens": row["target_tokens"],
            "token_count": row["token_count"],
            "excerpt_sha256": sha256(row["text"].encode()).hexdigest(),
            "l1_flag": row["id"] in flags,
            "l2_verdict": verdicts[row["id"]]["verdict"],
        }
        for row in seeds
    ]
    counts = Counter(row["l2_verdict"] for row in rows)
    write(comparison / "screened-seeds.json", {
        "source_sha256": sha256(source).hexdigest(),
        "l1_receipt": str(lexical / L1_RECEIPT),
        "l2_receipt": str(comparison / "l2-receipt.json"),
        "rows": rows,
    })
    print("P1_LONG_SEED_SCREENED", len(rows), len(flags), dict(counts), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("prepare", "seal"))
    parser.add_argument("lexical", type=StoragePath)
    parser.add_argument("comparison", type=StoragePath)
    parser.add_argument("--references", type=StoragePath)
    args = parser.parse_args()
    if args.stage == "prepare":
        if args.references is None:
            parser.error("Preparation requires --references")
        prepare(args.lexical, args.references, args.comparison)
    else:
        seal(args.lexical, args.comparison)


if __name__ == "__main__":
    main()
