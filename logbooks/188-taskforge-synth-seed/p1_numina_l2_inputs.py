# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Prepare double-reviewed holdout comparisons for a broad math seed cohort."""

import argparse
import json
import re
from collections import Counter
from hashlib import sha256
from random import Random

from decon_variants import reference_rows
from p1_decon import CONTROL_COUNT, WINDOW
from rigging.filesystem.storage_path import StoragePath

TOPICS = ("algebra", "combinatorics", "geometry", "number theory")
FAMILIES = ("imo-answerbench", "imo-proofbench")
DRAW_PER_TOPIC = 20
FIGURE = re.compile(r"!\[|\[asy\]|\\includegraphics|\b(?:diagram|figure)\s+(?:below|above|shown)\b", re.I)


def read(path: StoragePath) -> object:
    return json.loads(path.read_bytes())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("qualification", type=StoragePath)
    parser.add_argument("references", type=StoragePath)
    parser.add_argument("output", type=StoragePath)
    args = parser.parse_args()
    qualified = args.qualification
    lexical = qualified / "lexical"
    manifest = read(args.references / "_manifest.json")
    l1 = read(lexical / "seed-decon-encoder-cpu.json")
    if l1["references"] != {entry["name"]: entry["expected_records"] for entry in manifest["benchmarks"]}:
        raise ValueError("The encoder receipt used a different held-out inventory")
    flagged = frozenset(l1["flagged_seed_ids"])
    retrieval = {row["seed"]: row["matches"] for row in read(lexical / "seed-retrieval-tfidf.json")}
    seeds = []
    quotas = Counter()
    for family in FAMILIES:
        sample = read(qualified / family / "sample.json")
        if l1["families"][family]["submitted"] != len(sample):
            raise ValueError(f"The encoder receipt missed source sample rows in {family}")
        for sample_row in sorted(sample, key=lambda row: sha256(("188-l2:" + row["seed_id"]).encode()).hexdigest()):
            identity = f"{family}/{sample_row['seed_id']}"
            text = sample_row["text"]
            category = sample_row["category"].strip().casefold()
            if (
                category not in TOPICS
                or quotas[family, category] >= DRAW_PER_TOPIC
                or identity in flagged
                or identity not in retrieval
                or FIGURE.search(text)
            ):
                continue
            quotas[family, category] += 1
            seeds.append({**sample_row, "id": identity, "family": family, "category": category})

    if any(quotas[family, topic] < DRAW_PER_TOPIC for family in FAMILIES for topic in TOPICS):
        raise ValueError(f"The balanced math seed pool is short: {dict(quotas)}")

    refs = {
        row["id"]: row["text"]
        for entry in manifest["benchmarks"]
        for row in reference_rows(args.references, entry)
    }
    pairs = []
    for row in seeds:
        for match in retrieval[row["id"]]:
            pairs.append({
                "seed": row["id"],
                "reference": match["reference"],
                "similarity": match["score"],
                "eval_text": refs[match["reference"]][:WINDOW],
                "document_excerpt": row["text"][:WINDOW],
                "known_positive": False,
            })
    generator = Random(1881432)
    if CONTROL_COUNT % len(FAMILIES):
        raise ValueError("The exact controls must cover the math families equally")
    controls = [
        key
        for family in FAMILIES
        for key in generator.sample(
            sorted(key for key, text in refs.items() if key.startswith(family + ":") and 80 <= len(text) <= WINDOW),
            CONTROL_COUNT // len(FAMILIES),
        )
    ]
    exact = [
        {
            "seed": None,
            "reference": key,
            "similarity": 1.0,
            "eval_text": refs[key],
            "document_excerpt": refs[key],
            "known_positive": True,
        }
        for key in controls
    ]
    (args.output / "seed-screen-input.json").write_text(json.dumps(seeds, ensure_ascii=False))
    (args.output / "pairs.json").write_text(json.dumps(exact + pairs, ensure_ascii=False))
    print("P1_NUMINA_L2_INPUTS", len(seeds), len(pairs), len(exact), flush=True)


if __name__ == "__main__":
    main()
