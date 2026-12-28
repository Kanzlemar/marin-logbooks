# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Prepare and seal physics seed selections using the standard two-teacher L2 screen."""

import argparse
import json
from collections import Counter, defaultdict
from hashlib import sha256
from random import Random

from decon_variants import reference_rows
from p1_decon import CONTROL_COUNT, WINDOW, windows
from p1_numina_seed_screen import read
from p1_physics_domains import PRIMARY_DOMAIN
from p1_physics_seed_screen import FAMILY
from rigging.filesystem.storage_path import StoragePath

QUOTAS = {
    "atomic physics": 8,
    "classical mechanics": 9,
    "electromagnetism": 9,
    "optics": 8,
    "quantum mechanics": 8,
    "thermodynamics and statistical mechanics": 8,
}
CANDIDATES_PER_DOMAIN = 16


def prepare(capacity: StoragePath, lexical: StoragePath, references: StoragePath, destination: StoragePath):
    manifest = read(references / "_manifest.json")
    l1 = read(lexical / "seed-decon-encoder-cpu.json")
    if l1["references"] != {entry["name"]: entry["expected_records"] for entry in manifest["benchmarks"]}:
        raise ValueError("The physics encoder receipt used a different held-out inventory")
    samples = read(capacity / "sample.json")
    if l1["families"][FAMILY]["submitted"] != len(samples):
        raise ValueError("The physics encoder receipt did not cover the seed sample")
    matches = {item["seed"]: item["matches"] for item in read(lexical / "seed-retrieval-tfidf.json")}
    flagged = set(l1["flagged_seed_ids"])
    seeds = []
    coverage = Counter()
    for row in sorted(samples, key=lambda item: sha256(("188-physics:" + item["seed_id"]).encode()).digest()):
        identity = f"{FAMILY}/{row['seed_id']}"
        domain = PRIMARY_DOMAIN[row["primary_category"]]
        if identity in flagged or identity not in matches or coverage[domain] >= CANDIDATES_PER_DOMAIN:
            continue
        coverage[domain] += 1
        seeds.append({**row, "id": identity, "family": FAMILY, "category": domain})
    if any(coverage[domain] < quota for domain, quota in QUOTAS.items()):
        raise ValueError(f"The physics shortlist lacks screened candidates in one or more domains: {coverage}")
    refs = {
        row["id"]: row["text"]
        for entry in manifest["benchmarks"]
        for row in reference_rows(references, entry)
    }
    controls = Random(1881432).sample(
        sorted(key for key, text in refs.items() if key.startswith(FAMILY + ":") and 80 <= len(text) <= WINDOW),
        CONTROL_COUNT,
    )
    pairs = [
        {"seed": None, "reference": key, "similarity": 1.0, "eval_text": refs[key],
         "document_excerpt": refs[key], "known_positive": True}
        for key in controls
    ]
    for row in seeds:
        for match in matches[row["id"]]:
            reference = refs[match["reference"]]
            excerpt = windows(row["text"], reference)
            pairs.append({
                "seed": row["id"],
                "reference": match["reference"],
                "similarity": match["score"],
                "eval_text": windows(reference, excerpt),
                "document_excerpt": excerpt,
                "known_positive": False,
            })
    (destination / "seed-screen-input.json").write_text(json.dumps(seeds, ensure_ascii=False))
    (destination / "pairs.json").write_text(json.dumps(pairs, ensure_ascii=False))
    print("P1_PHYSICS_L2_PREPARED", len(seeds), len(pairs), json.dumps(coverage, sort_keys=True), flush=True)


def finalize(capacity: StoragePath, comparison: StoragePath, output: StoragePath):
    receipt_path = comparison / "l2-receipt.json"
    receipt = read(receipt_path)
    seeds = read(comparison / "seed-screen-input.json")
    verdicts = read(comparison / "l2-verdicts.json")
    if (
        receipt["pairs"] != len(read(comparison / "pairs.json"))
        or receipt["known_positives"] != CONTROL_COUNT
        or receipt["screen_positive_hits"] != CONTROL_COUNT
        or receipt["verified_positive_hits"] != CONTROL_COUNT
        or set(verdicts) != {row["id"] for row in seeds}
    ):
        raise ValueError("Physics L2 lacks complete comparisons or verified positive controls")
    census_path = capacity / "capacity.json"
    census = read(census_path)
    categories = Counter()
    for subject, count in census["categories"].items():
        categories[PRIMARY_DOMAIN[subject]] += count
    if sum(categories.values()) != census["distinct_capacity"] or census["distinct_capacity"] < 50_000:
        raise ValueError("The physics corpus lacks the minimum distinct scope-matched capacity")
    eligible = defaultdict(list)
    for row in seeds:
        if verdicts[row["id"]]["verdict"] == "INDEPENDENT":
            eligible[row["category"]].append(row)
    if any(len(eligible[domain]) < count for domain, count in QUOTAS.items()):
        raise ValueError("The physics L2 shortlist does not cover all benchmark quotas")
    document_evidence = census["source"]
    rows = []
    for domain, count in QUOTAS.items():
        for row in eligible[domain][:count]:
            rows.append({
                "seed_id": row["seed_id"],
                "category": domain,
                "title": f"arXiv abstract in {row['primary_category']}",
                "text": row["text"],
                "text_sha256": sha256(row["text"].encode()).hexdigest(),
                "source_url": row["source_url"],
                "source_revision": document_evidence["document_artifact"],
                "license": row["license"],
                "license_receipt": document_evidence["document_license_evidence"],
                "sft_overlap": {"v9": None, "v10": None},
            })
    qualification = {
        "family": FAMILY,
        "distinct_eligible_seeds": census["distinct_capacity"],
        "capacity_scope": "licensed scoped physics abstracts after cited-paper exclusion and before selected holdout screening",
        "eligible_by_category": categories,
        "category_quotas": QUOTAS,
        "near_duplicate": census["near_duplicate"],
        "eval_decontamination_receipt": str(receipt_path),
        "source_capacity_receipt": str(census_path),
    }
    output.write_text(json.dumps({"qualification": qualification, "rows": rows}, ensure_ascii=False, sort_keys=True))
    print("P1_PHYSICS_SELECTION", len(rows), json.dumps(QUOTAS, sort_keys=True), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    first = commands.add_parser("prepare")
    first.add_argument("capacity", type=StoragePath)
    first.add_argument("lexical", type=StoragePath)
    first.add_argument("references", type=StoragePath)
    first.add_argument("destination", type=StoragePath)
    second = commands.add_parser("finalize")
    second.add_argument("capacity", type=StoragePath)
    second.add_argument("comparison", type=StoragePath)
    second.add_argument("output", type=StoragePath)
    args = parser.parse_args()
    if args.action == "prepare":
        prepare(args.capacity, args.lexical, args.references, args.destination)
    else:
        finalize(args.capacity, args.comparison, args.output)


if __name__ == "__main__":
    main()
