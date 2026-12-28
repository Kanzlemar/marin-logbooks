# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Seal shortlists from independently reviewed Numina seed comparisons."""

import argparse
import json
from collections import Counter, defaultdict
from hashlib import sha256

from rigging.filesystem.storage_path import StoragePath

FAMILIES = ("imo-answerbench", "imo-proofbench")
QUOTAS = {"algebra": 13, "combinatorics": 13, "geometry": 12, "number theory": 12}


def read(path: StoragePath) -> dict | list:
    return json.loads(path.read_bytes())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("qualification", type=StoragePath)
    parser.add_argument("comparison", type=StoragePath)
    parser.add_argument("output", type=StoragePath)
    args = parser.parse_args()
    endpoint = args.comparison
    seeds = read(endpoint / "seed-screen-input.json")
    candidates = read(endpoint / "pairs.json")
    receipt = endpoint / "l2-receipt.json"
    review = read(receipt)
    verdicts = read(endpoint / "l2-verdicts.json")
    if (
        review.get("pairs") != len(candidates)
        or review.get("known_positives") != 20
        or review.get("screen_positive_hits") != 20
        or review.get("verified_positive_hits") != 20
        or set(verdicts) != {row["id"] for row in seeds}
    ):
        raise ValueError("Numina L2 lacks complete coverage or verified positive controls")
    overlap = read(args.qualification / "v9-prompt-overlap.json")
    eligible = defaultdict(list)
    for row in seeds:
        if verdicts[row["id"]]["verdict"] == "INDEPENDENT":
            eligible[row["family"], row["category"]].append(row)

    for family in FAMILIES:
        capacity = read(args.qualification / family / "capacity.json")
        revision = capacity["revision"]
        source = f"https://huggingface.co/datasets/{capacity['source']}/tree/{revision}"
        if capacity["family"] != family or capacity["phase"] != "pre_eval_decontamination":
            raise ValueError(f"Numina capacity receipt does not match {family}")
        scope = Counter()
        for category, count in capacity["categories"].items():
            scope[category.casefold().strip()] += count
        categories = {category: scope[category] for category in QUOTAS}
        if sum(categories.values()) < 50_000:
            raise ValueError(f"{family} has too few scope-matched source records")
        if any(len(eligible[family, category]) < quota for category, quota in QUOTAS.items()):
            raise ValueError(f"{family} has too few independent shortlist entries in one of its domains")
        selected = []
        for category, quota in QUOTAS.items():
            for row in eligible[family, category][:quota]:
                text = row["text"]
                selected.append({
                    "seed_id": row["seed_id"],
                    "category": category,
                    "title": f"NuminaMath competition {category} seed",
                    "text": text,
                    "text_sha256": sha256(text.encode()).hexdigest(),
                    "source_url": source,
                    "source_revision": revision,
                    "source_row": row["source_row"],
                    "license": capacity["license"],
                    "license_receipt": capacity["license_card"],
                    "sft_overlap": {"v9": None, "v10": None},
                    "v9_rl_prompt_filter_match": overlap["matches"].get(row["id"]),
                })
        data = {
            "qualification": {
                "family": family,
                "distinct_eligible_seeds": sum(categories.values()),
                "capacity_scope": "usable non-synthetic source problem census before selected holdout screening",
                "eligible_by_category": categories,
                "category_quotas": QUOTAS,
                "near_duplicate": capacity["near_duplicate"],
                "eval_decontamination_receipt": str(receipt),
                "source_capacity_receipt": str(args.qualification / family / "capacity.json"),
                "v9_rl_prompt_filter_receipt": str(args.qualification / "v9-prompt-overlap.json"),
            },
            "rows": selected,
        }
        (args.output / family / "seeds.json").write_text(json.dumps(data, ensure_ascii=False, sort_keys=True))
        print("P1_NUMINA_SELECTION", family, len(selected), sum(categories.values()), flush=True)


if __name__ == "__main__":
    main()
