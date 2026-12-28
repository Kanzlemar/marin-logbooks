# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Locate CC0 arXiv abstracts in the published physics benchmark domains."""

import argparse
import json
from collections import Counter

from p1_arxiv_scope_capacity import METADATA, REVISION, papers, subject_metadata
from p1_physics_domains import BENCHMARK_SCOPE, PRIMARY_DOMAIN
from rigging.filesystem.storage_path import StoragePath

SOURCE = "cp/arxiv_abstracts"
LICENSE_CARD = "https://huggingface.co/datasets/common-pile/arxiv_abstracts_filtered"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inventory", type=StoragePath)
    parser.add_argument("output", type=StoragePath)
    args = parser.parse_args()
    (entry,) = [
        item for item in json.loads(args.inventory.read_text())
        if item["name"] == SOURCE and item["exists"]
    ]
    subjects = {}
    files = set()
    for path, batch in subject_metadata():
        files.add(path)
        for row in batch:
            tags = (row["categories"] or "").split()
            if tags and tags[0] in PRIMARY_DOMAIN and all(not tag.startswith(("q-bio", "cs.CR")) for tag in tags):
                subjects[row["id"]] = tags[0]
    records, physical = papers(entry, subjects)
    eligible = [
        {**paper, "primary_category": subjects[key], "domain": PRIMARY_DOMAIN[subjects[key]]}
        for key, paper in records.items()
        if paper["license"] == "cc0-1.0"
    ]
    domains = Counter(row["domain"] for row in eligible)
    receipt = {
        "benchmark_scope": BENCHMARK_SCOPE,
        "document_artifact": entry["normalization_artifact"],
        "document_license_evidence": LICENSE_CARD,
        "metadata_revision": f"https://huggingface.co/datasets/{METADATA}/tree/{REVISION}",
        "metadata_shards": len(files),
        "document_physical_rows": physical,
        "phase": "pre_eval_decontamination",
        "physics_scope_distinct": len(eligible),
        "primary_domains": dict(domains),
    }
    (args.output / "receipt.json").write_text(json.dumps(receipt, sort_keys=True))
    (args.output / "physics-ids.json").write_text(json.dumps(eligible, sort_keys=True))
    print("P1_PHYSICS_ABSTRACT_SCOPE", len(eligible), json.dumps(domains, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
