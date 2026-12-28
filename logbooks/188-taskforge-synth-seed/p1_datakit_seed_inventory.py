# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Find materialized Datakit pretraining and prompt source artifacts for the P1 seed census."""

import argparse
import json

from marin.datakit.normalize import NormalizedData
from marin.datakit.sft_sources import all_sft_sources
from marin.datakit.sources import all_sources
from marin.execution.artifact import read_artifact
from rigging.filesystem.storage_path import StoragePath

PRETRAINING = frozenset(
    {
        "cp/arxiv_abstracts",
        "cp/arxiv_papers",
        "cp/caselaw",
        "cp/doab",
        "cp/library_of_congress",
        "cp/libretexts",
        "cp/oercommons",
        "cp/peS2o",
        "cp/peps",
        "cp/pre_1929_books",
        "cp/pressbooks",
        "cp/project_gutenberg",
        "cp/public_domain_review",
        "cp/pubmed",
        "cp/regulations",
        "cp/stackexchange",
        "cp/uk_hansard",
        "cp/wikiteam",
        "numinamath-1.5",
        "starcoder2/documentation",
        "swe-rebench-contree",
        "swe-rebench-openhands",
        "swe-zero-12m",
        "nemotron-terminal",
        "sec-edgar",
    }
)
CHAT_PREFIX = ("nemotron_sft/", "numinamath-1.5", "swe-rebench-openhands", "nemotron-terminal")


def record(kind, name, normalized):
    path = normalized.output_path
    artifact = StoragePath(path) / ".artifact.json"
    compatible = artifact.exists()
    item = {"kind": kind, "name": name, "normalization_artifact": str(artifact), "exists": compatible}
    if compatible:
        result = read_artifact(path, NormalizedData)
        item["parquet_root"] = str(result.main_output_dir)
        item["counters"] = {field: count for field, count in result.counters.items() if "doc" in field or "row" in field}
    return item


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=StoragePath)
    parser.add_argument("--pretraining-sources", nargs="+", choices=sorted(PRETRAINING))
    args = parser.parse_args()
    sources = set(args.pretraining_sources) if args.pretraining_sources else PRETRAINING
    rows = []
    for name, source in sorted(all_sources().items()):
        if name in sources:
            rows.append(record("pretraining", name, source.normalized))
    if not args.pretraining_sources:
        for name, source in sorted(all_sft_sources().items()):
            if name.startswith(CHAT_PREFIX):
                rows.append(record("chat", name, source.chat_steps[-1]))
    args.output.write_text(json.dumps(rows, sort_keys=True))
    print("P1_DATAKIT_SEED_INVENTORY", len(rows), sum(row["exists"] for row in rows), flush=True)
    for row in rows:
        print("P1_DATAKIT_SEED_SOURCE", json.dumps(row, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
