# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Join subject categories to the licensed Common Pile arXiv paper records."""

import argparse
import json
from collections import Counter
from pathlib import PurePosixPath

from huggingface_hub import HfFileSystem
from pyarrow import parquet as pq
from rigging.filesystem.factory import url_to_fs
from rigging.filesystem.storage_path import StoragePath

METADATA = "librarian-bots/arxiv-metadata-snapshot"
REVISION = "7a91ec75077278829d2bc6db927294181261729b"
FULL_TEXT = "cp/arxiv_papers"
LICENCES = {
    "https://creativecommons.org/publicdomain/zero/1.0/": "cc0-1.0",
    "https://creativecommons.org/licenses/by/3.0/": "cc-by-3.0",
    "https://creativecommons.org/licenses/by/4.0/": "cc-by-4.0",
    "https://creativecommons.org/licenses/by-sa/4.0/": "cc-by-sa-4.0",
}
PHYSICS = frozenset({
    "astro-ph", "cond-mat", "gr-qc", "hep-ex", "hep-lat", "hep-ph", "hep-th",
    "math-ph", "nlin", "nucl-ex", "nucl-th", "physics", "quant-ph",
})


def license_id(value: str) -> str | None:
    key = value.rsplit(" - ", 1)[-1]
    return LICENCES.get(key)


def papers(entry: dict, primary_subjects: dict | None = None) -> tuple[dict, int]:
    result = {}
    physical = 0
    paths = sorted((StoragePath(entry["parquet_root"]) / "**/*.parquet").glob(), key=str)
    for path in paths:
        fs, key = url_to_fs(str(path))
        with fs.open(key, "rb", cache_type="none") as stream:
            for batch in pq.ParquetFile(stream).iter_batches(batch_size=2048, columns=["source_id", "metadata"]):
                for row in batch.to_pylist():
                    physical += 1
                    if primary_subjects is not None and row["source_id"] not in primary_subjects:
                        continue
                    metadata = row["metadata"]
                    metadata = json.loads(metadata) if isinstance(metadata, str) else metadata
                    if not metadata or not row["source_id"]:
                        continue
                    license_label = metadata.get("license") or ""
                    if identifier := license_id(license_label):
                        result.setdefault(row["source_id"], {
                            "paper_id": row["source_id"],
                            "license": identifier,
                            "source_url": metadata["url"],
                            "source_shard": str(path),
                        })
    return result, physical


def subject_metadata():
    fs = HfFileSystem(token=False)
    path = f"datasets/{METADATA}@{REVISION}/data/*.parquet"
    files = sorted(fs.glob(path))
    if not files:
        raise ValueError("The pinned arXiv metadata mirror has no Parquet shards")
    for file in files:
        with fs.open(file, "rb", block_size=4 * 1024**2) as stream:
            for batch in pq.ParquetFile(stream).iter_batches(batch_size=4096, columns=["id", "categories"]):
                yield PurePosixPath(file).name, batch.to_pylist()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inventory", type=StoragePath)
    parser.add_argument("output", type=StoragePath)
    args = parser.parse_args()
    (entry,) = [
        value for value in json.loads(args.inventory.read_text())
        if value["name"] == FULL_TEXT and value["exists"]
    ]
    records, physical = papers(entry)
    domains = Counter()
    counts = Counter()
    eligible = {}
    linked = set()
    files = set()
    for file, batch in subject_metadata():
        if file not in files:
            print("P1_ARXIV_SCOPE_METADATA", file, len(eligible), flush=True)
            files.add(file)
        for row in batch:
            paper = records.get(row["id"])
            if paper is None or not row["categories"]:
                continue
            tags = row["categories"].split()
            if paper["paper_id"] in linked:
                continue
            linked.add(paper["paper_id"])
            domain = tags[0].split(".", 1)[0]
            domains[domain] += 1
            if domain in PHYSICS and all(not tag.startswith(("q-bio", "cs.CR")) for tag in tags):
                eligible[paper["paper_id"]] = {**paper, "primary_category": tags[0], "domain": domain}
                counts[paper["license"]] += 1
    receipt = {
        "document_artifact": entry["normalization_artifact"],
        "metadata_revision": f"https://huggingface.co/datasets/{METADATA}/tree/{REVISION}",
        "metadata_shards": len(files),
        "document_physical_rows": physical,
        "licensed_distinct_documents": len(records),
        "linked_subject_counts": dict(domains),
        "physics_scope_distinct": len(eligible),
        "physics_scope_licenses": dict(counts),
        "phase": "pre_eval_decontamination",
    }
    (args.output / "receipt.json").write_text(json.dumps(receipt, sort_keys=True))
    (args.output / "physics-ids.json").write_text(json.dumps(list(eligible.values()), sort_keys=True))
    print("P1_ARXIV_SCOPE_CAPACITY", json.dumps(receipt, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
