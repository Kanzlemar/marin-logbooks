# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Locate revision-bearing columns and file counts across the staged Datakit corpus views."""

import argparse
import json
from collections import Counter

from pyarrow import parquet as pq
from rigging.filesystem.factory import url_to_fs
from rigging.filesystem.storage_path import StoragePath


def inspect(source: dict, *, sample_metadata: bool = False) -> dict:
    files = sorted((StoragePath(source["parquet_root"]) / "**/*.parquet").glob(), key=str)
    schemas = []
    metadata_keys = Counter()
    source_licenses = Counter()
    language = Counter()
    examples = {0, len(files) // 2, len(files) - 1} if sample_metadata and files else set(range(min(3, len(files))))
    for index in sorted(examples):
        file = files[index]
        fs, key = url_to_fs(str(file))
        with fs.open(key, "rb", cache_type="none") as stream:
            parquet = pq.ParquetFile(stream)
            schema = parquet.schema_arrow
            schemas.append({
                "path": str(file),
                "raw_rows": parquet.metadata.num_rows,
                "fields": [field.name for field in schema],
                "metadata_keys": sorted(key.decode(errors="replace") for key in (schema.metadata or {})),
            })
            if sample_metadata and "metadata" in schema.names and parquet.num_row_groups:
                groups = sorted({0, parquet.num_row_groups // 2, parquet.num_row_groups - 1})
                for group in groups:
                    batches = parquet.iter_batches(batch_size=64, row_groups=[group], columns=["metadata"])
                    for row in next(batches).to_pylist():
                        raw = row["metadata"]
                        value = json.loads(raw) if isinstance(raw, str) else raw
                        if not isinstance(value, dict):
                            continue
                        metadata_keys.update(value.keys())
                        source_licenses[str(value.get("license"))] += 1
                        language[str(value.get("language"))] += 1
    return {
        "name": source["name"],
        "normalization_artifact": source["normalization_artifact"],
        "parquet_shards": len(files),
        "schema_samples": schemas,
        "sampled_metadata_fields": dict(metadata_keys),
        "sampled_licenses": dict(source_licenses),
        "sampled_languages": dict(language),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inventory", type=StoragePath)
    parser.add_argument("output", type=StoragePath)
    parser.add_argument("--sources", nargs="+")
    parser.add_argument("--sample-metadata", action="store_true")
    args = parser.parse_args()
    entries = json.loads(args.inventory.read_text())
    results = [
        inspect(entry, sample_metadata=args.sample_metadata)
        for entry in entries
        if entry["exists"] and (args.sources is None or entry["name"] in args.sources)
    ]
    if args.sources is not None and {row["name"] for row in results} != set(args.sources):
        raise ValueError("One or more requested Datakit views are missing")
    args.output.write_text(json.dumps(results, sort_keys=True))
    for row in results:
        print("P1_DATAKIT_PROFILE", row["name"], row["parquet_shards"], [
            item["fields"] for item in row["schema_samples"][:1]
        ], flush=True)
        if args.sample_metadata:
            print("P1_DATAKIT_LICENSE_SAMPLE", row["name"], json.dumps(row["sampled_licenses"], sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
