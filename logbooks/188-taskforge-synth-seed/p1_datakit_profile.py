# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Locate revision-bearing columns and file counts across the staged Datakit corpus views."""

import argparse
import json

from pyarrow import parquet as pq
from rigging.filesystem.factory import url_to_fs
from rigging.filesystem.storage_path import StoragePath


def inspect(source: dict) -> dict:
    files = sorted((StoragePath(source["parquet_root"]) / "**/*.parquet").glob(), key=str)
    schemas = []
    for file in files[:3]:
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
    return {
        "name": source["name"],
        "normalization_artifact": source["normalization_artifact"],
        "parquet_shards": len(files),
        "schema_samples": schemas,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inventory", type=StoragePath)
    parser.add_argument("output", type=StoragePath)
    args = parser.parse_args()
    entries = json.loads(args.inventory.read_text())
    results = [inspect(entry) for entry in entries if entry["exists"]]
    args.output.write_text(json.dumps(results, sort_keys=True))
    for row in results:
        print("P1_DATAKIT_PROFILE", row["name"], row["parquet_shards"], [
            item["fields"] for item in row["schema_samples"][:1]
        ], flush=True)


if __name__ == "__main__":
    main()
