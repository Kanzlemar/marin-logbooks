# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Resolve prompt-only SFT storage and row provenance without reading responses."""

import argparse
import json

from p1_sft_prompt_inputs import RELEASES, read
from p1_sft_seed_inventory import ROOT
from pyarrow import parquet as pq
from rigging.filesystem.factory import url_to_fs
from rigging.filesystem.storage_path import StoragePath


def parquet_schema(uri: str) -> list[dict[str, str]]:
    fs, key = url_to_fs(uri)
    with fs.open(key, "rb") as handle:
        schema = pq.ParquetFile(handle).schema_arrow
        return [{"field": field.name, "type": str(field.type)} for field in schema]


def source_paths(entry: object) -> list[str]:
    if isinstance(entry, str):
        return [entry] if entry.startswith("s3://") else []
    if isinstance(entry, list):
        return [path for item in entry for path in source_paths(item)]
    if isinstance(entry, dict):
        return [path for item in entry.values() for path in source_paths(item)]
    return []


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=StoragePath)
    args = parser.parse_args()
    results = {}
    for version, (episode, release) in RELEASES.items():
        root = ROOT / episode
        manifest = read(root / release / "manifest.json")
        ledger = read(StoragePath(manifest["inventory"]["uri"]))
        entries = ledger["sources"]
        if isinstance(entries, dict):
            entries = list(entries.values())
        paths = {path for row in entries for path in source_paths({"counts": row.get("counts"), "shards": row.get("shards")})}
        examples = []
        for candidate in sorted(path for path in paths if path.endswith(".parquet"))[:16]:
            if StoragePath(candidate).exists():
                examples.append({"path": candidate, "schema": parquet_schema(candidate)})
        prompt_root = root / "rl-prompts-v1"
        prompt_manifest = prompt_root / "manifest.json"
        dedicated = {}
        if prompt_manifest.exists():
            prompt = read(prompt_manifest)
            files = sorted(str(file) for file in (prompt_root / "corpus/**/*.parquet").glob())
            dedicated = {
                "manifest": str(prompt_manifest),
                "manifest_fields": sorted(prompt),
                "manifest_counts": {
                    key: value for key, value in prompt.items() if isinstance(value, int) and not isinstance(value, bool)
                },
                "parquet_shards": len(files),
                "schema": parquet_schema(files[0]) if files else [],
            }
        results[version] = {
            "inventory_uri": manifest["inventory"]["uri"],
            "source_components": len(entries),
            "inventory_storage_paths": sorted(paths),
            "example_schemas": examples,
            "dedicated_prompt_corpus": dedicated,
        }
        print(
            "P1_SFT_PROMPT_SCHEMA",
            version,
            json.dumps({"paths": len(paths), "examples": examples[:2], "dedicated": dedicated}, sort_keys=True),
            flush=True,
        )
    args.output.write_text(json.dumps(results, sort_keys=True))


if __name__ == "__main__":
    main()
