# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Merge document census shards and audit a uniform near-duplicate sample in-region."""

import argparse
import json
from bisect import bisect_right
from collections import Counter, defaultdict
from itertools import accumulate
from random import Random

from p1_datakit_long_capacity import files
from p1_seed_capacity import SAMPLE_SIZE, SEED, near_duplicates
from pyarrow import parquet as pq
from rigging.filesystem.factory import url_to_fs
from rigging.filesystem.storage_path import StoragePath

LENGTHS = (32_768, 65_536, 131_072)


def sample_text(rows: list[dict]) -> list[dict]:
    shards = defaultdict(list)
    for row in rows:
        shards[row["source_parquet"]].append(row)
    sample = []
    for path, members in sorted(shards.items()):
        fs, key = url_to_fs(path)
        with fs.open(key, "rb", cache_type="none") as stream:
            parquet = pq.ParquetFile(stream)
            boundaries = [0, *accumulate(parquet.metadata.row_group(i).num_rows for i in range(parquet.num_row_groups))]
            groups = defaultdict(list)
            for row in members:
                group = bisect_right(boundaries, row["source_row"]) - 1
                groups[group].append(row)
            for index, items in groups.items():
                text = parquet.read_row_group(index, columns=["text"])["text"]
                for row in items:
                    value = text[row["source_row"] - boundaries[index]].as_py()
                    sample.append({**row, "text": value})
    return sample


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("profile", type=StoragePath)
    parser.add_argument("output", type=StoragePath)
    parser.add_argument("--shards", type=int, required=True)
    args = parser.parse_args()
    components = files(json.loads(args.profile.read_text()))
    parts = [
        json.loads((args.output / "parts" / f"{index:02d}.json").read_text())
        for index in range(args.shards)
    ]
    pins = {(part["tokenizer"], part["tokenizer_manifest_sha256"]) for part in parts}
    if len(pins) != 1:
        raise ValueError("Document length census shards used different tokenization")
    census = Counter()
    distinct = {}
    for index, part in enumerate(parts):
        expected = [str(path) for _, path in components[index :: args.shards]]
        if part["job_shard"] != index or part["job_shards"] != args.shards or part["input_shards"] != expected:
            raise ValueError("The source census shard failed its exact membership check")
        census.update(part["raw_rows_by_source"])
        for row in part["eligible"]:
            previous = distinct.get(row["seed_id"])
            if previous is None or row["tokens"] > previous["tokens"]:
                distinct[row["seed_id"]] = row

    population = list(distinct.values())
    sample = Random(SEED).sample(population, min(SAMPLE_SIZE, len(population)))
    overlap = near_duplicates(sample_text(sample)) if sample else {"measured": 0, "flags": 0, "rate": None}
    tiers = {count: sum(row["tokens"] >= count for row in population) for count in LENGTHS}
    by_source = {
        source: {
            count: sum(row["source"] == source and row["tokens"] >= count for row in population)
            for count in LENGTHS
        }
        for source in sorted(census)
    }
    (tokenizer, pin), = pins
    receipt = {
        "phase": "before_heldout_decontamination",
        "tokenizer": tokenizer,
        "tokenizer_manifest_sha256": pin,
        "input_shards": len(components),
        "raw_rows_by_source": dict(census),
        "distinct_at_length": tiers,
        "distinct_at_length_by_source": by_source,
        "near_duplicate": overlap,
        "source_license_evidence": parts[0]["source_license_evidence"],
    }
    (args.output / "receipt.json").write_text(json.dumps(receipt, sort_keys=True))
    (args.output / "sample-index.json").write_text(json.dumps(sample, sort_keys=True))
    print("P1_DATAKIT_LONG_CAPACITY", json.dumps(receipt, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
