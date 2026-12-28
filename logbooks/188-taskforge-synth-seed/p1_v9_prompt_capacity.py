# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Measure candidate supply in the materialized V9 prompt-only artifact."""

import argparse
import json
from hashlib import sha256

from p1_seed_capacity import Population, near_duplicates
from p1_sft_seed_inventory import ROOT
from pyarrow import parquet as pq
from rigging.filesystem.factory import url_to_fs
from rigging.filesystem.storage_path import StoragePath
from marin.datakit.decon_keys import text_stream

PROMPT_ROOT = ROOT / "2026.11.22-v9-overthinking/rl-prompts-v1"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=StoragePath)
    args = parser.parse_args()
    manifest = json.loads((PROMPT_ROOT / "manifest.json").read_text())
    files = sorted((PROMPT_ROOT / "corpus/**/*.parquet").glob(), key=str)
    if not files:
        raise ValueError("V9 prompt census requires a materialized corpus")
    population = Population()
    raw = 0
    for file in files:
        fs, key = url_to_fs(str(file))
        with fs.open(key, "rb", cache_type="none") as stream:
            for batch in pq.ParquetFile(stream).iter_batches(batch_size=128, columns=["id", "text"]):
                for row in batch.to_pylist():
                    raw += 1
                    prompt = row["text"]
                    if not prompt:
                        continue
                    identity = sha256(text_stream(prompt).encode()).hexdigest()
                    population.add(identity, "unclassified", "v9-prompt-only", {
                        "seed_id": identity, "source_id": row["id"], "text": prompt,
                    })
    receipt = {
        "manifest_uri": str(PROMPT_ROOT / "manifest.json"),
        "manifest_sha256": sha256((PROMPT_ROOT / "manifest.json").read_bytes()).hexdigest(),
        "manifest_status": manifest.get("status"),
        "manifest_totals": manifest.get("totals"),
        "parquet_shards": len(files),
        "raw_prompt_rows": raw,
        "distinct_prompt_rows": len(population.identities),
        "exact_duplicate_rows": population.exact_duplicates,
        "near_duplicate": near_duplicates(population.sample),
        "qualification": "pre_provenance_and_eval_decontamination",
    }
    (args.output / "receipt.json").write_text(json.dumps(receipt, sort_keys=True))
    (args.output / "sample.json").write_text(json.dumps(population.sample, ensure_ascii=False))
    print("P1_V9_PROMPT_CAPACITY", json.dumps(receipt, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
