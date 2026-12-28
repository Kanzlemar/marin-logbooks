# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Measure distinct licensed physics sources for rendered, original physics tasks."""

import argparse
import json
import re
from hashlib import sha256

from decon_variants import reference_rows
from marin.datakit.decon_keys import text_stream
from p1_seed_capacity import Population, near_duplicates
from pyarrow import parquet as pq
from rigging.filesystem.factory import url_to_fs
from rigging.filesystem.storage_path import StoragePath

ARXIV = re.compile(
    r"(?:arxiv\.org/(?:abs|pdf)/|(?:10\.48550/)?arxiv[:.]\s*)"
    r"(\d{4}\.\d{4,5}|[a-z-]+(?:\.[a-z]{2})?/\d{7})",
    re.I,
)
MIN_DOCUMENT_CHARS = 3000


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scoped_papers", type=StoragePath)
    parser.add_argument("references", type=StoragePath)
    parser.add_argument("output", type=StoragePath)
    parser.add_argument("--minimum-content-chars", type=int, default=MIN_DOCUMENT_CHARS)
    args = parser.parse_args()
    provenance = json.loads((args.scoped_papers / "receipt.json").read_text())
    keys = json.loads((args.scoped_papers / "physics-ids.json").read_text())
    manifest = json.loads((args.references / "_manifest.json").read_text())
    if manifest["status"] != "complete":
        raise ValueError("Physics source capacity requires the sealed T6 references")
    cited = {
        paper.casefold()
        for entry in manifest["benchmarks"]
        for row in reference_rows(args.references, entry)
        for paper in ARXIV.findall(row["text"])
    }
    candidates = {row["paper_id"]: row for row in keys if row["paper_id"].casefold() not in cited}
    sources = sorted({row["source_shard"] for row in candidates.values()})
    population = Population()
    observed = set()
    for uri in sources:
        fs, key = url_to_fs(uri)
        with fs.open(key, "rb", cache_type="none") as stream:
            for batch in pq.ParquetFile(stream).iter_batches(batch_size=64, columns=["source_id", "text"]):
                for row in batch.to_pylist():
                    seed = candidates.get(row["source_id"])
                    if seed is None or seed["source_shard"] != uri:
                        continue
                    observed.add(row["source_id"])
                    text = row["text"]
                    if not text or len(text) < args.minimum_content_chars:
                        continue
                    stream_text = text_stream(text)
                    if len(stream_text) < args.minimum_content_chars:
                        continue
                    identity = sha256(stream_text.encode()).hexdigest()
                    population.add(identity, seed["primary_category"], seed["license"], {
                        **seed, "seed_id": identity, "text": text
                    })
        print("P1_PHYSICS_CAPACITY_SHARD", len(observed), len(population.identities), flush=True)
    if observed != candidates.keys():
        raise ValueError("Licensed arXiv IDs could not be joined to every materialized document")
    receipt = {
        "family": "physics-verified",
        "phase": "before_selected_seed_content_decontamination",
        "source": provenance,
        "candidate_ids_cited_in_eval": len(keys) - len(candidates),
        "minimum_content_chars": args.minimum_content_chars,
        "distinct_capacity": len(population.identities),
        "exact_duplicate_rows": population.exact_duplicates,
        "categories": population.categories,
        "source_license_counts": population.source_counts,
        "near_duplicate": near_duplicates(population.sample),
    }
    (args.output / "capacity.json").write_text(json.dumps(receipt, sort_keys=True))
    (args.output / "sample.json").write_text(json.dumps(population.sample, sort_keys=True))
    print("P1_PHYSICS_CAPACITY", len(population.identities), len(cited), json.dumps(receipt["near_duplicate"]), flush=True)


if __name__ == "__main__":
    main()
