# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Compare Numina seed samples with the RL prompt panel used to filter V9."""

import argparse
import json
from collections import Counter, defaultdict
from hashlib import sha256

from marin.datakit.decon_keys import text_stream
from overlap import WIDTH, ngrams
from p1_v9_prompt_capacity import PROMPT_ROOT
from pyarrow import parquet as pq
from rigging.filesystem.factory import url_to_fs
from rigging.filesystem.storage_path import StoragePath

MATCH_FRACTION = 0.75


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("seed_source", type=StoragePath)
    parser.add_argument("output", type=StoragePath)
    args = parser.parse_args()
    seeds = json.loads(args.seed_source.read_text())
    manifest_path = PROMPT_ROOT / "manifest.json"
    raw_manifest = manifest_path.read_bytes()
    manifest = json.loads(raw_manifest)
    files = sorted((PROMPT_ROOT / "corpus/**/*.parquet").glob(), key=str)
    if manifest["status"] != "COMPLETE" or not files:
        raise ValueError("Overlap requires the sealed RL prompt filter panel")

    exact = defaultdict(list)
    owners = defaultdict(list)
    counts = {}
    for item in seeds:
        seed_id = item["id"]
        exact[text_stream(item["text"])].append(seed_id)
        grams = set(ngrams(item["text"]))
        counts[seed_id] = len(grams)
        for gram in grams:
            owners[gram].append(seed_id)
    best: dict[str, tuple[float, str]] = {}
    observed = 0

    def remember(seed: str, score: float, row_id: str) -> None:
        if score >= MATCH_FRACTION and (seed not in best or best[seed] < (score, row_id)):
            best[seed] = (score, row_id)

    for path in files:
        fs, key = url_to_fs(str(path))
        with fs.open(key, "rb", cache_type="none") as stream:
            for batch in pq.ParquetFile(stream).iter_batches(batch_size=256, columns=["id", "text"]):
                for row in batch.to_pylist():
                    observed += 1
                    text = row["text"]
                    if not text:
                        continue
                    for seed in exact.get(text_stream(text), ()):
                        remember(seed, 1.0, row["id"])
                    hits = Counter(
                        seed for gram in set(ngrams(text)) for seed in owners.get(gram, ())
                    )
                    for seed, value in hits.items():
                        remember(seed, value / counts[seed], row["id"])
        print("P1_V9_SEED_OVERLAP_SCAN", observed, len(best), flush=True)
    if observed != manifest["totals"]["prompts"]:
        raise ValueError("The prompt scan does not cover the V9 manifest count")
    cohort = Counter(item["family"] for item in seeds if item["id"] in best)
    receipt = {
        "purpose": "informational_rl_prompt_filter_overlap",
        "source_seed_count": len(seeds),
        "source_seed_input": str(args.seed_source),
        "rl_prompt_manifest": str(manifest_path),
        "rl_prompt_manifest_sha256": sha256(raw_manifest).hexdigest(),
        "rl_prompts": observed,
        "ngram_width": WIDTH,
        "containment_threshold": MATCH_FRACTION,
        "matched_by_family": dict(cohort),
        "matches": {
            seed: {"containment": match[0], "rl_prompt_id": match[1]}
            for seed, match in sorted(best.items())
        },
    }
    args.output.write_text(json.dumps(receipt, sort_keys=True))
    print("P1_V9_SEED_OVERLAP", len(seeds), observed, json.dumps(cohort, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
