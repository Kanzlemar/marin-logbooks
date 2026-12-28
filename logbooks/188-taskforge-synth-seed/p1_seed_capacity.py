# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Measure distinct real-source capacity and residual n-gram duplication."""

import argparse
import json
from collections import Counter
from hashlib import sha256
from random import Random

import dupekit
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from finestore.rl.licenses import LicenseVerdict, license_verdict
from huggingface_hub import hf_hub_download
from marin.datakit.decon_keys import text_stream
from rigging.filesystem.storage_path import StoragePath

NUMINA_REPO = "project-numina/NuminaMath-1.5"
NUMINA_REVISION = "1b05109f9e5c1ad06c0663519502416c30b300f8"
NUMINA_LICENSE = "apache-2.0"
NUMINA_FILES = tuple(f"data/train-{index:05d}-of-00003.parquet" for index in range(3))
NUMINA_COLUMNS = (
    "problem",
    "problem_is_valid",
    "solution_is_valid",
    "question_type",
    "problem_type",
    "source",
    "synthetic",
)
SAMPLE_SIZE = 1000
SIGNATURES = 128
NGRAM = 13
NEAR_DUPLICATE = 0.8
SEED = 1881432
FAMILY_BY_TYPE = {
    "math-word-problem": "imo-answerbench",
    "proof": "imo-proofbench",
}


class Population:
    """Seed identity census with a uniform sample of the eligible distinct identities."""

    def __init__(self):
        self.identities = set()
        self.sample = []
        self.rng = Random(SEED)
        self.categories = Counter()
        self.source_counts = Counter()
        self.exact_duplicates = 0

    def add(self, identity, category, source, seed):
        if identity in self.identities:
            self.exact_duplicates += 1
            return
        self.identities.add(identity)
        self.categories[category] += 1
        self.source_counts[source] += 1
        index = self.rng.randrange(len(self.identities))
        if len(self.sample) < SAMPLE_SIZE:
            self.sample.append(seed)
        elif index < SAMPLE_SIZE:
            self.sample[index] = seed


def near_duplicates(rows, *, ngram_size=NGRAM):
    text = pa.record_batch({"text": [row["text"] for row in rows]})
    pipeline = [
        dupekit.Transformation.CleanText(input_col="text", output_col="clean"),
        dupekit.Transformation.MinHash(
            input_col="clean", output_col="signature", num_perms=SIGNATURES, ngram_size=ngram_size, seed=SEED
        ),
    ]
    signatures = dupekit.transform(text, pipeline)["signature"].to_pylist()
    measured = [index for index, signature in enumerate(signatures) if signature is not None]
    if not measured:
        return {"measured": 0, "flags": 0, "rate": None, "matching_pairs": 0}
    matrix = np.asarray([signatures[index] for index in measured])
    matched = np.zeros(len(measured), dtype=bool)
    pairs = 0
    for start in range(0, len(measured), 32):
        end = min(start + 32, len(measured))
        similarities = (matrix[start:end, None, :] == matrix[None, :, :]).mean(axis=-1)
        for index, row in enumerate(similarities, start=start):
            flags = row[index + 1 :] >= NEAR_DUPLICATE
            if flags.any():
                matched[index] = True
                matched[index + 1 :] |= flags
                pairs += int(flags.sum())
    return {
        "measured": len(measured),
        "flags": int(matched.sum()),
        "rate": float(matched.mean()),
        "matching_pairs": pairs,
        "ngrams": ngram_size,
        "minhash_permutations": SIGNATURES,
        "similarity_threshold": NEAR_DUPLICATE,
    }


def numina(output):
    if license_verdict((NUMINA_LICENSE,)) is not LicenseVerdict.ALLOWED:
        raise ValueError("The pinned NuminaMath license must pass the Marin allowlist")
    populations = {family: Population() for family in sorted(set(FAMILY_BY_TYPE.values()))}
    observed = Counter()
    for name in NUMINA_FILES:
        local = hf_hub_download(repo_id=NUMINA_REPO, filename=name, repo_type="dataset", revision=NUMINA_REVISION)
        parquet = pq.ParquetFile(local)
        row_index = 0
        for batch in parquet.iter_batches(batch_size=2048, columns=list(NUMINA_COLUMNS)):
            for row in batch.to_pylist():
                row_index += 1
                kind = (row["question_type"] or "").casefold().strip()
                observed[kind] += 1
                family = FAMILY_BY_TYPE.get(kind)
                if (
                    family is None
                    or row["synthetic"] is not False
                    or row["problem_is_valid"] != "Yes"
                    or row["solution_is_valid"] != "Yes"
                ):
                    continue
                problem = row["problem"] or ""
                stream = text_stream(problem)
                if len(stream) < NGRAM:
                    continue
                identity = sha256(stream.encode()).hexdigest()
                category = (row["problem_type"] or "unclassified").strip()
                source = (row["source"] or "unknown").strip()
                populations[family].add(
                    identity,
                    category,
                    source,
                    {
                        "seed_id": identity,
                        "text": problem,
                        "category": category,
                        "source": source,
                        "source_row": f"{name}:{row_index - 1}",
                    },
                )
        if row_index != parquet.metadata.num_rows:
            raise ValueError(f"Numina census did not cover all rows in {name}")
        print("P1_SEED_NUMINA_FILE", name, row_index, flush=True)
    print("P1_SEED_NUMINA_TYPES", json.dumps(observed, sort_keys=True), flush=True)
    for family, population in populations.items():
        quality = near_duplicates(population.sample)
        receipt = {
            "family": family,
            "source": NUMINA_REPO,
            "revision": NUMINA_REVISION,
            "license": NUMINA_LICENSE,
            "license_card": f"https://huggingface.co/datasets/{NUMINA_REPO}/blob/{NUMINA_REVISION}/README.md",
            "phase": "pre_eval_decontamination",
            "distinct_capacity": len(population.identities),
            "exact_duplicate_rows": population.exact_duplicates,
            "categories": population.categories,
            "upstream_source_counts": population.source_counts,
            "sample_size": len(population.sample),
            "near_duplicate": quality,
        }
        target = output / family
        (target / "capacity.json").write_text(json.dumps(receipt, sort_keys=True))
        (target / "sample.json").write_text(json.dumps(population.sample, ensure_ascii=False))
        print("P1_SEED_CAPACITY", family, len(population.identities), json.dumps(quality), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=StoragePath)
    args = parser.parse_args()
    numina(args.output)


if __name__ == "__main__":
    main()
