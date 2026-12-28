# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Measure the pinned public-domain natural-document subset of the #162 LCE release."""

import argparse
import json
from bisect import bisect_right
from collections import Counter, defaultdict
from hashlib import sha256
from itertools import accumulate
from random import Random

import numpy as np
from levanter.store.cache import TreeCache
from p1_seed_capacity import SAMPLE_SIZE, SEED, near_duplicates
from p1_seed_inventory import LCE
from rigging.filesystem.storage_path import StoragePath
from transformers import AutoTokenizer

PUBLIC_DOMAIN_COMPONENTS = {
    "cp_caselaw": "https://huggingface.co/datasets/common-pile/caselaw_access_project_filtered",
    "cp_library_of_congress": "https://huggingface.co/datasets/common-pile/library_of_congress",
    "cp_pre_1929_books": "https://huggingface.co/datasets/common-pile/pre_1929_books_filtered",
    "cp_project_gutenberg": "https://huggingface.co/datasets/common-pile/project_gutenberg",
}
BATCH_SIZE = 16


def load_manifest():
    raw = (LCE / "data-262k.json").read_bytes()
    return json.loads(raw), sha256(raw).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=StoragePath)
    args = parser.parse_args()
    manifest, pin = load_manifest()
    caches = []
    counted = set()
    counts = Counter()
    sample_rows = defaultdict(list)
    exemplar = {"input_ids": np.array([0], dtype=np.int32)}
    for name, node in sorted(manifest["components"].items()):
        source = name.split("__", 1)[0]
        if source not in PUBLIC_DOMAIN_COMPONENTS:
            continue
        child = node.get("child", node)
        path = child.get("cache_dir")
        if not path or path in counted:
            continue
        counted.add(path)
        cache = TreeCache.load(path, exemplar)
        caches.append((source, path, cache))
        counts[source] += len(cache)
    offsets = [0, *accumulate(len(cache) for _, _, cache in caches)]
    population = offsets[-1]
    if population < SAMPLE_SIZE:
        raise ValueError("Not enough pinned public-domain LCE records for the audit sample")
    for index in sorted(Random(SEED).sample(range(population), SAMPLE_SIZE)):
        bucket = bisect_right(offsets, index) - 1
        sample_rows[bucket].append(index - offsets[bucket])
    tokenizer = AutoTokenizer.from_pretrained(manifest["tokenizer"], token=False)
    sample = []
    for bucket, indices in sorted(sample_rows.items()):
        source, path, cache = caches[bucket]
        for start in range(0, len(indices), BATCH_SIZE):
            batch = indices[start : start + BATCH_SIZE]
            for row_index, row in zip(batch, cache.get_batch_sync(batch), strict=True):
                tokens = row["input_ids"]
                text = tokenizer.decode(tokens, skip_special_tokens=True)
                sample.append(
                    {
                        "text": text,
                        "text_sha256": sha256(text.encode()).hexdigest(),
                        "source": source,
                        "license": "public-domain",
                        "license_evidence": PUBLIC_DOMAIN_COMPONENTS[source],
                        "cache": path,
                        "row_index": row_index,
                        "token_count": len(tokens),
                    }
                )
        print("P1_LCE_RAW_CAPACITY", source, len(cache), len(indices), flush=True)
    if len(sample) != SAMPLE_SIZE:
        raise ValueError("Sample coordinate coverage differs from the pinned draw")
    duplicate = near_duplicates(sample)
    receipt = {
        "phase": "public_domain_subset_before_taskforge_eval_decontamination",
        "release_sha256": pin,
        "source_rows": counts,
        "physical_candidates": population,
        "sampled": len(sample),
        "exact_distinct_sample": len({row["text_sha256"] for row in sample}),
        "near_duplicate": duplicate,
        "source_license_evidence": PUBLIC_DOMAIN_COMPONENTS,
        "sampled_32k_or_longer": sum(row["token_count"] >= 32_768 for row in sample),
        "sampled_64k_or_longer": sum(row["token_count"] >= 65_536 for row in sample),
        "sampled_128k_or_longer": sum(row["token_count"] >= 131_072 for row in sample),
    }
    (args.output / "receipt.json").write_text(json.dumps(receipt, sort_keys=True))
    # Store source coordinates and fingerprints to reproduce the sample without duplicating the raw documents.
    (args.output / "sample-index.json").write_text(
        json.dumps([{key: value for key, value in row.items() if key != "text"} for row in sample], sort_keys=True)
    )
    print("P1_LCE_CAPACITY", json.dumps(receipt, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
