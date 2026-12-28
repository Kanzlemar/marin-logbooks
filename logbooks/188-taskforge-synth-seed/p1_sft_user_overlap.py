# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Measure Numina overlap with framed user messages in the V9 and V10 SFT releases."""

import argparse
import json
from collections import Counter, defaultdict
from hashlib import sha256
from urllib.parse import urlsplit

import numpy as np
from iris.cluster.client.job_info import get_job_info
from levanter.store.cache import CacheCatalog, TreeCache
from levanter.tokenizers import load_tokenizer
from marin.datakit.decon_keys import text_stream
from overlap import WIDTH, ngrams
from p1_sft_catalog_layout import cache_identity
from p1_sft_prompt_inputs import RELEASES, read
from p1_sft_seed_inventory import ROOT
from p1_v10_user_role_probe import user_frames, user_spans
from rigging.filesystem.storage_path import StoragePath

BATCH_ROWS = 16
BLOCK_ROWS = 16_384
CONTAINMENT = 0.75
BUCKET = "marin-us-east-08a"


def source_caches():
    caches = {}
    tokenizer_path = None
    for version, (episode, release) in RELEASES.items():
        root = ROOT / episode / release
        data = read(root / "data.json")
        tokenizer_path = tokenizer_path or data["tokenizer"]
        if tokenizer_path != data["tokenizer"]:
            raise ValueError("The compared SFT releases use different tokenizers")
        catalog = CacheCatalog.from_json((root / "cache_catalog.json").read_text())
        for name in sorted(data["components"]):
            if not name.startswith("sft/"):
                continue
            entry = catalog.entry("train", name)
            if entry is None or urlsplit(entry.cache_dir).netloc != BUCKET:
                raise ValueError(f"Expected a regional, catalogued chat cache for {name}")
            key = cache_identity(entry.cache_dir, entry.ledger.to_dict())
            _, versions = caches.setdefault(key, (entry, set()))
            versions.add(version)
    return tokenizer_path, caches


def input_index(seeds: list[dict]):
    exact = defaultdict(list)
    owners = defaultdict(list)
    counts = {}
    for seed in seeds:
        key = seed["id"]
        exact[text_stream(seed["text"])].append(key)
        grams = set(ngrams(seed["text"]))
        counts[key] = len(grams)
        for gram in grams:
            owners[gram].append(key)
    return exact, owners, counts


def prompt_matches(text: str, exact: dict, owners: dict, counts: dict):
    for key in exact.get(text_stream(text), ()):
        yield key, 1.0
    hits = Counter(key for gram in set(ngrams(text)) for key in owners.get(gram, ()))
    for key, hits_count in hits.items():
        score = hits_count / counts[key]
        if score >= CONTAINMENT:
            yield key, score


def scan(seeds: list[dict], output: StoragePath, limit: int | None):
    job = get_job_info()
    if job is None:
        raise ValueError("Run cache comparisons in a regional Iris job")
    part = output / "parts" / f"{job.task_index:02d}.json"
    if part.exists():
        prior = read(part)
        if (prior["shard"], prior["shards"], prior["scope"]) != (job.task_index, job.num_tasks, limit):
            raise ValueError("The completed SFT scan uses a different partition")
        print("P1_SFT_USER_REUSED_PART", job.task_index, flush=True)
        return
    layout = {"shard": job.task_index, "shards": job.num_tasks, "scope": limit}
    seed_digest = sha256(json.dumps(seeds, sort_keys=True).encode()).hexdigest()
    tokenizer_path, caches = source_caches()
    tokenizer = load_tokenizer(tokenizer_path)
    frames = user_frames(tokenizer)
    exact, owners, counts = input_index(seeds)
    stats = defaultdict(Counter)
    best = defaultdict(dict)
    exemplar = {"input_ids": np.zeros(0, dtype=np.int32)}
    for cache_id, (entry, versions) in sorted(caches.items()):
        checkpoint = output / "cache-parts" / f"{job.task_index:02d}" / f"{cache_id}.json"
        binding = {**layout, "cache": cache_id, "seed_digest": seed_digest}
        if checkpoint.exists():
            item = read(checkpoint)
            if item["binding"] != binding:
                raise ValueError("An SFT cache checkpoint uses a different input or partition")
            counts_for_cache, cache_matches = item["counts"], item["matches"]
        else:
            rows = entry.ledger.total_num_rows
            scan_rows = min(rows, limit) if limit is not None else rows
            counts_for_cache = Counter()
            cache_matches = {}
            if job.task_index * BLOCK_ROWS < scan_rows:
                cache = TreeCache.load_from_ledger(entry.cache_dir, exemplar, entry.ledger)
                for start in range(job.task_index * BLOCK_ROWS, scan_rows, job.num_tasks * BLOCK_ROWS):
                    stop = min(start + BLOCK_ROWS, scan_rows)
                    for begin in range(start, stop, BATCH_ROWS):
                        ordinals = range(begin, min(begin + BATCH_ROWS, stop))
                        for ordinal, row in zip(ordinals, cache.get_batch_sync(list(ordinals)), strict=True):
                            tokens = row["input_ids"]
                            spans = tuple(user_spans(tokens, *frames))
                            counts_for_cache["rows"] += 1
                            counts_for_cache["rows_with_complete_user"] += bool(spans)
                            counts_for_cache["user_messages"] += len(spans)
                            for turn, (left, right) in enumerate(spans):
                                text = tokenizer.decode(tokens[left:right].tolist())
                                for key, score in prompt_matches(text, exact, owners, counts):
                                    match = [score, cache_id, ordinal, turn]
                                    if key not in cache_matches or cache_matches[key] < match:
                                        cache_matches[key] = match
                del cache
            checkpoint.write_text(json.dumps({
                "binding": binding, "counts": counts_for_cache, "matches": cache_matches
            }, sort_keys=True))
        for version in versions:
            stats[version].update(counts_for_cache)
            for key, match in cache_matches.items():
                if key not in best[version] or best[version][key] < match:
                    best[version][key] = match
        print("P1_SFT_USER_CACHE", job.task_index, cache_id[:12], dict(counts_for_cache), flush=True)
    record = {**layout, "stats": stats, "matches": best}
    part.write_text(json.dumps(record, sort_keys=True))


def merge(output: StoragePath, shards: int):
    _, caches = source_caches()
    expected = Counter()
    for entry, versions in caches.values():
        for version in versions:
            expected[version] += entry.ledger.total_num_rows
    stats = defaultdict(Counter)
    best = defaultdict(dict)
    for shard in range(shards):
        item = read(output / "parts" / f"{shard:02d}.json")
        if item["shard"] != shard or item["shards"] != shards or item["scope"] is not None:
            raise ValueError("Missing or sampled SFT scan shard")
        for version, counts in item["stats"].items():
            stats[version].update(counts)
        for version, matches in item["matches"].items():
            for key, match in matches.items():
                if key not in best[version] or best[version][key] < match:
                    best[version][key] = match
    if Counter({version: counts["rows"] for version, counts in stats.items()}) != expected:
        raise ValueError("SFT scan did not cover the pinned cache ledgers")
    details = {
        "purpose": "informational_sft_prompt_overlap",
        "ngram_width": WIDTH,
        "containment_threshold": CONTAINMENT,
        "stats": stats,
        "matches": best,
        "caches": {key: {"uri": entry.cache_dir, "versions": sorted(versions)}
                   for key, (entry, versions) in sorted(caches.items())},
    }
    (output / "receipt.json").write_text(json.dumps(details, sort_keys=True))
    print("P1_SFT_USER_OVERLAP_COMPLETE", json.dumps({
        "coverage": stats, "matching_seeds": {version: len(best[version]) for version in RELEASES}
    }, sort_keys=True), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=StoragePath)
    parser.add_argument("--seeds", type=StoragePath)
    parser.add_argument("--sample-per-cache", type=int)
    parser.add_argument("--merge-shards", type=int)
    args = parser.parse_args()
    if args.merge_shards:
        merge(args.output, args.merge_shards)
    elif args.seeds:
        scan(read(args.seeds), args.output, args.sample_per_cache)
    else:
        parser.error("Supply the seed index for scanning or the shard count to merge")


if __name__ == "__main__":
    main()
