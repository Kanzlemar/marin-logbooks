# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Verify explicit user-role boundaries in a sample of the V10 SFT caches."""

import argparse
import json
from collections import Counter
from random import Random

import numpy as np
from levanter.store.cache import CacheCatalog, TreeCache
from levanter.tokenizers import load_tokenizer
from p1_sft_prompt_inputs import RELEASES, read
from p1_sft_seed_inventory import ROOT
from rigging.filesystem.storage_path import StoragePath

ROLES = ("system", "user", "assistant", "tool", "ipython")
SAMPLE_COMPONENTS = 12
SAMPLE_ROWS = 12


def user_frames(tokenizer):
    vocab = tokenizer.get_vocab()
    start, end, turn_end = (vocab[token] for token in ("<|start_header_id|>", "<|end_header_id|>", "<|eot_id|>"))
    roles = {tuple(tokenizer.encode(role)): role for role in ROLES}
    if start != 128006 or len(roles) != len(ROLES):
        raise ValueError("Tokenizer does not match the pinned serialized-chat framing")
    return roles, start, end, turn_end


def user_spans(tokens: np.ndarray, role_tokens: dict, start: int, end: int, turn_end: int):
    headers = np.flatnonzero(tokens == start).tolist()
    for left, right in zip(headers, headers[1:] + [len(tokens)], strict=True):
        frame = tokens[left + 1 : right]
        delimiters = np.flatnonzero(frame == end)
        if not len(delimiters):
            continue
        header_end = int(delimiters[0])
        role = role_tokens.get(tuple(frame[:header_end].tolist()))
        if role != "user":
            continue
        content_start = left + header_end + 2
        stops = np.flatnonzero(tokens[content_start:right] == turn_end)
        if len(stops) and int(stops[0]) > 0:
            yield content_start, content_start + int(stops[0])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=StoragePath)
    args = parser.parse_args()
    episode, release = RELEASES["v10"]
    root = ROOT / episode / release
    data = read(root / "data.json")
    catalog = CacheCatalog.from_json((root / "cache_catalog.json").read_text())
    tokenizer = load_tokenizer(data["tokenizer"])
    frames = user_frames(tokenizer)
    exemplar = {"input_ids": np.zeros(0, dtype=np.int32), "loss_weights": np.zeros(0, dtype=np.float32)}
    names = sorted(
        name for name in data["components"] if name.startswith("sft/") and catalog.entry("train", name)
    )
    rng = Random(1881432)
    examples = rng.sample(names, min(SAMPLE_COMPONENTS, len(names)))
    results = {}
    for name in examples:
        entry = catalog.entry("train", name)
        if entry is None:
            raise ValueError(f"Missing cache ledger for {name}")
        cache = TreeCache.load_from_ledger(entry.cache_dir, exemplar, entry.ledger)
        ordinals = sorted(rng.sample(range(entry.ledger.total_num_rows), min(SAMPLE_ROWS, entry.ledger.total_num_rows)))
        counts = Counter()
        for row in cache.get_batch_sync(ordinals):
            counts["sampled_rows"] += 1
            spans = tuple(user_spans(row["input_ids"], *frames))
            counts["rows_with_user"] += bool(spans)
            counts["user_messages"] += len(spans)
            counts["user_tokens"] += sum(right - left for left, right in spans)
            counts["user_spans_with_loss"] += sum(
                bool(np.any(row["loss_weights"][left:right])) for left, right in spans
            )
        results[name] = {**counts, "cache_rows": entry.ledger.total_num_rows}
    report = {
        "release": str(root),
        "tokenizer": data["tokenizer"],
        "sft_components": len(names),
        "sample": results,
        "totals": dict(sum((Counter(row) for row in results.values()), Counter())),
    }
    args.output.write_text(json.dumps(report, sort_keys=True))
    print("P1_V10_USER_ROLE", len(names), len(results), json.dumps(report["totals"], sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
