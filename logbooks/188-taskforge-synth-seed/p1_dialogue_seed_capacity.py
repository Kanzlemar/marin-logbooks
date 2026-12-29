# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Measure distinct human dialogue prompts at pinned, openly licensed sources."""

import argparse
import gzip
import json
import re
from collections import Counter
from hashlib import sha256

from huggingface_hub import HfFileSystem
from marin.datakit.decon_keys import text_stream
from p1_seed_capacity import Population, near_duplicates
from pyarrow import parquet as pq
from rigging.filesystem.storage_path import StoragePath

OASST = "OpenAssistant/oasst2@179dd21fc55192153d94adb0e0ce8f69e222bf75"
ANTHROPIC = "Anthropic/hh-rlhf@84e2ad8be2e662e521db649a03bf3a99c0bbd44e"
HELPFUL = ("helpful-base", "helpful-online", "helpful-rejection-sampled")
TURN = re.compile(r"\n\n(Human|Assistant):\s*")


def human_turns(transcript: str) -> tuple[str, ...]:
    parts = TURN.split(transcript)
    roles = parts[1::2]
    if not roles or roles[0] != "Human" or len(roles) % 2 or roles != ["Human", "Assistant"] * (len(roles) // 2):
        return ()
    return tuple(text.strip() for role, text in zip(roles, parts[2::2], strict=True) if role == "Human")


def helpful_threads(fs: HfFileSystem, observed: Counter):
    for section in HELPFUL:
        source = f"datasets/{ANTHROPIC}/{section}/train.jsonl.gz"
        with fs.open(source, "rb") as compressed, gzip.open(compressed, "rt") as rows:
            for ordinal, line in enumerate(rows):
                observed[section] += 1
                row = json.loads(line)
                turns = human_turns(row["chosen"])
                if turns and turns == human_turns(row["rejected"]):
                    yield {"source": source, "row": ordinal, "license": "mit", "turns": turns, "language": "en"}


def assistant_threads(fs: HfFileSystem, observed: Counter):
    columns = (
        "message_id", "parent_id", "message_tree_id", "text", "role", "lang",
        "deleted", "review_result", "synthetic",
    )
    messages = {}
    sources = sorted(fs.glob(f"datasets/{OASST}/data/*.parquet"))
    if not sources:
        raise ValueError("The pinned OpenAssistant release has no message Parquet files")
    for source in sources:
        with fs.open(source, "rb") as handle:
            for batch in pq.ParquetFile(handle).iter_batches(batch_size=4096, columns=list(columns)):
                observed["openassistant"] += batch.num_rows
                for row in batch.to_pylist():
                    if not row["deleted"] and not row["synthetic"] and row["review_result"] is not False:
                        messages[row["message_id"]] = row
    best_by_tree = {}
    for row in messages.values():
        if row["role"] != "prompter":
            continue
        turns = []
        item = row
        while item is not None:
            if item["role"] == "prompter":
                turns.append(item["text"].strip())
            parent = item["parent_id"]
            if not parent:
                break
            item = messages.get(parent)
        if item is None:
            continue
        candidate = (len(turns), row["message_id"], row["lang"], tuple(reversed(turns)))
        tree = row["message_tree_id"]
        if tree not in best_by_tree or candidate > best_by_tree[tree]:
            best_by_tree[tree] = candidate
    for tree, (_, message, language, turns) in sorted(best_by_tree.items()):
        yield {
            "source": f"datasets/{OASST}", "tree": tree, "message": message,
            "license": "apache-2.0", "turns": turns, "language": language,
        }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=StoragePath)
    args = parser.parse_args()
    fs = HfFileSystem(token=False)
    observed = Counter()
    lengths = Counter()
    populations = {size: Population() for size in (1, 2, 3)}
    for collect in (helpful_threads, assistant_threads):
        for row in collect(fs, observed):
            turns = row["turns"]
            if not all(turns):
                continue
            lengths[len(turns)] += 1
            text = "\n\n".join(turns)
            identity = sha256(text_stream(text).encode()).hexdigest()
            for minimum, population in populations.items():
                if len(turns) >= minimum:
                    population.add(identity, row["language"], row["source"], {**row, "id": identity, "text": text})
    receipt = {"source_rows": observed, "available_human_turns": lengths, "supports": {}}
    for minimum, population in populations.items():
        (args.output / f"sample-at-least-{minimum}.json").write_text(
            json.dumps(population.sample, ensure_ascii=False, sort_keys=True)
        )
        receipt["supports"][minimum] = {
            "distinct_prompts": len(population.identities),
            "languages": population.categories,
            "exact_duplicates": population.exact_duplicates,
            "by_source": population.source_counts,
            "near_duplicates": near_duplicates(population.sample),
        }
    (args.output / "receipt.json").write_text(json.dumps(receipt, sort_keys=True))
    print("P1_DIALOGUE_CAPACITY", json.dumps(receipt, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
