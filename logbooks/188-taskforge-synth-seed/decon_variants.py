# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Screen W0 seed candidates with Datakit lexical keys and its pinned encoder."""

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from marin.datakit.decon_keys import (
    WINDOW,
    excerpt,
    record_hit_indices,
    record_readings,
    record_window_hashes,
)
from rigging.filesystem.buckets import filesystem_for
from rigging.filesystem.storage_path import StoragePath


def scan(w0: str, references: str, *, device: str | None = None) -> dict:
    writer = StoragePath(w0)
    catalog = StoragePath(references)
    manifest = json.loads((catalog / "_manifest.json").read_text())
    if manifest["status"] != "complete":
        raise ValueError("Seed scan requires a sealed reference manifest")
    seeds = json.loads((writer / "seed-screen-input.json").read_text())
    owners: dict[int, set[int]] = defaultdict(set)
    missing = Counter()
    for index, seed in enumerate(seeds):
        if not seed["text"]:
            missing["repair" if seed["repair"] else seed["family"]] += 1
            continue
        for key in np.unique(record_window_hashes(seed["text"])):
            owners[int(key)].add(index)
    keys = np.asarray(sorted(owners), dtype=np.uint64)
    hits: dict[int, set[str]] = defaultdict(set)
    pairs = []
    items = {}
    reference_counts = {}
    for entry in manifest["benchmarks"]:
        fs, path = filesystem_for(str(catalog / entry["artifact"]))
        with fs.open(path, "rb", cache_type="none") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != entry["sha256"]:
                raise ValueError(f"Reference shard changed: {entry['name']}")
            stream.seek(0)
            total = 0
            source = pq.ParquetFile(stream, pre_buffer=False)
            for batch in source.iter_batches(batch_size=8, columns=["id", "text"], use_threads=False):
                for row in batch.to_pylist():
                    question = row["text"]
                    record_id = row["id"]
                    for offset in record_hit_indices(question, keys):
                        for index in owners[int(keys[offset])]:
                            if record_id in hits[index]:
                                continue
                            hits[index].add(record_id)
                            if device:
                                passage = matching_excerpt(seeds[index]["text"], question, keys[offset])
                                pairs.append({"seed": index, "item": record_id, "right": passage})
                                items[record_id] = question
                    total += 1
            if total != entry["expected_records"]:
                raise ValueError(f"Reference row count changed: {entry['name']}")
            reference_counts[entry["name"]] = total
    flagged = score_candidates(pairs, items, device) if device else Counter()
    by_family: dict[str, Counter] = defaultdict(Counter)
    for index, seed in enumerate(seeds):
        key = "repair" if seed["repair"] else seed["family"]
        by_family[key]["submitted"] += 1
        by_family[key]["missing_seed_text"] = missing[key]
        by_family[key]["lexical_candidates"] += bool(hits[index])
        by_family[key]["lexical_candidate_pairs"] += len(hits[index])
        if device:
            by_family[key]["encoder_flagged_seeds"] += bool(flagged[index])
            by_family[key]["encoder_flagged_pairs"] += flagged[index]
        if seed["family"].startswith("swebench") and not seed["repository"]:
            by_family[key]["missing_repository"] += 1
    result = {
        "references": reference_counts,
        "families": {key: dict(value) for key, value in sorted(by_family.items())},
        "scope": (
            "Datakit normalized 20-character candidates and pinned mmBERT scores."
            if device
            else "Datakit normalized 20-character key candidates."
        ),
    }
    name = f"seed-decon-encoder-{device}.json" if device else "seed-decon.json"
    (writer / name).write_text(json.dumps(result, indent=2, sort_keys=True))
    return result


def matching_excerpt(seed: str, question: str, key_hash: np.uint64) -> str:
    seed_readings = record_readings(seed)
    question_readings = record_readings(question)
    for reading in question_readings:
        offsets = np.flatnonzero(reading.hashes == key_hash)
        if len(offsets):
            offset = int(offsets[0])
            return excerpt(
                seed_readings, len(question), reading.stream, reading.stream[offset : offset + WINDOW], offset
            ).text
    raise ValueError("Candidate key is missing from the reference text")


def score_candidates(pairs: list[dict], items: dict[str, str], device: str) -> Counter:
    from experiments.datakit.decontam.config import CUTOFF, decon_models, require_decon_models  # noqa: PLC0415

    if not pairs:
        return Counter()
    require_decon_models()
    rows = [
        {"id": key, "question": question, "choices": [], "answer": "", "passage": ""} for key, question in items.items()
    ]
    with TemporaryDirectory() as directory:
        pq.write_table(pa.Table.from_pylist(rows), Path(directory) / "items.parquet")
        scorer = decon_models().load(directory, device)
        scores = scorer(pd.DataFrame(pairs))
    return Counter(pair["seed"] for pair, score in zip(pairs, scores, strict=True) if score >= CUTOFF)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--w0", required=True)
    parser.add_argument("--references", required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"))
    args = parser.parse_args()
    result = scan(args.w0, args.references, device=args.device)
    print(
        "W0_SEED_DECON",
        json.dumps({key: value for key, value in result.items() if key != "references"}, sort_keys=True),
        flush=True,
    )


if __name__ == "__main__":
    main()
