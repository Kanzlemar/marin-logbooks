# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Screen W0 seed candidates with Datakit lexical keys and its pinned encoder."""

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from collections.abc import Iterator
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from marin.datakit.decon_keys import (
    WINDOW,
    Reading,
    excerpt,
    record_hit_indices,
    record_readings,
    record_window_hashes,
)
from rigging.filesystem.buckets import filesystem_for
from rigging.filesystem.storage_path import StoragePath


def reference_rows(catalog: StoragePath, entry: dict) -> Iterator[dict]:
    fs, path = filesystem_for(str(catalog / entry["artifact"]))
    with fs.open(path, "rb", cache_type="none") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != entry["sha256"]:
            raise ValueError(f"Reference shard changed: {entry['name']}")
        stream.seek(0)
        total = 0
        source = pq.ParquetFile(stream, pre_buffer=False)
        for batch in source.iter_batches(batch_size=8, columns=["id", "text"], use_threads=False):
            total += batch.num_rows
            yield from batch.to_pylist()
        if total != entry["expected_records"]:
            raise ValueError(f"Reference row count changed: {entry['name']}")


def scan(
    w0: str,
    references: str,
    *,
    device: str | None = None,
    output_name: str | None = None,
    families: tuple[str, ...] = (),
    seed_ids: frozenset[str] | None = None,
) -> dict:
    writer = StoragePath(w0)
    catalog = StoragePath(references)
    manifest = json.loads((catalog / "_manifest.json").read_text())
    if manifest["status"] != "complete":
        raise ValueError("Seed scan requires a sealed reference manifest")
    seeds = json.loads((writer / "seed-screen-input.json").read_text())
    if families:
        if not output_name:
            raise ValueError("A partial scan requires a separate output name")
        seeds = [seed for seed in seeds if not seed["repair"] and seed["family"] in families]
    if seed_ids is not None:
        if not output_name:
            raise ValueError("A partial scan requires a separate output name")
        seeds = [seed for seed in seeds if seed["id"] in seed_ids]
        if {seed["id"] for seed in seeds} != seed_ids or len(seeds) != len(seed_ids):
            raise ValueError("L1 shard membership does not match the accepted task snapshot")
    owners: dict[int, set[int]] = defaultdict(set)
    seed_readings = {}
    missing = Counter()
    for index, seed in enumerate(seeds):
        if not seed["text"]:
            missing["repair" if seed["repair"] else seed["family"]] += 1
            continue
        if device:
            seed_readings[index] = record_readings(seed["text"])
            hashes = np.concatenate([reading.hashes for reading in seed_readings[index]])
        else:
            hashes = record_window_hashes(seed["text"])
        for key in np.unique(hashes):
            owners[int(key)].add(index)
    keys = np.asarray(sorted(owners), dtype=np.uint64)
    hits: dict[int, set[str]] = defaultdict(set)
    pairs = []
    items = {}
    reference_counts = {}
    for entry in manifest["benchmarks"]:
        for row in reference_rows(catalog, entry):
            question = row["text"]
            record_id = row["id"]
            question_readings = None
            for offset in record_hit_indices(question, keys):
                for index in owners[int(keys[offset])]:
                    if record_id in hits[index]:
                        continue
                    hits[index].add(record_id)
                    if device:
                        if question_readings is None:
                            question_readings = record_readings(question)
                        passage = matching_excerpt(seed_readings[index], question_readings, len(question), keys[offset])
                        pairs.append({"seed": index, "item": record_id, "right": passage})
                        items[record_id] = question
        reference_counts[entry["name"]] = entry["expected_records"]
        print("W0_REFERENCE_SCAN", entry["name"], entry["expected_records"], flush=True)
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
    name = output_name or (f"seed-decon-encoder-{device}.json" if device else "seed-decon.json")
    if device:
        result["flagged_seed_ids"] = [seeds[index]["id"] for index in sorted(flagged)]
    (writer / name).write_text(json.dumps(result, indent=2, sort_keys=True))
    return result


def matching_excerpt(
    seed_readings: list[Reading], question_readings: list[Reading], question_chars: int, key_hash: np.uint64
) -> str:
    for reading in question_readings:
        offsets = np.flatnonzero(reading.hashes == key_hash)
        if len(offsets):
            offset = int(offsets[0])
            return excerpt(
                seed_readings, question_chars, reading.stream, reading.stream[offset : offset + WINDOW], offset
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
        frame = pd.DataFrame(pairs)
        unique = frame.drop_duplicates(["item", "right"]).loc[:, ["item", "right"]].reset_index(drop=True)
        flagged = []
        print("ENCODER_PAIRS", len(frame), "unique", len(unique), flush=True)
        for offset in range(0, len(unique), 256):
            batch = unique.iloc[offset : offset + 256]
            flagged.append(batch.loc[scorer(batch) >= CUTOFF])
            print("ENCODER_PROGRESS", min(offset + len(batch), len(unique)), len(unique), flush=True)
    matched = frame.merge(pd.concat(flagged), on=["item", "right"])
    return Counter(matched["seed"])


def retrieval(w0: str, references: str, *, top_k: int = 3) -> dict:
    """Keep the top TF-IDF matches and their similarity for each input."""
    from sklearn.feature_extraction.text import TfidfVectorizer  # noqa: PLC0415 - optional retrieval dependency

    writer, catalog = StoragePath(w0), StoragePath(references)
    manifest = json.loads((catalog / "_manifest.json").read_text())
    if manifest["status"] != "complete":
        raise ValueError("Seed retrieval requires a sealed reference manifest")
    seeds = json.loads((writer / "seed-screen-input.json").read_text())
    rows = [row for entry in manifest["benchmarks"] for row in reference_rows(catalog, entry)]
    vectorizer = TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=200_000, dtype=np.float32)
    reference_vectors = vectorizer.fit_transform(row["text"] for row in rows)
    scores = (vectorizer.transform(seed["text"] for seed in seeds) @ reference_vectors.T).toarray()
    matches = []
    for seed, row_scores in zip(seeds, scores, strict=True):
        order = np.argsort(-row_scores, kind="stable")[:top_k]
        matches.append(
            {
                "seed": seed["id"],
                "family": "repair" if seed["repair"] else seed["family"],
                "matches": [
                    {"reference": rows[index]["id"], "score": float(row_scores[index])}
                    for index in order
                    if row_scores[index] > 0
                ],
            }
        )
    (writer / "seed-retrieval-tfidf.json").write_text(json.dumps(matches, indent=2))
    return {
        "reference_records": len(rows),
        "seeds_with_matches": dict(Counter(row["family"] for row in matches if row["matches"])),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--w0", required=True)
    parser.add_argument("--references", required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"))
    parser.add_argument("--output-name")
    parser.add_argument("--families", nargs="+", default=())
    parser.add_argument("--tfidf", action="store_true")
    args = parser.parse_args()
    if args.tfidf:
        print("W0_SEED_RETRIEVAL", json.dumps(retrieval(args.w0, args.references), sort_keys=True), flush=True)
        return
    result = scan(args.w0, args.references, device=args.device, output_name=args.output_name, families=args.families)
    print(
        "W0_SEED_DECON",
        json.dumps(
            {key: value for key, value in result.items() if key not in {"references", "flagged_seed_ids"}},
            sort_keys=True,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
