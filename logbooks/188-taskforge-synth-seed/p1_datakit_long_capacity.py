# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Count long licensed Datakit source documents without duplicating corpus text."""

import argparse
import json
from collections import Counter
from hashlib import sha256

from iris.cluster.client.job_info import get_job_info
from marin.datakit.decon_keys import text_stream
from p1_arxiv_scope_capacity import license_id
from p1_lce_seed_capacity import PUBLIC_DOMAIN_COMPONENTS, load_manifest
from pyarrow import parquet as pq
from rigging.filesystem.factory import url_to_fs
from rigging.filesystem.storage_path import StoragePath
from transformers import AutoTokenizer

FLOOR = 32_768
DOCUMENT_LICENSE_SOURCES = {"cp/doab": "https://huggingface.co/datasets/common-pile/doab_filtered"}
SOURCES = {name.replace("cp_", "cp/", 1): url for name, url in PUBLIC_DOMAIN_COMPONENTS.items()}
SOURCES.update(DOCUMENT_LICENSE_SOURCES)


def files(profile: list[dict]) -> list[tuple[str, StoragePath]]:
    shards = []
    for entry in profile:
        name = entry["name"]
        if name in SOURCES:
            inventory = StoragePath(entry["normalization_artifact"]).parent / "outputs/main"
            shards.extend((name, path) for path in (inventory / "**/*.parquet").glob())
    return sorted(shards, key=lambda item: (item[0], str(item[1])))


def scan(path: StoragePath, source: str, tokenizer: AutoTokenizer) -> tuple[int, list[dict]]:
    key = str(path)
    fs, object_path = url_to_fs(key)
    eligible = []
    columns = ["id", "source_id", "text"]
    if source in DOCUMENT_LICENSE_SOURCES:
        columns.append("metadata")
    with fs.open(object_path, "rb", cache_type="none") as handle:
        parquet = pq.ParquetFile(handle)
        offset = 0
        for batch in parquet.iter_batches(batch_size=8, columns=columns):
            rows = batch.to_pylist()
            selected = []
            for index, row in enumerate(rows):
                if not row["text"] or len(row["text"].encode()) < FLOOR:
                    continue
                license_name = "public-domain"
                if source in DOCUMENT_LICENSE_SOURCES:
                    metadata = row["metadata"]
                    fields = json.loads(metadata) if isinstance(metadata, str) else metadata or {}
                    license_name = license_id(fields.get("license") or "")
                    if license_name is None:
                        continue
                selected.append((offset + index, row, license_name))
            offset += len(rows)
            if not selected:
                continue
            tokens = tokenizer(
                [row["text"] for _, row, _ in selected],
                add_special_tokens=False,
                return_length=True,
                return_attention_mask=False,
                return_token_type_ids=False,
                verbose=False,
            )["length"]
            for (offset_in_file, row, license_name), count in zip(selected, tokens, strict=True):
                if count >= FLOOR:
                    eligible.append({
                        "seed_id": sha256(text_stream(row["text"]).encode()).hexdigest(),
                        "row_id": row["id"],
                        "source_row_id": row["source_id"],
                        "source": source,
                        "license": license_name,
                        "source_parquet": key,
                        "source_row": offset_in_file,
                        "tokens": count,
                    })
        return offset, eligible


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("profile", type=StoragePath)
    parser.add_argument("output", type=StoragePath)
    args = parser.parse_args()
    job = get_job_info()
    if job is None:
        raise ValueError("The regional seed census must run as an Iris job")
    manifest, pin = load_manifest()
    tokenizer = AutoTokenizer.from_pretrained(manifest["tokenizer"], token=False)
    profile = json.loads(args.profile.read_text())
    shards = files(profile)
    if not shards:
        raise ValueError("The Datakit profile has no materialized licensed Parquet")
    selected = shards[job.task_index :: job.num_tasks]
    counts = Counter()
    rows = []
    for source, path in selected:
        length, eligible = scan(path, source, tokenizer)
        counts[source] += length
        rows.extend(eligible)
        print("P1_DATAKIT_LONG_SHARD", job.task_index, source, length, len(eligible), flush=True)
    record = {
        "job_shard": job.task_index,
        "job_shards": job.num_tasks,
        "tokenizer": manifest["tokenizer"],
        "tokenizer_manifest_sha256": pin,
        "source_license_evidence": SOURCES,
        "raw_rows_by_source": dict(counts),
        "input_shards": [str(path) for _, path in selected],
        "eligible": rows,
    }
    (args.output / "parts" / f"{job.task_index:02d}.json").write_text(json.dumps(record, sort_keys=True))


if __name__ == "__main__":
    main()
