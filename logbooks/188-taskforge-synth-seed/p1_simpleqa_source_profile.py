# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Pin the Wikidata claims and English label inventories for SimpleQA seed research."""

import argparse
import json

from huggingface_hub import HfApi, HfFileSystem
from pyarrow import parquet as pq
from rigging.filesystem.storage_path import StoragePath

DATASETS = (
    ("permutans/wikidata-claims", "all/"),
    ("permutans/wikidata-labels", "en/"),
    ("permutans/wikidata-links", "enwiki/"),
)
RELEASE = "20260928"


def profile(api: HfApi, fs: HfFileSystem, name: str, prefix: str) -> dict:
    info = api.dataset_info(name, revision=RELEASE, files_metadata=True)
    files = {entry.rfilename: entry.size for entry in info.siblings if entry.rfilename.endswith(".parquet")}
    candidates = sorted(path for path in files if path.startswith(prefix))
    sizes = {
        path: size for path, size in files.items()
        if path.split("/", 1)[0] in {"all", "en", "enwiki", "en.wikipedia"}
    }
    schema = None
    if candidates:
        with fs.open(f"datasets/{name}@{info.sha}/{candidates[0]}", "rb", block_size=1024**2) as handle:
            schema = str(pq.ParquetFile(handle).schema_arrow)
    return {
        "source": name,
        "revision": info.sha,
        "release": RELEASE,
        "license": info.card_data.license,
        "parquet_prefixes": sorted({name.split("/", 1)[0] for name in files}),
        "scoped_files": sizes,
        "schema": schema,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=StoragePath)
    args = parser.parse_args()
    api = HfApi(token=False)
    fs = HfFileSystem(token=False)
    inventory = [profile(api, fs, name, prefix) for name, prefix in DATASETS]
    args.output.write_text(json.dumps(inventory, indent=2))
    for result in inventory:
        print(
            "P1_SIMPLEQA_SOURCE",
            result["source"],
            result["revision"],
            result["license"],
            len(result["scoped_files"]),
            sum(result["scoped_files"].values()),
            result["schema"],
            flush=True,
        )


if __name__ == "__main__":
    main()
