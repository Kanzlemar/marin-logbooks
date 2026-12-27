# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Read a bounded document sample from the regional Harrier cache."""

import argparse
import hashlib
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from levanter.store.cache import TreeCache
from rigging.filesystem.s3_compat import configure_coreweave_s3
from rigging.filesystem.storage_path import StoragePath

STORE = os.environ.get("CHUNKWISE_RETROFIT_STORE", "")
CELLS = tuple(f"cluster={cluster}/quality=4" for cluster in range(4))
CONTEXT = 1024
DOC_BATCH = 128
TRAIN_START = 0
VALID_START = 50_000
MAX_DOCUMENTS = 8192
VOCAB_SIZE = 128256


def cache_windows(cache: TreeCache, first_doc: int, count: int, max_docs: int = MAX_DOCUMENTS) -> np.ndarray:
    """Take nonoverlapping windows inside documents from a bounded row range."""
    windows = []
    limit = first_doc + max_docs
    for start in range(first_doc, limit, DOC_BATCH):
        docs = cache.get_batch_sync(slice(start, min(limit, start + DOC_BATCH)))
        for doc in docs:
            ids = doc["input_ids"]
            for offset in range(0, len(ids) - CONTEXT + 1, CONTEXT):
                windows.append(ids[offset : offset + CONTEXT])
                if len(windows) == count:
                    result = np.asarray(windows, dtype=np.int32)
                    if result.min() < 0 or result.max() >= VOCAB_SIZE:
                        raise ValueError(f"Out-of-vocabulary token in {cache.cache_dir}")
                    return result
    raise ValueError(f"{cache.cache_dir} only supplied {len(windows)} of {count} windows")


def load_windows(
    train_count: int, valid_count: int, train_doc_limit: int = MAX_DOCUMENTS, train_first_doc: int = TRAIN_START
) -> tuple[np.ndarray, np.ndarray]:
    """Read equal counts from each cell with disjoint training and validation rows."""
    if min(train_count, valid_count) <= 0 or train_count % len(CELLS) or valid_count % len(CELLS):
        raise ValueError(f"Window counts must be positive multiples of {len(CELLS)}")
    train_end = train_first_doc + train_doc_limit
    valid_end = VALID_START + MAX_DOCUMENTS
    if train_first_doc < 0 or train_doc_limit <= 0 or (train_first_doc < valid_end and train_end > VALID_START):
        raise ValueError("Training and validation document ranges must be disjoint")
    if not STORE:
        raise ValueError("Set CHUNKWISE_RETROFIT_STORE to the root of the token cache")
    configure_coreweave_s3()
    train = []
    valid = []
    for cell in CELLS:
        cache = TreeCache.load(f"{STORE}/{cell}", {"input_ids": np.empty(0, dtype=np.int32)})
        train.append(cache_windows(cache, train_first_doc, train_count // len(CELLS), train_doc_limit))
        valid.append(cache_windows(cache, VALID_START, valid_count // len(CELLS)))
    return np.stack(train, axis=1).reshape(-1, CONTEXT), np.stack(valid, axis=1).reshape(-1, CONTEXT)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-windows", required=True, type=int)
    parser.add_argument("--valid-windows", required=True, type=int)
    parser.add_argument("--train-first-doc", required=True, type=int)
    parser.add_argument("--train-doc-limit", required=True, type=int)
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()
    print(json.dumps({"event": "window_pool_start", "store": STORE, "cells": CELLS, **vars(args)}), flush=True)
    train, valid = load_windows(args.train_windows, args.valid_windows, args.train_doc_limit, args.train_first_doc)
    with TemporaryDirectory() as temp:
        for split, windows in (("train", train), ("validation", valid)):
            path = Path(temp) / f"{split}.npy"
            np.save(path, windows, allow_pickle=False)
            with path.open("rb") as stream:
                digest = hashlib.file_digest(stream, "sha256").hexdigest()
            destination = StoragePath(f"{args.output_dir.rstrip('/')}/{path.name}")
            destination.upload_from(str(path))
            print(
                json.dumps(
                    {
                        "event": "window_pool_file",
                        "path": str(destination),
                        "shape": windows.shape,
                        "bytes": path.stat().st_size,
                        "sha256": digest,
                    }
                ),
                flush=True,
            )


if __name__ == "__main__":
    main()
