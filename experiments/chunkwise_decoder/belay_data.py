# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Stage contiguous 4096-token rows from the regional Belay caches."""

import argparse
import asyncio
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from levanter.store.cache import TreeCache
from rigging.filesystem.s3_compat import configure_coreweave_s3
from rigging.filesystem.storage_path import StoragePath

SEQUENCE_LENGTH = 4096
VOCAB_SIZE = 16384
READ_ROWS = 256
EXEMPLAR = {"input_ids": np.empty(0, dtype=np.int32)}


async def stage_rows(source: str, destination: str, local: Path, start: int, count: int) -> dict:
    """Materialize one immutable, range-checked array and return its manifest record."""
    cache = TreeCache.load(source, EXEMPLAR)
    available = (await cache.async_flat_field_length("input_ids")) // SEQUENCE_LENGTH
    if count <= 0 or start < 0 or start + count > available:
        raise ValueError(f"Requested rows [{start}, {start + count}) from {available} at {source}")
    array = np.lib.format.open_memmap(local, mode="w+", dtype=np.uint16, shape=(count, SEQUENCE_LENGTH))
    for row in range(0, count, READ_ROWS):
        rows = min(READ_ROWS, count - row)
        first = (start + row) * SEQUENCE_LENGTH
        (block,) = await cache.get_flat_field_batch("input_ids", [first], rows * SEQUENCE_LENGTH)
        if block.size != rows * SEQUENCE_LENGTH or block.min() < 0 or block.max() >= VOCAB_SIZE:
            raise ValueError(f"Invalid token block at {source}:{first}")
        array[row : row + rows] = block.reshape(rows, SEQUENCE_LENGTH)
    array.flush()
    with local.open("rb") as stream:
        sha256 = hashlib.file_digest(stream, "sha256").hexdigest()
    target = StoragePath(destination)
    target.upload_from(str(local))
    record = {
        "source": source,
        "destination": destination,
        "start": start,
        "rows": count,
        "source_rows": available,
        "bytes": local.stat().st_size,
        "sha256": sha256,
    }
    print(json.dumps({"event": "staged_rows", **record}), flush=True)
    return record


async def stage(args: argparse.Namespace) -> None:
    """Publish the readiness manifest only after all requested arrays are uploaded."""
    with TemporaryDirectory() as scratch:
        local = Path(scratch)
        output = args.output.rstrip("/")
        sources = {"train": (args.train, args.train_start, args.train_rows)}
        sources.update({name: (path, 0, args.eval_rows) for name, path in args.eval})
        records = {}
        for name, (path, start, limit) in sources.items():
            if name != "train":
                cache = TreeCache.load(path, EXEMPLAR)
                limit = min(limit, (await cache.async_flat_field_length("input_ids")) // SEQUENCE_LENGTH)
            file = local / f"{name}.npy"
            records[name] = await stage_rows(path, f"{output}/{file.name}", file, start, limit)
            file.unlink()
        manifest = local / "manifest.json"
        manifest.write_text(json.dumps({"sequence_length": SEQUENCE_LENGTH, "files": records}, indent=2) + "\n")
        StoragePath(f"{output}/manifest.json").upload_from(str(manifest))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", required=True)
    parser.add_argument("--train-start", type=int, default=0)
    parser.add_argument("--train-rows", type=int, required=True)
    parser.add_argument("--eval", nargs=2, action="append", default=[], metavar=("NAME", "URL"))
    parser.add_argument("--eval-rows", type=int, default=256)
    parser.add_argument("--output", required=True)
    configure_coreweave_s3()
    asyncio.run(stage(parser.parse_args()))


if __name__ == "__main__":
    main()
