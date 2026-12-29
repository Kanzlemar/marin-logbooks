# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0
"""Safe in-region cleanup of temporary copied .safetensors shards after evals seal.

Preserves edit_manifest.json, config.json, model.safetensors.index.json, and all eval FineStore
archives and analysis artifacts. Only deletes *.safetensors files inside the specified arm
directories under the mochi-loop-v2 checkpoints prefix.
"""

from __future__ import annotations

import argparse
import json
import sys

import rigging.filesystem.factory as fs_factory

ALLOWED_PREFIX = "s3://marin-us-east-08a/marin/experiments/mochi-loop-v2/checkpoints/"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--prefix", default=ALLOWED_PREFIX)
    parser.add_argument("--arms", required=True, help="Comma-separated checkpoint directory names to purge .safetensors from")
    parser.add_argument("--execute", action="store_true", help="Actually delete; otherwise dry-run")
    args = parser.parse_args()

    if not args.prefix.startswith(ALLOWED_PREFIX):
        raise ValueError(f"Refusing to operate outside {ALLOWED_PREFIX}: {args.prefix}")

    fs, base_path = fs_factory.url_to_fs(args.prefix.rstrip("/"))
    summary: dict[str, dict[str, int]] = {}
    for arm in [a.strip() for a in args.arms.split(",") if a.strip()]:
        arm_dir = f"{base_path}/{arm}"
        if not fs.exists(arm_dir):
            summary[arm] = {"files": 0, "bytes": 0}
            continue
        entries = fs.ls(arm_dir, detail=True)
        n_del = 0
        b_del = 0
        for e in entries:
            name = e["name"] if isinstance(e, dict) else str(e)
            size = int(e.get("size", 0)) if isinstance(e, dict) else 0
            if name.endswith(".safetensors"):
                if args.execute:
                    fs.rm(name)
                n_del += 1
                b_del += size
        summary[arm] = {"files": n_del, "bytes": b_del}
        print(
            f"{'Deleted' if args.execute else 'Would delete'} {n_del} shards ({b_del / 1e9:.1f} GB) in {arm}",
            file=sys.stderr,
            flush=True,
        )

    print(json.dumps({"execute": args.execute, "summary": summary}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
