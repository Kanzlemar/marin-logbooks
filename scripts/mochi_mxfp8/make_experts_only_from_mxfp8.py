#!/usr/bin/env python3
# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Build an experts-only MXFP8 checkpoint in <60s by combining:
- The 144 already-quantized routed-expert MXFP8 shards from --mxfp8-src (S3 server-side copy)
- The 49 BF16 dense/attention/latent/shared-expert shards from --bf16-src (S3 server-side copy)
and updating config.json ignore rules + model.safetensors.index.json.
"""

from __future__ import annotations

import argparse
import json
import time
from concurrent.futures import ThreadPoolExecutor

from rigging.filesystem.buckets import filesystem_for

EXPERTS_ONLY_IGNORE = [
    "lm_head",
    "model.embed_tokens",
    "re:.*router$",
    "re:.*gated_norm\\..*",
    "re:.*attn_gate$",
    "re:.*self_attn\\..*",
    "re:.*latent_down_proj$",
    "re:.*latent_up_proj$",
    "re:.*shared_experts\\..*",
]


def _join(base: str, rel: str) -> str:
    return base.rstrip("/") + "/" + rel.lstrip("/")


def _read_json(url: str) -> dict:
    fs, p = filesystem_for(url)
    with fs.open(p, "rb") as f:
        return json.loads(f.read().decode("utf-8"))


def _write_json(url: str, payload: dict) -> None:
    fs, p = filesystem_for(url)
    with fs.open(p, "wb") as f:
        f.write((json.dumps(payload, indent=2, sort_keys=True) + "\n").encode("utf-8"))


def _s3_copy(src_url: str, dst_url: str) -> None:
    src_fs, src_p = filesystem_for(src_url)
    dst_fs, dst_p = filesystem_for(dst_url)
    # Same bucket -> fast server-side copy
    src_fs.copy(src_p, dst_p)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--bf16-src", required=True)
    parser.add_argument("--mxfp8-src", required=True)
    parser.add_argument("--dst", required=True)
    args = parser.parse_args()

    t0 = time.monotonic()
    bf16_idx = _read_json(_join(args.bf16_src, "model.safetensors.index.json"))
    mxfp8_idx = _read_json(_join(args.mxfp8_src, "model.safetensors.index.json"))

    # Group keys by shard in bf16_idx
    shard_to_bf16_keys: dict[str, list[str]] = {}
    for k, s in bf16_idx["weight_map"].items():
        shard_to_bf16_keys.setdefault(s, []).append(k)

    shard_to_mxfp8_keys: dict[str, list[str]] = {}
    for k, s in mxfp8_idx["weight_map"].items():
        shard_to_mxfp8_keys.setdefault(s, []).append(k)

    copy_jobs: list[tuple[str, str]] = []
    new_weight_map: dict[str, str] = {}
    expert_shards = 0
    dense_shards = 0

    in_place = args.mxfp8_src.rstrip("/") == args.dst.rstrip("/")
    for shard, keys in sorted(shard_to_bf16_keys.items()):
        is_pure_routed_expert = all(".mlp.experts." in k for k in keys)
        if is_pure_routed_expert:
            expert_shards += 1
            if not in_place:
                copy_jobs.append((_join(args.mxfp8_src, shard), _join(args.dst, shard)))
            for mk in shard_to_mxfp8_keys[shard]:
                new_weight_map[mk] = shard
        else:
            # Verify no routed expert tensors live in dense shards
            assert not any(".mlp.experts." in k for k in keys), f"Mixed shard {shard}"
            dense_shards += 1
            copy_jobs.append((_join(args.bf16_src, shard), _join(args.dst, shard)))
            for bk in keys:
                new_weight_map[bk] = shard

    print(
        f"Copying {len(copy_jobs)} shards ({'in-place: keeping' if in_place else 'copying'} "
        f"{expert_shards} MXFP8 expert shards + copying {dense_shards} BF16 dense shards)...",
        flush=True,
    )
    with ThreadPoolExecutor(max_workers=16) as pool:
        futs = [pool.submit(_s3_copy, s, d) for s, d in copy_jobs]
        for fut in futs:
            fut.result()

    # Copy auxiliary files from bf16-src
    bf16_fs, bf16_p = filesystem_for(args.bf16_src)
    skip = {"config.json", "model.safetensors.index.json"}
    for entry in bf16_fs.ls(bf16_p, detail=True):
        if entry.get("type") == "directory":
            continue
        name = entry["name"].rstrip("/").rsplit("/", 1)[-1]
        if name in skip or name.endswith(".safetensors") or name.startswith("."):
            continue
        _s3_copy(_join(args.bf16_src, name), _join(args.dst, name))

    # Compute total dst size
    dst_fs, dst_p = filesystem_for(args.dst)
    total_bytes = sum(
        int(e.get("size", 0))
        for e in dst_fs.ls(dst_p, detail=True)
        if e["name"].endswith(".safetensors")
    )

    _write_json(
        _join(args.dst, "model.safetensors.index.json"),
        {"metadata": {"total_size": total_bytes}, "weight_map": new_weight_map},
    )

    cfg = _read_json(_join(args.mxfp8_src, "config.json"))
    cfg["quantization_config"]["ignore"] = list(EXPERTS_ONLY_IGNORE)
    _write_json(_join(args.dst, "config.json"), cfg)

    print(
        f"DONE in {time.monotonic() - t0:.1f}s: {expert_shards} MXFP8 expert shards + "
        f"{dense_shards} BF16 dense shards = {total_bytes / 1e9:.2f} GB -> {args.dst}",
        flush=True,
    )


if __name__ == "__main__":
    main()
