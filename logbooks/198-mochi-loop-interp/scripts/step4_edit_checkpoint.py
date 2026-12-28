# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0
"""Step 4 helper: Fast in-region S3 checkpoint editor for Mochi SFT2 (BF16 schema-3).

Performs server-side S3 CopyObject for all untouched safetensors shards (~20s for 1.07 TB),
downloads/edits/re-uploads ONLY the few shards containing target weights:
  - head_o_proj_scale: scale columns [h*128:(h+1)*128] of model.layers.{L}.self_attn.o_proj.weight
  - router_bias_delta: add delta to model.layers.{L}.mlp.router.bias[e] (FP32)
  - o_proj_dir_damp: project out rank-1 direction v from model.layers.{L}.self_attn.o_proj.weight

Preserves exact HF schema-3 format so production vLLM (TP1/DP16/EP16, BF16, CUDA graphs ON)
serves the edited checkpoint unchanged.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import boto3
import numpy as np
import torch
from botocore.config import Config
from safetensors.torch import load_file, save_file


def _parse_s3(uri: str) -> tuple[str, str]:
    parsed = urlparse(uri)
    if parsed.scheme != "s3":
        raise ValueError(f"Expected s3:// URI, got {uri!r}")
    return parsed.netloc, parsed.path.lstrip("/").rstrip("/")


def _s3_client():
    endpoint = os.environ.get("AWS_ENDPOINT_URL_S3") or os.environ.get("AWS_ENDPOINT_URL")
    cfg = Config(
        s3={"addressing_style": "virtual"},
        retries={"max_attempts": 6, "mode": "standard"},
        max_pool_connections=32,
        read_timeout=300,
        connect_timeout=30,
    )
    return boto3.client("s3", endpoint_url=endpoint, config=cfg)


def _list_keys(client, bucket: str, prefix: str) -> list[str]:
    keys: list[str] = []
    paginator = client.get_paginator("list_objects_v2")
    for page in paginator.paginate(Bucket=bucket, Prefix=prefix + "/"):
        for item in page.get("Contents", []):
            rel = item["Key"][len(prefix) + 1 :]
            if rel and not rel.endswith("/"):
                keys.append(rel)
    return sorted(keys)


def _copy_object_in_bucket(client, src_bucket: str, src_key: str, dst_bucket: str, dst_key: str) -> None:
    client.copy_object(
        Bucket=dst_bucket,
        Key=dst_key,
        CopySource={"Bucket": src_bucket, "Key": src_key},
    )


def apply_edits_to_state(
    state: dict[str, torch.Tensor],
    shard_edits: list[dict[str, Any]],
    head_dim: int = 128,
) -> list[dict[str, Any]]:
    """Apply in-place edits to tensors in one shard; return audit records."""
    audit: list[dict[str, Any]] = []
    for edit in shard_edits:
        kind = edit["kind"]
        key = edit["key"]
        tensor = state[key]
        if kind == "head_o_proj_scale":
            h = int(edit["head"])
            scale = float(edit["scale"])
            c0, c1 = h * head_dim, (h + 1) * head_dim
            assert tensor.ndim == 2 and tensor.shape[1] >= c1, f"{key} shape {tuple(tensor.shape)}"
            before = tensor[:, c0:c1].float()
            norm_before = float(before.norm().item())
            after = (before * scale).to(tensor.dtype)
            assert torch.isfinite(after).all(), f"Nonfinite after edit on {key}"
            tensor[:, c0:c1] = after
            norm_after = float(tensor[:, c0:c1].float().norm().item())
            audit.append(
                {
                    "kind": kind,
                    "key": key,
                    "head": h,
                    "scale": scale,
                    "norm_before": round(norm_before, 4),
                    "norm_after": round(norm_after, 4),
                }
            )
        elif kind == "router_bias_delta":
            e = int(edit["expert"])
            delta = float(edit["delta"])
            assert tensor.ndim == 1 and e < tensor.shape[0], f"{key} shape {tuple(tensor.shape)}"
            val_before = float(tensor[e].item())
            tensor[e] = tensor[e].float() + delta
            val_after = float(tensor[e].item())
            assert torch.isfinite(tensor).all(), f"Nonfinite after edit on {key}"
            audit.append(
                {
                    "kind": kind,
                    "key": key,
                    "expert": e,
                    "delta": delta,
                    "val_before": round(val_before, 5),
                    "val_after": round(val_after, 5),
                }
            )
        else:
            raise ValueError(f"Unknown edit kind: {kind!r}")
    return audit


def main() -> int:
    parser = argparse.ArgumentParser(description="Create edited Mochi SFT2 checkpoint via fast S3 copy + shard patch.")
    parser.add_argument("--src-s3", required=True)
    parser.add_argument("--dst-s3", required=True)
    parser.add_argument("--edit-spec-json", required=True, help="JSON string or local path describing edits")
    parser.add_argument("--copy-workers", type=int, default=16)
    args = parser.parse_args()

    t0 = time.monotonic()
    if Path(args.edit_spec_json).exists():
        spec = json.loads(Path(args.edit_spec_json).read_text())
    else:
        spec = json.loads(args.edit_spec_json)

    src_bucket, src_prefix = _parse_s3(args.src_s3)
    dst_bucket, dst_prefix = _parse_s3(args.dst_s3)
    client = _s3_client()

    # Download config.json and model.safetensors.index.json
    work_dir = Path("/tmp/step4_edit")
    work_dir.mkdir(parents=True, exist_ok=True)
    idx_local = work_dir / "model.safetensors.index.json"
    cfg_local = work_dir / "config.json"
    client.download_file(src_bucket, f"{src_prefix}/model.safetensors.index.json", str(idx_local))
    client.download_file(src_bucket, f"{src_prefix}/config.json", str(cfg_local))

    weight_map: dict[str, str] = json.loads(idx_local.read_text())["weight_map"]
    config = json.loads(cfg_local.read_text())
    head_dim = int(config.get("head_dim", 128))

    # Map edits to exact tensor keys and shards
    edits_by_shard: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for item in spec.get("head_o_proj_scale", []):
        L = int(item["layer"])
        key = f"model.layers.{L}.self_attn.o_proj.weight"
        if key not in weight_map:
            raise KeyError(f"Missing key {key} in weight_map")
        edits_by_shard[weight_map[key]].append({"kind": "head_o_proj_scale", "key": key, "head": int(item["head"]), "scale": float(item["scale"])})

    for item in spec.get("router_bias_delta", []):
        L = int(item["layer"])
        key = f"model.layers.{L}.mlp.router.bias"
        if key not in weight_map:
            raise KeyError(f"Missing key {key} in weight_map")
        edits_by_shard[weight_map[key]].append({"kind": "router_bias_delta", "key": key, "expert": int(item["expert"]), "delta": float(item["delta"])})

    all_rel_files = _list_keys(client, src_bucket, src_prefix)
    touched_shards = set(edits_by_shard.keys())
    copy_files = [rel for rel in all_rel_files if rel not in touched_shards]
    print(
        f"[step4_edit] Total files={len(all_rel_files)}, server-side copy={len(copy_files)}, "
        f"shards to patch={len(touched_shards)} ({sum(len(v) for v in edits_by_shard.values())} edits)",
        flush=True,
    )

    # 1. Server-side copy all untouched files in parallel
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.copy_workers) as pool:
        futs = [
            pool.submit(
                _copy_object_in_bucket,
                client,
                src_bucket,
                f"{src_prefix}/{rel}",
                dst_bucket,
                f"{dst_prefix}/{rel}",
            )
            for rel in copy_files
        ]
        for fut in concurrent.futures.as_completed(futs):
            fut.result()
    print(f"[step4_edit] Server-side copied {len(copy_files)} files in {time.monotonic() - t0:.1f}s", flush=True)

    # 2. Download, patch, verify, and upload ONLY touched shards
    all_audits: list[dict[str, Any]] = []
    for shard_rel in sorted(touched_shards):
        t_s = time.monotonic()
        local_shard = work_dir / Path(shard_rel).name
        client.download_file(src_bucket, f"{src_prefix}/{shard_rel}", str(local_shard))
        state = load_file(str(local_shard))
        audits = apply_edits_to_state(state, edits_by_shard[shard_rel], head_dim=head_dim)
        all_audits.extend(audits)
        out_shard = work_dir / f"patched_{Path(shard_rel).name}"
        save_file(state, str(out_shard), metadata={"format": "pt"})
        client.upload_file(str(out_shard), dst_bucket, f"{dst_prefix}/{shard_rel}")
        local_shard.unlink(missing_ok=True)
        out_shard.unlink(missing_ok=True)
        print(
            f"[step4_edit] Patched {shard_rel} ({len(audits)} edits, {time.monotonic() - t_s:.1f}s)",
            flush=True,
        )

    manifest = {
        "src_s3": args.src_s3,
        "dst_s3": args.dst_s3,
        "edit_spec": spec,
        "n_copied_files": len(copy_files),
        "n_patched_shards": len(touched_shards),
        "audits": all_audits,
        "elapsed_sec": round(time.monotonic() - t0, 1),
    }
    manifest_bytes = json.dumps(manifest, indent=2).encode("utf-8")
    client.put_object(Bucket=dst_bucket, Key=f"{dst_prefix}/edit_manifest.json", Body=manifest_bytes)
    print("STEP4_EDIT_MANIFEST_BEGIN")
    print(manifest_bytes.decode("utf-8"))
    print("STEP4_EDIT_MANIFEST_END")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
