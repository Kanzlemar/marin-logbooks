# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0
"""Step 4 helper: Fast, zero-torch in-region S3 checkpoint editor for Mochi SFT2 (BF16 schema-3).

Uses Marin's `rigging.filesystem.factory` (`s3fs` native server-side S3 CopyObject) for all
untouched safetensors shards, and downloads/patches/re-uploads ONLY the few shards containing
target weights using exact binary safetensors byte-slice patching (untouched tensors in a
patched shard are preserved byte-for-byte verbatim):
  - head_o_proj_scale: scale columns [h*128:(h+1)*128] of model.layers.{L}.self_attn.o_proj.weight (BF16)
  - router_bias_delta: add delta to model.layers.{L}.mlp.router.bias[e] (FP32)

Preserves exact HF schema-3 format so production vLLM (TP1/DP16/EP16, BF16, CUDA graphs ON)
serves the edited checkpoint unchanged.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import struct
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import rigging.filesystem.factory as fs_factory


def _bf16_bytes_to_f32(buf: bytes | bytearray | memoryview, shape: tuple[int, ...]) -> np.ndarray:
    u16 = np.frombuffer(buf, dtype=np.uint16).reshape(shape)
    u32 = u16.astype(np.uint32) << 16
    return u32.view(np.float32)


def _f32_to_bf16_bytes(arr: np.ndarray) -> bytes:
    """IEEE round-to-nearest-even FP32 -> BF16 (matches PyTorch .to(torch.bfloat16))."""
    f32 = np.ascontiguousarray(arr, dtype=np.float32)
    u32 = f32.view(np.uint32)
    # Round-to-nearest-even bias: 0x7FFF + ((u32 >> 16) & 1)
    rounding_bias = np.uint32(0x7FFF) + ((u32 >> np.uint32(16)) & np.uint32(1))
    bf16 = ((u32 + rounding_bias) >> np.uint32(16)).astype(np.uint16)
    return bf16.tobytes()


def patch_safetensors_file(
    src_path: Path,
    dst_path: Path,
    shard_edits: list[dict[str, Any]],
    head_dim: int = 128,
) -> list[dict[str, Any]]:
    """Patch target tensors in a safetensors file in-place (untouched bytes copied verbatim)."""
    raw = bytearray(src_path.read_bytes())
    header_len = struct.unpack("<Q", raw[:8])[0]
    data_start = 8 + header_len
    header = json.loads(raw[8:data_start].decode("utf-8"))

    audit: list[dict[str, Any]] = []
    for edit in shard_edits:
        kind = edit["kind"]
        key = edit["key"]
        if key not in header:
            raise KeyError(f"Tensor {key!r} not in safetensors header")
        meta = header[key]
        dtype = meta["dtype"]
        shape = tuple(int(x) for x in meta["shape"])
        off0, off1 = meta["data_offsets"]
        abs0, abs1 = data_start + off0, data_start + off1
        view = memoryview(raw)[abs0:abs1]

        if kind == "head_o_proj_scale":
            h = int(edit["head"])
            scale = float(edit["scale"])
            c0, c1 = h * head_dim, (h + 1) * head_dim
            assert len(shape) == 2 and shape[1] >= c1, f"{key} shape {shape}"
            if dtype == "BF16":
                arr = _bf16_bytes_to_f32(view, shape).copy()
            elif dtype == "F32":
                arr = np.frombuffer(view, dtype=np.float32).reshape(shape).copy()
            else:
                raise ValueError(f"Unsupported dtype {dtype!r} for {key}")
            norm_before = float(np.linalg.norm(arr[:, c0:c1]))
            arr[:, c0:c1] *= scale
            assert np.isfinite(arr[:, c0:c1]).all(), f"Nonfinite after edit on {key}"
            if dtype == "BF16":
                new_bytes = _f32_to_bf16_bytes(arr)
                arr_rt = _bf16_bytes_to_f32(new_bytes, shape)
                norm_after = float(np.linalg.norm(arr_rt[:, c0:c1]))
            else:
                new_bytes = np.ascontiguousarray(arr, dtype=np.float32).tobytes()
                norm_after = float(np.linalg.norm(arr[:, c0:c1]))
            assert len(new_bytes) == abs1 - abs0
            raw[abs0:abs1] = new_bytes
            audit.append(
                {
                    "kind": kind,
                    "key": key,
                    "dtype": dtype,
                    "head": h,
                    "scale": scale,
                    "norm_before": round(norm_before, 4),
                    "norm_after": round(norm_after, 4),
                }
            )
        elif kind == "router_bias_delta":
            e = int(edit["expert"])
            delta = float(edit["delta"])
            assert len(shape) == 1 and e < shape[0], f"{key} shape {shape}"
            if dtype == "F32":
                arr = np.frombuffer(view, dtype=np.float32).reshape(shape).copy()
            elif dtype == "BF16":
                arr = _bf16_bytes_to_f32(view, shape).copy()
            else:
                raise ValueError(f"Unsupported dtype {dtype!r} for {key}")
            val_before = float(arr[e])
            arr[e] = val_before + delta
            assert np.isfinite(arr).all(), f"Nonfinite after edit on {key}"
            if dtype == "F32":
                new_bytes = np.ascontiguousarray(arr, dtype=np.float32).tobytes()
                val_after = float(arr[e])
            else:
                new_bytes = _f32_to_bf16_bytes(arr)
                val_after = float(_bf16_bytes_to_f32(new_bytes, shape)[e])
            assert len(new_bytes) == abs1 - abs0
            raw[abs0:abs1] = new_bytes
            audit.append(
                {
                    "kind": kind,
                    "key": key,
                    "dtype": dtype,
                    "expert": e,
                    "delta": delta,
                    "val_before": round(val_before, 5),
                    "val_after": round(val_after, 5),
                }
            )
        else:
            raise ValueError(f"Unknown edit kind: {kind!r}")

    dst_path.write_bytes(raw)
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

    src_fs, src_prefix = fs_factory.url_to_fs(args.src_s3.rstrip("/"))
    dst_fs, dst_prefix = fs_factory.url_to_fs(args.dst_s3.rstrip("/"))

    work_dir = Path("/tmp/step4_edit")
    work_dir.mkdir(parents=True, exist_ok=True)

    with src_fs.open(f"{src_prefix}/model.safetensors.index.json", "rb") as f:
        weight_map: dict[str, str] = json.loads(f.read().decode("utf-8"))["weight_map"]
    with src_fs.open(f"{src_prefix}/config.json", "rb") as f:
        config = json.loads(f.read().decode("utf-8"))
    head_dim = int(config.get("head_dim", 128))

    edits_by_shard: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for item in spec.get("head_o_proj_scale", []):
        L = int(item["layer"])
        key = f"model.layers.{L}.self_attn.o_proj.weight"
        if key not in weight_map:
            raise KeyError(f"Missing key {key} in weight_map")
        edits_by_shard[weight_map[key]].append(
            {"kind": "head_o_proj_scale", "key": key, "head": int(item["head"]), "scale": float(item["scale"])}
        )

    for item in spec.get("router_bias_delta", []):
        L = int(item["layer"])
        key = f"model.layers.{L}.mlp.router.bias"
        if key not in weight_map:
            raise KeyError(f"Missing key {key} in weight_map")
        edits_by_shard[weight_map[key]].append(
            {"kind": "router_bias_delta", "key": key, "expert": int(item["expert"]), "delta": float(item["delta"])}
        )

    entries = src_fs.find(src_prefix)
    all_rel_files = sorted(
        p[len(src_prefix) + 1 :] for p in entries if p.startswith(src_prefix + "/") and not p.endswith("/")
    )
    touched_shards = set(edits_by_shard.keys())
    copy_files = [rel for rel in all_rel_files if rel not in touched_shards]
    print(
        f"[step4_edit] Total files={len(all_rel_files)}, server-side copy={len(copy_files)}, "
        f"shards to patch={len(touched_shards)} ({sum(len(v) for v in edits_by_shard.values())} edits)",
        flush=True,
    )

    def _copy_one(rel: str) -> None:
        src_fs.copy_file(f"{src_prefix}/{rel}", f"{dst_prefix}/{rel}")

    with concurrent.futures.ThreadPoolExecutor(max_workers=args.copy_workers) as pool:
        futs = [pool.submit(_copy_one, rel) for rel in copy_files]
        for fut in concurrent.futures.as_completed(futs):
            fut.result()
    print(f"[step4_edit] Server-side copied {len(copy_files)} files in {time.monotonic() - t0:.1f}s", flush=True)

    all_audits: list[dict[str, Any]] = []
    for shard_rel in sorted(touched_shards):
        t_s = time.monotonic()
        local_shard = work_dir / Path(shard_rel).name
        out_shard = work_dir / f"patched_{Path(shard_rel).name}"
        src_fs.get_file(f"{src_prefix}/{shard_rel}", str(local_shard))
        audits = patch_safetensors_file(local_shard, out_shard, edits_by_shard[shard_rel], head_dim=head_dim)
        all_audits.extend(audits)
        dst_fs.put_file(str(out_shard), f"{dst_prefix}/{shard_rel}")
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
    with dst_fs.open(f"{dst_prefix}/edit_manifest.json", "wb") as f:
        f.write(manifest_bytes)
    print("STEP4_EDIT_MANIFEST_BEGIN")
    print(manifest_bytes.decode("utf-8"))
    print("STEP4_EDIT_MANIFEST_END")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
