# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0
"""Step 1a: In-region CPU discovery + attn_gate weight norm & transition analysis across Mochi lineage.

Reads ONLY the small attn_gate.weight tensors (~28 MB per checkpoint out of 1.07 TB) via
safetensors byte-range seeks over fsspec, avoiding full shard downloads. Also probes for the
exact Big Mochi RL step-200 HF export path and inspects the SFT2 data manifest.
"""

from __future__ import annotations

import argparse
import json
import os
import struct
import time
from pathlib import Path
from typing import Any

import numpy as np
import rigging.filesystem.factory as fs_factory
from rigging.filesystem.s3_compat import configure_coreweave_s3

OUT_S3_DEFAULT = "s3://marin-us-east-08a/marin/experiments/mochi-gate-sft/weights"

CANDIDATE_CHECKPOINTS: list[tuple[str, list[str]]] = [
    (
        "pre_lce_390251",
        [
            "s3://marin-us-east-08a/marin/exports/mochi/merged/139b752890-cpu-20261118-a1",
            "s3://marin-us-east-02a/marin/exports/mochi/merged/139b752890-cpu-20261118-a1",
        ],
    ),
    (
        "post_lce_393491",
        [
            "s3://marin-us-east-08a/marin/users/benfeuer/mochi-bringup/models/mochi-base-step393491/2026.11.17.1/hf",
            "s3://marin-us-east-02a/marin/exports/mochi/step-393491/468c3103dd-cpu-a1",
        ],
    ),
    (
        "sft1_400407",
        [
            "s3://marin-us-east-08a/marin/models/mochi-sft/hero-sft-fullab-step393k-v2/step-400407/2af3f828aa-cpu-a1",
        ],
    ),
    (
        "sft2_404731",
        [
            "s3://marin-us-east-08a/marin/models/mochi-sft2/ricardo-lean-repair-books/step-404731/hf",
        ],
    ),
    (
        "rl_200",
        [
            "s3://marin-us-east-08a/marin/users/dlwh/checkpoints/mochi-rl/train-long-levanter-10rack-b0b13b7b6d-in-59542a09-resume-step-160/2026.11.25/exports/global_step_200/policy",
            "s3://marin-us-east-02a/marin/users/dlwh/checkpoints/mochi-rl/train-long-levanter-10rack-b0b13b7b6d-in-59542a09-resume-step-160/2026.11.25/exports/global_step_200/policy",
            "s3://marin-us-east-08a/marin/models/big-mochi/rl-step200",
            "s3://marin-us-east-08a/marin/models/mochi-rl/step-200",
        ],
    ),
]

# Key heads from #198 and #203 Phase 1A
COPIER_HEADS: list[tuple[int, int, str]] = [
    (46, 2, "L46H02"),
    (46, 3, "L46H03"),
    (43, 0, "L43H00"),
    (35, 2, "L35H02"),
    (35, 3, "L35H03"),
    (39, 1, "L39H01"),
    (39, 2, "L39H02"),
    (39, 3, "L39H03"),
    (41, 21, "L41H21"),
]

BRAKE_HEADS: list[tuple[int, int, str]] = [
    (46, 0, "L46H00"),
    (46, 1, "L46H01"),
    (46, 12, "L46H12"),
    (45, 27, "L45H27"),
    (40, 27, "L40H27"),
    (35, 0, "L35H00"),
    (35, 1, "L35H01"),
    (43, 3, "L43H03"),
]

SFT2_MANIFEST_URI = "s3://marin-us-east-08a/marin/experiments/mochi-sft2/manifests/ricardo-lean-repair-books/data.json"


def _bf16_bytes_to_f32(buf: bytes, shape: tuple[int, ...]) -> np.ndarray:
    u16 = np.frombuffer(buf, dtype=np.uint16)
    u32 = u16.astype(np.uint32) << np.uint32(16)
    return u32.view(np.float32).reshape(shape)


def _exists(uri: str) -> bool:
    fs, path = fs_factory.url_to_fs(uri)
    try:
        return bool(fs.exists(path))
    except Exception:
        return False


def _read_bytes(uri: str) -> bytes:
    fs, path = fs_factory.url_to_fs(uri)
    with fs.open(path, "rb") as f:
        return f.read()


def _write_bytes(uri: str, data: bytes) -> None:
    fs, path = fs_factory.url_to_fs(uri)
    parent = os.path.dirname(path)
    if parent:
        try:
            fs.makedirs(parent, exist_ok=True)
        except Exception:
            pass
    with fs.open(path, "wb") as f:
        f.write(data)


def _list_dir(uri: str) -> list[str]:
    fs, path = fs_factory.url_to_fs(uri)
    try:
        entries = fs.ls(path, detail=False)
        return sorted(str(e) for e in entries)
    except Exception as exc:
        return [f"<err: {exc}>"]


def _discover_rl200() -> str | None:
    """Search known dlwh mochi-rl prefixes for a global_step_200 HF policy export."""
    for bucket in ("marin-us-east-08a", "marin-us-east-02a"):
        base = f"s3://{bucket}/marin/users/dlwh/checkpoints/mochi-rl"
        if not _exists(base):
            continue
        entries = _list_dir(base)
        print(f"[discover] {base}: {len(entries)} entries", flush=True)
        for e in entries:
            if "b0b13b7b6d" in e or "resume-step-160" in e or "10rack" in e:
                print(f"  candidate dir: {e}", flush=True)
                # Check common export subpaths
                prefix = e if e.startswith("s3://") else f"s3://{e}"
                for sub in (
                    "2026.11.25/exports/global_step_200/policy",
                    "exports/global_step_200/policy",
                    "2026.12.18/exports/global_step_200/policy",
                ):
                    cand = f"{prefix.rstrip('/')}/{sub}"
                    if _exists(f"{cand}/model.safetensors.index.json"):
                        print(f"  FOUND RL 200: {cand}", flush=True)
                        return cand
                # List inside 2026.11.25/exports if present
                exp_dir = f"{prefix.rstrip('/')}/2026.11.25/exports"
                if _exists(exp_dir):
                    sub_entries = _list_dir(exp_dir)
                    print(f"    exports in {exp_dir}: {sub_entries[:10]}", flush=True)
                    for se in sub_entries:
                        if "200" in se:
                            se_uri = se if se.startswith("s3://") else f"s3://{se}"
                            for leaf in ("policy", "hf", ""):
                                cand = f"{se_uri.rstrip('/')}/{leaf}".rstrip("/")
                                if _exists(f"{cand}/model.safetensors.index.json"):
                                    print(f"  FOUND RL 200: {cand}", flush=True)
                                    return cand
    return None


def _read_safetensors_keys_range(shard_uri: str, keys: list[str]) -> dict[str, np.ndarray]:
    """Read specific tensor keys from a remote safetensors shard using byte-range seeks."""
    fs, path = fs_factory.url_to_fs(shard_uri)
    out: dict[str, np.ndarray] = {}
    with fs.open(path, "rb") as f:
        hlen = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(hlen).decode("utf-8"))
        data_start = 8 + hlen
        for k in keys:
            meta = header[k]
            dtype = meta["dtype"]
            shape = tuple(int(x) for x in meta["shape"])
            off0, off1 = meta["data_offsets"]
            f.seek(data_start + off0)
            buf = f.read(off1 - off0)
            if dtype == "BF16":
                out[k] = _bf16_bytes_to_f32(buf, shape).copy()
            elif dtype == "F32":
                out[k] = np.frombuffer(buf, dtype=np.float32).reshape(shape).copy()
            elif dtype == "F16":
                out[k] = np.frombuffer(buf, dtype=np.float16).reshape(shape).astype(np.float32).copy()
            else:
                raise ValueError(f"Unsupported dtype {dtype} for {k}")
    return out


def extract_attn_gates(ckpt_uri: str) -> tuple[np.ndarray, dict[str, Any], list[str]]:
    """Extract [L, H, D] float32 attn_gate weights and config.json from an HF export."""
    base = ckpt_uri.rstrip("/")
    cfg = json.loads(_read_bytes(f"{base}/config.json").decode("utf-8"))
    index = json.loads(_read_bytes(f"{base}/model.safetensors.index.json").decode("utf-8"))
    weight_map: dict[str, str] = index["weight_map"]
    files = [Path(p).name for p in _list_dir(base) if not p.endswith(".safetensors")]

    n_l = int(cfg["num_hidden_layers"])
    n_h = int(cfg["num_attention_heads"])
    d = int(cfg["hidden_size"])

    by_shard: dict[str, list[tuple[int, str]]] = {}
    for layer_idx in range(n_l):
        k = f"model.layers.{layer_idx}.self_attn.attn_gate.weight"
        assert k in weight_map, f"Missing {k} in {ckpt_uri}"
        by_shard.setdefault(weight_map[k], []).append((layer_idx, k))

    gates = np.zeros((n_l, n_h, d), dtype=np.float32)
    for shard_name, items in sorted(by_shard.items()):
        shard_uri = f"{base}/{shard_name}"
        tensors = _read_safetensors_keys_range(shard_uri, [k for _, k in items])
        for layer_idx, k in items:
            arr = tensors[k]
            if arr.shape == (n_h, d):
                gates[layer_idx] = arr
            elif arr.shape == (d, n_h):
                gates[layer_idx] = arr.T
            else:
                raise ValueError(f"Unexpected shape {arr.shape} for {k}")

    return gates, cfg, files


def summarize_gates(gates: np.ndarray) -> dict[str, Any]:
    # gates: [L, H, D]
    norms = np.linalg.norm(gates, axis=-1)  # [L, H]
    layer_mean = norms.mean(axis=-1)
    copier_norms = {name: round(float(norms[L, H]), 5) for L, H, name in COPIER_HEADS}
    brake_norms = {name: round(float(norms[L, H]), 5) for L, H, name in BRAKE_HEADS}
    return {
        "whole_tensor_l2": round(float(np.linalg.norm(gates)), 4),
        "head_l2_min": round(float(norms.min()), 5),
        "head_l2_p10": round(float(np.percentile(norms, 10)), 5),
        "head_l2_median": round(float(np.median(norms)), 5),
        "head_l2_mean": round(float(norms.mean()), 5),
        "head_l2_p90": round(float(np.percentile(norms, 90)), 5),
        "head_l2_p99": round(float(np.percentile(norms, 99)), 5),
        "head_l2_max": round(float(norms.max()), 5),
        "layer_mean_l2": [round(float(x), 4) for x in layer_mean],
        "late_L35_47_mean_l2": round(float(norms[35:].mean()), 5),
        "L46_mean_l2": round(float(norms[46].mean()), 5),
        "copier_mean_l2": round(float(np.mean(list(copier_norms.values()))), 5),
        "brake_mean_l2": round(float(np.mean(list(brake_norms.values()))), 5),
        "copier_head_l2": copier_norms,
        "brake_head_l2": brake_norms,
    }


def compare_gates(name_a: str, g_a: np.ndarray, name_b: str, g_b: np.ndarray) -> dict[str, Any]:
    diff = g_b - g_a  # [L, H, D]
    norm_a = np.linalg.norm(g_a, axis=-1)
    norm_b = np.linalg.norm(g_b, axis=-1)
    diff_norm = np.linalg.norm(diff, axis=-1)
    rel_diff = diff_norm / np.maximum(norm_a, 1e-8)
    dot = np.sum(g_a * g_b, axis=-1)
    cos = dot / np.maximum(norm_a * norm_b, 1e-8)
    delta_norm = norm_b - norm_a

    def head_table(heads: list[tuple[int, int, str]]) -> dict[str, dict[str, float]]:
        return {
            hname: {
                "norm_a": round(float(norm_a[L, H]), 5),
                "norm_b": round(float(norm_b[L, H]), 5),
                "delta_norm": round(float(delta_norm[L, H]), 5),
                "diff_l2": round(float(diff_norm[L, H]), 5),
                "rel_diff": round(float(rel_diff[L, H]), 5),
                "cos_sim": round(float(cos[L, H]), 5),
            }
            for L, H, hname in heads
        }

    # Top-10 heads by largest norm increase and largest norm decrease
    flat_dn = delta_norm.reshape(-1)
    top_inc = np.argsort(flat_dn)[::-1][:10]
    top_dec = np.argsort(flat_dn)[:10]
    n_h = g_a.shape[1]

    return {
        "transition": f"{name_a} -> {name_b}",
        "whole_diff_l2": round(float(np.linalg.norm(diff)), 4),
        "whole_rel_diff": round(float(np.linalg.norm(diff) / max(np.linalg.norm(g_a), 1e-8)), 5),
        "mean_head_cos": round(float(cos.mean()), 5),
        "min_head_cos": round(float(cos.min()), 5),
        "mean_delta_norm": round(float(delta_norm.mean()), 5),
        "mean_rel_diff": round(float(rel_diff.mean()), 5),
        "L46_mean_rel_diff": round(float(rel_diff[46].mean()), 5),
        "L46_mean_cos": round(float(cos[46].mean()), 5),
        "copier_heads": head_table(COPIER_HEADS),
        "brake_heads": head_table(BRAKE_HEADS),
        "top10_norm_increase": [
            {
                "head": f"L{idx // n_h:02d}H{idx % n_h:02d}",
                "delta_norm": round(float(flat_dn[idx]), 5),
                "norm_a": round(float(norm_a.reshape(-1)[idx]), 5),
                "norm_b": round(float(norm_b.reshape(-1)[idx]), 5),
                "cos_sim": round(float(cos.reshape(-1)[idx]), 5),
            }
            for idx in top_inc
        ],
        "top10_norm_decrease": [
            {
                "head": f"L{idx // n_h:02d}H{idx % n_h:02d}",
                "delta_norm": round(float(flat_dn[idx]), 5),
                "norm_a": round(float(norm_a.reshape(-1)[idx]), 5),
                "norm_b": round(float(norm_b.reshape(-1)[idx]), 5),
                "cos_sim": round(float(cos.reshape(-1)[idx]), 5),
            }
            for idx in top_dec
        ],
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-s3", default=OUT_S3_DEFAULT)
    args = parser.parse_args()
    configure_coreweave_s3()
    t0 = time.monotonic()

    resolved: dict[str, str] = {}
    for label, candidates in CANDIDATE_CHECKPOINTS:
        found = None
        for uri in candidates:
            if _exists(f"{uri.rstrip('/')}/model.safetensors.index.json"):
                found = uri
                break
        if found is None and label == "rl_200":
            found = _discover_rl200()
        if found is not None:
            resolved[label] = found
            print(f"[resolve] {label} -> {found}", flush=True)
        else:
            print(f"[resolve] {label} -> NOT FOUND", flush=True)

    # Also check if 08a has any mochi exports under exports/mochi
    for probe_dir in ("s3://marin-us-east-08a/marin/exports/mochi", "s3://marin-us-east-08a/marin/models"):
        if _exists(probe_dir):
            print(f"[dir] {probe_dir}: {_list_dir(probe_dir)[:25]}", flush=True)

    gates_by_ckpt: dict[str, np.ndarray] = {}
    ckpt_summaries: dict[str, Any] = {}
    out_s3 = args.out_s3.rstrip("/")

    for label, uri in resolved.items():
        t1 = time.monotonic()
        print(f"[extract] {label} from {uri} ...", flush=True)
        gates, cfg, meta_files = extract_attn_gates(uri)
        gates_by_ckpt[label] = gates
        summary = summarize_gates(gates)
        ckpt_summaries[label] = {
            "uri": uri,
            "meta_files": meta_files,
            "config_subset": {
                k: cfg.get(k)
                for k in (
                    "architectures",
                    "model_type",
                    "num_hidden_layers",
                    "num_attention_heads",
                    "num_key_value_heads",
                    "global_num_key_value_heads",
                    "hidden_size",
                    "sliding_window",
                    "global_every",
                    "max_position_embeddings",
                    "qk_mult",
                    "log_scaling_n_floor",
                    "log_scaling_alpha",
                    "log_scaling_power",
                    "vocab_size",
                )
            },
            "gate_weight_stats": summary,
            "extract_sec": round(time.monotonic() - t1, 1),
        }
        tmp_npz = Path(f"/tmp/{label}_attn_gate.npz")
        np.savez_compressed(tmp_npz, attn_gate=gates)
        _write_bytes(f"{out_s3}/{label}_attn_gate.npz", tmp_npz.read_bytes())
        tmp_npz.unlink(missing_ok=True)
        print(
            f"[extract] {label} done in {time.monotonic() - t1:.1f}s | whole_l2={summary['whole_tensor_l2']} "
            f"| L46H02={summary['copier_head_l2']['L46H02']} L46H00={summary['brake_head_l2']['L46H00']} "
            f"L45H27={summary['brake_head_l2']['L45H27']} L46H12={summary['brake_head_l2']['L46H12']}",
            flush=True,
        )

    transitions = []
    for a, b in (
        ("pre_lce_390251", "post_lce_393491"),
        ("post_lce_393491", "sft1_400407"),
        ("sft1_400407", "sft2_404731"),
        ("pre_lce_390251", "sft2_404731"),
        ("sft1_400407", "rl_200"),
    ):
        if a in gates_by_ckpt and b in gates_by_ckpt:
            transitions.append(compare_gates(a, gates_by_ckpt[a], b, gates_by_ckpt[b]))

    sft2_manifest = None
    if _exists(SFT2_MANIFEST_URI):
        sft2_manifest = json.loads(_read_bytes(SFT2_MANIFEST_URI).decode("utf-8"))
        print(f"[manifest] Loaded SFT2 manifest keys: {list(sft2_manifest.keys())}", flush=True)

    report = {
        "resolved_checkpoints": resolved,
        "checkpoints": ckpt_summaries,
        "transitions": transitions,
        "sft2_manifest": sft2_manifest,
        "elapsed_sec": round(time.monotonic() - t0, 1),
    }
    report_bytes = json.dumps(report, indent=2).encode("utf-8")
    _write_bytes(f"{out_s3}/lineage_gate_weights.json", report_bytes)
    out_dir = os.environ.get("IRIS_OUTPUT_DIR")
    if out_dir:
        Path(out_dir).mkdir(parents=True, exist_ok=True)
        (Path(out_dir) / "lineage_gate_weights.json").write_bytes(report_bytes)

    print(f"[done] Saved {out_s3}/lineage_gate_weights.json in {time.monotonic() - t0:.1f}s", flush=True)
    # Print concise summary table to stdout for immediate inspection
    print("\n=== LINEAGE ATTN_GATE WEIGHT NORMS ===", flush=True)
    for label in resolved:
        s = ckpt_summaries[label]["gate_weight_stats"]
        print(
            f"{label:16s} | whole={s['whole_tensor_l2']:7.2f} mean={s['head_l2_mean']:.4f} "
            f"L46={s['L46_mean_l2']:.4f} | copiers={s['copier_mean_l2']:.4f} brakes={s['brake_mean_l2']:.4f} | "
            f"L46H02={s['copier_head_l2']['L46H02']:.4f} L46H00={s['brake_head_l2']['L46H00']:.4f} "
            f"L45H27={s['brake_head_l2']['L45H27']:.4f} L40H27={s['brake_head_l2']['L40H27']:.4f} "
            f"L46H12={s['brake_head_l2']['L46H12']:.4f}",
            flush=True,
        )
    print("\n=== LINEAGE TRANSITIONS ===", flush=True)
    for tr in transitions:
        print(
            f"{tr['transition']:34s} | whole_diff={tr['whole_diff_l2']:6.2f} ({tr['whole_rel_diff']*100:5.2f}%) "
            f"mean_cos={tr['mean_head_cos']:.5f} L46_rel={tr['L46_mean_rel_diff']*100:5.2f}% "
            f"L46H02_dnorm={tr['copier_heads']['L46H02']['delta_norm']:+.4f} "
            f"L46H00_dnorm={tr['brake_heads']['L46H00']['delta_norm']:+.4f} "
            f"L45H27_dnorm={tr['brake_heads']['L45H27']['delta_norm']:+.4f} "
            f"L46H12_dnorm={tr['brake_heads']['L46H12']['delta_norm']:+.4f}",
            flush=True,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
