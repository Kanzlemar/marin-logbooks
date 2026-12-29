# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0
"""Scan OV copying (+) vs copy-suppression (-) sign across layers 24..47 and join with Step 3 loop stats."""

from __future__ import annotations

import json
import struct
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import rigging.filesystem.factory as fs_factory

sys.path.insert(0, str(Path(__file__).resolve().parent))
from step4_edit_checkpoint import _bf16_bytes_to_f32

SRC_S3 = "s3://marin-us-east-08a/marin/models/mochi-sft2/ricardo-lean-repair-books/step-404731/hf"
ACT_S3 = "s3://marin-us-east-08a/marin/experiments/mochi-loop-interp/activations/v2"
LAYERS = tuple(range(24, 48))


def _load_tensors(fs, prefix: str, shard_name: str, keys: list[str], tmp_dir: Path) -> dict[str, np.ndarray]:
    local = tmp_dir / Path(shard_name).name
    fs.get_file(f"{prefix}/{shard_name}", str(local))
    out: dict[str, np.ndarray] = {}
    with open(local, "rb") as f:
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
    local.unlink(missing_ok=True)
    return out


def main() -> int:
    fs, prefix = fs_factory.url_to_fs(SRC_S3)
    tmp_dir = Path("/tmp/ov_scan")
    tmp_dir.mkdir(parents=True, exist_ok=True)

    # Load Step 2 attn metrics to get exact DiD copy mass, gate, and out_norm for EVERY head!
    afs, aprefix = fs_factory.url_to_fs(ACT_S3)
    with afs.open(f"{aprefix}/meta.json", "rb") as f:
        meta = json.loads(f.read().decode("utf-8"))
    ar_local = tmp_dir / "ar.npz"
    afs.get_file(f"{aprefix}/attn_and_router_v1.npz", str(ar_local))
    ar = np.load(ar_local)
    attn = ar["attn_metrics"].astype(np.float64)  # [N, 6, 48, 48, 10]
    traces = meta["traces"]
    by_pair: dict[str, dict[str, int]] = defaultdict(dict)
    for slot, rec in enumerate(traces):
        if rec["role"] in ("strict_loop", "non_loop_control"):
            by_pair[rec["pair_id"]][rec["role"]] = slot
    pairs = [(d["strict_loop"], d["non_loop_control"], int(traces[d["strict_loop"]]["period"])) for _, d in sorted(by_pair.items()) if len(d) == 2]
    s_idx = np.asarray([p[0] for p in pairs])
    c_idx = np.asarray([p[1] for p in pairs])
    p_long = np.asarray([p[2] > 2048 for p in pairs])

    # Precompute per-(L, H) DiD copy mass, >2k copy mass, gate, dgate, out_norm
    did_copy = ((attn[s_idx, 5, :, :, 3] - attn[s_idx, 0, :, :, 3]) - (attn[c_idx, 5, :, :, 3] - attn[c_idx, 0, :, :, 3])).mean(axis=0)
    did_copy_gt2k = ((attn[s_idx[p_long], 5, :, :, 3] - attn[s_idx[p_long], 0, :, :, 3]) - (attn[c_idx[p_long], 5, :, :, 3] - attn[c_idx[p_long], 0, :, :, 3])).mean(axis=0)
    gate_in = attn[s_idx, 5, :, :, 8].mean(axis=0)
    dgate = ((attn[s_idx, 5, :, :, 8] - attn[s_idx, 0, :, :, 8]) - (attn[c_idx, 5, :, :, 8] - attn[c_idx, 0, :, :, 8])).mean(axis=0)
    out_norm = attn[s_idx, 5, :, :, 9].mean(axis=0)

    with fs.open(f"{prefix}/model.safetensors.index.json", "rb") as f:
        weight_map: dict[str, str] = json.loads(f.read().decode("utf-8"))["weight_map"]
    with fs.open(f"{prefix}/config.json", "rb") as f:
        cfg = json.loads(f.read().decode("utf-8"))
    head_dim = int(cfg.get("head_dim", 128))
    num_heads = int(cfg.get("num_attention_heads", 48))

    embed_key = next(k for k in weight_map if "embed_tokens" in k and k.endswith(".weight"))
    lm_key = next((k for k in weight_map if "lm_head" in k and k.endswith(".weight")), embed_key)

    # Load embed & lm_head first
    em_shards: dict[str, list[str]] = defaultdict(list)
    for k in (embed_key, lm_key):
        em_shards[weight_map[k]].append(k)
    em_tensors: dict[str, np.ndarray] = {}
    for sh, ks in em_shards.items():
        em_tensors.update(_load_tensors(fs, prefix, sh, ks, tmp_dir))

    W_E = em_tensors[embed_key]
    W_U = em_tensors[lm_key]
    rng = np.random.default_rng(42)
    tok_idx = rng.choice(np.arange(1000, min(W_E.shape[0] - 1000, 100000)), size=512, replace=False)
    E_s = W_E[tok_idx].astype(np.float32)
    U_s = W_U[tok_idx].astype(np.float32)
    E_rms = E_s / (np.sqrt((E_s ** 2).mean(axis=-1, keepdims=True)) + 1e-6)
    del W_E, W_U, em_tensors

    # Load layers 24..47 shard-by-shard to keep RAM low
    shard_to_keys: dict[str, list[str]] = defaultdict(list)
    for L in LAYERS:
        for suf in ("v_proj.weight", "o_proj.weight"):
            k = f"model.layers.{L}.self_attn.{suf}"
            shard_to_keys[weight_map[k]].append(k)

    layer_v: dict[int, np.ndarray] = {}
    layer_o: dict[int, np.ndarray] = {}
    rows: list[dict[str, Any]] = []

    def _eval_layer(L: int) -> None:
        W_V = layer_v.pop(L)
        W_O = layer_o.pop(L)
        n_kv = W_V.shape[0] // head_dim
        gs = num_heads // n_kv
        is_glob = ((L + 1) % 4 == 0) or (L == 47)
        for h in range(num_heads):
            kv_h = h // gs
            Wv_h = W_V[kv_h * head_dim : (kv_h + 1) * head_dim, :]
            Wo_h = W_O[:, h * head_dim : (h + 1) * head_dim]
            out_s = (E_rms @ Wv_h.T) @ Wo_h.T
            logits = out_s @ U_s.T
            diag = np.diag(logits)
            off = (logits.sum(axis=1) - diag) / (len(tok_idx) - 1)
            margin = float((diag - off).mean())
            top1 = float((logits.argmax(axis=1) == np.arange(len(tok_idx))).mean())
            bot1 = float((logits.argmin(axis=1) == np.arange(len(tok_idx))).mean())
            dc = float(did_copy[L, h])
            on = float(out_norm[L, h])
            # Effective signed direct logit contribution during loops: did_copy * out_norm * ov_margin
            signed_eff = dc * on * margin
            rows.append(
                {
                    "id": f"L{L:02d}H{h:02d}",
                    "L": L,
                    "H": h,
                    "glob": is_glob,
                    "did_copy": round(dc, 4),
                    "gt2k": round(float(did_copy_gt2k[L, h]), 4),
                    "gate": round(float(gate_in[L, h]), 3),
                    "dgate": round(float(dgate[L, h]), 3),
                    "norm": round(on, 2),
                    "ov_margin": round(margin, 4),
                    "top1": round(top1, 3),
                    "bot1": round(bot1, 3),
                    "signed_eff": round(signed_eff, 4),
                }
            )

    for sh, ks in sorted(shard_to_keys.items()):
        loaded = _load_tensors(fs, prefix, sh, ks, tmp_dir)
        for k, arr in loaded.items():
            L = int(k.split(".")[2])
            if k.endswith("v_proj.weight"):
                layer_v[L] = arr
            else:
                layer_o[L] = arr
            if L in layer_v and L in layer_o:
                _eval_layer(L)

    print("=== TOP 15 TRUE COPYING GAS-PEDAL HEADS (signed_eff > 0, L24..47) ===")
    for r in sorted(rows, key=lambda x: -x["signed_eff"])[:15]:
        print(f"  {r['id']} glob={str(r['glob']):5s} did={r['did_copy']:.3f} >2k={r['gt2k']:.3f} gate={r['gate']:.2f}({r['dgate']:+.2f}) norm={r['norm']:5.2f} margin={r['ov_margin']:+.4f} top1={r['top1']:.3f} bot1={r['bot1']:.3f} seff={r['signed_eff']:+.4f}")

    print("\n=== TOP 15 COPY-SUPPRESSION BRAKE HEADS (signed_eff < 0, L24..47) ===")
    for r in sorted(rows, key=lambda x: x["signed_eff"])[:15]:
        print(f"  {r['id']} glob={str(r['glob']):5s} did={r['did_copy']:.3f} >2k={r['gt2k']:.3f} gate={r['gate']:.2f}({r['dgate']:+.2f}) norm={r['norm']:5.2f} margin={r['ov_margin']:+.4f} top1={r['top1']:.3f} bot1={r['bot1']:.3f} seff={r['signed_eff']:+.4f}")

    print("\n=== TOP 15 STRONGEST NEGATIVE OV-MARGIN HEADS OVERALL (L24..47) ===")
    for r in sorted(rows, key=lambda x: x["ov_margin"])[:15]:
        print(f"  {r['id']} glob={str(r['glob']):5s} did={r['did_copy']:.3f} >2k={r['gt2k']:.3f} gate={r['gate']:.2f}({r['dgate']:+.2f}) norm={r['norm']:5.2f} margin={r['ov_margin']:+.4f} top1={r['top1']:.3f} bot1={r['bot1']:.3f} seff={r['signed_eff']:+.4f}")

    print("\nOV_SCAN_JSON_BEGIN")
    print(json.dumps({
        "top_copy_gas": sorted(rows, key=lambda x: -x["signed_eff"])[:20],
        "top_copy_brake": sorted(rows, key=lambda x: x["signed_eff"])[:20],
        "top_neg_ov": sorted(rows, key=lambda x: x["ov_margin"])[:20],
    }, indent=2))
    print("OV_SCAN_JSON_END")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
