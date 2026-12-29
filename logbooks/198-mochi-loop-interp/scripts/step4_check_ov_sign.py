# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0
"""Check the OV circuit sign (copying '+' vs copy-suppression '-') of Mochi SFT2's loop heads.

Computes exact direct token-copying OV alignment from the BF16 safetensors weights on CPU:
  For each head (L, h) with KV head kv_h = h // (num_heads // num_kv_heads):
    v_t = W_V[kv_h] @ e_t    (where e_t = normalized embed_tokens[t])
    out_t = W_O[h] @ v_t
    logit_self_t = u_t @ out_t   (direct logit on token t itself)
    logit_other_mean = mean_{j != t} (u_j @ out_t)
    ov_copy_margin = mean_t (logit_self_t - logit_other_mean)
    ov_copy_cos = mean_t cos(out_t, u_t)
    ov_top1_acc = frac_t (argmax_j (U_sample @ out_t) == t)
    ov_bot1_acc = frac_t (argmin_j (U_sample @ out_t) == t)  # copy-suppression signature!

Also inspects 3 GenomeQA trials where Arm 0 was clean and Arm A collapsed to P <= 64.
"""

from __future__ import annotations

import json
import struct
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import rigging.filesystem.factory as fs_factory
from evalrecords.rollout_results import SCORED_OUTCOMES, logical_samples, terminal_attempts
from finestore.reader import ReadView

sys.path.insert(0, str(Path(__file__).resolve().parent))
from step4_edit_checkpoint import _bf16_bytes_to_f32

SRC_S3 = "s3://marin-us-east-08a/marin/models/mochi-sft2/ricardo-lean-repair-books/step-404731/hf"
TARGET_LAYERS = (27, 35, 39, 43, 46, 47)
ARM_A_HEADS = {
    (46, 2), (46, 1), (46, 3),
    (43, 9), (43, 35), (43, 13), (43, 8), (43, 14),
    (39, 40), (39, 47),
    (35, 6), (35, 2), (35, 1),
    (27, 38), (27, 33), (27, 32),
}


def _load_tensors_from_shard(fs, prefix: str, shard_name: str, keys: list[str], tmp_dir: Path) -> dict[str, np.ndarray]:
    local = tmp_dir / Path(shard_name).name
    if not local.exists():
        fs.get_file(f"{prefix}/{shard_name}", str(local))
    with open(local, "rb") as f:
        hlen = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(hlen).decode("utf-8"))
        data_start = 8 + hlen
        out: dict[str, np.ndarray] = {}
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
            else:
                raise ValueError(f"Unsupported dtype {dtype} for {k}")
    local.unlink(missing_ok=True)
    return out


def main() -> int:
    fs, prefix = fs_factory.url_to_fs(SRC_S3)
    tmp_dir = Path("/tmp/ov_sign")
    tmp_dir.mkdir(parents=True, exist_ok=True)

    with fs.open(f"{prefix}/model.safetensors.index.json", "rb") as f:
        weight_map: dict[str, str] = json.loads(f.read().decode("utf-8"))["weight_map"]
    with fs.open(f"{prefix}/config.json", "rb") as f:
        cfg = json.loads(f.read().decode("utf-8"))

    head_dim = int(cfg.get("head_dim", 128))
    num_heads = int(cfg.get("num_attention_heads", 48))

    # Locate embed & lm_head keys
    embed_key = next(k for k in weight_map if "embed_tokens" in k and k.endswith(".weight"))
    lm_key = next((k for k in weight_map if "lm_head" in k and k.endswith(".weight")), embed_key)
    print(f"[ov] embed={embed_key}, lm_head={lm_key}", flush=True)

    # Identify all v_proj / qkv / o_proj keys for TARGET_LAYERS
    needed_keys = {embed_key, lm_key}
    layer_v_key: dict[int, str] = {}
    layer_o_key: dict[int, str] = {}
    for L in TARGET_LAYERS:
        o_k = f"model.layers.{L}.self_attn.o_proj.weight"
        v_k = f"model.layers.{L}.self_attn.v_proj.weight"
        if v_k not in weight_map:
            # print available self_attn keys for layer L
            avail = [k for k in weight_map if k.startswith(f"model.layers.{L}.self_attn.")]
            raise KeyError(f"Missing {v_k}; available: {avail}")
        layer_v_key[L] = v_k
        layer_o_key[L] = o_k
        needed_keys.add(v_k)
        needed_keys.add(o_k)

    by_shard: dict[str, list[str]] = defaultdict(list)
    for k in sorted(needed_keys):
        by_shard[weight_map[k]].append(k)

    print(f"[ov] Loading {len(needed_keys)} tensors across {len(by_shard)} shards...", flush=True)
    tensors: dict[str, np.ndarray] = {}
    for shard_name, keys in sorted(by_shard.items()):
        tensors.update(_load_tensors_from_shard(fs, prefix, shard_name, keys, tmp_dir))

    W_E = tensors[embed_key]  # [V, H]
    W_U = tensors[lm_key]     # [V, H]
    V, H = W_E.shape
    rng = np.random.default_rng(42)
    # Sample 1024 common mid-vocab tokens (avoid special tokens at start/end)
    tok_idx = rng.choice(np.arange(1000, min(V - 1000, 100000)), size=1024, replace=False)
    E_s = W_E[tok_idx].astype(np.float32)  # [M, H]
    U_s = W_U[tok_idx].astype(np.float32)  # [M, H]
    # RMS-normalize E_s (approximating input layernorm) and unit-normalize U_s for cosine
    E_rms = E_s / (np.sqrt((E_s ** 2).mean(axis=-1, keepdims=True)) + 1e-6)
    U_unit = U_s / (np.linalg.norm(U_s, axis=-1, keepdims=True) + 1e-6)

    # Also check raw unnormalized E_s
    results: list[dict[str, Any]] = []
    for L in TARGET_LAYERS:
        W_V = tensors[layer_v_key[L]]  # [n_kv * head_dim, H]
        W_O = tensors[layer_o_key[L]]  # [H, num_heads * head_dim]
        n_kv = W_V.shape[0] // head_dim
        group_size = num_heads // n_kv
        for h in range(num_heads):
            kv_h = h // group_size
            Wv_h = W_V[kv_h * head_dim : (kv_h + 1) * head_dim, :]  # [D, H]
            Wo_h = W_O[:, h * head_dim : (h + 1) * head_dim]        # [H, D]
            # OV map on sampled tokens: [M, H] -> [M, D] -> [M, H]
            out_s = (E_rms @ Wv_h.T) @ Wo_h.T  # [M, H]
            logits_mm = out_s @ U_s.T          # [M, M]
            diag = np.diag(logits_mm)
            off_mean = (logits_mm.sum(axis=1) - diag) / (len(tok_idx) - 1)
            margin = float((diag - off_mean).mean())
            out_unit = out_s / (np.linalg.norm(out_s, axis=-1, keepdims=True) + 1e-6)
            cos_self = float((out_unit * U_unit).sum(axis=-1).mean())
            top1 = float((logits_mm.argmax(axis=1) == np.arange(len(tok_idx))).mean())
            bot1 = float((logits_mm.argmin(axis=1) == np.arange(len(tok_idx))).mean())
            # Eigenvalue/trace summary of W_O_h @ W_V_h (tr(Wo @ Wv) = tr(Wv @ Wo) on D x D!)
            M_dd = Wv_h @ Wo_h  # [D, D]
            tr_dd = float(np.trace(M_dd))
            results.append(
                {
                    "id": f"L{L:02d}H{h:02d}",
                    "layer": L,
                    "head": h,
                    "in_armA": (L, h) in ARM_A_HEADS,
                    "n_kv": n_kv,
                    "ov_margin": round(margin, 4),
                    "ov_cos": round(cos_self, 5),
                    "ov_top1": round(top1, 4),
                    "ov_bot1": round(bot1, 4),
                    "tr_wv_wo": round(tr_dd, 4),
                }
            )

    print("\n=== ARM A 16 HEADS: OV COPYING (+) vs COPY-SUPPRESSION (-) SIGN ===")
    arm_a_rows = [r for r in results if r["in_armA"]]
    for r in sorted(arm_a_rows, key=lambda x: -x["ov_margin"]):
        role = "COPY (+)" if r["ov_margin"] > 0.2 else ("SUPPRESS (-)" if r["ov_margin"] < -0.2 else "NEUTRAL")
        print(
            f"  {r['id']}  {role:12s}  margin={r['ov_margin']:+8.4f}  cos={r['ov_cos']:+.4f}  "
            f"top1={r['ov_top1']:.3f}  bot1={r['ov_bot1']:.3f}  tr(WvWo)={r['tr_wv_wo']:+7.3f}"
        )

    print("\n=== TOP 10 MOST POSITIVE COPYING HEADS IN LAYERS 27,35,39,43,46,47 ===")
    for r in sorted(results, key=lambda x: -x["ov_margin"])[:10]:
        print(
            f"  {r['id']}  inA={str(r['in_armA']):5s}  margin={r['ov_margin']:+8.4f}  cos={r['ov_cos']:+.4f}  "
            f"top1={r['ov_top1']:.3f}  bot1={r['ov_bot1']:.3f}"
        )

    print("\n=== TOP 10 MOST NEGATIVE COPY-SUPPRESSION HEADS IN LAYERS 27,35,39,43,46,47 ===")
    for r in sorted(results, key=lambda x: x["ov_margin"])[:10]:
        print(
            f"  {r['id']}  inA={str(r['in_armA']):5s}  margin={r['ov_margin']:+8.4f}  cos={r['ov_cos']:+.4f}  "
            f"top1={r['ov_top1']:.3f}  bot1={r['ov_bot1']:.3f}"
        )

    # Also inspect 3 GenomeQA Arm A responses to see what the P<=64 loops actually look like!
    print("\n=== SAMPLE ARM A GENOMEQA RESPONSES (TAIL PREVIEW) ===")
    gqa_a = ReadView("s3://marin-us-east-08a/marin/experiments/mochi-loop-interp/evals/v1/loopinterp-armA-heads-top16-s025-genomeqa/results")
    att_a = terminal_attempts(gqa_a)
    samp_a = {(r["trial_id"], r["doc_id"]): r for r in logical_samples(gqa_a)}
    shown = 0
    for k, a in sorted(att_a.items()):
        if a.get("outcome") not in SCORED_OUTCOMES:
            continue
        if a.get("stop_reason") != "length":
            continue
        ds, row, tr = k
        s = samp_a.get((f"{ds}/{tr}/{a['retry']}", a["task_id"]))
        if not s:
            continue
        txt = str(s.get("output") or "")
        print(f"\n--- GenomeQA row={row} len_chars={len(txt)} tok={a.get('completion_tokens')} ---")
        print("HEAD:", repr(txt[:300]))
        print("TAIL:", repr(txt[-400:]))
        shown += 1
        if shown >= 3:
            break

    print("\nOV_SIGN_JSON_BEGIN")
    print(json.dumps({"armA_heads": arm_a_rows}, indent=2))
    print("OV_SIGN_JSON_END")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
