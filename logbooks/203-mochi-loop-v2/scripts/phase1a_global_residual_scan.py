# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0
"""Phase 1A: Complete 48-layer OV-sign & activation scan for long (P>2048) and residual medium loops.

Reuses #198 Step 2 activations (s3://marin-us-east-08a/marin/experiments/mochi-loop-interp/activations/v2)
and Mochi SFT2 step-404731 safetensors in-region on cw-us-east-08a CPU.

Computes for EVERY head (48 layers x 48 heads = 2,304):
  - Direct-logit OV copy margin (ov_margin, top1, bot1) via E_rms @ W_V^T @ W_O^T @ W_U^T
  - Residual-stream OV identity trace tr(W_V W_O) (catches mid-depth global layers!)
  - KV-group index
  - Activation statistics across:
      * P > 2048 pairs (onset_1st and in_loop) -> isolates the 12 global no-RoPE layers (3,7,...,47)
      * P = 65..2048 pairs (overall, 65..256, 257..1024, 1025..2048, plus low-L46H02 vs high-L46H02 split)
      * P <= 64 pairs
      * Normal non-loop control out_norm & gate (collateral-damage risk proxy)
      * Predicted post-Arm-D residual signed_eff balance
"""

from __future__ import annotations

import argparse
import json
import struct
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import rigging.filesystem.factory as fs_factory

sys.path.insert(0, str(Path(__file__).resolve().parent))
from edit_checkpoint import _bf16_bytes_to_f32

SRC_S3 = "s3://marin-us-east-08a/marin/models/mochi-sft2/ricardo-lean-repair-books/step-404731/hf"
ACT_S3 = "s3://marin-us-east-08a/marin/experiments/mochi-loop-interp/activations/v2"
OUT_S3 = "s3://marin-us-east-08a/marin/experiments/mochi-loop-v2/analysis/phase1a_ov_scan_all48.json"

ARM_D_SCALES: dict[tuple[int, int], float] = {
    (46, 2): 0.5,
    (46, 3): 0.5,
    (43, 0): 0.5,
    (46, 0): 2.0,
    (46, 1): 1.5,
    (35, 1): 2.0,
}

# Window indices in attn_metrics [N, 6, 48, 48, 10]
W_PRE_FAR = 0
W_ONSET = 4
W_IN_LOOP = 5

# Metric indices
M_HARM_COPY = 3
M_GATE = 8
M_OUT_NORM = 9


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


def _did_mean(attn: np.ndarray, s_idx: np.ndarray, c_idx: np.ndarray, mask: np.ndarray, w_post: int, m_idx: int) -> np.ndarray:
    si = s_idx[mask]
    ci = c_idx[mask]
    if si.size == 0:
        return np.zeros((attn.shape[2], attn.shape[3]), dtype=np.float64)
    return ((attn[si, w_post, :, :, m_idx] - attn[si, W_PRE_FAR, :, :, m_idx]) - (attn[ci, w_post, :, :, m_idx] - attn[ci, W_PRE_FAR, :, :, m_idx])).mean(axis=0)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-s3", default=OUT_S3)
    args = parser.parse_args()
    t0 = time.monotonic()

    tmp_dir = Path("/tmp/phase1a_ov")
    tmp_dir.mkdir(parents=True, exist_ok=True)

    # 1. Load Step 2 activations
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
    pairs = [
        (d["strict_loop"], d["non_loop_control"], int(traces[d["strict_loop"]]["period"]), traces[d["strict_loop"]]["split"])
        for _, d in sorted(by_pair.items())
        if len(d) == 2
    ]
    s_idx = np.asarray([p[0] for p in pairs], dtype=np.int64)
    c_idx = np.asarray([p[1] for p in pairs], dtype=np.int64)
    periods = np.asarray([p[2] for p in pairs], dtype=np.int64)
    splits = np.asarray([p[3] for p in pairs])

    all_m = np.ones(len(pairs), dtype=bool)
    p_short = periods <= 64
    p_mid = (periods > 64) & (periods <= 2048)
    p_mid_a = (periods > 64) & (periods <= 256)
    p_mid_b = (periods > 256) & (periods <= 1024)
    p_mid_c = (periods > 1024) & (periods <= 2048)
    p_long = periods > 2048
    p_long_tr = p_long & (splits == "train")
    p_long_va = p_long & (splits == "val")

    # Within medium loops, split by L46H02 copy-mass quartile to see which backup heads fire when L46H02 is weak!
    l46h02_mid_copy = attn[s_idx[p_mid], W_IN_LOOP, 46, 2, M_HARM_COPY]
    q25 = float(np.percentile(l46h02_mid_copy, 25))
    q75 = float(np.percentile(l46h02_mid_copy, 75))
    mid_indices = np.flatnonzero(p_mid)
    mid_low_l46 = np.zeros(len(pairs), dtype=bool)
    mid_high_l46 = np.zeros(len(pairs), dtype=bool)
    mid_low_l46[mid_indices[l46h02_mid_copy <= q25]] = True
    mid_high_l46[mid_indices[l46h02_mid_copy >= q75]] = True

    print(
        f"[phase1a] pairs={len(pairs)} short={p_short.sum()} mid={p_mid.sum()} "
        f"(65-256:{p_mid_a.sum()}, 257-1024:{p_mid_b.sum()}, 1025-2048:{p_mid_c.sum()}) "
        f"long={p_long.sum()} (train={p_long_tr.sum()}, val={p_long_va.sum()}) "
        f"L46H02 mid q25={q25:.3f} q75={q75:.3f}",
        flush=True,
    )

    # Precompute DiD tensors [48, 48]
    did_all = _did_mean(attn, s_idx, c_idx, all_m, W_IN_LOOP, M_HARM_COPY)
    did_short = _did_mean(attn, s_idx, c_idx, p_short, W_IN_LOOP, M_HARM_COPY)
    did_mid = _did_mean(attn, s_idx, c_idx, p_mid, W_IN_LOOP, M_HARM_COPY)
    did_mid_onset = _did_mean(attn, s_idx, c_idx, p_mid, W_ONSET, M_HARM_COPY)
    did_mid_a = _did_mean(attn, s_idx, c_idx, p_mid_a, W_IN_LOOP, M_HARM_COPY)
    did_mid_b = _did_mean(attn, s_idx, c_idx, p_mid_b, W_IN_LOOP, M_HARM_COPY)
    did_mid_c = _did_mean(attn, s_idx, c_idx, p_mid_c, W_IN_LOOP, M_HARM_COPY)
    did_mid_low46 = _did_mean(attn, s_idx, c_idx, mid_low_l46, W_IN_LOOP, M_HARM_COPY)
    did_mid_high46 = _did_mean(attn, s_idx, c_idx, mid_high_l46, W_IN_LOOP, M_HARM_COPY)

    did_gt2k_in = _did_mean(attn, s_idx, c_idx, p_long, W_IN_LOOP, M_HARM_COPY)
    did_gt2k_on = _did_mean(attn, s_idx, c_idx, p_long, W_ONSET, M_HARM_COPY)
    did_gt2k_tr = _did_mean(attn, s_idx, c_idx, p_long_tr, W_IN_LOOP, M_HARM_COPY)
    did_gt2k_va = _did_mean(attn, s_idx, c_idx, p_long_va, W_IN_LOOP, M_HARM_COPY)

    gate_all = attn[s_idx, W_IN_LOOP, :, :, M_GATE].mean(axis=0)
    dgate_all = _did_mean(attn, s_idx, c_idx, all_m, W_IN_LOOP, M_GATE)
    gate_mid = attn[s_idx[p_mid], W_IN_LOOP, :, :, M_GATE].mean(axis=0)
    dgate_mid = _did_mean(attn, s_idx, c_idx, p_mid, W_IN_LOOP, M_GATE)
    gate_gt2k_in = attn[s_idx[p_long], W_IN_LOOP, :, :, M_GATE].mean(axis=0)
    dgate_gt2k_in = _did_mean(attn, s_idx, c_idx, p_long, W_IN_LOOP, M_GATE)
    dgate_gt2k_on = _did_mean(attn, s_idx, c_idx, p_long, W_ONSET, M_GATE)
    ctrl_gate = attn[c_idx, W_IN_LOOP, :, :, M_GATE].mean(axis=0)

    norm_all = attn[s_idx, W_IN_LOOP, :, :, M_OUT_NORM].mean(axis=0)
    norm_mid = attn[s_idx[p_mid], W_IN_LOOP, :, :, M_OUT_NORM].mean(axis=0)
    norm_gt2k_in = attn[s_idx[p_long], W_IN_LOOP, :, :, M_OUT_NORM].mean(axis=0)
    norm_gt2k_on = attn[s_idx[p_long], W_ONSET, :, :, M_OUT_NORM].mean(axis=0)
    ctrl_norm = attn[c_idx, W_IN_LOOP, :, :, M_OUT_NORM].mean(axis=0)

    # 2. Load checkpoint index & self_attn tensor inventory
    fs, prefix = fs_factory.url_to_fs(SRC_S3)
    with fs.open(f"{prefix}/model.safetensors.index.json", "rb") as f:
        weight_map: dict[str, str] = json.loads(f.read().decode("utf-8"))["weight_map"]
    with fs.open(f"{prefix}/config.json", "rb") as f:
        cfg = json.loads(f.read().decode("utf-8"))
    head_dim = int(cfg.get("head_dim", 128))
    num_heads = int(cfg.get("num_attention_heads", 48))

    l46_attn_keys = sorted(k for k in weight_map if k.startswith("model.layers.46.self_attn."))
    l35_attn_keys = sorted(k for k in weight_map if k.startswith("model.layers.35.self_attn."))
    print(f"[phase1a] L46 self_attn keys: {l46_attn_keys}", flush=True)
    print(f"[phase1a] L35 self_attn keys: {l35_attn_keys}", flush=True)

    embed_key = next(k for k in weight_map if "embed_tokens" in k and k.endswith(".weight"))
    lm_key = next((k for k in weight_map if "lm_head" in k and k.endswith(".weight")), embed_key)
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
    E_rms = E_s / (np.sqrt((E_s**2).mean(axis=-1, keepdims=True)) + 1e-6)
    del W_E, W_U, em_tensors

    # 3. Scan ALL 48 layers (0..47) shard-by-shard
    shard_to_keys: dict[str, list[str]] = defaultdict(list)
    for L in range(48):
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
            Wv_h = W_V[kv_h * head_dim : (kv_h + 1) * head_dim, :]  # [128, 6144]
            Wo_h = W_O[:, h * head_dim : (h + 1) * head_dim]  # [6144, 128]
            # Direct logit OV copy/anti-copy margin
            out_s = (E_rms @ Wv_h.T) @ Wo_h.T
            logits = out_s @ U_s.T
            diag = np.diag(logits)
            off = (logits.sum(axis=1) - diag) / (len(tok_idx) - 1)
            margin = float((diag - off).mean())
            top1 = float((logits.argmax(axis=1) == np.arange(len(tok_idx))).mean())
            bot1 = float((logits.argmin(axis=1) == np.arange(len(tok_idx))).mean())
            # Residual-stream identity copy trace: tr(W_O W_V) = tr(W_V W_O) = sum(Wv_h * Wo_h.T)
            tr_vo = float((Wv_h * Wo_h.T).sum())

            armD_s = ARM_D_SCALES.get((L, h), 1.0)
            dc_all = float(did_all[L, h])
            dc_mid = float(did_mid[L, h])
            dc_gt2k_in = float(did_gt2k_in[L, h])
            dc_gt2k_on = float(did_gt2k_on[L, h])
            n_all = float(norm_all[L, h])
            n_mid = float(norm_mid[L, h])
            n_g_in = float(norm_gt2k_in[L, h])
            n_g_on = float(norm_gt2k_on[L, h])

            seff_all = dc_all * n_all * margin
            seff_mid = dc_mid * n_mid * margin
            seff_gt2k_in = dc_gt2k_in * n_g_in * margin
            seff_gt2k_on = dc_gt2k_on * n_g_on * margin
            treff_gt2k_in = dc_gt2k_in * n_g_in * (tr_vo / head_dim)
            treff_gt2k_on = dc_gt2k_on * n_g_on * (tr_vo / head_dim)

            rows.append(
                {
                    "id": f"L{L:02d}H{h:02d}",
                    "L": L,
                    "H": h,
                    "kv": int(kv_h),
                    "glob": is_glob,
                    "armD_scale": armD_s,
                    "ov_margin": round(margin, 4),
                    "top1": round(top1, 3),
                    "bot1": round(bot1, 3),
                    "tr_vo": round(tr_vo, 3),
                    "did_all": round(dc_all, 4),
                    "did_short": round(float(did_short[L, h]), 4),
                    "did_mid": round(dc_mid, 4),
                    "did_mid_on": round(float(did_mid_onset[L, h]), 4),
                    "did_mid_65_256": round(float(did_mid_a[L, h]), 4),
                    "did_mid_257_1024": round(float(did_mid_b[L, h]), 4),
                    "did_mid_1025_2048": round(float(did_mid_c[L, h]), 4),
                    "did_mid_low46": round(float(did_mid_low46[L, h]), 4),
                    "did_mid_high46": round(float(did_mid_high46[L, h]), 4),
                    "did_gt2k_in": round(dc_gt2k_in, 4),
                    "did_gt2k_on": round(dc_gt2k_on, 4),
                    "did_gt2k_tr": round(float(did_gt2k_tr[L, h]), 4),
                    "did_gt2k_va": round(float(did_gt2k_va[L, h]), 4),
                    "gate_all": round(float(gate_all[L, h]), 3),
                    "dgate_all": round(float(dgate_all[L, h]), 3),
                    "gate_mid": round(float(gate_mid[L, h]), 3),
                    "dgate_mid": round(float(dgate_mid[L, h]), 3),
                    "gate_gt2k": round(float(gate_gt2k_in[L, h]), 3),
                    "dgate_gt2k": round(float(dgate_gt2k_in[L, h]), 3),
                    "dgate_gt2k_on": round(float(dgate_gt2k_on[L, h]), 3),
                    "ctrl_gate": round(float(ctrl_gate[L, h]), 3),
                    "norm_all": round(n_all, 2),
                    "norm_mid": round(n_mid, 2),
                    "norm_gt2k": round(n_g_in, 2),
                    "ctrl_norm": round(float(ctrl_norm[L, h]), 2),
                    "seff_all": round(seff_all, 4),
                    "seff_mid": round(seff_mid, 4),
                    "seff_mid_post_armD": round(seff_mid * armD_s, 4),
                    "seff_gt2k_in": round(seff_gt2k_in, 4),
                    "seff_gt2k_on": round(seff_gt2k_on, 4),
                    "seff_gt2k_post_armD": round(seff_gt2k_in * armD_s, 4),
                    "treff_gt2k_in": round(treff_gt2k_in, 4),
                    "treff_gt2k_on": round(treff_gt2k_on, 4),
                }
            )

    for idx_sh, (sh, ks) in enumerate(sorted(shard_to_keys.items())):
        loaded = _load_tensors(fs, prefix, sh, ks, tmp_dir)
        for k, arr in loaded.items():
            L = int(k.split(".")[2])
            if k.endswith("v_proj.weight"):
                layer_v[L] = arr
            else:
                layer_o[L] = arr
            if L in layer_v and L in layer_o:
                _eval_layer(L)
        if (idx_sh + 1) % 10 == 0:
            print(f"[phase1a] Processed {idx_sh + 1}/{len(shard_to_keys)} shards ({time.monotonic() - t0:.1f}s)", flush=True)

    glob_rows = [r for r in rows if r["glob"]]
    loc_rows = [r for r in rows if not r["glob"]]

    # Global summaries restricted to P > 2048
    glob_pos_in = sorted(glob_rows, key=lambda r: -r["seff_gt2k_in"])[:25]
    glob_neg_in = sorted(glob_rows, key=lambda r: r["seff_gt2k_in"])[:25]
    glob_pos_on = sorted(glob_rows, key=lambda r: -r["seff_gt2k_on"])[:20]
    glob_neg_on = sorted(glob_rows, key=lambda r: r["seff_gt2k_on"])[:20]
    glob_tr_pos = sorted(glob_rows, key=lambda r: -r["treff_gt2k_in"])[:20]
    glob_tr_neg = sorted(glob_rows, key=lambda r: r["treff_gt2k_in"])[:20]
    glob_neg_ov_all = sorted(glob_rows, key=lambda r: r["ov_margin"])[:25]
    glob_pos_ov_all = sorted(glob_rows, key=lambda r: -r["ov_margin"])[:25]
    glob_copy_top = sorted(glob_rows, key=lambda r: -r["did_gt2k_in"])[:25]

    # Medium-loop & residual summaries
    l46_all = sorted([r for r in rows if r["L"] == 46], key=lambda r: r["H"])
    mid_post_armD_pos = sorted(rows, key=lambda r: -r["seff_mid_post_armD"])[:25]
    mid_post_armD_neg = sorted(rows, key=lambda r: r["seff_mid_post_armD"])[:25]
    mid_low46_gas = sorted(
        [r for r in rows if r["ov_margin"] > 0.005],
        key=lambda r: -(r["did_mid_low46"] * r["norm_mid"] * r["ov_margin"]),
    )[:20]
    gate_closing_brakes = sorted(
        [r for r in rows if r["ov_margin"] < -0.015 and r["dgate_mid"] < -0.08],
        key=lambda r: r["ov_margin"] * r["norm_mid"],
    )[:25]
    l47_top = sorted([r for r in rows if r["L"] == 47], key=lambda r: -abs(r["seff_gt2k_in"]))[:16]

    # Summed push-pull balance before & after Arm D
    def _balance(sub: list[dict[str, Any]], key: str) -> dict[str, float]:
        pos = sum(r[key] for r in sub if r[key] > 0)
        neg = sum(r[key] for r in sub if r[key] < 0)
        return {"pos": round(pos, 4), "neg": round(neg, 4), "net": round(pos + neg, 4)}

    balance = {
        "mid_pre_armD_all": _balance(rows, "seff_mid"),
        "mid_post_armD_all": _balance(rows, "seff_mid_post_armD"),
        "mid_post_armD_L46_only": _balance(l46_all, "seff_mid_post_armD"),
        "mid_post_armD_nonL46": _balance([r for r in rows if r["L"] != 46], "seff_mid_post_armD"),
        "gt2k_pre_armD_glob": _balance(glob_rows, "seff_gt2k_in"),
        "gt2k_post_armD_glob": _balance(glob_rows, "seff_gt2k_post_armD"),
    }

    summary = {
        "elapsed_sec": round(time.monotonic() - t0, 1),
        "n_heads_scanned": len(rows),
        "l46_attn_keys": l46_attn_keys,
        "l35_attn_keys": l35_attn_keys,
        "push_pull_balance": balance,
        "global_p_gt_2048_top_gas_inloop": glob_pos_in,
        "global_p_gt_2048_top_brake_inloop": glob_neg_in,
        "global_p_gt_2048_top_gas_onset": glob_pos_on,
        "global_p_gt_2048_top_brake_onset": glob_neg_on,
        "global_p_gt_2048_top_tr_gas": glob_tr_pos,
        "global_p_gt_2048_top_tr_brake": glob_tr_neg,
        "global_strongest_neg_ov": glob_neg_ov_all,
        "global_strongest_pos_ov": glob_pos_ov_all,
        "global_top_raw_copy_gt2k": glob_copy_top,
        "l47_top": l47_top,
        "l46_all_48_heads": l46_all,
        "mid_post_armD_top_gas": mid_post_armD_pos,
        "mid_post_armD_top_brake": mid_post_armD_neg,
        "mid_low_l46h02_backup_gas": mid_low46_gas,
        "gate_closing_brakes": gate_closing_brakes,
    }

    full_payload = {**summary, "all_heads": rows}
    ofs, opath = fs_factory.url_to_fs(args.out_s3)
    with ofs.open(opath, "wb") as f:
        f.write(json.dumps(full_payload, indent=2).encode("utf-8"))

    # Pretty console tables
    def _p(title: str, items: list[dict[str, Any]], mode: str = "glob") -> None:
        print(f"\n=== {title} ===")
        for r in items[:15]:
            if mode == "glob":
                print(
                    f"  {r['id']} kv={r['kv']} sD={r['armD_scale']:.1f} "
                    f"gt2k_in={r['did_gt2k_in']:+.3f}(tr={r['did_gt2k_tr']:+.2f}/va={r['did_gt2k_va']:+.2f}) "
                    f"on={r['did_gt2k_on']:+.3f} g={r['gate_gt2k']:.2f}({r['dgate_gt2k']:+.2f}) "
                    f"n={r['norm_gt2k']:4.2f}(c={r['ctrl_norm']:4.2f}) "
                    f"ov={r['ov_margin']:+.4f}(t1={r['top1']:.2f}/b1={r['bot1']:.2f}) tr={r['tr_vo']:+6.2f} "
                    f"seff={r['seff_gt2k_in']:+.4f} teff={r['treff_gt2k_in']:+.4f}"
                )
            else:
                print(
                    f"  {r['id']} kv={r['kv']:2d} glob={str(r['glob'])[0]} sD={r['armD_scale']:.1f} "
                    f"mid={r['did_mid']:+.3f}(lo46={r['did_mid_low46']:+.2f}/hi46={r['did_mid_high46']:+.2f}) "
                    f"g={r['gate_mid']:.2f}({r['dgate_mid']:+.2f}) n={r['norm_mid']:5.2f}(c={r['ctrl_norm']:4.2f}) "
                    f"ov={r['ov_margin']:+.4f}(t1={r['top1']:.2f}/b1={r['bot1']:.2f}) "
                    f"seff_D={r['seff_mid_post_armD']:+.4f}"
                )

    print("\n=== PUSH-PULL BALANCE ===")
    print(json.dumps(balance, indent=2))
    _p("GLOBAL P>2048 TOP GAS PEDALS (in_loop direct-logit seff)", glob_pos_in, "glob")
    _p("GLOBAL P>2048 TOP BRAKES (in_loop direct-logit seff)", glob_neg_in, "glob")
    _p("GLOBAL P>2048 TOP GAS PEDALS (onset_1st seff)", glob_pos_on, "glob")
    _p("GLOBAL P>2048 TOP BRAKES (onset_1st seff)", glob_neg_on, "glob")
    _p("GLOBAL P>2048 TOP RESIDUAL-TRACE GAS (treff)", glob_tr_pos, "glob")
    _p("GLOBAL P>2048 TOP RESIDUAL-TRACE BRAKES (treff)", glob_tr_neg, "glob")
    _p("GLOBAL STRONGEST NEGATIVE OV HEADS", glob_neg_ov_all, "glob")
    _p("GLOBAL TOP RAW COPY MASS ON P>2048", glob_copy_top, "glob")
    _p("POST-ARM-D RESIDUAL MEDIUM GAS PEDALS", mid_post_armD_pos, "mid")
    _p("MEDIUM LOW-L46H02 BACKUP GAS PEDALS", mid_low46_gas, "mid")
    _p("GATE-CLOSING NEGATIVE-OV BRAKES (mid loops)", gate_closing_brakes, "mid")

    print("\nPHASE1A_SUMMARY_JSON_BEGIN")
    print(json.dumps(summary, indent=2))
    print("PHASE1A_SUMMARY_JSON_END")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
