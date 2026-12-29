# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0
"""Step 1c: Complete 5-checkpoint lineage gate, copy-mass, and paired-transition analysis.

Reads all 5 lineage checkpoints on the frozen #198 trace set (170 strict/control pairs + 32 rambling):
  1. pre_lce_390251
  2. post_lce_393491
  3. sft1_400407
  4. sft2_404731  (reused directly from #198 activations/v2)
  5. rl_200       (Big Mochi RL step 200)

Computes exact paired-difference tests across consecutive lineage transitions
(pre_lce -> post_lce -> sft1 -> sft2, and sft1 -> rl_200), per-head gate means/DiDs
at pre_far, onset_1st, and in_loop, copier-vs-brake asymmetry, P<=2048 vs P>2048 slices,
held-out val slice, and joins with attn_gate parameter norms & weight deltas.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import rigging.filesystem.factory as fs_factory
from rigging.filesystem.s3_compat import configure_coreweave_s3
from scipy import stats

CHECKPOINT_SOURCES: list[tuple[str, str, str]] = [
    (
        "pre_lce_390251",
        "s3://marin-us-east-08a/marin/experiments/mochi-gate-sft/activations/pre_lce_390251",
        "attn_gates_v1.npz",
    ),
    (
        "post_lce_393491",
        "s3://marin-us-east-08a/marin/experiments/mochi-gate-sft/activations/post_lce_393491",
        "attn_gates_v1.npz",
    ),
    (
        "sft1_400407",
        "s3://marin-us-east-08a/marin/experiments/mochi-gate-sft/activations/sft1_400407",
        "attn_gates_v1.npz",
    ),
    (
        "sft2_404731",
        "s3://marin-us-east-08a/marin/experiments/mochi-loop-interp/activations/v2",
        "attn_and_router_v1.npz",
    ),
    (
        "rl_200",
        "s3://marin-us-east-08a/marin/experiments/mochi-gate-sft/activations/rl_200",
        "attn_gates_v1.npz",
    ),
]

WEIGHTS_JSON_S3 = "s3://marin-us-east-08a/marin/experiments/mochi-gate-sft/weights/lineage_gate_weights.json"
OV_SCAN_S3 = "s3://marin-us-east-08a/marin/experiments/mochi-loop-v2/analysis/phase1a_ov_scan_all48.json"
OUT_S3_DEFAULT = "s3://marin-us-east-08a/marin/experiments/mochi-gate-sft/analysis"

W_PRE_FAR = 0
W_PRE_256 = 1
W_PRE_128 = 2
W_PRE_64 = 3
W_ONSET = 4
W_IN_LOOP = 5

M_P_MINUS_1 = 0
M_HARM_COPY = 3
M_CTRL = 5
M_ENT = 6
M_GATE = 8
M_OUT_NORM = 9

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

BRIEF_HEADS: list[tuple[int, int, str, str]] = [
    (46, 2, "L46H02", "copier"),
    (46, 3, "L46H03", "copier"),
    (43, 0, "L43H00", "copier_global"),
    (35, 2, "L35H02", "copier_global"),
    (46, 0, "L46H00", "brake"),
    (46, 1, "L46H01", "brake"),
    (45, 27, "L45H27", "brake"),
    (40, 27, "L40H27", "brake"),
    (46, 12, "L46H12", "brake"),
    (35, 1, "L35H01", "brake_global"),
    (35, 0, "L35H00", "brake_global"),
    (43, 3, "L43H03", "brake_global"),
]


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


def _pair_did(arr: np.ndarray, s_idx: np.ndarray, c_idx: np.ndarray, w_post: int) -> np.ndarray:
    return (arr[s_idx, w_post] - arr[s_idx, W_PRE_FAR]) - (arr[c_idx, w_post] - arr[c_idx, W_PRE_FAR])


def _mean_ci(x: np.ndarray) -> tuple[float, float]:
    m = float(np.mean(x))
    se = float(np.std(x, ddof=1) / np.sqrt(len(x))) if len(x) > 1 else 0.0
    return m, 1.96 * se


def _paired_delta(a: np.ndarray, b: np.ndarray) -> dict[str, Any]:
    diff = b - a
    m, ci = _mean_ci(diff)
    t_stat, p_val = stats.ttest_rel(b, a)
    return {
        "mean_a": round(float(a.mean()), 5),
        "mean_b": round(float(b.mean()), 5),
        "delta": round(m, 5),
        "ci95": round(ci, 5),
        "t_stat": round(float(t_stat), 3),
        "p_val": float(p_val),
    }


def analyze_checkpoint(
    label: str,
    prefix: str,
    npz_name: str,
    tmp_dir: Path,
    ov_heads: list[dict[str, Any]] | None,
) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    meta = json.loads(_read_bytes(f"{prefix}/meta.json").decode("utf-8"))
    local_npz = tmp_dir / f"{label}.npz"
    fs, path = fs_factory.url_to_fs(f"{prefix}/{npz_name}")
    fs.get_file(path, str(local_npz))
    d = np.load(local_npz)
    attn = d["attn_metrics"].astype(np.float64)
    lp = d["next_logprob"].astype(np.float64)
    ent = d["next_entropy"].astype(np.float64)
    gl_mean = d["gate_logit_mean"].astype(np.float64) if "gate_logit_mean" in d else None
    local_npz.unlink(missing_ok=True)

    traces = meta["traces"]
    by_pair: dict[str, dict[str, int]] = defaultdict(dict)
    ramb_idx: list[int] = []
    for slot, rec in enumerate(traces):
        if rec["role"] in ("strict_loop", "non_loop_control"):
            by_pair[rec["pair_id"]][rec["role"]] = slot
        elif rec["role"] == "rambling_loop":
            ramb_idx.append(slot)
    pairs = [
        (
            d_p["strict_loop"],
            d_p["non_loop_control"],
            int(traces[d_p["strict_loop"]]["period"]),
            str(traces[d_p["strict_loop"]].get("split", "train")),
        )
        for _, d_p in sorted(by_pair.items())
        if len(d_p) == 2
    ]
    s_idx = np.asarray([p[0] for p in pairs], dtype=np.int64)
    c_idx = np.asarray([p[1] for p in pairs], dtype=np.int64)
    periods = np.asarray([p[2] for p in pairs], dtype=np.int64)
    val_mask = np.asarray([p[3] == "val" for p in pairs], dtype=bool)
    p_le2k = periods <= 2048
    p_gt2k = periods > 2048

    gate = attn[:, :, :, :, M_GATE]
    copy = attn[:, :, :, :, M_HARM_COPY]
    out_norm = attn[:, :, :, :, M_OUT_NORM]

    gate_did_inloop_pairs = _pair_did(gate, s_idx, c_idx, W_IN_LOOP)
    gate_did_onset_pairs = _pair_did(gate, s_idx, c_idx, W_ONSET)
    copy_did_inloop_pairs = _pair_did(copy, s_idx, c_idx, W_IN_LOOP)
    outn_did_inloop_pairs = _pair_did(out_norm, s_idx, c_idx, W_IN_LOOP)

    gate_did_inloop = gate_did_inloop_pairs.mean(axis=0)
    copy_did_inloop = copy_did_inloop_pairs.mean(axis=0)
    outn_did_inloop = outn_did_inloop_pairs.mean(axis=0)

    head_details: dict[str, dict[str, Any]] = {}
    for L, H, hname, role in BRIEF_HEADS:
        m_did, ci_did = _mean_ci(gate_did_inloop_pairs[:, L, H])
        m_on, ci_on = _mean_ci(gate_did_onset_pairs[:, L, H])
        entry: dict[str, Any] = {
            "role": role,
            "ctrl_prefar_gate": round(float(gate[c_idx, W_PRE_FAR, L, H].mean()), 5),
            "strict_prefar_gate": round(float(gate[s_idx, W_PRE_FAR, L, H].mean()), 5),
            "strict_onset_gate": round(float(gate[s_idx, W_ONSET, L, H].mean()), 5),
            "strict_inloop_gate": round(float(gate[s_idx, W_IN_LOOP, L, H].mean()), 5),
            "ctrl_inloop_gate": round(float(gate[c_idx, W_IN_LOOP, L, H].mean()), 5),
            "gate_did_inloop": round(m_did, 5),
            "gate_did_inloop_ci95": round(ci_did, 5),
            "gate_did_onset": round(m_on, 5),
            "gate_did_onset_ci95": round(ci_on, 5),
            "gate_did_inloop_le2k": round(float(gate_did_inloop_pairs[p_le2k, L, H].mean()), 5),
            "gate_did_inloop_gt2k": round(float(gate_did_inloop_pairs[p_gt2k, L, H].mean()), 5),
            "gate_did_inloop_val": round(float(gate_did_inloop_pairs[val_mask, L, H].mean()), 5),
            "copy_did_inloop": round(float(copy_did_inloop[L, H]), 5),
            "copy_did_gt2k": round(float(copy_did_inloop_pairs[p_gt2k, L, H].mean()), 5),
            "strict_inloop_out_norm": round(float(out_norm[s_idx, W_IN_LOOP, L, H].mean()), 4),
            "ctrl_prefar_out_norm": round(float(out_norm[c_idx, W_PRE_FAR, L, H].mean()), 4),
            "out_norm_did_inloop": round(float(outn_did_inloop[L, H]), 4),
        }
        if gl_mean is not None:
            gl_did = _pair_did(gl_mean, s_idx, c_idx, W_IN_LOOP)[:, L, H]
            entry["gate_logit_did_inloop"] = round(float(gl_did.mean()), 5)
            entry["gate_logit_ctrl_prefar"] = round(float(gl_mean[c_idx, W_PRE_FAR, L, H].mean()), 5)
            entry["gate_logit_strict_inloop"] = round(float(gl_mean[s_idx, W_IN_LOOP, L, H].mean()), 5)
        head_details[hname] = entry

    brief_brakes = [(46, 0), (45, 27), (40, 27), (46, 12)]
    brief_brake_pair = np.mean([gate_did_inloop_pairs[:, L, H] for L, H in brief_brakes], axis=0)
    brief_asym_pair = gate_did_inloop_pairs[:, 46, 2] - brief_brake_pair
    brief_asym_onset_pair = gate_did_onset_pairs[:, 46, 2] - np.mean(
        [gate_did_onset_pairs[:, L, H] for L, H in brief_brakes], axis=0
    )

    l46_gas_pair = 0.5 * (gate_did_inloop_pairs[:, 46, 2] + gate_did_inloop_pairs[:, 46, 3])
    l46_brk_pair = 0.5 * (gate_did_inloop_pairs[:, 46, 0] + gate_did_inloop_pairs[:, 46, 1])
    l46_asym_pair = l46_gas_pair - l46_brk_pair

    copier_pair = np.mean([gate_did_inloop_pairs[:, L, H] for L, H, _ in COPIER_HEADS], axis=0)
    brake_pair = np.mean([gate_did_inloop_pairs[:, L, H] for L, H, _ in BRAKE_HEADS], axis=0)
    full_asym_pair = copier_pair - brake_pair

    glob_copiers = [(43, 0), (35, 2), (35, 3), (39, 1), (39, 2), (39, 3)]
    glob_brakes = [(35, 0), (35, 1), (43, 3)]
    g_cop_gt2k = np.mean([gate_did_inloop_pairs[p_gt2k, L, H] for L, H in glob_copiers], axis=0)
    g_brk_gt2k = np.mean([gate_did_inloop_pairs[p_gt2k, L, H] for L, H in glob_brakes], axis=0)
    glob_asym_gt2k = g_cop_gt2k - g_brk_gt2k

    # Also compute absolute in-loop gate gap: L46H02_inloop - mean(4 brakes_inloop)
    brief_abs_inloop_gap = gate[s_idx, W_IN_LOOP, 46, 2] - np.mean(
        [gate[s_idx, W_IN_LOOP, L, H] for L, H in brief_brakes], axis=0
    )
    brief_abs_ctrl_gap = gate[c_idx, W_PRE_FAR, 46, 2] - np.mean(
        [gate[c_idx, W_PRE_FAR, L, H] for L, H in brief_brakes], axis=0
    )

    ov_corr = None
    if ov_heads is not None:
        ov_vals = []
        gd_vals = []
        for hrec in ov_heads:
            L = int(hrec["L"])
            H = int(hrec["H"])
            if L >= 35 and float(hrec.get("did_copy", 0.0)) > 0.02:
                ov_vals.append(float(hrec["ov_margin"]))
                gd_vals.append(float(gate_did_inloop[L, H]))
        if len(ov_vals) >= 10:
            r_sp, p_sp = stats.spearmanr(ov_vals, gd_vals)
            ov_corr = {"n_heads": len(ov_vals), "spearman_rho": round(float(r_sp), 4), "p_val": float(p_sp)}

    ctrl_gate_all = gate[c_idx, W_PRE_FAR].mean(axis=0)
    asym_summary = {
        "brief_L46H02_minus_4brakes": {
            "mean": round(_mean_ci(brief_asym_pair)[0], 5),
            "ci95": round(_mean_ci(brief_asym_pair)[1], 5),
            "val_mean": round(float(brief_asym_pair[val_mask].mean()), 5),
            "onset_mean": round(_mean_ci(brief_asym_onset_pair)[0], 5),
            "L46H02_did": round(float(gate_did_inloop[46, 2]), 5),
            "mean_4brakes_did": round(float(brief_brake_pair.mean()), 5),
            "abs_inloop_gap": round(float(brief_abs_inloop_gap.mean()), 5),
            "abs_ctrl_gap": round(float(brief_abs_ctrl_gap.mean()), 5),
        },
        "L46_kv0_gas_minus_brake": {
            "mean": round(_mean_ci(l46_asym_pair)[0], 5),
            "ci95": round(_mean_ci(l46_asym_pair)[1], 5),
            "gas_did": round(float(l46_gas_pair.mean()), 5),
            "brake_did": round(float(l46_brk_pair.mean()), 5),
        },
        "all_named_copiers_minus_brakes": {
            "mean": round(_mean_ci(full_asym_pair)[0], 5),
            "ci95": round(_mean_ci(full_asym_pair)[1], 5),
            "copier_did": round(float(copier_pair.mean()), 5),
            "brake_did": round(float(brake_pair.mean()), 5),
        },
        "global_Pgt2k_copiers_minus_brakes": {
            "mean": round(_mean_ci(glob_asym_gt2k)[0], 5),
            "ci95": round(_mean_ci(glob_asym_gt2k)[1], 5),
            "copier_did": round(float(g_cop_gt2k.mean()), 5),
            "brake_did": round(float(g_brk_gt2k.mean()), 5),
        },
        "late_copy_heads_ov_vs_gate_did": ov_corr,
    }

    lm_stats = {
        "strict_prefar_lp": round(float(lp[s_idx, W_PRE_FAR].mean()), 5),
        "strict_onset_lp": round(float(lp[s_idx, W_ONSET].mean()), 5),
        "strict_inloop_lp": round(float(lp[s_idx, W_IN_LOOP].mean()), 5),
        "ctrl_prefar_lp": round(float(lp[c_idx, W_PRE_FAR].mean()), 5),
        "ctrl_inloop_lp": round(float(lp[c_idx, W_IN_LOOP].mean()), 5),
        "strict_prefar_ent": round(float(ent[s_idx, W_PRE_FAR].mean()), 5),
        "strict_onset_ent": round(float(ent[s_idx, W_ONSET].mean()), 5),
        "strict_inloop_ent": round(float(ent[s_idx, W_IN_LOOP].mean()), 5),
        "ctrl_inloop_ent": round(float(ent[c_idx, W_IN_LOOP].mean()), 5),
        "ramb_inloop_lp": round(float(lp[ramb_idx, W_IN_LOOP].mean()), 5) if ramb_idx else None,
        "ramb_inloop_ent": round(float(ent[ramb_idx, W_IN_LOOP].mean()), 5) if ramb_idx else None,
    }

    pair_arrays = {
        "gate_did_inloop_mean": gate_did_inloop,
        "ctrl_gate_mean": ctrl_gate_all,
        "brief_asym_pair": brief_asym_pair,
        "brief_asym_onset_pair": brief_asym_onset_pair,
        "full_asym_pair": full_asym_pair,
        "glob_asym_gt2k": glob_asym_gt2k,
        "L46H02_did_pair": gate_did_inloop_pairs[:, 46, 2],
        "L46H00_did_pair": gate_did_inloop_pairs[:, 46, 0],
        "L45H27_did_pair": gate_did_inloop_pairs[:, 45, 27],
        "L40H27_did_pair": gate_did_inloop_pairs[:, 40, 27],
        "L46H12_did_pair": gate_did_inloop_pairs[:, 46, 12],
        "inloop_ent_pair": ent[s_idx, W_IN_LOOP],
        "inloop_lp_pair": lp[s_idx, W_IN_LOOP],
    }

    res = {
        "label": label,
        "n_pairs": len(pairs),
        "global_ctrl_prefar_gate_mean": round(float(ctrl_gate_all.mean()), 5),
        "global_ctrl_prefar_gate_std": round(float(ctrl_gate_all.std()), 5),
        "global_gate_did_mean": round(float(gate_did_inloop.mean()), 5),
        "global_gate_did_std": round(float(gate_did_inloop.std()), 5),
        "global_gate_did_abs_mean": round(float(np.abs(gate_did_inloop).mean()), 5),
        "global_gate_did_p95_abs": round(float(np.percentile(np.abs(gate_did_inloop), 95)), 5),
        "L46_ctrl_gate_mean": round(float(ctrl_gate_all[46].mean()), 5),
        "L46_gate_did_abs_mean": round(float(np.abs(gate_did_inloop[46]).mean()), 5),
        "asymmetry": asym_summary,
        "lm_stats": lm_stats,
        "heads": head_details,
    }
    return res, pair_arrays


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-s3", default=OUT_S3_DEFAULT)
    args = parser.parse_args()
    configure_coreweave_s3()
    t0 = time.monotonic()

    tmp_dir = Path("/tmp/lineage_analysis")
    tmp_dir.mkdir(parents=True, exist_ok=True)

    ov_heads = None
    if _exists(OV_SCAN_S3):
        ov_raw = json.loads(_read_bytes(OV_SCAN_S3).decode("utf-8"))
        ov_heads = ov_raw.get("all_heads") or ov_raw.get("heads")

    weights_report = json.loads(_read_bytes(WEIGHTS_JSON_S3).decode("utf-8")) if _exists(WEIGHTS_JSON_S3) else None

    results: dict[str, dict[str, Any]] = {}
    arrays: dict[str, dict[str, np.ndarray]] = {}

    for label, prefix, npz_name in CHECKPOINT_SOURCES:
        if not _exists(f"{prefix}/{npz_name}"):
            print(f"[skip] {label}: missing {prefix}/{npz_name}", flush=True)
            continue
        print(f"[analyze] {label} ...", flush=True)
        res, arrs = analyze_checkpoint(label, prefix, npz_name, tmp_dir, ov_heads)
        results[label] = res
        arrays[label] = arrs

    # Paired transition tests
    transitions_stats: list[dict[str, Any]] = []
    for a, b in (
        ("pre_lce_390251", "post_lce_393491"),
        ("post_lce_393491", "sft1_400407"),
        ("sft1_400407", "sft2_404731"),
        ("pre_lce_390251", "sft2_404731"),
        ("sft1_400407", "rl_200"),
    ):
        if a not in arrays or b not in arrays:
            continue
        gd_diff = arrays[b]["gate_did_inloop_mean"] - arrays[a]["gate_did_inloop_mean"]
        n_h = gd_diff.shape[1]
        flat = gd_diff.ravel()
        top_open = np.argsort(flat)[::-1][:8]
        top_close = np.argsort(flat)[:8]
        tr = {
            "transition": f"{a} -> {b}",
            "brief_asym": _paired_delta(arrays[a]["brief_asym_pair"], arrays[b]["brief_asym_pair"]),
            "brief_asym_onset": _paired_delta(arrays[a]["brief_asym_onset_pair"], arrays[b]["brief_asym_onset_pair"]),
            "full_asym": _paired_delta(arrays[a]["full_asym_pair"], arrays[b]["full_asym_pair"]),
            "glob_asym_gt2k": _paired_delta(arrays[a]["glob_asym_gt2k"], arrays[b]["glob_asym_gt2k"]),
            "L46H02_did": _paired_delta(arrays[a]["L46H02_did_pair"], arrays[b]["L46H02_did_pair"]),
            "L46H00_did": _paired_delta(arrays[a]["L46H00_did_pair"], arrays[b]["L46H00_did_pair"]),
            "L45H27_did": _paired_delta(arrays[a]["L45H27_did_pair"], arrays[b]["L45H27_did_pair"]),
            "L40H27_did": _paired_delta(arrays[a]["L40H27_did_pair"], arrays[b]["L40H27_did_pair"]),
            "L46H12_did": _paired_delta(arrays[a]["L46H12_did_pair"], arrays[b]["L46H12_did_pair"]),
            "inloop_ent": _paired_delta(arrays[a]["inloop_ent_pair"], arrays[b]["inloop_ent_pair"]),
            "top_more_open_heads": [
                {"head": f"L{i // n_h:02d}H{i % n_h:02d}", "delta_did": round(float(flat[i]), 4)} for i in top_open
            ],
            "top_more_closed_heads": [
                {"head": f"L{i // n_h:02d}H{i % n_h:02d}", "delta_did": round(float(flat[i]), 4)} for i in top_close
            ],
        }
        transitions_stats.append(tr)

    cross_corr: list[dict[str, Any]] = []
    labels = list(results.keys())
    for i, a in enumerate(labels):
        for b in labels[i + 1 :]:
            ga = arrays[a]["gate_did_inloop_mean"]
            gb = arrays[b]["gate_did_inloop_mean"]
            r_did, _ = stats.pearsonr(ga.ravel(), gb.ravel())
            rho_did, _ = stats.spearmanr(ga.ravel(), gb.ravel())
            r_ctrl, _ = stats.pearsonr(arrays[a]["ctrl_gate_mean"].ravel(), arrays[b]["ctrl_gate_mean"].ravel())
            r_l46, _ = stats.pearsonr(ga[46].ravel(), gb[46].ravel())
            cross_corr.append(
                {
                    "pair": f"{a} vs {b}",
                    "gate_did_pearson_r": round(float(r_did), 5),
                    "gate_did_spearman_rho": round(float(rho_did), 5),
                    "L46_gate_did_pearson_r": round(float(r_l46), 5),
                    "ctrl_gate_pearson_r": round(float(r_ctrl), 5),
                }
            )

    report = {
        "checkpoints": results,
        "paired_transitions": transitions_stats,
        "cross_checkpoint_correlations": cross_corr,
        "weights_summary": (
            {k: v["gate_weight_stats"] for k, v in weights_report["checkpoints"].items()} if weights_report else None
        ),
        "weights_transitions": weights_report["transitions"] if weights_report else None,
        "elapsed_sec": round(time.monotonic() - t0, 1),
    }

    out_s3 = args.out_s3.rstrip("/")
    payload = json.dumps(report, indent=2).encode("utf-8")
    _write_bytes(f"{out_s3}/lineage_gate_report_v2.json", payload)
    out_dir = os.environ.get("IRIS_OUTPUT_DIR")
    if out_dir:
        Path(out_dir).mkdir(parents=True, exist_ok=True)
        (Path(out_dir) / "lineage_gate_report_v2.json").write_bytes(payload)

    print("\n=== 1. LINEAGE GATE DiD (in_loop) & ASYMMETRY ===", flush=True)
    hdr = (
        f"{'checkpoint':16s} | {'L46H02':>7s} {'L46H03':>7s} {'L46H00':>7s} {'L46H01':>7s} "
        f"{'L45H27':>7s} {'L40H27':>7s} {'L46H12':>7s} | {'BRIEF_asym':>10s} {'(onset)':>8s} {'(val)':>7s} "
        f"{'all_asym':>8s} {'glob>2k':>8s} | {'inloop_H':>8s}"
    )
    print(hdr, flush=True)
    print("-" * len(hdr), flush=True)
    for lbl, r in results.items():
        h = r["heads"]
        a = r["asymmetry"]
        lm = r["lm_stats"]
        print(
            f"{lbl:16s} | "
            f"{h['L46H02']['gate_did_inloop']:+7.3f} {h['L46H03']['gate_did_inloop']:+7.3f} "
            f"{h['L46H00']['gate_did_inloop']:+7.3f} {h['L46H01']['gate_did_inloop']:+7.3f} "
            f"{h['L45H27']['gate_did_inloop']:+7.3f} {h['L40H27']['gate_did_inloop']:+7.3f} "
            f"{h['L46H12']['gate_did_inloop']:+7.3f} | "
            f"{a['brief_L46H02_minus_4brakes']['mean']:+10.4f} "
            f"{a['brief_L46H02_minus_4brakes']['onset_mean']:+8.4f} "
            f"{a['brief_L46H02_minus_4brakes']['val_mean']:+7.3f} "
            f"{a['all_named_copiers_minus_brakes']['mean']:+8.4f} "
            f"{a['global_Pgt2k_copiers_minus_brakes']['mean']:+8.4f} | "
            f"{lm['strict_inloop_ent']:8.5f}",
            flush=True,
        )

    print("\n=== 2. ABSOLUTE GATE MEANS (ctrl_prefar -> strict_inloop) ===", flush=True)
    for lbl, r in results.items():
        h = r["heads"]
        print(
            f"{lbl:16s} | global={r['global_ctrl_prefar_gate_mean']:.4f} L46={r['L46_ctrl_gate_mean']:.4f} | "
            f"L46H02:{h['L46H02']['ctrl_prefar_gate']:.3f}->{h['L46H02']['strict_inloop_gate']:.3f} "
            f"L46H00:{h['L46H00']['ctrl_prefar_gate']:.3f}->{h['L46H00']['strict_inloop_gate']:.3f} "
            f"L45H27:{h['L45H27']['ctrl_prefar_gate']:.3f}->{h['L45H27']['strict_inloop_gate']:.3f} "
            f"L40H27:{h['L40H27']['ctrl_prefar_gate']:.3f}->{h['L40H27']['strict_inloop_gate']:.3f} "
            f"L46H12:{h['L46H12']['ctrl_prefar_gate']:.3f}->{h['L46H12']['strict_inloop_gate']:.3f}",
            flush=True,
        )

    print("\n=== 3. GLOBAL HEADS (P>2048 SLICE GATE DiD & COPY DiD) ===", flush=True)
    for lbl, r in results.items():
        h = r["heads"]
        print(
            f"{lbl:16s} | gate_DiD(>2k): L43H00={h['L43H00']['gate_did_inloop_gt2k']:+.3f} "
            f"L35H02={h['L35H02']['gate_did_inloop_gt2k']:+.3f} "
            f"L35H01={h['L35H01']['gate_did_inloop_gt2k']:+.3f} "
            f"L35H00={h['L35H00']['gate_did_inloop_gt2k']:+.3f} "
            f"L43H03={h['L43H03']['gate_did_inloop_gt2k']:+.3f}",
            flush=True,
        )

    print("\n=== 4. PAIRED TRANSITION TESTS (n=170 pairs) ===", flush=True)
    for tr in transitions_stats:
        ba = tr["brief_asym"]
        ga = tr["glob_asym_gt2k"]
        h2 = tr["L46H02_did"]
        ent_tr = tr["inloop_ent"]
        print(
            f"{tr['transition']:34s} | BRIEF_asym {ba['delta']:+.4f}±{ba['ci95']:.4f} (p={ba['p_val']:.2e}) | "
            f"L46H02 {h2['delta']:+.4f} (p={h2['p_val']:.2e}) | "
            f"glob>2k {ga['delta']:+.4f} (p={ga['p_val']:.2e}) | "
            f"inloop_H {ent_tr['delta']:+.5f} (p={ent_tr['p_val']:.2e})",
            flush=True,
        )

    print("\n=== 5. PER-HEAD WEIGHT TRANSITIONS (attn_gate.weight) ===", flush=True)
    if weights_report:
        for tr in weights_report["transitions"]:
            ch = tr["copier_heads"]
            bh = tr["brake_heads"]
            print(
                f"{tr['transition']:34s} | L46H02 rel={ch['L46H02']['rel_diff']*100:5.2f}% cos={ch['L46H02']['cos_sim']:.4f} | "
                f"L46H00 rel={bh['L46H00']['rel_diff']*100:5.2f}% cos={bh['L46H00']['cos_sim']:.4f} | "
                f"L45H27 rel={bh['L45H27']['rel_diff']*100:5.2f}% cos={bh['L45H27']['cos_sim']:.4f} | "
                f"L46H12 rel={bh['L46H12']['rel_diff']*100:5.2f}% cos={bh['L46H12']['cos_sim']:.4f}",
                flush=True,
            )

    print(f"\n[done] Saved {out_s3}/lineage_gate_report_v2.json in {time.monotonic() - t0:.1f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
