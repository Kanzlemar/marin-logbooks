# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0
"""Step 3: Rank Mochi SFT2 attention heads & MoE experts by loop specificity and fit held-out onset probes.

Runs in-region on cw-us-east-08a CPU reading Step 2's attn_and_router_v1.npz, residuals_v1.npz,
and meta.json from S3. Outputs comprehensive JSON report + ranked candidate lists for Step 4
interventions (top head o_proj scaling and top router.bias expert dampening).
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
from scipy import stats

WINDOW_NAMES = ("pre_far", "pre_256", "pre_128", "pre_64", "onset_1st", "in_loop")
W_PRE_FAR = 0
W_PRE_256 = 1
W_PRE_128 = 2
W_PRE_64 = 3
W_ONSET = 4
W_IN_LOOP = 5

M_P_MINUS_1 = 0
M_P = 1
M_P_PM1 = 2
M_HARM_COPY = 3
M_HARM_MATCH = 4
M_CTRL = 5
M_ENT = 6
M_SINK = 7
M_GATE = 8
M_OUT_NORM = 9


def _read_s3_bytes(uri: str) -> bytes:
    fs, path = fs_factory.url_to_fs(uri)
    with fs.open(path, "rb") as f:
        return f.read()


def _write_s3_bytes(uri: str, data: bytes) -> None:
    fs, path = fs_factory.url_to_fs(uri)
    parent = os.path.dirname(path)
    if parent:
        try:
            fs.makedirs(parent, exist_ok=True)
        except Exception:
            pass
    with fs.open(path, "wb") as f:
        f.write(data)


def _auroc(y_true: np.ndarray, scores: np.ndarray) -> float:
    """Exact ROC-AUC via Mann-Whitney U (rank-based, handles ties cleanly)."""
    y = np.asarray(y_true, dtype=np.int32)
    s = np.asarray(scores, dtype=np.float64)
    pos = y == 1
    neg = y == 0
    n_pos = int(pos.sum())
    n_neg = int(neg.sum())
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    ranks = stats.rankdata(s)
    u = ranks[pos].sum() - n_pos * (n_pos + 1) / 2.0
    return float(u / (n_pos * n_neg))


def _bootstrap_auroc_ci(y_true: np.ndarray, scores: np.ndarray, n_boot: int = 1000, seed: int = 42) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    n = len(y_true)
    vals = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        if y_true[idx].sum() == 0 or y_true[idx].sum() == n:
            continue
        vals.append(_auroc(y_true[idx], scores[idx]))
    if not vals:
        return (float("nan"), float("nan"))
    return (float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5)))


def _fit_ridge_logistic(X_tr: np.ndarray, y_tr: np.ndarray, reg_lambda: float) -> tuple[np.ndarray, float, np.ndarray, np.ndarray]:
    """L2-regularized logistic regression via L-BFGS on standardized features (no sklearn dep required)."""
    from scipy.optimize import minimize

    mean = X_tr.mean(axis=0, keepdims=True)
    std = X_tr.std(axis=0, keepdims=True)
    std = np.where(std < 1e-6, 1.0, std)
    Xs = (X_tr - mean) / std
    n, d = Xs.shape
    y = y_tr.astype(np.float64)

    # Solve in dual or primal with L-BFGS (d=6144, n=300 -> dual kernel trick is 100x faster and exact!)
    # Wait: primal w = X^T alpha -> K = Xs @ Xs^T is [n, n] (300 x 300)!
    # Minimize (1/n) sum_i log(1 + exp(-y_signed_i * (K @ alpha + b)_i)) + (lam/2) alpha^T K alpha
    # Exact dual equivalence of L2-regularized logistic regression!
    K = (Xs @ Xs.T).astype(np.float64)
    y_pm = 2.0 * y - 1.0

    def loss_and_grad(params: np.ndarray) -> tuple[float, np.ndarray]:
        alpha = params[:-1]
        b = params[-1]
        Ka = K @ alpha
        z = Ka + b
        yz = y_pm * z
        # Numerically stable log(1 + exp(-yz))
        loss_vec = np.logaddexp(0.0, -yz)
        loss = float(loss_vec.mean() + 0.5 * reg_lambda * float(alpha @ Ka))
        # dL/dz = -(y_pm / n) * sigmoid(-yz)
        sig_neg = 1.0 / (1.0 + np.exp(np.clip(yz, -40.0, 40.0)))
        dL_dz = -(y_pm * sig_neg) / n
        grad_alpha = K @ (dL_dz + reg_lambda * alpha)
        grad_b = float(dL_dz.sum())
        grad = np.empty_like(params)
        grad[:-1] = grad_alpha
        grad[-1] = grad_b
        return loss, grad

    init = np.zeros(n + 1, dtype=np.float64)
    res = minimize(loss_and_grad, init, jac=True, method="L-BFGS-B", options={"maxiter": 300, "ftol": 1e-10})
    alpha_opt = res.x[:-1]
    b_opt = float(res.x[-1])
    w_std = (Xs.T @ alpha_opt).astype(np.float64)
    return w_std, b_opt, mean[0], std[0]


def _predict_probe(X: np.ndarray, w_std: np.ndarray, b: float, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    Xs = (X - mean) / std
    return Xs @ w_std + b


def _select_lambda_group_cv(X: np.ndarray, y: np.ndarray, groups: list[str], lambdas: tuple[float, ...]) -> float:
    """Leave-one-benchmark-group-out CV on training benchmarks to pick L2 lambda without leakage."""
    uniq_groups = sorted(set(groups))
    g_arr = np.asarray(groups)
    best_lam = lambdas[0]
    best_auc = -1.0
    for lam in lambdas:
        oof_scores = np.zeros(len(y), dtype=np.float64)
        for g in uniq_groups:
            val_m = g_arr == g
            tr_m = ~val_m
            if y[val_m].sum() == 0 or y[val_m].sum() == val_m.sum():
                continue
            w, b, mu, sd = _fit_ridge_logistic(X[tr_m], y[tr_m], lam)
            oof_scores[val_m] = _predict_probe(X[val_m], w, b, mu, sd)
        auc = _auroc(y, oof_scores)
        if auc > best_auc:
            best_auc = auc
            best_lam = lam
    return best_lam


def main() -> int:
    parser = argparse.ArgumentParser(description="Step 3: Analyze Step 2 activations, rank heads/experts, fit probes.")
    parser.add_argument("--in-prefix", default="s3://marin-us-east-08a/marin/experiments/mochi-loop-interp/activations/v2")
    parser.add_argument("--out-prefix", default="s3://marin-us-east-08a/marin/experiments/mochi-loop-interp/analysis/v2")
    args = parser.parse_args()

    t0 = time.monotonic()
    in_prefix = args.in_prefix.rstrip("/")
    out_prefix = args.out_prefix.rstrip("/")

    tmp_dir = Path("/tmp/step3_work")
    tmp_dir.mkdir(parents=True, exist_ok=True)

    meta = json.loads(_read_s3_bytes(f"{in_prefix}/meta.json").decode("utf-8"))
    traces = meta["traces"]
    n_l = int(meta["num_layers"])
    n_h = int(meta["num_heads"])
    n_e = int(meta["num_experts"])
    global_every = int(meta.get("global_every", 4))
    is_long_layer = [(i + 1) % global_every == 0 or i == n_l - 1 for i in range(n_l)]

    ar_path = tmp_dir / "attn_and_router_v1.npz"
    res_path = tmp_dir / "residuals_v1.npz"
    ar_path.write_bytes(_read_s3_bytes(f"{in_prefix}/attn_and_router_v1.npz"))
    res_path.write_bytes(_read_s3_bytes(f"{in_prefix}/residuals_v1.npz"))

    ar = np.load(ar_path)
    attn = ar["attn_metrics"].astype(np.float64)  # [N, W, L, H, 10]
    efreq = ar["expert_freq"].astype(np.float64)  # [N, W, L, E]
    eweight = ar["expert_weight"].astype(np.float64)  # [N, W, L, E]
    rent = ar["router_entropy"].astype(np.float64)  # [N, W, L]
    rtop1 = ar["router_top1_logit"].astype(np.float64)  # [N, W, L]
    next_lp = ar["next_logprob"].astype(np.float64)  # [N, W]
    next_ent = ar["next_entropy"].astype(np.float64)  # [N, W]

    res_npz = np.load(res_path)
    residual_layers = res_npz["residual_layers"].tolist()
    residuals = res_npz["residuals"].astype(np.float32)  # [N, W, 16, 6144]

    # Build paired index arrays: pairs[(pair_id)] = (strict_slot, ctrl_slot)
    by_pair: dict[str, dict[str, int]] = defaultdict(dict)
    rambling_slots: list[int] = []
    for slot, rec in enumerate(traces):
        role = rec["role"]
        if role in ("strict_loop", "non_loop_control"):
            by_pair[rec["pair_id"]][role] = slot
        elif role == "rambling_loop":
            rambling_slots.append(slot)

    pairs: list[tuple[int, int, dict[str, Any]]] = []
    for pid, d in sorted(by_pair.items()):
        if "strict_loop" in d and "non_loop_control" in d:
            s_slot = d["strict_loop"]
            c_slot = d["non_loop_control"]
            pairs.append((s_slot, c_slot, traces[s_slot]))

    s_idx = np.asarray([p[0] for p in pairs], dtype=np.int64)
    c_idx = np.asarray([p[1] for p in pairs], dtype=np.int64)
    pair_splits = np.asarray([p[2]["split"] for p in pairs])
    pair_benches = np.asarray([p[2]["benchmark"] for p in pairs])
    pair_periods = np.asarray([int(p[2]["period"]) for p in pairs], dtype=np.int64)
    tr_mask = pair_splits == "train"
    va_mask = pair_splits == "val"
    p_short = pair_periods <= 64
    p_mid = (pair_periods > 64) & (pair_periods <= 2048)
    p_long = pair_periods > 2048
    p_le_2048 = pair_periods <= 2048

    print(
        f"[step3] Loaded {len(traces)} traces -> {len(pairs)} matched pairs "
        f"(train={tr_mask.sum()}, val={va_mask.sum()}, P<=64:{p_short.sum()}, "
        f"65..2048:{p_mid.sum()}, >2048:{p_long.sum()}), rambling={len(rambling_slots)}",
        flush=True,
    )

    # =========================================================================
    # 0. LM-head next-token logprob & entropy trajectory across windows
    # =========================================================================
    lm_summary = {}
    for w_i, w_name in enumerate(WINDOW_NAMES):
        lm_summary[w_name] = {
            "strict_lp": round(float(next_lp[s_idx, w_i].mean()), 4),
            "ctrl_lp": round(float(next_lp[c_idx, w_i].mean()), 4),
            "rambling_lp": round(float(next_lp[rambling_slots, w_i].mean()), 4) if rambling_slots else None,
            "strict_ent": round(float(next_ent[s_idx, w_i].mean()), 4),
            "ctrl_ent": round(float(next_ent[c_idx, w_i].mean()), 4),
            "rambling_ent": round(float(next_ent[rambling_slots, w_i].mean()), 4) if rambling_slots else None,
            "strict_router_ent": round(float(rent[s_idx, w_i].mean()), 4),
            "ctrl_router_ent": round(float(rent[c_idx, w_i].mean()), 4),
            "strict_router_top1": round(float(rtop1[s_idx, w_i].mean()), 4),
            "ctrl_router_top1": round(float(rtop1[c_idx, w_i].mean()), 4),
        }

    # =========================================================================
    # 1. Attention Head Loop-Specificity Ranking (48 x 48 = 2,304 heads)
    # =========================================================================
    # Difference-in-differences on harmonic copy mass (m*P - 1) and match mass (m*P)
    def _did(metric_idx: int, w_post: int, w_pre: int = W_PRE_FAR) -> np.ndarray:
        # returns [n_pairs, L, H]
        s_diff = attn[s_idx, w_post, :, :, metric_idx] - attn[s_idx, w_pre, :, :, metric_idx]
        c_diff = attn[c_idx, w_post, :, :, metric_idx] - attn[c_idx, w_pre, :, :, metric_idx]
        return s_diff - c_diff

    did_copy_inloop = _did(M_HARM_COPY, W_IN_LOOP)  # [P, L, H]
    did_copy_onset = _did(M_HARM_COPY, W_ONSET)
    did_match_inloop = _did(M_HARM_MATCH, W_IN_LOOP)
    did_pm1_inloop = _did(M_P_MINUS_1, W_IN_LOOP)
    did_p_inloop = _did(M_P, W_IN_LOOP)
    did_ppm1_inloop = _did(M_P_PM1, W_IN_LOOP)
    did_gate_inloop = _did(M_GATE, W_IN_LOOP)
    did_outnorm_inloop = _did(M_OUT_NORM, W_IN_LOOP)
    did_ent_inloop = _did(M_ENT, W_IN_LOOP)

    # Excess over distance-matched control offsets inside strict in_loop
    excess_copy = attn[s_idx, W_IN_LOOP, :, :, M_P_MINUS_1] - attn[s_idx, W_IN_LOOP, :, :, M_CTRL]
    # Effective weighted periodic copying: DiD(harm_copy) * mean gated head output norm in_loop
    mean_out_norm = attn[s_idx, W_IN_LOOP, :, :, M_OUT_NORM].mean(axis=0)  # [L, H]
    eff_copy_score = did_copy_inloop.mean(axis=0) * mean_out_norm

    # Train vs held-out val Spearman correlation across all 2,304 heads
    tr_copy_mean = did_copy_inloop[tr_mask].mean(axis=0)
    va_copy_mean = did_copy_inloop[va_mask].mean(axis=0)
    head_train_val_rho, head_train_val_p = stats.spearmanr(tr_copy_mean.ravel(), va_copy_mean.ravel())

    tr_match_mean = did_match_inloop[tr_mask].mean(axis=0)
    va_match_mean = did_match_inloop[va_mask].mean(axis=0)
    head_match_tv_rho, _ = stats.spearmanr(tr_match_mean.ravel(), va_match_mean.ravel())

    tr_gate_mean = did_gate_inloop[tr_mask].mean(axis=0)
    va_gate_mean = did_gate_inloop[va_mask].mean(axis=0)
    head_gate_tv_rho, _ = stats.spearmanr(tr_gate_mean.ravel(), va_gate_mean.ravel())

    # Global vs Local layer aggregate profile across depth
    layer_attn_profile = []
    for L in range(n_l):
        layer_attn_profile.append(
            {
                "layer": L,
                "is_global": bool(is_long_layer[L]),
                "max_head_did_copy_inloop": round(float(did_copy_inloop[:, L, :].mean(axis=0).max()), 5),
                "mean_did_copy_inloop": round(float(did_copy_inloop[:, L, :].mean()), 5),
                "max_head_did_copy_p_gt_2048": round(float(did_copy_inloop[p_long, L, :].mean(axis=0).max()), 5) if p_long.any() else 0.0,
                "max_head_did_copy_p_le_2048": round(float(did_copy_inloop[p_le_2048, L, :].mean(axis=0).max()), 5),
                "max_head_did_match_inloop": round(float(did_match_inloop[:, L, :].mean(axis=0).max()), 5),
                "mean_did_gate_inloop": round(float(did_gate_inloop[:, L, :].mean()), 5),
            }
        )

    def _head_row(L: int, h: int) -> dict[str, Any]:
        d_all = did_copy_inloop[:, L, h]
        sd = float(d_all.std(ddof=1))
        t_stat = float(d_all.mean() / (sd / np.sqrt(len(d_all)) + 1e-12))
        cohen_d = float(d_all.mean() / (sd + 1e-12))
        # Fraction of strict traces with harmonic copy mass > 0.10 in_loop
        fire_rate_10 = float((attn[s_idx, W_IN_LOOP, L, h, M_HARM_COPY] > 0.10).mean())
        fire_rate_ctrl = float((attn[c_idx, W_IN_LOOP, L, h, M_HARM_COPY] > 0.10).mean())
        # Cross-benchmark consistency: fraction of 15 benchmarks with positive DiD
        bench_pos = 0
        uniq_b = sorted(set(pair_benches.tolist()))
        for b in uniq_b:
            if d_all[pair_benches == b].mean() > 0:
                bench_pos += 1
        return {
            "layer": int(L),
            "head": int(h),
            "is_global": bool(is_long_layer[L]),
            "did_copy_inloop": round(float(d_all.mean()), 5),
            "did_copy_inloop_train": round(float(did_copy_inloop[tr_mask, L, h].mean()), 5),
            "did_copy_inloop_val": round(float(did_copy_inloop[va_mask, L, h].mean()), 5),
            "did_copy_onset": round(float(did_copy_onset[:, L, h].mean()), 5),
            "did_copy_p_le_64": round(float(did_copy_inloop[p_short, L, h].mean()), 5) if p_short.any() else 0.0,
            "did_copy_p_65_2048": round(float(did_copy_inloop[p_mid, L, h].mean()), 5) if p_mid.any() else 0.0,
            "did_copy_p_gt_2048": round(float(did_copy_inloop[p_long, L, h].mean()), 5) if p_long.any() else 0.0,
            "did_p_minus_1": round(float(did_pm1_inloop[:, L, h].mean()), 5),
            "did_p": round(float(did_p_inloop[:, L, h].mean()), 5),
            "did_p_pm1": round(float(did_ppm1_inloop[:, L, h].mean()), 5),
            "did_match_inloop": round(float(did_match_inloop[:, L, h].mean()), 5),
            "excess_over_ctrl_offset": round(float(excess_copy[:, L, h].mean()), 5),
            "strict_inloop_harm_copy": round(float(attn[s_idx, W_IN_LOOP, L, h, M_HARM_COPY].mean()), 5),
            "strict_prefar_harm_copy": round(float(attn[s_idx, W_PRE_FAR, L, h, M_HARM_COPY].mean()), 5),
            "ctrl_inloop_harm_copy": round(float(attn[c_idx, W_IN_LOOP, L, h, M_HARM_COPY].mean()), 5),
            "strict_inloop_gate": round(float(attn[s_idx, W_IN_LOOP, L, h, M_GATE].mean()), 4),
            "did_gate_inloop": round(float(did_gate_inloop[:, L, h].mean()), 4),
            "strict_inloop_out_norm": round(float(mean_out_norm[L, h]), 3),
            "eff_copy_score": round(float(eff_copy_score[L, h]), 4),
            "did_ent_inloop": round(float(did_ent_inloop[:, L, h].mean()), 4),
            "t_stat": round(t_stat, 2),
            "cohen_d": round(cohen_d, 3),
            "fire_rate_gt10pct": round(fire_rate_10, 3),
            "ctrl_fire_rate_gt10pct": round(fire_rate_ctrl, 3),
            "benches_positive": f"{bench_pos}/{len(uniq_b)}",
        }

    all_heads = [_head_row(L, h) for L in range(n_l) for h in range(n_h)]
    top_heads_copy = sorted(all_heads, key=lambda r: -r["did_copy_inloop"])[:40]
    top_heads_eff = sorted(all_heads, key=lambda r: -r["eff_copy_score"])[:40]
    top_heads_global_long = sorted([r for r in all_heads if r["is_global"]], key=lambda r: -r["did_copy_p_gt_2048"])[:30]
    top_heads_onset = sorted(all_heads, key=lambda r: -r["did_copy_onset"])[:30]
    top_heads_match = sorted(all_heads, key=lambda r: -r["did_match_inloop"])[:30]
    top_heads_gate = sorted(all_heads, key=lambda r: -abs(r["did_gate_inloop"]))[:25]

    # =========================================================================
    # 2. MoE Expert Loop-Specificity Ranking (48 x 384 = 18,432 experts)
    # =========================================================================
    did_efreq_inloop = (efreq[s_idx, W_IN_LOOP] - efreq[s_idx, W_PRE_FAR]) - (efreq[c_idx, W_IN_LOOP] - efreq[c_idx, W_PRE_FAR])
    did_efreq_onset = (efreq[s_idx, W_ONSET] - efreq[s_idx, W_PRE_FAR]) - (efreq[c_idx, W_ONSET] - efreq[c_idx, W_PRE_FAR])
    did_eweight_inloop = (eweight[s_idx, W_IN_LOOP] - eweight[s_idx, W_PRE_FAR]) - (eweight[c_idx, W_IN_LOOP] - eweight[c_idx, W_PRE_FAR])

    tr_ef = did_efreq_inloop[tr_mask].mean(axis=0)
    va_ef = did_efreq_inloop[va_mask].mean(axis=0)
    exp_train_val_rho, exp_train_val_p = stats.spearmanr(tr_ef.ravel(), va_ef.ravel())

    mean_ef_did = did_efreq_inloop.mean(axis=0)  # [L, E]
    std_ef_did = did_efreq_inloop.std(axis=0, ddof=1)
    t_ef_did = mean_ef_did / (std_ef_did / np.sqrt(len(pairs)) + 1e-12)

    # Pre-select top 200 positive and top 50 negative experts by t_stat and mean_ef_did for full annotation
    flat_order_pos = np.argsort(-mean_ef_did.ravel())[:100]
    flat_order_t = np.argsort(-t_ef_did.ravel())[:100]
    flat_order_neg = np.argsort(mean_ef_did.ravel())[:40]
    cand_flat = sorted(set(flat_order_pos.tolist() + flat_order_t.tolist() + flat_order_neg.tolist()))
    uniq_b = sorted(set(pair_benches.tolist()))

    expert_rows = []
    for idx_f in cand_flat:
        L, e = divmod(idx_f, n_e)
        d_all = did_efreq_inloop[:, L, e]
        s_in = float(efreq[s_idx, W_IN_LOOP, L, e].mean())
        s_pre = float(efreq[s_idx, W_PRE_FAR, L, e].mean())
        c_in = float(efreq[c_idx, W_IN_LOOP, L, e].mean())
        r_in = float(efreq[rambling_slots, W_IN_LOOP, L, e].mean()) if rambling_slots else 0.0
        bench_pos = sum(1 for b in uniq_b if d_all[pair_benches == b].mean() > 0)
        expert_rows.append(
            {
                "layer": int(L),
                "expert": int(e),
                "is_global": bool(is_long_layer[L]),
                "did_freq_inloop": round(float(mean_ef_did[L, e]), 5),
                "did_freq_train": round(float(tr_ef[L, e]), 5),
                "did_freq_val": round(float(va_ef[L, e]), 5),
                "did_freq_onset": round(float(did_efreq_onset[:, L, e].mean()), 5),
                "did_weight_inloop": round(float(did_eweight_inloop[:, L, e].mean()), 5),
                "strict_inloop_freq": round(s_in, 5),
                "strict_prefar_freq": round(s_pre, 5),
                "ctrl_inloop_freq": round(c_in, 5),
                "rambling_inloop_freq": round(r_in, 5),
                "enrichment_ratio": round((s_in + 1e-4) / (c_in + 1e-4), 3),
                "t_stat": round(float(t_ef_did[L, e]), 2),
                "cohen_d": round(float(mean_ef_did[L, e] / (std_ef_did[L, e] + 1e-12)), 3),
                "benches_positive": f"{bench_pos}/{len(uniq_b)}",
            }
        )

    top_experts_pos = sorted(expert_rows, key=lambda r: -r["did_freq_inloop"])[:40]
    top_experts_tstat = sorted(expert_rows, key=lambda r: -r["t_stat"])[:40]
    top_experts_neg = sorted(expert_rows, key=lambda r: r["did_freq_inloop"])[:20]

    # =========================================================================
    # 3. Per-Layer Linear Probes on Pooled Residual Activations (Held-Out Benchmarks!)
    # =========================================================================
    probe_tasks = (
        ("onset_within_256", W_PRE_256),
        ("onset_within_128", W_PRE_128),
        ("onset_within_64", W_PRE_64),
        ("at_onset_1st", W_ONSET),
        ("in_loop", W_IN_LOOP),
    )
    lambdas = (1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0)
    probe_results: dict[str, list[dict[str, Any]]] = {}
    probe_weights: dict[str, np.ndarray] = {}

    # Assemble binary train (11 benchmarks) and held-out val (4 benchmarks) index lists
    tr_s = s_idx[tr_mask]
    tr_c = c_idx[tr_mask]
    va_s = s_idx[va_mask]
    va_c = c_idx[va_mask]
    tr_slots = np.concatenate([tr_s, tr_c])
    va_slots = np.concatenate([va_s, va_c])
    y_tr = np.concatenate([np.ones(len(tr_s), dtype=np.int32), np.zeros(len(tr_c), dtype=np.int32)])
    y_va = np.concatenate([np.ones(len(va_s), dtype=np.int32), np.zeros(len(va_c), dtype=np.int32)])
    tr_groups = [traces[int(i)]["benchmark"] for i in tr_slots]
    va_benches = [traces[int(i)]["benchmark"] for i in va_slots]

    for task_name, w_idx in probe_tasks:
        layer_rows = []
        w_stack = np.zeros((len(residual_layers), residuals.shape[-1]), dtype=np.float32)
        for slot_l, layer_id in enumerate(residual_layers):
            X_tr = residuals[tr_slots, w_idx, slot_l, :].astype(np.float64)
            X_va = residuals[va_slots, w_idx, slot_l, :].astype(np.float64)
            lam = _select_lambda_group_cv(X_tr, y_tr, tr_groups, lambdas)
            w_std, b_opt, mu, sd = _fit_ridge_logistic(X_tr, y_tr, lam)
            tr_scores = _predict_probe(X_tr, w_std, b_opt, mu, sd)
            va_scores = _predict_probe(X_va, w_std, b_opt, mu, sd)

            tr_auc = _auroc(y_tr, tr_scores)
            va_auc = _auroc(y_va, va_scores)
            va_ci_lo, va_ci_hi = _bootstrap_auroc_ci(y_va, va_scores, n_boot=500, seed=42 + layer_id)

            # Paired accuracy on held-out val pairs (strict score > matched control score)
            n_vp = len(va_s)
            paired_acc = float((va_scores[:n_vp] > va_scores[n_vp:]).mean())

            # Per held-out benchmark AUC
            per_bench_auc = {}
            for b in sorted(set(va_benches)):
                bm = np.asarray([x == b for x in va_benches])
                per_bench_auc[b] = round(_auroc(y_va[bm], va_scores[bm]), 4)

            # Specificity check on rambling-loop traces (fraction scored above 0.0 threshold vs controls)
            ramb_pos_rate = None
            ctrl_pos_rate = round(float((va_scores[n_vp:] > 0.0).mean()), 4)
            strict_pos_rate = round(float((va_scores[:n_vp] > 0.0).mean()), 4)
            if rambling_slots:
                X_ramb = residuals[rambling_slots, w_idx, slot_l, :].astype(np.float64)
                ramb_scores = _predict_probe(X_ramb, w_std, b_opt, mu, sd)
                ramb_pos_rate = round(float((ramb_scores > 0.0).mean()), 4)

            # Raw unstandardized direction in residual space
            w_raw = (w_std / sd).astype(np.float32)
            w_norm = float(np.linalg.norm(w_raw))
            w_stack[slot_l] = w_raw / (w_norm + 1e-12)

            layer_rows.append(
                {
                    "layer": int(layer_id),
                    "is_global": bool(is_long_layer[layer_id]),
                    "reg_lambda": lam,
                    "train_auc": round(tr_auc, 4),
                    "val_auc": round(va_auc, 4),
                    "val_auc_ci95": [round(va_ci_lo, 4), round(va_ci_hi, 4)],
                    "val_paired_acc": round(paired_acc, 4),
                    "val_strict_gt0": strict_pos_rate,
                    "val_ctrl_gt0": ctrl_pos_rate,
                    "rambling_gt0": ramb_pos_rate,
                    "per_val_benchmark_auc": per_bench_auc,
                }
            )
        probe_results[task_name] = layer_rows
        probe_weights[task_name] = w_stack
        best_l = max(layer_rows, key=lambda r: r["val_auc"])
        print(
            f"[step3] Probe {task_name:18s}: best layer={best_l['layer']:2d} "
            f"val_AUC={best_l['val_auc']:.4f} {best_l['val_auc_ci95']} "
            f"paired_acc={best_l['val_paired_acc']:.3f} ramb_gt0={best_l['rambling_gt0']}",
            flush=True,
        )

    # Save probe directions to S3
    pw_path = tmp_dir / "probe_directions_v1.npz"
    np.savez_compressed(pw_path, residual_layers=np.asarray(residual_layers, dtype=np.int32), **probe_weights)
    _write_s3_bytes(f"{out_prefix}/probe_directions_v1.npz", pw_path.read_bytes())

    report = {
        "in_prefix": in_prefix,
        "out_prefix": out_prefix,
        "elapsed_sec": round(time.monotonic() - t0, 1),
        "n_pairs": len(pairs),
        "n_train_pairs": int(tr_mask.sum()),
        "n_val_pairs": int(va_mask.sum()),
        "n_rambling": len(rambling_slots),
        "period_counts": {"p_le_64": int(p_short.sum()), "p_65_2048": int(p_mid.sum()), "p_gt_2048": int(p_long.sum())},
        "train_val_generalization": {
            "attn_harm_copy_spearman_rho": round(float(head_train_val_rho), 4),
            "attn_harm_copy_p": float(head_train_val_p),
            "attn_harm_match_spearman_rho": round(float(head_match_tv_rho), 4),
            "attn_gate_spearman_rho": round(float(head_gate_tv_rho), 4),
            "expert_freq_did_spearman_rho": round(float(exp_train_val_rho), 4),
            "expert_freq_did_p": float(exp_train_val_p),
        },
        "lm_and_router_trajectory": lm_summary,
        "layer_attn_profile": layer_attn_profile,
        "top_heads_copy": top_heads_copy,
        "top_heads_effective": top_heads_eff,
        "top_heads_global_p_gt_2048": top_heads_global_long,
        "top_heads_onset": top_heads_onset,
        "top_heads_match": top_heads_match,
        "top_heads_gate": top_heads_gate,
        "top_experts_did_freq": top_experts_pos,
        "top_experts_tstat": top_experts_tstat,
        "top_experts_suppressed": top_experts_neg,
        "probes": probe_results,
    }

    report_bytes = json.dumps(report, indent=2, ensure_ascii=False).encode("utf-8")
    _write_s3_bytes(f"{out_prefix}/step3_report.json", report_bytes)
    out_dir = os.environ.get("IRIS_OUTPUT_DIR")
    if out_dir:
        Path(out_dir).mkdir(parents=True, exist_ok=True)
        (Path(out_dir) / "step3_report.json").write_bytes(report_bytes)

    print("STEP3_SUMMARY_BEGIN")
    compact = {
        "train_val_generalization": report["train_val_generalization"],
        "lm_and_router_trajectory": report["lm_and_router_trajectory"],
        "top15_heads_copy": report["top_heads_copy"][:15],
        "top10_heads_global_p_gt_2048": report["top_heads_global_p_gt_2048"][:10],
        "top10_heads_effective": report["top_heads_effective"][:10],
        "top15_experts_tstat": report["top_experts_tstat"][:15],
        "probes_best_layer": {
            k: max(v, key=lambda r: r["val_auc"]) for k, v in report["probes"].items()
        },
    }
    print(json.dumps(compact, indent=2))
    print("STEP3_SUMMARY_END")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
