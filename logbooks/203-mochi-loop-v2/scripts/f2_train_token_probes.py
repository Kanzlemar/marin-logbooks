# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0
"""Train & calibrate single-token linear onset probes for Arm F2 (probe-gated conditional intervention).

Reads single-token residual activations at L34 (-> L35), L42 (-> L43), L43, L44, L45 (-> L46)
collected by f1_collect_token_activations.py.
Trains L2-regularized logistic probes strictly on split_id == 0 (10 train benchmarks) with
leave-one-benchmark-group-out CV for lambda, and evaluates strictly on split_id == 1 (3 held-out
val benchmarks: gpqa-diamond, ifbench, imo-proofbench) at:
  - pre_far (negative control — must stay near chance!)
  - pre_256, pre_128, pre_64 (pre-onset!)
  - onset_1st, in_loop
  - normal control tokens (FPR calibration at 1%, 2%, 5%)

Exports ready-to-serve CUDA-graph-safe hook .npz files for:
  - mochi-sft2-armF2-probe-armD.npz (conditional Arm D 6-head scaling on L35, L43, L46)
  - mochi-sft2-armF2-probe-armF.npz (conditional stronger Arm F scaling on L35, L43, L46)
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import rigging.filesystem.factory as fs_factory
import torch
import torch.nn.functional as F
from scipy import stats

DEFAULT_ACT_PREFIX = "s3://marin-us-east-08a/marin/experiments/mochi-loop-v2/f1_activations/v1"
DEFAULT_OUT_PREFIX = "s3://marin-us-east-08a/marin/experiments/mochi-loop-v2/f2_probes"
PROBE_LAYERS = (34, 42, 43, 44, 45)


def _auroc(y: np.ndarray, s: np.ndarray) -> float:
    pos = y == 1
    neg = y == 0
    n_pos, n_neg = int(pos.sum()), int(neg.sum())
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    ranks = stats.rankdata(s)
    return float((ranks[pos].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def _fit_probe_torch(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    reg_lambda: float,
    device: torch.device,
    steps: int = 200,
) -> tuple[np.ndarray, float]:
    """Fit L2-regularized logistic regression on standardized features and return unstandardized (w, b)."""
    mu = X_tr.mean(axis=0, keepdims=True)
    sd = X_tr.std(axis=0, keepdims=True)
    sd = np.where(sd < 1e-6, 1.0, sd)
    Xs = torch.from_numpy(((X_tr - mu) / sd).astype(np.float32)).to(device)
    yt = torch.from_numpy(y_tr.astype(np.float32)).to(device)

    # Balance class weights so positive & negative classes contribute equally
    n_pos = max(1.0, float(yt.sum().item()))
    n_neg = max(1.0, float((1.0 - yt).sum().item()))
    pos_weight = torch.tensor([n_neg / n_pos], device=device)

    w = torch.zeros(Xs.shape[1], device=device, requires_grad=True)
    b = torch.zeros(1, device=device, requires_grad=True)
    opt = torch.optim.LBFGS([w, b], lr=0.5, max_iter=steps, history_size=20, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        logits = Xs @ w + b
        loss = F.binary_cross_entropy_with_logits(logits, yt, pos_weight=pos_weight) + 0.5 * reg_lambda * (w @ w)
        loss.backward()
        return loss

    opt.step(closure)
    w_std = w.detach().cpu().numpy().astype(np.float64)
    b_std = float(b.detach().cpu().item())

    # Fold standardization into raw space: ((x - mu)/sd) @ w_std + b_std = x @ (w_std/sd) + (b_std - (mu/sd) @ w_std)
    w_raw = (w_std / sd[0]).astype(np.float32)
    b_raw = float(b_std - np.dot(mu[0] / sd[0], w_std))
    return w_raw, b_raw


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--act-prefix", default=DEFAULT_ACT_PREFIX)
    parser.add_argument("--out-prefix", default=DEFAULT_OUT_PREFIX)
    parser.add_argument("--target-fpr", type=float, default=0.02, help="Train-calibrated FPR on normal control tokens")
    parser.add_argument("--sharpness", type=float, default=2.0)
    args = parser.parse_args()

    t0 = time.monotonic()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tmp = Path("/tmp/f2_probes")
    tmp.mkdir(parents=True, exist_ok=True)
    fs, apfx = fs_factory.url_to_fs(args.act_prefix.rstrip("/"))
    meta_p = tmp / "token_meta.npz"
    fs.get_file(f"{apfx}/token_meta.npz", str(meta_p))
    meta = np.load(meta_p)
    role_id = meta["role_id"]  # 0=ctrl, 1=strict, 2=rambling
    split_id = meta["split_id"]  # 0=train, 1=val
    win_id = meta["win_id"]  # 0=pre_far, 1=pre_256, 2=pre_128, 3=pre_64, 4=onset_1st, 5=in_loop, 6=uniform_bg
    bench_id = meta["bench_id"]

    tr_m = split_id == 0
    va_m = split_id == 1

    # Train positives: strict_loop tokens in pre_128, pre_64, onset_1st, in_loop (win_id in {2,3,4,5})
    # Train negatives: all non_loop_control tokens (role_id == 0) + strict pre_far (win_id == 0)
    tr_pos = tr_m & (role_id == 1) & np.isin(win_id, [2, 3, 4, 5])
    tr_neg = tr_m & ((role_id == 0) | ((role_id == 1) & (win_id == 0)))
    tr_use = tr_pos | tr_neg
    y_tr = tr_pos[tr_use].astype(np.int32)
    b_tr = bench_id[tr_use]

    va_ctrl = va_m & (role_id == 0)
    va_windows = {
        "pre_far": va_m & (role_id == 1) & (win_id == 0),
        "pre_256": va_m & (role_id == 1) & (win_id == 1),
        "pre_128": va_m & (role_id == 1) & (win_id == 2),
        "pre_64": va_m & (role_id == 1) & (win_id == 3),
        "onset_1st": va_m & (role_id == 1) & (win_id == 4),
        "in_loop": va_m & (role_id == 1) & (win_id == 5),
    }

    lambdas = (1e-2, 1e-1, 1.0, 10.0, 50.0)
    probes: dict[int, dict[str, Any]] = {}
    probe_report: dict[str, Any] = {}

    for L in PROBE_LAYERS:
        lp = tmp / f"layer_{L:02d}.npy"
        fs.get_file(f"{apfx}/layer_{L:02d}.npy", str(lp))
        X = np.load(lp)  # [N, 6144] fp16

        X_tr = X[tr_use].astype(np.float32)
        # 5-fold benchmark-grouped CV on train benchmarks to select lambda
        uniq_b = sorted(set(b_tr.tolist()))
        best_lam, best_cv = lambdas[0], -1.0
        for lam in lambdas:
            oof = np.zeros(len(y_tr), dtype=np.float64)
            # Group into 5 folds of benchmarks
            for fold in range(5):
                val_bs = set(uniq_b[fold::5])
                vm = np.isin(b_tr, list(val_bs))
                tm = ~vm
                if y_tr[vm].sum() == 0 or y_tr[vm].sum() == vm.sum():
                    continue
                wf, bf = _fit_probe_torch(X_tr[tm], y_tr[tm], lam, device, steps=120)
                oof[vm] = X_tr[vm] @ wf + bf
            auc_cv = _auroc(y_tr, oof)
            if auc_cv > best_cv:
                best_cv = auc_cv
                best_lam = lam

        w_raw, b_raw = _fit_probe_torch(X_tr, y_tr, best_lam, device, steps=200)

        # Calibrate bias shift on TRAIN control tokens so sigmoid fires at target_fpr (e.g., 2% -> logit=0 at 98th pct of ctrl)
        tr_ctrl_scores = X[tr_m & (role_id == 0)].astype(np.float32) @ w_raw + b_raw
        thresh_fpr1 = float(np.percentile(tr_ctrl_scores, 99.0))
        thresh_fpr2 = float(np.percentile(tr_ctrl_scores, 98.0))
        thresh_fpr5 = float(np.percentile(tr_ctrl_scores, 95.0))
        chosen_thresh = float(np.percentile(tr_ctrl_scores, 100.0 * (1.0 - args.target_fpr)))
        b_cal = b_raw - chosen_thresh

        # Evaluate strictly on HELD-OUT VAL benchmarks (single-token level!)
        va_ctrl_s = X[va_ctrl].astype(np.float32) @ w_raw + b_cal
        va_fpr = float((va_ctrl_s > 0.0).mean())
        va_mean_p_ctrl = float((1.0 / (1.0 + np.exp(-np.clip(va_ctrl_s * args.sharpness, -30, 30)))).mean())

        win_stats: dict[str, Any] = {}
        for wname, wmask in va_windows.items():
            ws = X[wmask].astype(np.float32) @ w_raw + b_cal
            y_comb = np.concatenate([np.ones(len(ws), dtype=np.int32), np.zeros(len(va_ctrl_s), dtype=np.int32)])
            s_comb = np.concatenate([ws, va_ctrl_s])
            tpr = float((ws > 0.0).mean())
            mean_p = float((1.0 / (1.0 + np.exp(-np.clip(ws * args.sharpness, -30, 30)))).mean())
            win_stats[wname] = {
                "val_token_auc": round(_auroc(y_comb, s_comb), 4),
                "val_tpr_at_cal": round(tpr, 4),
                "val_mean_gate_p": round(mean_p, 4),
            }

        probes[L] = {"w": w_raw, "b_cal": b_cal, "b_raw": b_raw}
        probe_report[f"L{L:02d}"] = {
            "layer": L,
            "best_lambda": best_lam,
            "train_group_cv_auc": round(best_cv, 4),
            "target_train_fpr": args.target_fpr,
            "val_ctrl_fpr": round(va_fpr, 4),
            "val_ctrl_mean_gate_p": round(va_mean_p_ctrl, 4),
            "thresh_fpr_1_2_5": [round(thresh_fpr1, 3), round(thresh_fpr2, 3), round(thresh_fpr5, 3)],
            "val_windows": win_stats,
        }
        print(
            f"[f2_probe] L{L:02d} lam={best_lam} cv={best_cv:.4f} val_ctrl_fpr={va_fpr:.3f}(p={va_mean_p_ctrl:.3f}) "
            f"pre_far={win_stats['pre_far']['val_token_auc']:.3f} pre_128={win_stats['pre_128']['val_token_auc']:.3f}(tpr={win_stats['pre_128']['val_tpr_at_cal']:.2f}) "
            f"onset={win_stats['onset_1st']['val_token_auc']:.3f}(tpr={win_stats['onset_1st']['val_tpr_at_cal']:.2f}) "
            f"in_loop={win_stats['in_loop']['val_token_auc']:.3f}(tpr={win_stats['in_loop']['val_tpr_at_cal']:.2f})",
            flush=True,
        )
        lp.unlink(missing_ok=True)
        del X

    def _export_f2_hook(name: str, layer_head_scales: dict[int, dict[int, float]]) -> Path:
        f2_layers = sorted(layer_head_scales.keys())
        payload: dict[str, Any] = {
            "spec_json": np.array(json.dumps({"name": name, "f2_layers": f2_layers, "f1_layers": []})),
        }
        for L in f2_layers:
            in_L = L - 1  # incoming hidden_states entering layer L is layer L-1's output residual!
            assert in_L in probes, f"Need probe for layer {in_L} to gate layer {L}"
            delta = np.zeros((1, 48, 1), dtype=np.float32)
            for h, sc in layer_head_scales[L].items():
                delta[0, h, 0] = float(sc) - 1.0
            pfx = f"f2_L{L}_"
            payload[pfx + "w"] = probes[in_L]["w"].reshape(1, -1).astype(np.float32)
            payload[pfx + "b"] = np.asarray([probes[in_L]["b_cal"]], dtype=np.float32)
            payload[pfx + "sharpness"] = np.asarray([args.sharpness], dtype=np.float32)
            payload[pfx + "delta_scale"] = delta
        out_p = tmp / f"{name}.npz"
        np.savez(out_p, **payload)
        return out_p

    # Hook 1: Probe-gated conditional Arm D (exact 6 Arm D heads gated by L34->L35, L42->L43, L45->L46 probes!)
    h_armD = _export_f2_hook(
        "mochi-sft2-armF2-probe-armD",
        {
            35: {1: 2.0},
            43: {0: 0.5},
            46: {0: 2.0, 1: 1.5, 2: 0.5, 3: 0.5},
        },
    )
    # Hook 2: Probe-gated conditional stronger L46 + global L35/L43 (zero collateral risk on normal tokens!)
    h_armF = _export_f2_hook(
        "mochi-sft2-armF2-probe-armF",
        {
            35: {0: 2.5, 1: 3.0, 2: 0.25, 3: 0.35},
            43: {0: 0.25, 3: 2.0},
            46: {0: 2.5, 1: 1.5, 2: 0.25, 3: 0.25},
        },
    )

    ofs, opfx = fs_factory.url_to_fs(args.out_prefix.rstrip("/"))
    ofs.put_file(str(h_armD), f"{opfx}/{h_armD.name}")
    ofs.put_file(str(h_armF), f"{opfx}/{h_armF.name}")
    # Also publish directly to the canonical hooks/ prefix read by vllm_server.py
    hfs, hpfx = fs_factory.url_to_fs("s3://marin-us-east-08a/marin/experiments/mochi-loop-v2/hooks")
    hfs.put_file(str(h_armD), f"{hpfx}/{h_armD.name}")
    hfs.put_file(str(h_armF), f"{hpfx}/{h_armF.name}")

    full_rep = {
        "elapsed_sec": round(time.monotonic() - t0, 1),
        "target_fpr": args.target_fpr,
        "sharpness": args.sharpness,
        "hooks_s3": [f"{args.out_prefix.rstrip('/')}/{h_armD.name}", f"{args.out_prefix.rstrip('/')}/{h_armF.name}"],
        "probes": probe_report,
    }
    rep_bytes = json.dumps(full_rep, indent=2).encode("utf-8")
    with ofs.open(f"{opfx}/f2_probe_report.json", "wb") as f:
        f.write(rep_bytes)

    print("F2_PROBE_REPORT_BEGIN")
    print(rep_bytes.decode("utf-8"))
    print("F2_PROBE_REPORT_END")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
