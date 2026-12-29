# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0
"""Train a TopK Sparse Autoencoder (SAE) on Mochi SFT2 single-token residuals (Arm F1, #203).

Reads layer_{L}.npy [N_tokens, 6144] fp16 and token_meta.npz from S3.
Trains strictly on split_id == 0 (10 train benchmarks: strict + control + rambling),
never touching split_id == 1 (3 held-out val benchmarks: gpqa-diamond, ifbench, imo-proofbench).

Records:
  - Dictionary size (d_sae), sparsity (k_sparse, mean L0), reconstruction MSE, R^2 (explained var),
    cosine similarity, dead-feature fraction
  - Top loop-separating features selected on train benchmarks (onset_1st & in_loop vs controls,
    and P>2048 subset for global layers), evaluated strictly on held-out val benchmarks (AUC,
    strict fire rate, control fire rate, rambling fire rate, 99th-pct control threshold)
  - Ready-to-use JumpReLU hook slice (top-K loop features) saved to S3.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import rigging.filesystem.factory as fs_factory
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy import stats

DEFAULT_ACT_PREFIX = "s3://marin-us-east-08a/marin/experiments/mochi-loop-v2/f1_activations/v1"
DEFAULT_OUT_PREFIX = "s3://marin-us-east-08a/marin/experiments/mochi-loop-v2/f1_sae"


class TopKSAE(nn.Module):
    def __init__(self, d_in: int, d_sae: int, k_sparse: int) -> None:
        super().__init__()
        self.d_in = d_in
        self.d_sae = d_sae
        self.k_sparse = k_sparse
        self.b_dec = nn.Parameter(torch.zeros(d_in))
        self.w_enc = nn.Parameter(torch.empty(d_sae, d_in))
        self.b_enc = nn.Parameter(torch.zeros(d_sae))
        self.w_dec = nn.Parameter(torch.empty(d_in, d_sae))
        nn.init.kaiming_uniform_(self.w_dec, a=math.sqrt(5))
        with torch.no_grad():
            self.w_dec.data = F.normalize(self.w_dec.data, dim=0)
            self.w_enc.data.copy_(self.w_dec.data.T)

    @torch.no_grad()
    def normalize_decoder(self) -> None:
        self.w_dec.data = F.normalize(self.w_dec.data, dim=0)

    def encode_pre(self, x: torch.Tensor) -> torch.Tensor:
        return F.linear(x - self.b_dec, self.w_enc, self.b_enc)

    def forward(
        self, x: torch.Tensor, dead_mask: torch.Tensor | None = None, aux_k: int = 256
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        pre = self.encode_pre(x)
        pre_pos = F.relu(pre)
        top_vals, top_idx = torch.topk(pre_pos, k=self.k_sparse, dim=-1)
        z = torch.zeros_like(pre_pos)
        z.scatter_(-1, top_idx, top_vals)
        x_hat = F.linear(z, self.w_dec) + self.b_dec

        mse = (x - x_hat).pow(2).mean()
        aux_loss = torch.zeros((), device=x.device, dtype=x.dtype)
        if dead_mask is not None and bool(dead_mask.any()):
            res = (x - x_hat).detach()
            dead_pre = pre_pos * dead_mask.to(pre_pos.dtype)
            k_eff = min(aux_k, int(dead_mask.sum().item()))
            if k_eff > 0:
                av, ai = torch.topk(dead_pre, k=k_eff, dim=-1)
                za = torch.zeros_like(pre_pos)
                za.scatter_(-1, ai, av)
                res_hat = F.linear(za, self.w_dec)
                aux_loss = (res - res_hat).pow(2).mean()
        return x_hat, z, mse, aux_loss


def _auroc_vec(y_true: np.ndarray, scores: np.ndarray) -> np.ndarray:
    """Fast vectorized ROC-AUC across columns [N, F] via rankdata."""
    y = y_true.astype(bool)
    n_pos = int(y.sum())
    n_neg = int((~y).sum())
    if n_pos == 0 or n_neg == 0:
        return np.full(scores.shape[1], np.nan)
    ranks = np.apply_along_axis(stats.rankdata, 0, scores)
    u = ranks[y].sum(axis=0) - n_pos * (n_pos + 1) / 2.0
    return u / (n_pos * n_neg)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--act-prefix", default=DEFAULT_ACT_PREFIX)
    parser.add_argument("--out-prefix", default=DEFAULT_OUT_PREFIX)
    parser.add_argument("--layer", type=int, required=True)
    parser.add_argument("--d-sae", type=int, default=4096)
    parser.add_argument("--k-sparse", type=int, default=64)
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=2048)
    parser.add_argument("--lr", type=float, default=4e-4)
    parser.add_argument("--aux-coeff", type=float, default=0.03)
    parser.add_argument("--top-k-export", type=int, default=32)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    t0 = time.monotonic()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    tmp = Path(f"/tmp/f1_sae_L{args.layer}_d{args.d_sae}")
    tmp.mkdir(parents=True, exist_ok=True)
    fs, apfx = fs_factory.url_to_fs(args.act_prefix.rstrip("/"))
    meta_p = tmp / "token_meta.npz"
    lay_p = tmp / f"layer_{args.layer:02d}.npy"
    fs.get_file(f"{apfx}/token_meta.npz", str(meta_p))
    fs.get_file(f"{apfx}/layer_{args.layer:02d}.npy", str(lay_p))

    meta = np.load(meta_p)
    role_id = meta["role_id"]  # 0=ctrl, 1=strict, 2=rambling
    split_id = meta["split_id"]  # 0=train, 1=val
    win_id = meta["win_id"]  # 0=pre_far, 1=pre_256, 2=pre_128, 3=pre_64, 4=onset_1st, 5=in_loop, 6=uniform_bg
    period = meta["period"]

    X_np = np.load(lay_p)  # [N, 6144] fp16
    n_tok, d_in = X_np.shape
    tr_mask = split_id == 0
    va_mask = split_id == 1

    # Standardize RMS scale so lr/aux hyperparameters are layer-invariant, then fold scale back into weights at export
    X_tr_t = torch.from_numpy(X_np[tr_mask].astype(np.float32)).to(device)
    X_va_t = torch.from_numpy(X_np[va_mask].astype(np.float32)).to(device)
    rms_scale = float(X_tr_t.pow(2).mean().sqrt().item())
    X_tr_t = X_tr_t / rms_scale
    X_va_t = X_va_t / rms_scale
    mean_tr = X_tr_t.mean(dim=0)

    print(
        f"[f1_sae] L{args.layer} d_sae={args.d_sae} k={args.k_sparse} device={device} "
        f"train={X_tr_t.shape[0]} val={X_va_t.shape[0]} rms_scale={rms_scale:.4f}",
        flush=True,
    )

    sae = TopKSAE(d_in, args.d_sae, args.k_sparse).to(device)
    with torch.no_grad():
        sae.b_dec.copy_(mean_tr)

    opt = torch.optim.Adam(sae.parameters(), lr=args.lr, betas=(0.9, 0.999))
    n_tr = X_tr_t.shape[0]
    steps_per_epoch = math.ceil(n_tr / args.batch_size)
    total_steps = args.epochs * steps_per_epoch
    last_fired = torch.zeros(args.d_sae, device=device, dtype=torch.long)
    step = 0

    for ep in range(args.epochs):
        perm = torch.randperm(n_tr, device=device)
        ep_mse = 0.0
        n_b = 0
        for s in range(0, n_tr, args.batch_size):
            step += 1
            # Linear warmup 5%, cosine decay
            if step < max(1, int(0.05 * total_steps)):
                lr_now = args.lr * (step / max(1, int(0.05 * total_steps)))
            else:
                prog = (step - 0.05 * total_steps) / max(1.0, 0.95 * total_steps)
                lr_now = args.lr * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))
            for pg in opt.param_groups:
                pg["lr"] = lr_now

            xb = X_tr_t[perm[s : s + args.batch_size]]
            dead_mask = (step - last_fired) > max(100, steps_per_epoch)
            _, z, mse, aux = sae(xb, dead_mask=dead_mask if ep >= 1 else None)
            loss = mse + args.aux_coeff * aux
            opt.zero_grad(set_to_none=True)
            loss.backward()
            # Remove gradient component parallel to decoder columns
            if sae.w_dec.grad is not None:
                proj = (sae.w_dec.grad * sae.w_dec.data).sum(dim=0, keepdim=True)
                sae.w_dec.grad.sub_(proj * sae.w_dec.data)
            opt.step()
            sae.normalize_decoder()
            with torch.no_grad():
                fired = (z > 0).any(dim=0)
                last_fired[fired] = step
            ep_mse += float(mse.item())
            n_b += 1

        if (ep + 1) % 3 == 0 or ep == args.epochs - 1:
            with torch.no_grad():
                val_mses = []
                val_cos = []
                val_l0 = []
                val_var_num = 0.0
                val_var_den = float(((X_va_t - X_va_t.mean(dim=0)) ** 2).sum().item())
                val_fired = torch.zeros(args.d_sae, device=device, dtype=torch.bool)
                for s in range(0, X_va_t.shape[0], 4096):
                    xb = X_va_t[s : s + 4096]
                    xh, z, mse_v, _ = sae(xb)
                    val_mses.append(float(mse_v.item()) * xb.shape[0])
                    val_var_num += float(((xb - xh) ** 2).sum().item())
                    val_cos.append(float(F.cosine_similarity(xb, xh, dim=-1).mean().item()) * xb.shape[0])
                    val_l0.append(float((z > 0).float().sum(dim=-1).mean().item()) * xb.shape[0])
                    val_fired |= (z > 0).any(dim=0)
                va_mse = sum(val_mses) / X_va_t.shape[0]
                va_r2 = 1.0 - val_var_num / max(val_var_den, 1e-12)
                va_cos = sum(val_cos) / X_va_t.shape[0]
                va_l0 = sum(val_l0) / X_va_t.shape[0]
                dead_frac = 1.0 - float(val_fired.float().mean().item())
                print(
                    f"[f1_sae] ep {ep + 1:2d}/{args.epochs} tr_mse={ep_mse / n_b:.5f} "
                    f"va_mse={va_mse:.5f} va_R2={va_r2:.4f} va_cos={va_cos:.4f} L0={va_l0:.1f} dead={dead_frac:.3f}",
                    flush=True,
                )

    # Feature ranking strictly on TRAIN benchmarks (split_id == 0), then evaluated on HELD-OUT VAL (split_id == 1)
    @torch.no_grad()
    def _encode_subset(X_sub: torch.Tensor) -> np.ndarray:
        outs = []
        for s in range(0, X_sub.shape[0], 4096):
            xb = X_sub[s : s + 4096]
            _, z, _, _ = sae(xb)
            outs.append(z.cpu().numpy().astype(np.float32))
        return np.concatenate(outs, axis=0)

    Z_tr = _encode_subset(X_tr_t)  # [N_tr, d_sae]
    Z_va = _encode_subset(X_va_t)  # [N_va, d_sae]

    tr_role, tr_win, tr_per = role_id[tr_mask], win_id[tr_mask], period[tr_mask]
    va_role, va_win, va_per = role_id[va_mask], win_id[va_mask], period[va_mask]

    # Positive class: strict_loop tokens in pre_64 / onset_1st / in_loop (win_id in {3, 4, 5})
    # Negative class: non_loop_control tokens (role_id == 0, all windows)
    tr_pos = (tr_role == 1) & np.isin(tr_win, [3, 4, 5])
    tr_onset = (tr_role == 1) & np.isin(tr_win, [2, 3, 4])
    tr_inloop = (tr_role == 1) & (tr_win == 5)
    tr_gt2k = (tr_role == 1) & np.isin(tr_win, [4, 5]) & (tr_per > 2048)
    tr_ctrl = tr_role == 0
    tr_ramb = tr_role == 2

    va_pos = (va_role == 1) & np.isin(va_win, [3, 4, 5])
    va_pre = (va_role == 1) & np.isin(va_win, [1, 2, 3])
    va_onset = (va_role == 1) & (va_win == 4)
    va_inloop = (va_role == 1) & (va_win == 5)
    va_gt2k = (va_role == 1) & np.isin(va_win, [4, 5]) & (va_per > 2048)
    va_ctrl = va_role == 0

    mu_pos_tr = Z_tr[tr_pos].mean(axis=0)
    mu_ctrl_tr = Z_tr[tr_ctrl].mean(axis=0)
    sd_tr = np.sqrt(0.5 * (Z_tr[tr_pos].var(axis=0) + Z_tr[tr_ctrl].var(axis=0)) + 1e-8)
    cohen_d_tr = (mu_pos_tr - mu_ctrl_tr) / sd_tr

    mu_gt2k_tr = Z_tr[tr_gt2k].mean(axis=0) if tr_gt2k.any() else np.zeros(args.d_sae)
    cohen_d_gt2k_tr = (mu_gt2k_tr - mu_ctrl_tr) / sd_tr

    fire_pos_tr = (Z_tr[tr_pos] > 0).mean(axis=0)
    fire_ctrl_tr = (Z_tr[tr_ctrl] > 0).mean(axis=0)
    fire_onset_tr = (Z_tr[tr_onset] > 0).mean(axis=0)

    # Select top 80 candidate loop-promoting features on TRAIN ONLY for exact AUC evaluation on train & held-out val
    cand_top = np.argsort(-cohen_d_tr)[:60].tolist()
    cand_gt2k = np.argsort(-cohen_d_gt2k_tr)[:25].tolist()
    cand_neg = np.argsort(cohen_d_tr)[:15].tolist()  # anti-loop / control-specific features!
    cand_ids = sorted(set(cand_top + cand_gt2k + cand_neg))

    tr_eval_m = tr_pos | tr_ctrl
    va_eval_m = va_pos | va_ctrl
    y_tr_bin = tr_pos[tr_eval_m].astype(np.int32)
    y_va_bin = va_pos[va_eval_m].astype(np.int32)

    tr_aucs = _auroc_vec(y_tr_bin, Z_tr[tr_eval_m][:, cand_ids])
    va_aucs = _auroc_vec(y_va_bin, Z_va[va_eval_m][:, cand_ids])

    va_pre_m = va_pre | va_ctrl
    va_pre_aucs = _auroc_vec(va_pre[va_pre_m].astype(np.int32), Z_va[va_pre_m][:, cand_ids])

    va_gt2k_m = va_gt2k | va_ctrl
    va_gt2k_aucs = (
        _auroc_vec(va_gt2k[va_gt2k_m].astype(np.int32), Z_va[va_gt2k_m][:, cand_ids])
        if va_gt2k.any()
        else np.full(len(cand_ids), np.nan)
    )

    feat_rows: list[dict[str, Any]] = []
    for idx_c, fid in enumerate(cand_ids):
        p99_ctrl = float(np.percentile(Z_tr[tr_ctrl, fid], 99.0))
        p95_ctrl = float(np.percentile(Z_tr[tr_ctrl, fid], 95.0))
        feat_rows.append(
            {
                "feature": int(fid),
                "cohen_d_tr": round(float(cohen_d_tr[fid]), 3),
                "cohen_d_gt2k_tr": round(float(cohen_d_gt2k_tr[fid]), 3),
                "tr_auc": round(float(tr_aucs[idx_c]), 4),
                "va_auc": round(float(va_aucs[idx_c]), 4),
                "va_pre_auc": round(float(va_pre_aucs[idx_c]), 4),
                "va_gt2k_auc": round(float(va_gt2k_aucs[idx_c]), 4) if not np.isnan(va_gt2k_aucs[idx_c]) else None,
                "fire_pos_tr": round(float(fire_pos_tr[fid]), 4),
                "fire_onset_tr": round(float(fire_onset_tr[fid]), 4),
                "fire_ctrl_tr": round(float(fire_ctrl_tr[fid]), 4),
                "fire_ramb_tr": round(float((Z_tr[tr_ramb, fid] > 0).mean()), 4) if tr_ramb.any() else None,
                "fire_pos_va": round(float((Z_va[va_pos, fid] > 0).mean()), 4),
                "fire_onset_va": round(float((Z_va[va_onset, fid] > 0).mean()), 4),
                "fire_inloop_va": round(float((Z_va[va_inloop, fid] > 0).mean()), 4),
                "fire_ctrl_va": round(float((Z_va[va_ctrl, fid] > 0).mean()), 4),
                "mu_pos_tr": round(float(mu_pos_tr[fid] * rms_scale), 4),
                "mu_ctrl_tr": round(float(mu_ctrl_tr[fid] * rms_scale), 4),
                "thresh_p95_ctrl": round(p95_ctrl * rms_scale, 4),
                "thresh_p99_ctrl": round(p99_ctrl * rms_scale, 4),
            }
        )

    # Train-selected top loop-promoting features (positive Cohen's d & low ctrl fire rate)
    top_loop_feats = sorted(
        [r for r in feat_rows if r["cohen_d_tr"] > 0.3],
        key=lambda r: -r["cohen_d_tr"],
    )[: args.top_k_export]
    top_anti_feats = sorted([r for r in feat_rows if r["cohen_d_tr"] < -0.3], key=lambda r: r["cohen_d_tr"])[:10]

    # Fold rms_scale back into raw-residual space so runtime hook needs zero scaling constants:
    # x_norm = x / s; z_norm = relu((x/s - b_dec) @ W_enc^T + b_enc)
    # x_hat = s * (z_norm @ W_dec^T + b_dec) = (z_norm * s) @ W_dec^T + (s * b_dec)
    # If we set b_dec_raw = s * b_dec, b_enc_raw = s * b_enc, w_enc_raw = w_enc, w_dec_raw = w_dec:
    # then z_raw = relu((x - b_dec_raw) @ w_enc_raw^T + b_enc_raw) = s * z_norm!
    # and z_raw @ w_dec_raw^T + b_dec_raw == x_hat EXACTLY!
    w_enc_raw = sae.w_enc.detach().cpu().numpy().astype(np.float32)
    b_enc_raw = (sae.b_enc.detach().cpu().numpy() * rms_scale).astype(np.float32)
    w_dec_raw = sae.w_dec.detach().cpu().numpy().astype(np.float32)
    b_dec_raw = (sae.b_dec.detach().cpu().numpy() * rms_scale).astype(np.float32)

    sel_idx = np.asarray([r["feature"] for r in top_loop_feats], dtype=np.int64)
    sel_thresh_p95 = np.asarray([r["thresh_p95_ctrl"] for r in top_loop_feats], dtype=np.float32)
    sel_thresh_p99 = np.asarray([r["thresh_p99_ctrl"] for r in top_loop_feats], dtype=np.float32)

    tag = f"L{args.layer:02d}_d{args.d_sae}_k{args.k_sparse}"
    ofs, opfx = fs_factory.url_to_fs(args.out_prefix.rstrip("/"))
    # Save compact top-K hook slice + full SAE weights to S3
    hook_slice_path = tmp / f"{tag}_top{len(sel_idx)}_slice.npz"
    np.savez(
        hook_slice_path,
        layer=np.int32(args.layer),
        feature_ids=sel_idx.astype(np.int32),
        w_enc=w_enc_raw[sel_idx],  # [K, 6144]
        b_enc=b_enc_raw[sel_idx],  # [K]
        w_dec=w_dec_raw[:, sel_idx],  # [6144, K]
        b_dec=b_dec_raw,  # [6144]
        thresh_p95=sel_thresh_p95,  # [K]
        thresh_p99=sel_thresh_p99,  # [K]
    )
    ofs.put_file(str(hook_slice_path), f"{opfx}/{tag}_top{len(sel_idx)}_slice.npz")

    sae_path = tmp / f"{tag}_sae.npz"
    np.savez(
        sae_path,
        w_enc=w_enc_raw.astype(np.float16),
        b_enc=b_enc_raw,
        w_dec=w_dec_raw.astype(np.float16),
        b_dec=b_dec_raw,
    )
    ofs.put_file(str(sae_path), f"{opfx}/{tag}_sae.npz")

    # Compute held-out generalization correlation of Cohen's d / AUC across candidates
    valid_c = [r for r in feat_rows if not np.isnan(r["tr_auc"]) and not np.isnan(r["va_auc"])]
    rho_tv = float(stats.spearmanr([r["tr_auc"] for r in valid_c], [r["va_auc"] for r in valid_c]).statistic)

    report = {
        "layer": args.layer,
        "d_sae": args.d_sae,
        "k_sparse": args.k_sparse,
        "epochs": args.epochs,
        "n_train_tokens": int(n_tr),
        "n_val_tokens": int(X_va_t.shape[0]),
        "rms_scale": round(rms_scale, 4),
        "val_mse": round(va_mse, 5),
        "val_r2_explained_var": round(va_r2, 4),
        "val_cosine_sim": round(va_cos, 4),
        "val_mean_l0": round(va_l0, 2),
        "val_dead_feature_frac": round(dead_frac, 4),
        "cand_train_val_auc_spearman": round(rho_tv, 4),
        "elapsed_sec": round(time.monotonic() - t0, 1),
        "top_loop_features": top_loop_feats[:20],
        "top_anti_loop_features": top_anti_feats,
    }
    report_bytes = json.dumps(report, indent=2).encode("utf-8")
    with ofs.open(f"{opfx}/{tag}_report.json", "wb") as f:
        f.write(report_bytes)

    print("F1_SAE_REPORT_BEGIN")
    print(report_bytes.decode("utf-8"))
    print("F1_SAE_REPORT_END")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
