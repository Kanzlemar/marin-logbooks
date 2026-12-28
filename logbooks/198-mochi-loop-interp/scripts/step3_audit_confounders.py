# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0
"""Quick Step 3 confounder audit & candidate-list dump.

Checks:
1. Pre-onset probe generalization when restricted strictly to traces where the
   window precedes the first prototype block [onset - P, onset):
   - pre_far (all pairs): checks topic/length leakage baseline
   - pre_256 restricted to P <= 128 (so [onset-256, onset-128) is 100% before prototype!)
   - pre_256 restricted to P <= 64
   - pre_128 restricted to P <= 64
   - also checks next_entropy / next_logprob in those strictly pre-prototype subsets!
2. Dumps top 25 ultra-specific experts (ctrl_inloop_freq < 0.025, enrichment >= 10x)
   and top 20 active copying heads (out_norm >= 0.4) from step3_report.json.
"""

from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import rigging.filesystem.factory as fs_factory

sys.path.insert(0, str(Path(__file__).resolve().parent))
from step3_analyze import (
    W_IN_LOOP,
    W_ONSET,
    W_PRE_64,
    W_PRE_128,
    W_PRE_256,
    W_PRE_FAR,
    _auroc,
    _bootstrap_auroc_ci,
    _fit_ridge_logistic,
    _predict_probe,
    _select_lambda_group_cv,
)


def _read_s3_bytes(uri: str) -> bytes:
    fs, path = fs_factory.url_to_fs(uri)
    with fs.open(path, "rb") as f:
        return f.read()


def main() -> int:
    act_prefix = "s3://marin-us-east-08a/marin/experiments/mochi-loop-interp/activations/v2"
    ana_prefix = "s3://marin-us-east-08a/marin/experiments/mochi-loop-interp/analysis/v2"

    tmp = Path("/tmp/step3_audit")
    tmp.mkdir(parents=True, exist_ok=True)
    meta = json.loads(_read_s3_bytes(f"{act_prefix}/meta.json").decode("utf-8"))
    report = json.loads(_read_s3_bytes(f"{ana_prefix}/step3_report.json").decode("utf-8"))

    ar_p = tmp / "ar.npz"
    res_p = tmp / "res.npz"
    ar_p.write_bytes(_read_s3_bytes(f"{act_prefix}/attn_and_router_v1.npz"))
    res_p.write_bytes(_read_s3_bytes(f"{act_prefix}/residuals_v1.npz"))
    ar = np.load(ar_p)
    res_npz = np.load(res_p)

    next_lp = ar["next_logprob"].astype(np.float64)
    next_ent = ar["next_entropy"].astype(np.float64)
    residual_layers = res_npz["residual_layers"].tolist()
    residuals = res_npz["residuals"].astype(np.float32)

    traces = meta["traces"]
    by_pair: dict[str, dict[str, int]] = defaultdict(dict)
    for slot, rec in enumerate(traces):
        if rec["role"] in ("strict_loop", "non_loop_control"):
            by_pair[rec["pair_id"]][rec["role"]] = slot

    pairs = []
    for pid, d in sorted(by_pair.items()):
        if "strict_loop" in d and "non_loop_control" in d:
            pairs.append((d["strict_loop"], d["non_loop_control"], traces[d["strict_loop"]]))

    s_idx = np.asarray([p[0] for p in pairs], dtype=np.int64)
    c_idx = np.asarray([p[1] for p in pairs], dtype=np.int64)
    splits = np.asarray([p[2]["split"] for p in pairs])
    benches = np.asarray([p[2]["benchmark"] for p in pairs])
    periods = np.asarray([int(p[2]["period"]) for p in pairs], dtype=np.int64)
    tr_mask = splits == "train"
    va_mask = splits == "val"

    lambdas = (1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0)

    def eval_probe(window_idx: int, pair_filter: np.ndarray | None, train_all: bool = True) -> dict[str, Any]:
        # Train on either all train pairs or filtered train pairs; evaluate on filtered val pairs
        tr_sel = tr_mask if train_all else (tr_mask & pair_filter)
        va_sel = va_mask if pair_filter is None else (va_mask & pair_filter)
        n_tr = int(tr_sel.sum())
        n_va = int(va_sel.sum())
        best = None
        all_layers = []
        y_tr = np.concatenate([np.ones(n_tr), np.zeros(n_tr)])
        y_va = np.concatenate([np.ones(n_va), np.zeros(n_va)])
        g_tr = list(benches[tr_sel]) + list(benches[tr_sel])
        for li, L in enumerate(residual_layers):
            X_tr = np.concatenate([residuals[s_idx[tr_sel], window_idx, li], residuals[c_idx[tr_sel], window_idx, li]], axis=0)
            X_va = np.concatenate([residuals[s_idx[va_sel], window_idx, li], residuals[c_idx[va_sel], window_idx, li]], axis=0)
            lam = 1.0
            w, b, mu, sd = _fit_ridge_logistic(X_tr, y_tr, lam)
            va_scores = _predict_probe(X_va, w, b, mu, sd)
            va_auc = _auroc(y_va, va_scores)
            ci = _bootstrap_auroc_ci(y_va, va_scores, n_boot=500, seed=42)
            s_sc = va_scores[:n_va]
            c_sc = va_scores[n_va:]
            paired_acc = float((s_sc > c_sc).mean()) if n_va > 0 else float("nan")
            rec = {
                "layer": int(L),
                "val_auc": round(va_auc, 4),
                "ci95": [round(ci[0], 4), round(ci[1], 4)],
                "paired_acc": round(paired_acc, 4),
                "n_val_pairs": n_va,
                "n_train_pairs": n_tr,
            }
            all_layers.append(rec)
            if best is None or va_auc > best["val_auc"]:
                best = rec
        # Also entropy-only baseline AUC on the exact same val slice!
        ent_s = -next_ent[s_idx[va_sel], window_idx]
        ent_c = -next_ent[c_idx[va_sel], window_idx]
        ent_auc = _auroc(y_va, np.concatenate([ent_s, ent_c]))
        return {
            "best_layer": best,
            "layer0_auc": all_layers[0]["val_auc"],
            "layer31_auc": next(r["val_auc"] for r in all_layers if r["layer"] == 31),
            "layer43_auc": next(r["val_auc"] for r in all_layers if r["layer"] == 43),
            "neg_entropy_only_val_auc": round(ent_auc, 4),
            "strict_ent_mean": round(float(next_ent[s_idx[va_sel], window_idx].mean()), 4),
            "ctrl_ent_mean": round(float(next_ent[c_idx[va_sel], window_idx].mean()), 4),
            "strict_lp_mean": round(float(next_lp[s_idx[va_sel], window_idx].mean()), 4),
            "ctrl_lp_mean": round(float(next_lp[c_idx[va_sel], window_idx].mean()), 4),
        }

    # Note: pre_256 = [onset-256, onset-128), pre_128 = [onset-128, onset-64), pre_64 = [onset-64, onset)
    # Prototype block is [onset - P, onset).
    # So pre_256 is 100% strictly BEFORE prototype iff P <= 128!
    # pre_128 is 100% strictly BEFORE prototype iff P <= 64!
    # pre_64 always overlaps prototype when P >= 64 (strictly before only for P == 0, never).
    # Also check P > 128 vs P <= 128 for pre_256!
    probe_audit = {
        "pre_far_all": eval_probe(W_PRE_FAR, None, train_all=True),
        "pre_256_all": eval_probe(W_PRE_256, None, train_all=True),
        "pre_256_strictly_pre_prototype_P_le_128_trainAll": eval_probe(W_PRE_256, periods <= 128, train_all=True),
        "pre_256_strictly_pre_prototype_P_le_128_trainFiltered": eval_probe(W_PRE_256, periods <= 128, train_all=False),
        "pre_256_inside_prototype_P_gt_128_trainAll": eval_probe(W_PRE_256, periods > 128, train_all=True),
        "pre_128_strictly_pre_prototype_P_le_64_trainAll": eval_probe(W_PRE_128, periods <= 64, train_all=True),
        "pre_128_inside_prototype_P_gt_64_trainAll": eval_probe(W_PRE_128, periods > 64, train_all=True),
        "pre_64_P_le_16_mostly_pre_prototype_trainAll": eval_probe(W_PRE_64, periods <= 16, train_all=True),
        "onset_1st_all": eval_probe(W_ONSET, None, train_all=True),
        "in_loop_all": eval_probe(W_IN_LOOP, None, train_all=True),
    }

    # Top active heads & top ultra-specific experts from step3_report.json
    heads_by_id = {}
    for key in ("top_heads_copy", "top_heads_effective", "top_heads_global_p_gt_2048", "top_heads_onset"):
        for h in report.get(key, []):
            heads_by_id[(h["layer"], h["head"])] = h
    heads_all = list(heads_by_id.values())

    exp_by_id = {}
    for key in ("top_experts_tstat", "top_experts_did_freq"):
        for e in report.get(key, []):
            exp_by_id[(e["layer"], e["expert"])] = e
    experts_all = list(exp_by_id.values())

    active_heads_eff = sorted(
        [h for h in heads_all if h["strict_inloop_out_norm"] >= 0.4 and h["did_copy_inloop"] >= 0.08],
        key=lambda r: r["eff_copy_score"],
        reverse=True,
    )[:20]

    active_global_gt2048 = sorted(
        [h for h in heads_all if h["is_global"] and h["strict_inloop_out_norm"] >= 0.4 and h["did_copy_p_gt_2048"] >= 0.08],
        key=lambda r: r["did_copy_p_gt_2048"],
        reverse=True,
    )[:15]

    gated_off_heads = sorted(
        [h for h in heads_all if h["did_copy_inloop"] >= 0.15 and h["strict_inloop_out_norm"] < 0.1],
        key=lambda r: r["did_copy_inloop"],
        reverse=True,
    )[:15]

    ultra_experts = sorted(
        [e for e in experts_all if e["ctrl_inloop_freq"] < 0.025 and e["enrichment_ratio"] >= 10.0],
        key=lambda r: r["t_stat"],
        reverse=True,
    )[:25]

    out = {
        "probe_confounder_audit": probe_audit,
        "top20_active_heads_by_eff": [
            {
                "id": f"L{h['layer']:02d}H{h['head']:02d}",
                "glob": h["is_global"],
                "did_copy": h["did_copy_inloop"],
                "p_gt_2k": h["did_copy_p_gt_2048"],
                "gate": h["strict_inloop_gate"],
                "dgate": h["did_gate_inloop"],
                "out_norm": h["strict_inloop_out_norm"],
                "eff": h["eff_copy_score"],
                "t": h["t_stat"],
                "benches": h["benches_positive"],
            }
            for h in active_heads_eff
        ],
        "top15_active_global_gt2048": [
            {
                "id": f"L{h['layer']:02d}H{h['head']:02d}",
                "did_copy": h["did_copy_inloop"],
                "p_gt_2k": h["did_copy_p_gt_2048"],
                "gate": h["strict_inloop_gate"],
                "out_norm": h["strict_inloop_out_norm"],
                "eff": h["eff_copy_score"],
                "t": h["t_stat"],
            }
            for h in active_global_gt2048
        ],
        "gated_off_induction_heads": [
            {
                "id": f"L{h['layer']:02d}H{h['head']:02d}",
                "glob": h["is_global"],
                "did_copy": h["did_copy_inloop"],
                "gate": h["strict_inloop_gate"],
                "out_norm": h["strict_inloop_out_norm"],
            }
            for h in gated_off_heads
        ],
        "top25_ultra_specific_experts": [
            {
                "id": f"L{e['layer']:02d}E{e['expert']:03d}",
                "glob": e["is_global"],
                "did_freq": e["did_freq_inloop"],
                "did_onset": e["did_freq_onset"],
                "strict": e["strict_inloop_freq"],
                "ctrl": e["ctrl_inloop_freq"],
                "ramb": e["rambling_inloop_freq"],
                "enrich": e["enrichment_ratio"],
                "t": e["t_stat"],
                "benches": e["benches_positive"],
            }
            for e in ultra_experts
        ],
    }

    print("STEP3_AUDIT_JSON_BEGIN")
    print(json.dumps(out, indent=2))
    print("STEP3_AUDIT_JSON_END")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
