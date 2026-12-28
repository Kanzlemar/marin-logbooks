# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0
"""Check </think> / end-of-response confounder on Step 3 residual probes.

Tests 3 confounder-free probe setups using existing Step 2 residuals + trace_set.jsonl.gz:
1. Check how often non_loop_control has already emitted </think> before pre_256 / onset_1st.
2. Strict vs Control restricted ONLY to pairs where BOTH strict and control are still
   inside <think> throughout [0, onset_abs + 256) (zero </think> confounder!).
3. Within-strict temporal probe (strict pre_256 / onset_1st / in_loop vs strict pre_far,
   both strictly inside <think> of the SAME strict-loop traces!).
4. Strict vs Rambling probe (both stuck inside <think> to length cap).
"""

from __future__ import annotations

import gzip
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import rigging.filesystem.factory as fs_factory
from transformers import AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
from step1_build_trace_set import MOCHI_SFT2_HF_S3, _download_tokenizer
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
)


def _read_s3_bytes(uri: str) -> bytes:
    fs, path = fs_factory.url_to_fs(uri)
    with fs.open(path, "rb") as f:
        return f.read()


def main() -> int:
    act_prefix = "s3://marin-us-east-08a/marin/experiments/mochi-loop-interp/activations/v2"
    trace_s3 = "s3://marin-us-east-08a/marin/experiments/mochi-loop-interp/traces/v2/trace_set.jsonl.gz"

    tmp = Path("/tmp/think_check")
    tmp.mkdir(parents=True, exist_ok=True)
    tok = _download_tokenizer(MOCHI_SFT2_HF_S3, tmp / "tok")
    think_close_ids = set(tok.encode("</think>", add_special_tokens=False))
    # Also check exact single special token id if present
    vocab_id = tok.convert_tokens_to_ids("</think>")
    if isinstance(vocab_id, int) and vocab_id >= 0:
        think_close_ids.add(vocab_id)

    meta = json.loads(_read_s3_bytes(f"{act_prefix}/meta.json").decode("utf-8"))
    res_p = tmp / "res.npz"
    res_p.write_bytes(_read_s3_bytes(f"{act_prefix}/residuals_v1.npz"))
    res_npz = np.load(res_p)
    residual_layers = res_npz["residual_layers"].tolist()
    residuals = res_npz["residuals"].astype(np.float32)

    # Load trace_set to locate </think> position in each trace
    raw_traces = [
        json.loads(line)
        for line in gzip.decompress(_read_s3_bytes(trace_s3)).decode("utf-8").splitlines()
        if line.strip()
    ]
    by_uid = {r["uid"]: r for r in raw_traces}

    traces = meta["traces"]
    think_close_pos: list[int] = []
    for rec in traces:
        full = by_uid[rec["uid"]]
        toks = full["eval_token_ids"]
        p_len = int(rec["prompt_len"])
        pos = -1
        for i in range(p_len, len(toks)):
            if toks[i] in think_close_ids:
                pos = i
                break
        think_close_pos.append(pos)

    by_pair: dict[str, dict[str, int]] = defaultdict(dict)
    ramb_slots: list[int] = []
    for slot, rec in enumerate(traces):
        if rec["role"] in ("strict_loop", "non_loop_control"):
            by_pair[rec["pair_id"]][rec["role"]] = slot
        elif rec["role"] == "rambling_loop":
            ramb_slots.append(slot)

    pairs = []
    for pid, d in sorted(by_pair.items()):
        if "strict_loop" in d and "non_loop_control" in d:
            pairs.append((d["strict_loop"], d["non_loop_control"], traces[d["strict_loop"]], traces[d["non_loop_control"]]))

    s_idx = np.asarray([p[0] for p in pairs])
    c_idx = np.asarray([p[1] for p in pairs])
    splits = np.asarray([p[2]["split"] for p in pairs])
    periods = np.asarray([int(p[2]["period"]) for p in pairs])
    tr_m = splits == "train"
    va_m = splits == "val"

    # Check whether </think> occurred before pre_256 (onset_abs - 128) or before onset_abs
    s_closed_before_pre256 = np.asarray([
        0 <= think_close_pos[p[0]] < int(p[2]["onset_abs"]) - 128 for p in pairs
    ])
    c_closed_before_pre256 = np.asarray([
        0 <= think_close_pos[p[1]] < int(p[3]["onset_abs"]) - 128 for p in pairs
    ])
    s_closed_before_onset = np.asarray([
        0 <= think_close_pos[p[0]] < int(p[2]["onset_abs"]) for p in pairs
    ])
    c_closed_before_onset = np.asarray([
        0 <= think_close_pos[p[1]] < int(p[3]["onset_abs"]) for p in pairs
    ])
    c_closed_anywhere = np.asarray([think_close_pos[p[1]] >= 0 for p in pairs])
    s_closed_anywhere = np.asarray([think_close_pos[p[0]] >= 0 for p in pairs])

    both_in_think_pre256 = (~s_closed_before_pre256) & (~c_closed_before_pre256)
    both_in_think_onset = (~s_closed_before_onset) & (~c_closed_before_onset)

    def run_binary(X_tr, y_tr, X_va, y_va):
        best = None
        by_l = {}
        for li, L in enumerate(residual_layers):
            w, b, mu, sd = _fit_ridge_logistic(X_tr[:, li, :], y_tr, 1.0)
            sc = _predict_probe(X_va[:, li, :], w, b, mu, sd)
            auc = _auroc(y_va, sc)
            ci = _bootstrap_auroc_ci(y_va, sc, n_boot=500, seed=42)
            by_l[L] = round(auc, 4)
            if best is None or auc > best["val_auc"]:
                best = {"layer": int(L), "val_auc": round(auc, 4), "ci95": [round(ci[0], 4), round(ci[1], 4)]}
        return {"best": best, "L0": by_l[0], "L27": by_l[27], "L31": by_l[31], "L43": by_l[43], "L46": by_l[46]}

    # 1. Clean Strict vs Control (BOTH still inside <think>!)
    def pair_probe(w_idx, mask):
        tr = tr_m & mask
        va = va_m & mask
        X_tr = np.concatenate([residuals[s_idx[tr], w_idx], residuals[c_idx[tr], w_idx]], axis=0)
        y_tr = np.concatenate([np.ones(tr.sum()), np.zeros(tr.sum())])
        X_va = np.concatenate([residuals[s_idx[va], w_idx], residuals[c_idx[va], w_idx]], axis=0)
        y_va = np.concatenate([np.ones(va.sum()), np.zeros(va.sum())])
        out = run_binary(X_tr, y_tr, X_va, y_va)
        out["n_tr_pairs"] = int(tr.sum())
        out["n_va_pairs"] = int(va.sum())
        return out

    # 2. Within-strict temporal probe (window w vs pre_far on the SAME strict traces!)
    def within_strict_probe(w_idx, mask=None):
        tr = tr_m if mask is None else (tr_m & mask)
        va = va_m if mask is None else (va_m & mask)
        X_tr = np.concatenate([residuals[s_idx[tr], w_idx], residuals[s_idx[tr], W_PRE_FAR]], axis=0)
        y_tr = np.concatenate([np.ones(tr.sum()), np.zeros(tr.sum())])
        X_va = np.concatenate([residuals[s_idx[va], w_idx], residuals[s_idx[va], W_PRE_FAR]], axis=0)
        y_va = np.concatenate([np.ones(va.sum()), np.zeros(va.sum())])
        out = run_binary(X_tr, y_tr, X_va, y_va)
        out["n_tr"] = int(tr.sum())
        out["n_va"] = int(va.sum())
        return out

    # 3. Within-control temporal probe (negative control! Does ctrl pre_256 vs ctrl pre_far separate?)
    def within_ctrl_probe(w_idx, mask=None):
        tr = tr_m if mask is None else (tr_m & mask)
        va = va_m if mask is None else (va_m & mask)
        X_tr = np.concatenate([residuals[c_idx[tr], w_idx], residuals[c_idx[tr], W_PRE_FAR]], axis=0)
        y_tr = np.concatenate([np.ones(tr.sum()), np.zeros(tr.sum())])
        X_va = np.concatenate([residuals[c_idx[va], w_idx], residuals[c_idx[va], W_PRE_FAR]], axis=0)
        y_va = np.concatenate([np.ones(va.sum()), np.zeros(va.sum())])
        out = run_binary(X_tr, y_tr, X_va, y_va)
        out["n_tr"] = int(tr.sum())
        out["n_va"] = int(va.sum())
        return out

    # 4. Strict vs Rambling (both stuck in <think>!)
    # Split rambling 50/50 for train/val
    r_tr = np.asarray(ramb_slots[: len(ramb_slots) // 2])
    r_va = np.asarray(ramb_slots[len(ramb_slots) // 2 :])
    def strict_vs_ramb(w_idx):
        X_tr = np.concatenate([residuals[s_idx[tr_m], w_idx], residuals[r_tr, w_idx]], axis=0)
        y_tr = np.concatenate([np.ones(tr_m.sum()), np.zeros(len(r_tr))])
        X_va = np.concatenate([residuals[s_idx[va_m], w_idx], residuals[r_va, w_idx]], axis=0)
        y_va = np.concatenate([np.ones(va_m.sum()), np.zeros(len(r_va))])
        return run_binary(X_tr, y_tr, X_va, y_va)

    summary = {
        "think_close_token_ids": sorted(think_close_ids),
        "think_close_rates": {
            "strict_closed_anywhere": round(float(s_closed_anywhere.mean()), 4),
            "ctrl_closed_anywhere": round(float(c_closed_anywhere.mean()), 4),
            "strict_closed_before_pre256": round(float(s_closed_before_pre256.mean()), 4),
            "ctrl_closed_before_pre256": round(float(c_closed_before_pre256.mean()), 4),
            "strict_closed_before_onset": round(float(s_closed_before_onset.mean()), 4),
            "ctrl_closed_before_onset": round(float(c_closed_before_onset.mean()), 4),
            "n_both_in_think_pre256_tr_va": [int((tr_m & both_in_think_pre256).sum()), int((va_m & both_in_think_pre256).sum())],
            "n_both_in_think_onset_tr_va": [int((tr_m & both_in_think_onset).sum()), int((va_m & both_in_think_onset).sum())],
        },
        "strict_vs_ctrl_BOTH_IN_THINK": {
            "pre_far": pair_probe(W_PRE_FAR, both_in_think_onset),
            "pre_256": pair_probe(W_PRE_256, both_in_think_pre256),
            "pre_256_P_le_128": pair_probe(W_PRE_256, both_in_think_pre256 & (periods <= 128)),
            "pre_128": pair_probe(W_PRE_128, both_in_think_onset),
            "pre_64": pair_probe(W_PRE_64, both_in_think_onset),
            "onset_1st": pair_probe(W_ONSET, both_in_think_onset),
            "in_loop": pair_probe(W_IN_LOOP, both_in_think_onset),
        },
        "within_strict_vs_prefar": {
            "pre_256_all": within_strict_probe(W_PRE_256),
            "pre_256_P_le_128": within_strict_probe(W_PRE_256, periods <= 128),
            "pre_128_P_le_64": within_strict_probe(W_PRE_128, periods <= 64),
            "onset_1st": within_strict_probe(W_ONSET),
            "in_loop": within_strict_probe(W_IN_LOOP),
        },
        "within_ctrl_vs_prefar_NEGATIVE_CONTROL": {
            "pre_256_in_think": within_ctrl_probe(W_PRE_256, both_in_think_pre256),
            "onset_1st_in_think": within_ctrl_probe(W_ONSET, both_in_think_onset),
        },
        "strict_vs_rambling": {
            "pre_far": strict_vs_ramb(W_PRE_FAR),
            "pre_256": strict_vs_ramb(W_PRE_256),
            "onset_1st": strict_vs_ramb(W_ONSET),
            "in_loop": strict_vs_ramb(W_IN_LOOP),
        },
    }
    print("THINK_CHECK_JSON_BEGIN")
    print(json.dumps(summary, indent=2))
    print("THINK_CHECK_JSON_END")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
