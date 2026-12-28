# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Statistical analysis of four-variant agentic macro-BPB scores vs December policy scores (#193).

Computes:
  - Cross-recipe and within-recipe Spearman / Pearson / Kendall correlations with 95% checkpoint-bootstrap CIs
  - Paired bootstrap delta vs whole-trace assistant BPB baseline
  - Item-bootstrap and split-half SNR per variant (analogous to marin#5401)
  - Per-domain vs per-benchmark alignment matrix
  - Cost per checkpoint (wall time, GPU-hours)
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import kendalltau, pearsonr, spearmanr

DOMAINS = (
    "swe_repair",
    "terminal",
    "browsing_search",
    "tool_schemas",
    "math_code",
    "long_context_retrieval",
)

# (metric_key, label, sign) where sign=-1 means lower metric should predict higher eval score.
VARIANTS: tuple[tuple[str, str, int], ...] = (
    ("whole_assistant_bpb", "A: Whole-trace assistant BPB", -1),
    ("whole_assistant_bpb_pass", "A-pass: Whole-trace BPB (success only)", -1),
    ("decisive_bpb", "B1: Decisive-token BPB (in-trace)", -1),
    ("decisive_bpb_pass", "B1-pass: Decisive BPB (success only)", -1),
    ("decisive_nothink_bpb", "B2: Decisive-token BPB (obs-only, no think)", -1),
    ("decisive_nothink_bpb_pass", "B2-pass: Decisive obs-only BPB (success)", -1),
    ("tool_call_bpb", "Diag: Tool-call BPB", -1),
    ("final_answer_bpb", "Diag: Final-answer BPB", -1),
    ("thinking_bpb", "Diag: Thinking BPB", -1),
    ("action_choice_bits", "C: Action-choice loss (bits)", -1),
    ("action_choice_bits_norm", "C-norm: Action-choice loss (byte-norm bits)", -1),
    ("action_choice_acc", "C-acc: Action-choice accuracy", +1),
    ("action_choice_acc_norm", "C-acc-norm: Action-choice byte-norm acc", +1),
    ("fail_minus_success_whole_bpb", "D-whole: Fail - Success BPB gap (whole)", +1),
    ("fail_minus_success_decisive_bpb", "D-dec: Fail - Success BPB gap (decisive)", +1),
    ("fail_minus_success_decisive_nothink_bpb", "D-nt: Fail - Success BPB gap (obs-only)", +1),
)


def aligned_spearman(x: np.ndarray, y: np.ndarray, sign: int) -> float:
    if len(x) < 3 or np.std(x) == 0 or np.std(y) == 0:
        return float("nan")
    r, _ = spearmanr(sign * x, y)
    return float(r)


def aligned_pearson(x: np.ndarray, y: np.ndarray, sign: int) -> float:
    if len(x) < 3 or np.std(x) == 0 or np.std(y) == 0:
        return float("nan")
    r, _ = pearsonr(sign * x, y)
    return float(r)


def aligned_kendall(x: np.ndarray, y: np.ndarray, sign: int) -> float:
    if len(x) < 3 or np.std(x) == 0 or np.std(y) == 0:
        return float("nan")
    r, _ = kendalltau(sign * x, y)
    return float(r)


def bootstrap_corr_ci(
    x: np.ndarray,
    y: np.ndarray,
    sign: int,
    *,
    n_boot: int = 10_000,
    seed: int = 20261228,
) -> tuple[float, float, float]:
    pt = aligned_spearman(x, y, sign)
    n = len(x)
    if n < 4 or math.isnan(pt):
        return pt, float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        bx, by = x[idx], y[idx]
        if np.std(bx) == 0 or np.std(by) == 0:
            continue
        r, _ = spearmanr(sign * bx, by)
        if not math.isnan(r):
            vals.append(float(r))
    if not vals:
        return pt, float("nan"), float("nan")
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return pt, float(lo), float(hi)


def paired_bootstrap_delta(
    x_var: np.ndarray,
    sign_var: int,
    x_base: np.ndarray,
    sign_base: int,
    y: np.ndarray,
    *,
    n_boot: int = 10_000,
    seed: int = 20261228,
) -> tuple[float, float, float, float]:
    """Paired bootstrap CI for rho(variant) - rho(baseline) over checkpoints."""
    pt = aligned_spearman(x_var, y, sign_var) - aligned_spearman(x_base, y, sign_base)
    n = len(y)
    if n < 4 or math.isnan(pt):
        return pt, float("nan"), float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    deltas = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        by = y[idx]
        bv, bb = x_var[idx], x_base[idx]
        if np.std(by) == 0 or np.std(bv) == 0 or np.std(bb) == 0:
            continue
        rv, _ = spearmanr(sign_var * bv, by)
        rb, _ = spearmanr(sign_base * bb, by)
        if not (math.isnan(rv) or math.isnan(rb)):
            deltas.append(float(rv - rb))
    if not deltas:
        return pt, float("nan"), float("nan"), float("nan")
    arr = np.asarray(deltas)
    lo, hi = np.percentile(arr, [2.5, 97.5])
    p_gt_0 = float(np.mean(arr > 0.0))
    return pt, float(lo), float(hi), p_gt_0


def compute_item_noise_sd(score_doc: dict[str, Any], *, n_boot: int = 500, seed: int = 20261228) -> dict[str, float]:
    """Bootstrap standard error of each macro metric from item resampling within each domain."""
    traces = score_doc.get("traces") or []
    choices = score_doc.get("choices") or []
    if not traces:
        return {}
    ln2 = math.log(2.0)
    by_dom_tr = {d: [r for r in traces if r["domain"] == d] for d in DOMAINS}
    by_dom_ch = {d: [r for r in choices if r["domain"] == d] for d in DOMAINS}
    rng = np.random.default_rng(seed)

    # Pre-extract numpy arrays per domain for fast vectorized bootstrapping.
    tr_arrays = {}
    for d, rows in by_dom_tr.items():
        if not rows:
            continue
        tr_arrays[d] = {
            "passed": np.array([1 if r["passed"] else 0 for r in rows], dtype=np.int8),
            "asst_nll": np.array([r["assistant_nll"] for r in rows], dtype=np.float64),
            "asst_b": np.array([r["assistant_bytes"] for r in rows], dtype=np.float64),
            "dec_nll": np.array([r["decisive_nll"] for r in rows], dtype=np.float64),
            "dec_b": np.array([r["decisive_bytes"] for r in rows], dtype=np.float64),
            "nt_nll": np.array([r["decisive_nothink_nll"] for r in rows], dtype=np.float64),
            "nt_b": np.array([r["decisive_nothink_bytes"] for r in rows], dtype=np.float64),
        }
    ch_arrays = {}
    for d, rows in by_dom_ch.items():
        if not rows:
            continue
        ch_arrays[d] = {
            "bits": np.array([r["choice_bits"] for r in rows], dtype=np.float64),
            "bits_norm": np.array([r["choice_bits_norm"] for r in rows], dtype=np.float64),
            "acc": np.array([r["acc"] for r in rows], dtype=np.float64),
            "acc_norm": np.array([r["acc_norm"] for r in rows], dtype=np.float64),
        }

    samples: dict[str, list[float]] = {k: [] for k in (
        "whole_assistant_bpb",
        "decisive_bpb",
        "decisive_nothink_bpb",
        "fail_minus_success_whole_bpb",
        "fail_minus_success_decisive_bpb",
        "fail_minus_success_decisive_nothink_bpb",
        "action_choice_bits",
        "action_choice_bits_norm",
        "action_choice_acc",
        "action_choice_acc_norm",
    )}

    for _ in range(n_boot):
        w_d, dec_d, nt_d = [], [], []
        gw_d, gd_d, gnt_d = [], [], []
        for d, arr in tr_arrays.items():
            n = len(arr["passed"])
            idx = rng.integers(0, n, size=n)
            p = arr["passed"][idx] == 1
            f = ~p
            an, ab = arr["asst_nll"][idx], arr["asst_b"][idx]
            dn, db = arr["dec_nll"][idx], arr["dec_b"][idx]
            nn, nb = arr["nt_nll"][idx], arr["nt_b"][idx]
            w_d.append(an.sum() / (ln2 * ab.sum()))
            dec_d.append(dn.sum() / (ln2 * db.sum()))
            nt_d.append(nn.sum() / (ln2 * nb.sum()))
            if p.any() and f.any():
                gw_d.append(an[f].sum() / (ln2 * ab[f].sum()) - an[p].sum() / (ln2 * ab[p].sum()))
                gd_d.append(dn[f].sum() / (ln2 * db[f].sum()) - dn[p].sum() / (ln2 * db[p].sum()))
                gnt_d.append(nn[f].sum() / (ln2 * nb[f].sum()) - nn[p].sum() / (ln2 * nb[p].sum()))
        samples["whole_assistant_bpb"].append(float(np.mean(w_d)))
        samples["decisive_bpb"].append(float(np.mean(dec_d)))
        samples["decisive_nothink_bpb"].append(float(np.mean(nt_d)))
        samples["fail_minus_success_whole_bpb"].append(float(np.mean(gw_d)))
        samples["fail_minus_success_decisive_bpb"].append(float(np.mean(gd_d)))
        samples["fail_minus_success_decisive_nothink_bpb"].append(float(np.mean(gnt_d)))

        cb, cbn, ca, can = [], [], [], []
        for d, arr in ch_arrays.items():
            n = len(arr["bits"])
            idx = rng.integers(0, n, size=n)
            cb.append(arr["bits"][idx].mean())
            cbn.append(arr["bits_norm"][idx].mean())
            ca.append(arr["acc"][idx].mean())
            can.append(arr["acc_norm"][idx].mean())
        samples["action_choice_bits"].append(float(np.mean(cb)))
        samples["action_choice_bits_norm"].append(float(np.mean(cbn)))
        samples["action_choice_acc"].append(float(np.mean(ca)))
        samples["action_choice_acc_norm"].append(float(np.mean(can)))

    return {k: float(np.std(v, ddof=1)) for k, v in samples.items()}


def analyze_panel(
    panel_name: str,
    ckpts: list[dict[str, Any]],
    score_docs: dict[str, dict[str, Any]],
    targets: tuple[str, ...],
) -> dict[str, Any]:
    rows = [c for c in ckpts if c["id"] in score_docs]
    out: dict[str, Any] = {"panel": panel_name, "n_checkpoints": len(rows), "checkpoints": [c["id"] for c in rows], "targets": {}}
    if len(rows) < 3:
        return out

    base_x = np.array([score_docs[c["id"]]["macro"]["whole_assistant_bpb"] for c in rows], dtype=np.float64)

    for tgt in targets:
        sub = [c for c in rows if c["scores"].get(tgt) is not None]
        if len(sub) < 3:
            continue
        y = np.array([c["scores"][tgt] for c in sub], dtype=np.float64)
        bx = np.array([score_docs[c["id"]]["macro"]["whole_assistant_bpb"] for c in sub], dtype=np.float64)
        tgt_res = {}
        for key, label, sign in VARIANTS:
            vals = [score_docs[c["id"]]["macro"].get(key) for c in sub]
            if any(v is None for v in vals):
                continue
            x = np.array(vals, dtype=np.float64)
            rho, lo, hi = bootstrap_corr_ci(x, y, sign)
            d_pt, d_lo, d_hi, p_gt = paired_bootstrap_delta(x, sign, bx, -1, y)
            tgt_res[key] = {
                "label": label,
                "sign": sign,
                "n": len(sub),
                "spearman": round(rho, 4),
                "ci95": [round(lo, 4) if not math.isnan(lo) else None, round(hi, 4) if not math.isnan(hi) else None],
                "pearson": round(aligned_pearson(x, y, sign), 4),
                "kendall": round(aligned_kendall(x, y, sign), 4),
                "delta_vs_whole": round(d_pt, 4),
                "delta_ci95": [round(d_lo, 4) if not math.isnan(d_lo) else None, round(d_hi, 4) if not math.isnan(d_hi) else None],
                "p_beats_whole": round(p_gt, 4) if not math.isnan(p_gt) else None,
            }
        out["targets"][tgt] = tgt_res
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze agentic macro-BPB scores vs December eval policy.")
    parser.add_argument("--december-json", required=True)
    parser.add_argument("--scores-dir", required=True, help="Local directory containing <checkpoint_id>.json files")
    parser.add_argument("--out-json", required=True)
    args = parser.parse_args()

    dec = json.loads(Path(args.december_json).read_text())
    ckpts = dec["checkpoints"]
    # Add derived 2-agent mean (SWE-ML + DS-1000) for merge variants that have those 2 agent benchmarks.
    for c in ckpts:
        s = c["scores"]
        if "swebench-multilingual" in s and "ds-1000" in s:
            s["swe_ds_mean"] = round(0.5 * (s["swebench-multilingual"] + s["ds-1000"]), 3)

    scores_dir = Path(args.scores_dir)
    score_docs: dict[str, dict[str, Any]] = {}
    for p in sorted(scores_dir.glob("*.json")):
        doc = json.loads(p.read_text())
        cid = doc.get("checkpoint_id")
        if cid:
            score_docs[cid] = doc

    full23 = [c for c in ckpts if c.get("complete_23")]
    snowball_full = [c for c in full23 if c["family"] == "snowball"]
    snowball_all = [c for c in ckpts if c["family"] == "snowball"]
    snowball_merges = [c for c in ckpts if c["family"] == "snowball" and (c["stage"] == "merge" or c["id"] == "snowball-v0.2")]
    mochi_full = [c for c in full23 if c["family"] == "mochi"]
    mochi_rl = [c for c in mochi_full if c["stage"] == "rl"]

    full_targets = ("agent_6_mean", "tb2", "swebench-multilingual", "swebench-pro-hard", "swebench-science", "ot-tblite", "ds-1000", "all_23_mean")
    merge_targets = ("swe_ds_mean", "swebench-multilingual", "ds-1000", "genomeqa", "gpqa-diamond")

    panels = {
        "all_full23": analyze_panel("All full-23 (Snowball + Mochi)", full23, score_docs, full_targets),
        "snowball_full23": analyze_panel("Snowball cross-recipe (full-23)", snowball_full, score_docs, full_targets),
        "snowball_all": analyze_panel("Snowball all (cross-recipe + merges)", snowball_all, score_docs, merge_targets),
        "snowball_merges": analyze_panel("Snowball v0.2 merge sweep (within-recipe)", snowball_merges, score_docs, merge_targets),
        "mochi_full23": analyze_panel("Mochi cross-recipe (full-23)", mochi_full, score_docs, full_targets),
        "mochi_rl": analyze_panel("Mochi RL only (within-recipe from SFT-400407)", mochi_rl, score_docs, full_targets),
    }

    # Compute item-bootstrap SNR across panels.
    noise_by_ckpt = {cid: compute_item_noise_sd(doc) for cid, doc in score_docs.items()}
    snr_report: dict[str, dict[str, Any]] = {}
    for pname, group in (
        ("all_full23", full23),
        ("snowball_full23", snowball_full),
        ("mochi_full23", mochi_full),
        ("snowball_merges", snowball_merges),
    ):
        present = [c["id"] for c in group if c["id"] in score_docs]
        if len(present) < 2:
            continue
        p_snr = {}
        for key, label, _ in VARIANTS:
            vals = [score_docs[cid]["macro"].get(key) for cid in present]
            noises = [noise_by_ckpt[cid].get(key) for cid in present if key in noise_by_ckpt[cid]]
            if any(v is None for v in vals) or not noises:
                continue
            sig_sd = float(np.std(vals, ddof=1))
            noise_sd = float(np.sqrt(np.mean(np.square(noises))))
            p_snr[key] = {
                "label": label,
                "signal_sd": round(sig_sd, 5),
                "item_noise_sd": round(noise_sd, 5),
                "snr": round(sig_sd / noise_sd, 2) if noise_sd > 0 else None,
            }
        snr_report[pname] = p_snr

    # Cost summary per family.
    cost_summary = {}
    for fam in ("snowball", "mochi"):
        docs = [d for d in score_docs.values() if d.get("family") == fam]
        if not docs:
            continue
        cost_summary[fam] = {
            "n_scored": len(docs),
            "gpu_type": docs[0]["timing"]["gpu_type"],
            "total_gpus": docs[0]["timing"]["total_gpus"],
            "mean_startup_s": round(float(np.mean([d["timing"]["startup_seconds"] for d in docs])), 1),
            "mean_trace_s": round(float(np.mean([d["timing"]["trace_scoring_seconds"] for d in docs])), 1),
            "mean_choice_s": round(float(np.mean([d["timing"]["choice_scoring_seconds"] for d in docs])), 1),
            "mean_total_s": round(float(np.mean([d["timing"]["total_seconds"] for d in docs])), 1),
            "mean_gpu_hours": round(float(np.mean([d["timing"]["gpu_hours"] for d in docs])), 3),
        }

    # Summary checkpoint table.
    summary_table = []
    for c in ckpts:
        cid = c["id"]
        if cid not in score_docs:
            continue
        d = score_docs[cid]
        summary_table.append(
            {
                "id": cid,
                "family": c["family"],
                "stage": c["stage"],
                "recipe": c["recipe"],
                "agent_6_mean": c["scores"].get("agent_6_mean"),
                "tb2": c["scores"].get("tb2"),
                "swebench_ml": c["scores"].get("swebench-multilingual"),
                "swebench_pro_hard": c["scores"].get("swebench-pro-hard"),
                "ds_1000": c["scores"].get("ds-1000"),
                "macro": d["macro"],
                "timing": d["timing"],
            }
        )

    report = {
        "scored_checkpoints": sorted(score_docs.keys()),
        "panels": panels,
        "snr": snr_report,
        "cost": cost_summary,
        "summary_table": summary_table,
    }
    Path(args.out_json).write_text(json.dumps(report, indent=2))
    print(f"Wrote analysis report for {len(score_docs)} checkpoints to {args.out_json}")


if __name__ == "__main__":
    main()
