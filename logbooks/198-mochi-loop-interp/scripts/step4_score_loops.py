# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0
"""Step 4 scorer: Compare intervention arms vs Arm 0 baseline on official scores + strict/rambling loops.

Runs in-region on cw-us-east-08a CPU reading FineStore eval archives written by launch_step4_eval.py.
Computes per-benchmark and macro:
  - Official Marin score from record.json and per-trial correctness
  - Exact token-level strict loop rate (reusing loop_onset.detect_strict_loop) + period buckets
  - Length-stop rate and non-strict length-stop (rambling proxy) rate
  - Response token length quantiles
  - Paired item-level transitions vs baseline:
      strict->clean, strict->rambling, strict->correct (recovered!),
      clean_correct->wrong (collateral damage!), McNemar p-values
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import rigging.filesystem.factory as fs_factory
from evalrecords.records import read_record
from evalrecords.rollout_results import (
    SCORED_OUTCOMES,
    logical_samples,
    terminal_attempts,
)
from finestore.reader import ReadView
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent))
from loop_onset import detect_strict_loop
from step1_build_trace_set import MOCHI_SFT2_HF_S3, _download_tokenizer, _reconstruct_tokens

DEFAULT_RECORDS_PREFIX = "s3://marin-us-east-08a/marin/experiments/mochi-loop-interp/evals/v1"


def _extract_finish_reason(sample: dict[str, Any], raw_obj: dict[str, Any] | None) -> str:
    fr = sample.get("finish_reason")
    if fr:
        return str(fr)
    if raw_obj:
        convs = raw_obj.get("conversations") or []
        if convs:
            c = convs[-1]
            if c.get("finish_reason"):
                return str(c["finish_reason"])
            steps = c.get("steps") or []
            if steps:
                turn = steps[-1].get("turn") or {}
                if turn.get("finish_reason"):
                    return str(turn["finish_reason"])
    return "unknown"


def _score_one_run(records_prefix: str, run_id: str, benchmark: str, tokenizer: Any) -> dict[str, Any]:
    run_dir = f"{records_prefix.rstrip('/')}/{run_id}"
    record = read_record(f"{run_dir}/record.json")
    results_dir = record.results_path or f"{run_dir}/results"
    cap = 65536 if benchmark == "genomeqa" else 131072

    view = ReadView(results_dir)
    attempts = terminal_attempts(view)
    samples = logical_samples(attempts)

    trials: list[dict[str, Any]] = []
    for sample in samples:
        outcome = str(sample.get("outcome", ""))
        if outcome not in SCORED_OUTCOMES:
            continue
        blob_raw = sample.get("result_blob")
        raw_obj = None
        if isinstance(blob_raw, (bytes, bytearray)):
            try:
                raw_obj = json.loads(blob_raw.decode("utf-8"))
            except Exception:
                raw_obj = None
        elif isinstance(blob_raw, str) and blob_raw:
            try:
                raw_obj = json.loads(blob_raw)
            except Exception:
                raw_obj = None

        _, resp_ids, tok_src, _ = _reconstruct_tokens(tokenizer, sample, raw_obj)
        match = detect_strict_loop(resp_ids)
        fr = _extract_finish_reason(sample, raw_obj)
        is_length_stop = (fr == "length") or (len(resp_ids) >= cap - 64)
        is_strict = match is not None
        is_non_strict_len = is_length_stop and not is_strict

        period_bucket = "none"
        if match is not None:
            if match.period <= 64:
                period_bucket = "p_le_64"
            elif match.period <= 2048:
                period_bucket = "p_65_2048"
            else:
                period_bucket = "p_gt_2048"

        score_val = sample.get("score")
        if score_val is None:
            metrics_map = sample.get("metrics") or {}
            if isinstance(metrics_map, dict) and metrics_map:
                first_num = next((v for v in metrics_map.values() if isinstance(v, (int, float))), None)
                score_val = first_num
        score_f = float(score_val) if score_val is not None else 0.0

        # Canonical item+trial key for paired comparison across arms
        item_key = f"{sample.get('item_id', sample.get('sample_id', ''))}::t{sample.get('trial_index', 0)}"
        trials.append(
            {
                "key": item_key,
                "score": score_f,
                "strict": is_strict,
                "period": int(match.period) if match else 0,
                "onset": int(match.onset) if match else -1,
                "run_len": int(match.run_len) if match else 0,
                "period_bucket": period_bucket,
                "length_stop": is_length_stop,
                "non_strict_length_stop": is_non_strict_len,
                "resp_len": len(resp_ids),
                "finish_reason": fr,
                "tok_src": tok_src,
            }
        )

    n = len(trials)
    lens = np.asarray([t["resp_len"] for t in trials], dtype=np.float64) if n else np.zeros(1)
    buckets = Counter(t["period_bucket"] for t in trials if t["strict"])
    return {
        "run_id": run_id,
        "benchmark": benchmark,
        "status": str(record.status),
        "official_metrics": {k: round(float(v), 5) for k, v in (record.metrics or {}).items() if isinstance(v, (int, float))},
        "n_scored": n,
        "mean_trial_score": round(float(np.mean([t["score"] for t in trials])), 5) if n else 0.0,
        "strict_rate": round(float(np.mean([t["strict"] for t in trials])), 5) if n else 0.0,
        "length_stop_rate": round(float(np.mean([t["length_stop"] for t in trials])), 5) if n else 0.0,
        "non_strict_length_stop_rate": round(float(np.mean([t["non_strict_length_stop"] for t in trials])), 5) if n else 0.0,
        "period_buckets": dict(buckets),
        "strict_p_le_64_rate": round(buckets["p_le_64"] / n, 5) if n else 0.0,
        "strict_p_65_2048_rate": round(buckets["p_65_2048"] / n, 5) if n else 0.0,
        "strict_p_gt_2048_rate": round(buckets["p_gt_2048"] / n, 5) if n else 0.0,
        "resp_len_mean": round(float(lens.mean()), 1),
        "resp_len_p50_p90": [int(np.percentile(lens, 50)), int(np.percentile(lens, 90))],
        "trials": trials,
    }


def _paired_comparison(base_trials: list[dict[str, Any]], treat_trials: list[dict[str, Any]]) -> dict[str, Any]:
    b_map = {t["key"]: t for t in base_trials}
    t_map = {t["key"]: t for t in treat_trials}
    keys = sorted(set(b_map) & set(t_map))
    if not keys:
        return {"n_paired": 0}

    n = len(keys)
    score_diffs = np.asarray([t_map[k]["score"] - b_map[k]["score"] for k in keys], dtype=np.float64)
    strict_to_clean = sum(1 for k in keys if b_map[k]["strict"] and not t_map[k]["strict"])
    clean_to_strict = sum(1 for k in keys if (not b_map[k]["strict"]) and t_map[k]["strict"])
    strict_to_nonstrict_len = sum(
        1 for k in keys if b_map[k]["strict"] and t_map[k]["non_strict_length_stop"]
    )
    n_base_strict = sum(1 for k in keys if b_map[k]["strict"])
    strict_recovered_correct = sum(
        1 for k in keys if b_map[k]["strict"] and (not t_map[k]["strict"]) and (t_map[k]["score"] > b_map[k]["score"] + 0.5)
    )
    n_base_clean_correct = sum(1 for k in keys if (not b_map[k]["strict"]) and b_map[k]["score"] >= 0.5)
    collateral_broken = sum(
        1 for k in keys if (not b_map[k]["strict"]) and b_map[k]["score"] >= 0.5 and t_map[k]["score"] < 0.5
    )

    # Exact binomial two-sided McNemar test on strict-loop discordances
    n_disc = strict_to_clean + clean_to_strict
    mcnemar_strict_p = float(stats.binomtest(strict_to_clean, n_disc, 0.5).pvalue) if n_disc > 0 else 1.0

    wins = int((score_diffs > 0.5).sum())
    losses = int((score_diffs < -0.5).sum())
    mcnemar_score_p = float(stats.binomtest(wins, wins + losses, 0.5).pvalue) if (wins + losses) > 0 else 1.0

    return {
        "n_paired": n,
        "delta_score": round(float(score_diffs.mean()), 5),
        "score_wins": wins,
        "score_losses": losses,
        "mcnemar_score_p": round(mcnemar_score_p, 5),
        "strict_to_clean": strict_to_clean,
        "clean_to_strict": clean_to_strict,
        "strict_to_nonstrict_len_rambling_proxy": strict_to_nonstrict_len,
        "mcnemar_strict_p": round(mcnemar_strict_p, 5),
        "n_base_strict": n_base_strict,
        "strict_recovered_correct": strict_recovered_correct,
        "n_base_clean_correct": n_base_clean_correct,
        "collateral_broken": collateral_broken,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Score Step 4 arms vs baseline on accuracy + strict/rambling loops.")
    parser.add_argument("--records-prefix", default=DEFAULT_RECORDS_PREFIX)
    parser.add_argument("--baseline-arm", default="arm0-baseline")
    parser.add_argument("--arms", required=True, help="Comma-separated arm names to score (include baseline)")
    parser.add_argument("--benchmarks", default="genomeqa,arc-agi-2,ifbench,gpqa-diamond")
    parser.add_argument("--out-s3", default=None)
    args = parser.parse_args()

    arms = [a.strip() for a in args.arms.split(",") if a.strip()]
    benches = [b.strip() for b in args.benchmarks.split(",") if b.strip()]
    tok = _download_tokenizer(MOCHI_SFT2_HF_S3, Path("/tmp/step4_tok"))

    results_by_arm: dict[str, dict[str, Any]] = {}
    trials_by_arm_bench: dict[tuple[str, str], list[dict[str, Any]]] = {}

    for arm in arms:
        per_bench: dict[str, Any] = {}
        for bench in benches:
            run_id = f"loopinterp-{arm}-{bench}"
            res = _score_one_run(args.records_prefix, run_id, bench, tok)
            trials_by_arm_bench[(arm, bench)] = res.pop("trials")
            per_bench[bench] = res
        macro_score = float(np.mean([per_bench[b]["mean_trial_score"] for b in benches]))
        macro_strict = float(np.mean([per_bench[b]["strict_rate"] for b in benches]))
        macro_len = float(np.mean([per_bench[b]["length_stop_rate"] for b in benches]))
        macro_ramb = float(np.mean([per_bench[b]["non_strict_length_stop_rate"] for b in benches]))
        results_by_arm[arm] = {
            "macro_score": round(macro_score, 5),
            "macro_strict_rate": round(macro_strict, 5),
            "macro_length_stop_rate": round(macro_len, 5),
            "macro_non_strict_length_stop_rate": round(macro_ramb, 5),
            "per_benchmark": per_bench,
        }

    # Paired deltas vs baseline arm
    paired_vs_base: dict[str, Any] = {}
    if args.baseline_arm in results_by_arm:
        for arm in arms:
            if arm == args.baseline_arm:
                continue
            per_b = {}
            all_b_trials = []
            all_t_trials = []
            for bench in benches:
                bt = trials_by_arm_bench[(args.baseline_arm, bench)]
                tt = trials_by_arm_bench[(arm, bench)]
                per_b[bench] = _paired_comparison(bt, tt)
                all_b_trials.extend([{**t, "key": f"{bench}::{t['key']}"} for t in bt])
                all_t_trials.extend([{**t, "key": f"{bench}::{t['key']}"} for t in tt])
            paired_vs_base[arm] = {
                "micro_pooled": _paired_comparison(all_b_trials, all_t_trials),
                "per_benchmark": per_b,
            }

    out = {
        "records_prefix": args.records_prefix,
        "baseline_arm": args.baseline_arm,
        "benchmarks": benches,
        "arms": results_by_arm,
        "paired_vs_baseline": paired_vs_base,
    }
    payload = json.dumps(out, indent=2)
    if args.out_s3:
        fs, path = fs_factory.url_to_fs(args.out_s3)
        with fs.open(path, "wb") as f:
            f.write(payload.encode("utf-8"))
    print("STEP4_SCORE_JSON_BEGIN")
    print(payload)
    print("STEP4_SCORE_JSON_END")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
