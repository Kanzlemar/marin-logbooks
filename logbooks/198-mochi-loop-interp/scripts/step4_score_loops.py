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
import re
import sys
import zlib
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import rigging.filesystem.factory as fs_factory
from evalrecords.records import read_record
from evalrecords.rollout_results import (
    SCORED_OUTCOMES,
    benchmark_scores,
    logical_samples,
    terminal_attempts,
)
from finestore.reader import ReadView
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent))
from loop_onset import detect_strict_loop
from step1_build_trace_set import MOCHI_SFT2_HF_S3, _download_tokenizer, _reconstruct_tokens

DEFAULT_RECORDS_PREFIX = "s3://marin-us-east-08a/marin/experiments/mochi-loop-interp/evals/v1"

RESTART_RE = re.compile(r"\b(?:wait|let\s+me\s+re-?check|actually|hmm+)\b", re.IGNORECASE)


def _compute_115_cheap_signals(text: str, approx_tokens: int) -> dict[str, Any]:
    """Exact #115 stage1_cheap_and_sample.py lexical strict-loop & restart detector."""
    raw_bytes = text.encode("utf-8", errors="replace")
    n_bytes = len(raw_bytes)
    words = text.lower().split()
    n_words = len(words)

    tail_zlib_ratio = None
    if n_bytes >= 2048:
        tail = raw_bytes[-8192:]
        tail_zlib_ratio = len(zlib.compress(tail, level=6)) / len(tail)

    n = 8
    max_consec_words = 0
    distinct_ratio = None
    if n_words >= n:
        total_grams = n_words - n + 1
        seen: set[tuple[str, ...]] = set()
        last_pos: dict[tuple[str, ...], int] = {}
        active_period_streak: dict[int, tuple[int, int]] = {}
        periodic_start = max(0, n_words - 12_000)
        for i in range(total_grams):
            gram = tuple(words[i : i + n])
            seen.add(gram)
            if i >= periodic_start:
                prev = last_pos.get(gram)
                last_pos[gram] = i
                if prev is not None:
                    period = i - prev
                    if 1 <= period <= 512:
                        prev_i, streak = active_period_streak.get(period, (-2, 0))
                        streak = streak + 1 if prev_i == i - 1 else 1
                        active_period_streak[period] = (i, streak)
                        if streak >= 3 * period:
                            run_words = streak + n - 1 + period
                            if run_words > max_consec_words:
                                max_consec_words = run_words
        if n_words >= 64:
            distinct_ratio = len(seen) / total_grams

    restart_count = len(RESTART_RE.findall(text))
    restart_per_1k = restart_count / (max(1, approx_tokens) / 1000.0) if approx_tokens >= 50 else 0.0
    cheap_strict = bool(
        (tail_zlib_ratio is not None and tail_zlib_ratio < 0.12)
        or (distinct_ratio is not None and distinct_ratio < 0.45)
        or (max_consec_words >= 120)
    )
    return {
        "cheap_strict_115": cheap_strict,
        "tail_zlib_ratio": round(tail_zlib_ratio, 4) if tail_zlib_ratio is not None else None,
        "ngram8_distinct_ratio": round(distinct_ratio, 4) if distinct_ratio is not None else None,
        "max_ngram8_consec_run_words": max_consec_words,
        "restart_per_1k_tok": round(restart_per_1k, 3),
    }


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


def _score_one_run(records_prefix: str, run_id: str, benchmark: str, tokenizer: Any, *, allow_incomplete: bool = False) -> dict[str, Any]:
    run_dir = f"{records_prefix.rstrip('/')}/{run_id}"
    record = None
    try:
        record = read_record(f"{run_dir}/record.json")
        results_dir = record.results_path or f"{run_dir}/results"
        status = str(record.status)
    except Exception:
        if not allow_incomplete:
            raise
        results_dir = f"{run_dir}/results"
        status = "in_progress"
    cap = 65536 if benchmark == "genomeqa" else 131072

    reader = ReadView(results_dir)
    attempts = terminal_attempts(reader)
    scores_map = benchmark_scores(reader, include_trials=True)
    if scores_map:
        _, bench_score = max(scores_map.items(), key=lambda kv: kv[1].coverage.n_scored)
        primary_trials = bench_score.primary_trials or {}
    else:
        bench_score = None
        primary_trials = {}

    samples_by_key: dict[tuple[str, str], dict[str, Any]] = {}
    for row in logical_samples(reader):
        samples_by_key[(row["trial_id"], row["doc_id"])] = row

    scored_keys = [k for k, a in sorted(attempts.items()) if a.get("outcome") in SCORED_OUTCOMES]
    blob_names = [attempts[k]["result_blob"] for k in scored_keys if attempts[k].get("result_blob")]
    blobs: dict[str, bytes] = {}
    for i in range(0, len(blob_names), 256):
        try:
            blobs.update(reader.read_blobs(blob_names[i : i + 256]))
        except Exception:
            pass

    trials: list[dict[str, Any]] = []
    for k in scored_keys:
        attempt = attempts[k]
        dataset, source_row, trial_num = k
        trial_id_str = f"{dataset}/{trial_num}/{attempt['retry']}"
        sample = samples_by_key.get((trial_id_str, attempt["task_id"]))
        if sample is None:
            continue
        raw_obj = None
        bname = attempt.get("result_blob")
        if bname and bname in blobs:
            try:
                raw_obj = json.loads(blobs[bname])
            except Exception:
                raw_obj = None

        _, resp_ids, tok_src, _ = _reconstruct_tokens(tokenizer, sample, raw_obj)
        resp_text = str(sample.get("output") or "")
        if not resp_text and resp_ids:
            resp_text = tokenizer.decode(resp_ids, skip_special_tokens=False)
        comp_tok = attempt.get("completion_tokens")
        n_tok = int(comp_tok) if comp_tok is not None else len(resp_ids)
        sig115 = _compute_115_cheap_signals(resp_text, n_tok)
        match = detect_strict_loop(resp_ids)
        fr = str(attempt.get("stop_reason") or _extract_finish_reason(sample, raw_obj))
        is_length_stop = (fr == "length") or (n_tok >= cap - 64)
        is_strict = match is not None
        is_non_strict_len = is_length_stop and (not is_strict) and (not sig115["cheap_strict_115"])

        period_bucket = "none"
        if match is not None:
            if match.period <= 64:
                period_bucket = "p_le_64"
            elif match.period <= 2048:
                period_bucket = "p_65_2048"
            else:
                period_bucket = "p_gt_2048"

        p_entry = primary_trials.get(k)
        score_f = float(p_entry[0]) if p_entry is not None else 0.0

        item_key = f"{source_row}::t{trial_num}"
        trials.append(
            {
                "key": item_key,
                "score": score_f,
                "strict": is_strict,
                "cheap_strict_115": sig115["cheap_strict_115"],
                "restart_per_1k_tok": sig115["restart_per_1k_tok"],
                "period": int(match.period) if match else 0,
                "onset": int(match.onset_resp) if match else -1,
                "run_len": int(match.run_len) if match else 0,
                "period_bucket": period_bucket,
                "length_stop": is_length_stop,
                "non_strict_length_stop": is_non_strict_len,
                "resp_len": n_tok,
                "finish_reason": fr,
                "tok_src": tok_src,
            }
        )

    n = len(trials)
    lens = np.asarray([t["resp_len"] for t in trials], dtype=np.float64) if n else np.zeros(1)
    buckets = Counter(t["period_bucket"] for t in trials if t["strict"])
    runaway_strict_count = sum(1 for t in trials if t["strict"] and (t["length_stop"] or t["cheap_strict_115"]))
    prim_metric = str(bench_score.protocol.primary_metric) if bench_score else ""
    prim_score = float(bench_score.metrics.get(prim_metric, 0.0)) if (bench_score and prim_metric) else 0.0
    return {
        "run_id": run_id,
        "benchmark": benchmark,
        "status": status,
        "primary_metric": prim_metric,
        "primary_score": round(prim_score, 5),
        "n_scored": n,
        "mean_trial_score": round(float(np.mean([t["score"] for t in trials])), 5) if n else 0.0,
        "strict_rate": round(float(np.mean([t["strict"] for t in trials])), 5) if n else 0.0,
        "runaway_strict_rate": round(runaway_strict_count / n, 5) if n else 0.0,
        "cheap_strict_115_rate": round(float(np.mean([t["cheap_strict_115"] for t in trials])), 5) if n else 0.0,
        "restart_per_1k_mean": round(float(np.mean([t["restart_per_1k_tok"] for t in trials])), 3) if n else 0.0,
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

    # Exact binomial two-sided McNemar test on strict-loop and #115 cheap-strict discordances
    n_disc = strict_to_clean + clean_to_strict
    mcnemar_strict_p = float(stats.binomtest(strict_to_clean, n_disc, 0.5).pvalue) if n_disc > 0 else 1.0

    cheap_to_clean = sum(1 for k in keys if b_map[k]["cheap_strict_115"] and not t_map[k]["cheap_strict_115"])
    clean_to_cheap = sum(1 for k in keys if (not b_map[k]["cheap_strict_115"]) and t_map[k]["cheap_strict_115"])
    n_cdisc = cheap_to_clean + clean_to_cheap
    mcnemar_cheap_p = float(stats.binomtest(cheap_to_clean, n_cdisc, 0.5).pvalue) if n_cdisc > 0 else 1.0

    wins = int((score_diffs > 0.5).sum())
    losses = int((score_diffs < -0.5).sum())
    mcnemar_score_p = float(stats.binomtest(wins, wins + losses, 0.5).pvalue) if (wins + losses) > 0 else 1.0

    return {
        "n_paired": n,
        "delta_score": round(float(score_diffs.mean()), 5),
        "score_wins": wins,
        "score_losses": losses,
        "mcnemar_score_p": float(f"{mcnemar_score_p:.3e}"),
        "strict_to_clean": strict_to_clean,
        "clean_to_strict": clean_to_strict,
        "mcnemar_strict_p": float(f"{mcnemar_strict_p:.3e}"),
        "cheap115_to_clean": cheap_to_clean,
        "clean_to_cheap115": clean_to_cheap,
        "mcnemar_cheap115_p": float(f"{mcnemar_cheap_p:.3e}"),
        "strict_to_nonstrict_len_rambling_proxy": strict_to_nonstrict_len,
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
    parser.add_argument("--allow-incomplete", action="store_true")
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
            res = _score_one_run(args.records_prefix, run_id, bench, tok, allow_incomplete=args.allow_incomplete)
            trials_by_arm_bench[(arm, bench)] = res.pop("trials")
            per_bench[bench] = res
        macro_score = float(np.mean([per_bench[b]["mean_trial_score"] for b in benches]))
        macro_strict = float(np.mean([per_bench[b]["strict_rate"] for b in benches]))
        macro_runaway_strict = float(np.mean([per_bench[b]["runaway_strict_rate"] for b in benches]))
        macro_cheap_115 = float(np.mean([per_bench[b]["cheap_strict_115_rate"] for b in benches]))
        macro_len = float(np.mean([per_bench[b]["length_stop_rate"] for b in benches]))
        macro_ramb = float(np.mean([per_bench[b]["non_strict_length_stop_rate"] for b in benches]))
        results_by_arm[arm] = {
            "macro_score": round(macro_score, 5),
            "macro_strict_rate": round(macro_strict, 5),
            "macro_runaway_strict_rate": round(macro_runaway_strict, 5),
            "macro_cheap_strict_115_rate": round(macro_cheap_115, 5),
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
