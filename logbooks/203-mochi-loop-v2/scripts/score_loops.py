# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0
"""Scorer for mochi-loop-v2 (#203): Compare candidate arms vs Arm 0 and Arm D.

Supports combining runs from multiple FineStore roots (e.g., #198's sealed Arm 0 & Arm D
for the original 4 benchmarks at seed=0, plus #203's new arms, held-out benchmarks, and seed=1).

Computes per-benchmark and macro:
  - Official Marin primary score & mean trial score
  - Exact token-level strict loop rate + period buckets (<=64, 65..2048, >2048)
  - Runaway strict rate (exact strict AND [length_stop OR #115 cheap strict])
  - #115 cheap strict rate & restart-phrase density per 1k tokens
  - Length-stop rate & non-strict length-stop rate (rambling proxy)
  - Paired item-level transitions vs any reference arm (W/L, McNemar p, recovered, collateral, s->rambling)
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import zlib
from collections import Counter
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
from tok_helpers import MOCHI_SFT2_HF_S3, download_tokenizer, reconstruct_tokens

RESTART_RE = re.compile(r"\b(?:wait|let\s+me\s+re-?check|actually|hmm+)\b", re.IGNORECASE)


def compute_115_cheap_signals(text: str, approx_tokens: int) -> dict[str, Any]:
    """Exact #115 lexical strict-loop and restart-phrase detector."""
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


def extract_finish_reason(sample: dict[str, Any], raw_obj: dict[str, Any] | None) -> str:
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


def score_one_run(run_dir: str, benchmark: str, tokenizer: Any, *, allow_incomplete: bool = False) -> dict[str, Any]:
    run_dir = run_dir.rstrip("/")
    run_id = run_dir.split("/")[-1]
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

    samples_by_key = {(row["trial_id"], row["doc_id"]): row for row in logical_samples(reader)}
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

        _, resp_ids, tok_src, resp_text = reconstruct_tokens(tokenizer, sample, raw_obj)
        if not resp_text and resp_ids:
            resp_text = tokenizer.decode(resp_ids, skip_special_tokens=False)
        comp_tok = attempt.get("completion_tokens")
        n_tok = int(comp_tok) if comp_tok is not None else len(resp_ids)
        sig115 = compute_115_cheap_signals(resp_text, n_tok)
        match = detect_strict_loop(resp_ids)
        fr = str(attempt.get("stop_reason") or extract_finish_reason(sample, raw_obj))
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
    runaway_buckets = Counter(
        t["period_bucket"] for t in trials if t["strict"] and (t["length_stop"] or t["cheap_strict_115"])
    )
    runaway_strict_count = sum(1 for t in trials if t["strict"] and (t["length_stop"] or t["cheap_strict_115"]))
    prim_metric = str(bench_score.protocol.primary_metric) if bench_score else ""
    prim_score = float(bench_score.metrics.get(prim_metric, 0.0)) if (bench_score and prim_metric) else 0.0
    return {
        "run_id": run_id,
        "run_dir": run_dir,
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
        "runaway_period_buckets": dict(runaway_buckets),
        "resp_len_mean": round(float(lens.mean()), 1),
        "resp_len_p50_p90": [int(np.percentile(lens, 50)), int(np.percentile(lens, 90))],
        "trials": trials,
    }


def paired_comparison(base_trials: list[dict[str, Any]], treat_trials: list[dict[str, Any]]) -> dict[str, Any]:
    b_map = {t["key"]: t for t in base_trials}
    t_map = {t["key"]: t for t in treat_trials}
    keys = sorted(set(b_map) & set(t_map))
    if not keys:
        return {"n_paired": 0}

    score_diffs = np.asarray([t_map[k]["score"] - b_map[k]["score"] for k in keys], dtype=np.float64)
    strict_to_clean = sum(1 for k in keys if b_map[k]["strict"] and not t_map[k]["strict"])
    clean_to_strict = sum(1 for k in keys if (not b_map[k]["strict"]) and t_map[k]["strict"])

    b_run = lambda r: bool(r["strict"] and (r["length_stop"] or r["cheap_strict_115"]))
    run_to_clean = sum(1 for k in keys if b_run(b_map[k]) and not b_run(t_map[k]))
    clean_to_run = sum(1 for k in keys if (not b_run(b_map[k])) and b_run(t_map[k]))

    strict_to_nonstrict_len = sum(1 for k in keys if b_map[k]["strict"] and t_map[k]["non_strict_length_stop"])
    n_base_strict = sum(1 for k in keys if b_map[k]["strict"])
    strict_recovered_correct = sum(
        1 for k in keys if b_map[k]["strict"] and (not t_map[k]["strict"]) and (t_map[k]["score"] > b_map[k]["score"] + 0.5)
    )
    n_base_clean_correct = sum(1 for k in keys if (not b_map[k]["strict"]) and b_map[k]["score"] >= 0.5)
    collateral_broken = sum(
        1 for k in keys if (not b_map[k]["strict"]) and b_map[k]["score"] >= 0.5 and t_map[k]["score"] < 0.5
    )

    n_disc = strict_to_clean + clean_to_strict
    mcnemar_strict_p = float(stats.binomtest(strict_to_clean, n_disc, 0.5).pvalue) if n_disc > 0 else 1.0
    n_rdisc = run_to_clean + clean_to_run
    mcnemar_run_p = float(stats.binomtest(run_to_clean, n_rdisc, 0.5).pvalue) if n_rdisc > 0 else 1.0

    cheap_to_clean = sum(1 for k in keys if b_map[k]["cheap_strict_115"] and not t_map[k]["cheap_strict_115"])
    clean_to_cheap = sum(1 for k in keys if (not b_map[k]["cheap_strict_115"]) and t_map[k]["cheap_strict_115"])
    n_cdisc = cheap_to_clean + clean_to_cheap
    mcnemar_cheap_p = float(stats.binomtest(cheap_to_clean, n_cdisc, 0.5).pvalue) if n_cdisc > 0 else 1.0

    wins = int((score_diffs > 0.5).sum())
    losses = int((score_diffs < -0.5).sum())
    mcnemar_score_p = float(stats.binomtest(wins, wins + losses, 0.5).pvalue) if (wins + losses) > 0 else 1.0

    return {
        "n_paired": len(keys),
        "delta_score": round(float(score_diffs.mean()), 5),
        "score_wins": wins,
        "score_losses": losses,
        "mcnemar_score_p": float(f"{mcnemar_score_p:.3e}"),
        "strict_to_clean": strict_to_clean,
        "clean_to_strict": clean_to_strict,
        "mcnemar_strict_p": float(f"{mcnemar_strict_p:.3e}"),
        "runaway_to_clean": run_to_clean,
        "clean_to_runaway": clean_to_run,
        "mcnemar_runaway_p": float(f"{mcnemar_run_p:.3e}"),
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
    parser = argparse.ArgumentParser(description="Score mochi-loop-v2 arms from a JSON manifest of run directories.")
    parser.add_argument("--manifest-json", required=True, help="Path or JSON string mapping arm -> {bench -> run_dir}")
    parser.add_argument("--references", default="arm0,armD", help="Comma-separated reference arm names for paired diffs")
    parser.add_argument("--core-benchmarks", default="genomeqa,arc-agi-2,ifbench,gpqa-diamond")
    parser.add_argument("--allow-incomplete", action="store_true")
    parser.add_argument("--out-s3", default=None)
    args = parser.parse_args()

    if Path(args.manifest_json).exists():
        manifest: dict[str, dict[str, str]] = json.loads(Path(args.manifest_json).read_text())
    else:
        manifest = json.loads(args.manifest_json)

    core_benches = [b.strip() for b in args.core_benchmarks.split(",") if b.strip()]
    refs = [r.strip() for r in args.references.split(",") if r.strip()]
    tok = download_tokenizer(MOCHI_SFT2_HF_S3, Path("/tmp/loopv2_tok"))

    results_by_arm: dict[str, dict[str, Any]] = {}
    trials_by_arm_bench: dict[tuple[str, str], list[dict[str, Any]]] = {}

    for arm, bench_map in manifest.items():
        per_bench: dict[str, Any] = {}
        for bench, run_dir in bench_map.items():
            res = score_one_run(run_dir, bench, tok, allow_incomplete=args.allow_incomplete)
            trials_by_arm_bench[(arm, bench)] = res.pop("trials")
            per_bench[bench] = res

        def _agg(blist: list[str]) -> dict[str, Any]:
            avail = [b for b in blist if b in per_bench]
            if not avail:
                return {}
            pb_tot = Counter()
            rpb_tot = Counter()
            for b in avail:
                pb_tot.update(per_bench[b]["period_buckets"])
                rpb_tot.update(per_bench[b]["runaway_period_buckets"])
            return {
                "benchmarks": avail,
                "macro_primary_score": round(float(np.mean([per_bench[b]["primary_score"] for b in avail])), 5),
                "macro_trial_score": round(float(np.mean([per_bench[b]["mean_trial_score"] for b in avail])), 5),
                "macro_strict_rate": round(float(np.mean([per_bench[b]["strict_rate"] for b in avail])), 5),
                "macro_runaway_strict_rate": round(float(np.mean([per_bench[b]["runaway_strict_rate"] for b in avail])), 5),
                "macro_cheap_strict_115_rate": round(float(np.mean([per_bench[b]["cheap_strict_115_rate"] for b in avail])), 5),
                "macro_length_stop_rate": round(float(np.mean([per_bench[b]["length_stop_rate"] for b in avail])), 5),
                "macro_non_strict_length_stop_rate": round(float(np.mean([per_bench[b]["non_strict_length_stop_rate"] for b in avail])), 5),
                "macro_restart_per_1k": round(float(np.mean([per_bench[b]["restart_per_1k_mean"] for b in avail])), 3),
                "period_buckets_sum": dict(pb_tot),
                "runaway_period_buckets_sum": dict(rpb_tot),
            }

        all_benches = list(per_bench.keys())
        heldout_benches = [b for b in all_benches if b not in core_benches]
        results_by_arm[arm] = {
            "core4_macro": _agg(core_benches),
            "heldout_macro": _agg(heldout_benches) if heldout_benches else {},
            "all_macro": _agg(all_benches),
            "per_benchmark": per_bench,
        }

    paired: dict[str, dict[str, Any]] = {}
    for ref in refs:
        if ref not in results_by_arm:
            continue
        paired[ref] = {}
        for arm in manifest:
            if arm == ref:
                continue
            shared_core = [b for b in core_benches if (ref, b) in trials_by_arm_bench and (arm, b) in trials_by_arm_bench]
            shared_all = [b for b in manifest[arm] if (ref, b) in trials_by_arm_bench and (arm, b) in trials_by_arm_bench]
            per_b = {}
            core_b_t, core_t_t = [], []
            all_b_t, all_t_t = [], []
            for b in shared_all:
                bt = trials_by_arm_bench[(ref, b)]
                tt = trials_by_arm_bench[(arm, b)]
                per_b[b] = paired_comparison(bt, tt)
                all_b_t.extend([{**t, "key": f"{b}::{t['key']}"} for t in bt])
                all_t_t.extend([{**t, "key": f"{b}::{t['key']}"} for t in tt])
                if b in shared_core:
                    core_b_t.extend([{**t, "key": f"{b}::{t['key']}"} for t in bt])
                    core_t_t.extend([{**t, "key": f"{b}::{t['key']}"} for t in tt])
            paired[ref][arm] = {
                "core4_micro": paired_comparison(core_b_t, core_t_t) if core_b_t else {},
                "all_micro": paired_comparison(all_b_t, all_t_t) if all_b_t else {},
                "per_benchmark": per_b,
            }

    out = {"arms": results_by_arm, "paired_vs_ref": paired}
    payload = json.dumps(out, indent=2)
    if args.out_s3:
        fs, path = fs_factory.url_to_fs(args.out_s3)
        with fs.open(path, "wb") as f:
            f.write(payload.encode("utf-8"))
    print("LOOPV2_SCORE_JSON_BEGIN")
    print(payload)
    print("LOOPV2_SCORE_JSON_END")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
