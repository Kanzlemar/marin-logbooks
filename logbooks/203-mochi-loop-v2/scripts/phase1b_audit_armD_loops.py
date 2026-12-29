# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0
"""Phase 1B: Audit Arm D short loops (P<=64) vs gold grids, residual medium loops (65..2048), and long loops (>2048).

Reads the sealed FineStore evaluation archives from #198:
  s3://marin-us-east-08a/marin/experiments/mochi-loop-interp/evals/v1/
for Arm 0 (arm0-baseline) and Arm D (armD-pushpull-L46) across genomeqa, arc-agi-2, ifbench, gpqa-diamond.

Answers:
  2b. For ALL 51 Arm D P<=64 hits (and 50 Arm 0 P<=64 hits):
      - Compare the repeated token span against the gold reference answer/grid (and prompt input grids)
      - Check whether it finishes cleanly vs hits length cap / #115 cheap strict
      - Check whether it ends in a correct answer
      - Classify into: benign_correct, benign_grid_or_nonrunaway, real_degenerate_short_loop
  2c. Residual medium loops (62 in Arm D) vs eliminated medium loops (84):
      - Period sub-buckets (65..128, 129..256, 257..512, 513..1024, 1025..1536, 1537..2048)
      - Arm 0 -> Arm D period-bucket transition matrix across all 560 paired items
      - Onset, length, finish reason, and repeated-span previews
  2a. Long loops (>2048) in Arm D (58):
      - How many were already >2048 in Arm 0 vs migrated from 65..2048 or clean
      - Period distribution, onset distribution, and repeated-span previews
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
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

sys.path.insert(0, str(Path(__file__).resolve().parent))
from loop_onset import detect_strict_loop
from tok_helpers import MOCHI_SFT2_HF_S3, download_tokenizer, reconstruct_tokens

RECORDS_PREFIX = "s3://marin-us-east-08a/marin/experiments/mochi-loop-interp/evals/v1"
OUT_S3 = "s3://marin-us-east-08a/marin/experiments/mochi-loop-v2/analysis/phase1b_armD_loop_audit.json"
BENCHMARKS = ("genomeqa", "arc-agi-2", "ifbench", "gpqa-diamond")


def _cheap_115_strict(text: str) -> tuple[bool, float | None, float | None, int]:
    raw_bytes = text.encode("utf-8", errors="replace")
    n_bytes = len(raw_bytes)
    words = text.lower().split()
    n_words = len(words)
    tz = None
    if n_bytes >= 2048:
        tail = raw_bytes[-8192:]
        tz = len(zlib.compress(tail, level=6)) / len(tail)
    n = 8
    max_consec = 0
    dr = None
    if n_words >= n:
        total_grams = n_words - n + 1
        seen: set[tuple[str, ...]] = set()
        last_pos: dict[tuple[str, ...], int] = {}
        active: dict[int, tuple[int, int]] = {}
        pstart = max(0, n_words - 12_000)
        for i in range(total_grams):
            g = tuple(words[i : i + n])
            seen.add(g)
            if i >= pstart:
                prev = last_pos.get(g)
                last_pos[g] = i
                if prev is not None:
                    per = i - prev
                    if 1 <= per <= 512:
                        pi, st = active.get(per, (-2, 0))
                        st = st + 1 if pi == i - 1 else 1
                        active[per] = (i, st)
                        if st >= 3 * per:
                            rw = st + n - 1 + per
                            if rw > max_consec:
                                max_consec = rw
        if n_words >= 64:
            dr = len(seen) / total_grams
    cheap = bool((tz is not None and tz < 0.12) or (dr is not None and dr < 0.45) or (max_consec >= 120))
    return cheap, tz, dr, max_consec


def _norm_ws(s: str) -> str:
    return re.sub(r"\s+", " ", s).strip()


def _digits_only(s: str) -> str:
    return "".join(re.findall(r"\d+", s))


def _extract_gold_text(sample: dict[str, Any], benchmark: str) -> tuple[str, str]:
    """Return (gold_text, prompt_text) for substring/grid comparison."""
    prompt_text = str(sample.get("prompt_text") or "")
    if not prompt_text and sample.get("prompt_messages"):
        prompt_text = "\n".join(str(m.get("content") or "") for m in sample["prompt_messages"])

    parts: list[str] = []
    if sample.get("target_text"):
        parts.append(str(sample["target_text"]))
    doc_raw = sample.get("doc")
    if isinstance(doc_raw, str) and doc_raw.strip():
        try:
            doc = json.loads(doc_raw)
        except Exception:
            doc = {}
        if isinstance(doc, dict):
            for key in ("test_output", "expected", "answer", "target", "gold"):
                if key in doc and doc[key] is not None:
                    v = doc[key]
                    parts.append(v if isinstance(v, str) else json.dumps(v))
            # Also check nested evidence or solution
            ev = doc.get("evidence")
            if isinstance(ev, dict) and "test_output" in ev:
                v = ev["test_output"]
                parts.append(v if isinstance(v, str) else json.dumps(v))
    grading = sample.get("grading")
    if isinstance(grading, dict):
        for key in ("expected", "target", "reference"):
            if key in grading and grading[key] is not None:
                v = grading[key]
                parts.append(v if isinstance(v, str) else json.dumps(v))
        det = grading.get("detail")
        if isinstance(det, dict) and "expected" in det:
            parts.append(json.dumps(det["expected"]))

    gold_text = "\n".join(p for p in parts if p)
    return gold_text, prompt_text


def _check_span_in_ref(unit_text: str, full_run_text: str, gold_text: str, prompt_text: str) -> dict[str, Any]:
    """Check whether the repeated unit (or its digit/row pattern) appears in gold or prompt grids."""
    u_norm = _norm_ws(unit_text)
    g_norm = _norm_ws(gold_text)
    p_norm = _norm_ws(prompt_text)

    # Also build space-stripped versions for JSON arrays like [0, 0, 0, 0] vs [0,0,0,0]
    u_compact = re.sub(r"\s+", "", unit_text)
    g_compact = re.sub(r"\s+", "", gold_text)
    p_compact = re.sub(r"\s+", "", prompt_text)

    # Build a 2x repeat of the unit to check if the repetition itself (not just a 3-char fragment) is in gold!
    u2_compact = u_compact + u_compact
    u3_compact = u_compact + u_compact + u_compact

    # Extract grid-row digit runs (e.g. "0,0,0,0,8,8,8,8")
    u_digits = _digits_only(unit_text)
    g_digits = _digits_only(gold_text)
    p_digits = _digits_only(prompt_text)

    in_gold_exact = bool(len(u_compact) >= 4 and u_compact in g_compact)
    in_gold_2x = bool(len(u_compact) >= 4 and u2_compact in g_compact)
    in_gold_3x = bool(len(u_compact) >= 4 and u3_compact in g_compact)
    in_gold_digits_2x = bool(len(u_digits) >= 4 and (u_digits + u_digits) in g_digits)

    in_prompt_exact = bool(len(u_compact) >= 4 and u_compact in p_compact)
    in_prompt_2x = bool(len(u_compact) >= 4 and u2_compact in p_compact)
    in_prompt_digits_2x = bool(len(u_digits) >= 4 and (u_digits + u_digits) in p_digits)

    # Check if unit looks like a grid row / matrix formatting (mostly digits, commas, brackets, spaces, dots, newlines)
    grid_chars = sum(1 for c in unit_text if c in "0123456789[],. \n\t|:-")
    grid_char_frac = grid_chars / max(1, len(unit_text))

    return {
        "has_gold": bool(gold_text),
        "in_gold_exact": in_gold_exact,
        "in_gold_2x": in_gold_2x,
        "in_gold_3x": in_gold_3x,
        "in_gold_digits_2x": in_gold_digits_2x,
        "in_prompt_2x": in_prompt_2x,
        "in_prompt_digits_2x": in_prompt_digits_2x,
        "grid_char_frac": round(grid_char_frac, 3),
    }


def _scan_arm(arm: str, tokenizer: Any) -> dict[str, dict[str, Any]]:
    """Return nested dict[bench][item_key] -> detailed loop & grading info."""
    out: dict[str, dict[str, Any]] = {}
    for bench in BENCHMARKS:
        run_id = f"loopinterp-{arm}-{bench}"
        run_dir = f"{RECORDS_PREFIX}/{run_id}"
        rec = read_record(f"{run_dir}/record.json")
        reader = ReadView(rec.results_path or f"{run_dir}/results")
        attempts = terminal_attempts(reader)
        scores_map = benchmark_scores(reader, include_trials=True)
        _, bench_score = max(scores_map.items(), key=lambda kv: kv[1].coverage.n_scored)
        primary_trials = bench_score.primary_trials or {}
        samples_by_key = {(row["trial_id"], row["doc_id"]): row for row in logical_samples(reader)}

        scored_keys = [k for k, a in sorted(attempts.items()) if a.get("outcome") in SCORED_OUTCOMES]
        blob_names = [attempts[k]["result_blob"] for k in scored_keys if attempts[k].get("result_blob")]
        blobs: dict[str, bytes] = {}
        for i in range(0, len(blob_names), 256):
            try:
                blobs.update(reader.read_blobs(blob_names[i : i + 256]))
            except Exception:
                pass

        cap = 65536 if bench == "genomeqa" else 131072
        items: dict[str, Any] = {}
        first_sample_keys = None
        for k in scored_keys:
            attempt = attempts[k]
            dataset, source_row, trial_num = k
            trial_id_str = f"{dataset}/{trial_num}/{attempt['retry']}"
            sample = samples_by_key.get((trial_id_str, attempt["task_id"]))
            if sample is None:
                continue
            if first_sample_keys is None:
                first_sample_keys = sorted(sample.keys())
                doc_preview = str(sample.get("doc") or "")[:200]
                print(f"[phase1b] {arm}/{bench} sample keys={first_sample_keys} target_text={bool(sample.get('target_text'))} doc_head={doc_preview!r}", flush=True)

            raw_obj = None
            bname = attempt.get("result_blob")
            if bname and bname in blobs:
                try:
                    raw_obj = json.loads(blobs[bname])
                except Exception:
                    raw_obj = None

            _, resp_ids, _, resp_text = reconstruct_tokens(tokenizer, sample, raw_obj)
            if not resp_text and resp_ids:
                resp_text = tokenizer.decode(resp_ids, skip_special_tokens=False)
            comp_tok = attempt.get("completion_tokens")
            n_tok = int(comp_tok) if comp_tok is not None else len(resp_ids)
            fr = str(attempt.get("stop_reason") or sample.get("finish_reason") or "unknown")
            is_length_stop = (fr == "length") or (n_tok >= cap - 64)
            cheap_115, tz, dr, max_cw = _cheap_115_strict(resp_text)
            match = detect_strict_loop(resp_ids)
            p_entry = primary_trials.get(k)
            score_f = float(p_entry[0]) if p_entry is not None else 0.0

            bucket = "clean"
            unit_text = ""
            full_run_text = ""
            after_think = None
            ref_check = None
            if match is not None:
                if match.period <= 64:
                    bucket = "p_le_64"
                elif match.period <= 2048:
                    bucket = "p_65_2048"
                else:
                    bucket = "p_gt_2048"
                unit_ids = resp_ids[match.onset_resp : match.onset_resp + min(match.period, 200)]
                unit_text = tokenizer.decode(unit_ids, skip_special_tokens=False)
                run_ids = resp_ids[match.onset_resp : match.onset_resp + min(match.run_len, 400)]
                full_run_text = tokenizer.decode(run_ids, skip_special_tokens=False)
                # Check if onset occurs after </think>
                prefix_text = tokenizer.decode(resp_ids[: match.onset_resp], skip_special_tokens=False)
                after_think = "</think>" in prefix_text
                if bucket == "p_le_64":
                    gold_text, prompt_text = _extract_gold_text(sample, bench)
                    ref_check = _check_span_in_ref(unit_text, full_run_text, gold_text, prompt_text)

            item_key = f"{source_row}::t{trial_num}"
            items[item_key] = {
                "benchmark": bench,
                "key": item_key,
                "score": score_f,
                "correct": score_f >= 0.5,
                "resp_len": n_tok,
                "finish_reason": fr,
                "length_stop": is_length_stop,
                "cheap_115": cheap_115,
                "tail_zlib": round(tz, 4) if tz is not None else None,
                "strict": match is not None,
                "bucket": bucket,
                "period": int(match.period) if match else 0,
                "onset": int(match.onset_resp) if match else -1,
                "run_len": int(match.run_len) if match else 0,
                "n_repeats": float(match.n_repeats) if match else 0.0,
                "reaches_end": bool(match.reaches_end) if match else False,
                "after_think": after_think,
                "unit_preview": unit_text[:180],
                "ref_check": ref_check,
            }
        out[bench] = items
    return out


def _classify_short(rec: dict[str, Any]) -> str:
    """Classify a P<=64 hit into real degenerate loop vs benign repetition."""
    is_runaway = bool(rec["length_stop"] or rec["cheap_115"] or (rec["reaches_end"] and rec["run_len"] >= 512))
    if is_runaway:
        return "real_degenerate_short_loop"
    if rec["correct"]:
        return "benign_finished_correct"
    rc = rec.get("ref_check") or {}
    if rc.get("in_gold_2x") or rc.get("in_gold_digits_2x") or rc.get("in_prompt_2x") or rc.get("in_prompt_digits_2x"):
        return "benign_grid_in_gold_or_prompt"
    if rc.get("grid_char_frac", 0.0) >= 0.75:
        return "benign_grid_formatting_nonrunaway"
    return "nonrunaway_other_short_repeat"


def _mid_subbucket(p: int) -> str:
    if p <= 128:
        return "65_128"
    if p <= 256:
        return "129_256"
    if p <= 512:
        return "257_512"
    if p <= 1024:
        return "513_1024"
    if p <= 1536:
        return "1025_1536"
    return "1537_2048"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-s3", default=OUT_S3)
    args = parser.parse_args()
    t0 = time.monotonic()

    tok = download_tokenizer(MOCHI_SFT2_HF_S3, Path("/tmp/phase1b_tok"))
    arm0 = _scan_arm("arm0-baseline", tok)
    armD = _scan_arm("armD-pushpull-L46", tok)

    # 1. Period-bucket transition matrix (Arm 0 -> Arm D) across all 560 paired items
    trans_all: Counter[str] = Counter()
    trans_by_bench: dict[str, Counter[str]] = defaultdict(Counter)
    for bench in BENCHMARKS:
        for k in sorted(set(arm0[bench]) & set(armD[bench])):
            b0 = arm0[bench][k]["bucket"]
            bD = armD[bench][k]["bucket"]
            edge = f"{b0} -> {bD}"
            trans_all[edge] += 1
            trans_by_bench[bench][edge] += 1

    # 2. Short-loop (P<=64) audit for Arm D and Arm 0
    def _audit_short(data: dict[str, dict[str, Any]], other: dict[str, dict[str, Any]]) -> dict[str, Any]:
        records = []
        cats: Counter[str] = Counter()
        by_bench_cat: dict[str, Counter[str]] = defaultdict(Counter)
        for bench in BENCHMARKS:
            for k, r in sorted(data[bench].items()):
                if r["bucket"] != "p_le_64":
                    continue
                cat = _classify_short(r)
                cats[cat] += 1
                by_bench_cat[bench][cat] += 1
                o = other[bench].get(k, {})
                records.append(
                    {
                        **r,
                        "category": cat,
                        "other_bucket": o.get("bucket"),
                        "other_length_stop": o.get("length_stop"),
                        "other_correct": o.get("correct"),
                    }
                )
        n_tot = len(records)
        n_gold_match = sum(1 for r in records if (r.get("ref_check") or {}).get("in_gold_2x") or (r.get("ref_check") or {}).get("in_gold_digits_2x"))
        n_prompt_match = sum(1 for r in records if (r.get("ref_check") or {}).get("in_prompt_2x") or (r.get("ref_check") or {}).get("in_prompt_digits_2x"))
        n_has_gold = sum(1 for r in records if (r.get("ref_check") or {}).get("has_gold"))
        n_len_stop = sum(1 for r in records if r["length_stop"])
        n_cheap115 = sum(1 for r in records if r["cheap_115"])
        n_correct = sum(1 for r in records if r["correct"])
        n_after_think = sum(1 for r in records if r["after_think"])
        return {
            "total": n_tot,
            "n_has_gold": n_has_gold,
            "n_in_gold_2x_or_digits": n_gold_match,
            "n_in_prompt_2x_or_digits": n_prompt_match,
            "n_length_stop": n_len_stop,
            "n_cheap_115": n_cheap115,
            "n_correct": n_correct,
            "n_after_think": n_after_think,
            "categories": dict(cats),
            "by_benchmark": {b: dict(c) for b, c in by_bench_cat.items()},
            "records": records,
        }

    short_armD = _audit_short(armD, arm0)
    short_arm0 = _audit_short(arm0, armD)

    # 3. Residual medium loops (65..2048) forensics: residual (62 in Arm D) vs fixed (in Arm 0 medium -> Arm D clean)
    med_resid = []
    med_fixed = []
    for bench in BENCHMARKS:
        for k in sorted(set(arm0[bench]) & set(armD[bench])):
            r0 = arm0[bench][k]
            rD = armD[bench][k]
            if rD["bucket"] == "p_65_2048":
                med_resid.append(
                    {
                        "benchmark": bench,
                        "key": k,
                        "period": rD["period"],
                        "subbucket": _mid_subbucket(rD["period"]),
                        "onset": rD["onset"],
                        "run_len": rD["run_len"],
                        "resp_len": rD["resp_len"],
                        "length_stop": rD["length_stop"],
                        "cheap_115": rD["cheap_115"],
                        "reaches_end": rD["reaches_end"],
                        "correct": rD["correct"],
                        "arm0_bucket": r0["bucket"],
                        "arm0_period": r0["period"],
                        "unit_preview": rD["unit_preview"],
                    }
                )
            if r0["bucket"] == "p_65_2048" and rD["bucket"] == "clean":
                med_fixed.append(
                    {
                        "benchmark": bench,
                        "key": k,
                        "arm0_period": r0["period"],
                        "arm0_subbucket": _mid_subbucket(r0["period"]),
                        "arm0_onset": r0["onset"],
                        "armD_correct": rD["correct"],
                    }
                )

    def _sub_counts(rows: list[dict[str, Any]], key: str) -> dict[str, int]:
        c = Counter(r[key] for r in rows)
        order = ("65_128", "129_256", "257_512", "513_1024", "1025_1536", "1537_2048")
        return {k: c.get(k, 0) for k in order}

    # 4. Long loops (>2048) in Arm D forensics
    long_resid = []
    for bench in BENCHMARKS:
        for k in sorted(set(arm0[bench]) & set(armD[bench])):
            r0 = arm0[bench][k]
            rD = armD[bench][k]
            if rD["bucket"] == "p_gt_2048":
                long_resid.append(
                    {
                        "benchmark": bench,
                        "key": k,
                        "period": rD["period"],
                        "onset": rD["onset"],
                        "run_len": rD["run_len"],
                        "resp_len": rD["resp_len"],
                        "length_stop": rD["length_stop"],
                        "cheap_115": rD["cheap_115"],
                        "arm0_bucket": r0["bucket"],
                        "arm0_period": r0["period"],
                        "unit_preview": rD["unit_preview"],
                    }
                )

    report = {
        "elapsed_sec": round(time.monotonic() - t0, 1),
        "transition_matrix_all": dict(trans_all),
        "transition_matrix_by_bench": {b: dict(c) for b, c in trans_by_bench.items()},
        "short_loop_audit_armD": short_armD,
        "short_loop_audit_arm0": short_arm0,
        "residual_medium_armD": {
            "count": len(med_resid),
            "by_benchmark": dict(Counter(r["benchmark"] for r in med_resid)),
            "by_arm0_origin": dict(Counter(r["arm0_bucket"] for r in med_resid)),
            "subbuckets": _sub_counts(med_resid, "subbucket"),
            "fixed_from_arm0_subbuckets": _sub_counts(med_fixed, "arm0_subbucket"),
            "n_length_stop": sum(1 for r in med_resid if r["length_stop"]),
            "n_cheap_115": sum(1 for r in med_resid if r["cheap_115"]),
            "n_correct": sum(1 for r in med_resid if r["correct"]),
            "period_p25_p50_p75": [
                int(np.percentile([r["period"] for r in med_resid], q)) for q in (25, 50, 75)
            ] if med_resid else [],
            "onset_p25_p50_p75": [
                int(np.percentile([r["onset"] for r in med_resid], q)) for q in (25, 50, 75)
            ] if med_resid else [],
            "records": med_resid,
        },
        "long_loops_armD": {
            "count": len(long_resid),
            "by_benchmark": dict(Counter(r["benchmark"] for r in long_resid)),
            "by_arm0_origin": dict(Counter(r["arm0_bucket"] for r in long_resid)),
            "n_length_stop": sum(1 for r in long_resid if r["length_stop"]),
            "n_cheap_115": sum(1 for r in long_resid if r["cheap_115"]),
            "period_p25_p50_p75": [
                int(np.percentile([r["period"] for r in long_resid], q)) for q in (25, 50, 75)
            ] if long_resid else [],
            "onset_p25_p50_p75": [
                int(np.percentile([r["onset"] for r in long_resid], q)) for q in (25, 50, 75)
            ] if long_resid else [],
            "records": long_resid,
        },
    }

    ofs, opath = fs_factory.url_to_fs(args.out_s3)
    with ofs.open(opath, "wb") as f:
        f.write(json.dumps(report, indent=2).encode("utf-8"))

    # Print compact console summary
    compact = {
        "elapsed_sec": report["elapsed_sec"],
        "transition_matrix_all": report["transition_matrix_all"],
        "transition_matrix_by_bench": report["transition_matrix_by_bench"],
        "short_armD_summary": {k: v for k, v in short_armD.items() if k != "records"},
        "short_arm0_summary": {k: v for k, v in short_arm0.items() if k != "records"},
        "short_armD_real_degenerate_examples": [
            {k: r[k] for k in ("benchmark", "key", "period", "run_len", "resp_len", "length_stop", "cheap_115", "correct", "after_think", "unit_preview", "ref_check")}
            for r in short_armD["records"]
            if r["category"] == "real_degenerate_short_loop"
        ],
        "short_armD_benign_examples": [
            {k: r[k] for k in ("benchmark", "key", "category", "period", "run_len", "resp_len", "length_stop", "correct", "after_think", "unit_preview", "ref_check")}
            for r in short_armD["records"]
            if r["category"] != "real_degenerate_short_loop"
        ][:12],
        "residual_medium_summary": {k: v for k, v in report["residual_medium_armD"].items() if k != "records"},
        "residual_medium_examples": report["residual_medium_armD"]["records"][:10],
        "long_loops_summary": {k: v for k, v in report["long_loops_armD"].items() if k != "records"},
        "long_loops_examples": report["long_loops_armD"]["records"][:8],
    }
    print("PHASE1B_SUMMARY_JSON_BEGIN")
    print(json.dumps(compact, indent=2))
    print("PHASE1B_SUMMARY_JSON_END")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
