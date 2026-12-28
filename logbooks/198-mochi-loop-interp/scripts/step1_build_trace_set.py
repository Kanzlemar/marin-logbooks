# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0
"""Step 1: Build and freeze matched Mochi SFT2 strict-loop + control trace set in-region.

Runs inside a cw-us-east-08a CPU Iris job (BATCH priority, /benfeuer/loopinterp-).
Reads Mochi SFT2 (step-404731) canonical marin-2026-12-10 FineStore eval archives from
s3://marin-us-east-02a/marin/evals, joins #115 stage2 LLM verdicts, extracts exact token IDs
(preferring rolloutengine prompt_token_ids/response_token_ids from result_blob, with
checkpoint tokenizer fallback), detects exact token-level strict-loop onset and primitive
period, matches each strict-loop trace to a same-benchmark length-matched non-loop control,
and writes the frozen dataset + manifest + intervention prompt bank to S3.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import gzip
import hashlib
import json
import os
import random
import sys
import time
from collections import Counter, defaultdict
from collections.abc import Mapping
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
from transformers import AutoTokenizer

from loop_onset import StrictLoopMatch, detect_strict_loop, max_exact_periodic_run

EVAL_ROOT = "s3://marin-us-east-02a/marin/evals"
STAGE2_VERDICTS_S3 = "s3://marin-us-east-02a/marin/experiments/mochi-loop-audit/stage2/verdicts_mochi_sft2.jsonl.gz"
MOCHI_SFT2_HF_S3 = "s3://marin-us-east-08a/marin/models/mochi-sft2/ricardo-lean-repair-books/step-404731/hf"
OUT_S3_PREFIX = "s3://marin-us-east-08a/marin/experiments/mochi-loop-interp/traces/v2"

# Canonical Mochi SFT2 (step-404731) single-turn/chat runs from #115 run_manifest.csv (4d6609db2).
SFT2_CHAT_RUNS: dict[str, str] = {
    "arc-agi-2": "policy-marin-2026-12-10-mochi-sft2-step404731-arc-agi-2-81f9c59155f3688051933d2b5a00b4bd-fb309f94f982-a1",
    "facts-grounding-v2": "policy-marin-2026-12-10-mochi-sft2-step404731-facts-grounding-v2-25e601333220f2661a61c0d9ecdb4e5b-261fe732011b-a1",
    "frontierscience-olympiad": "policy-marin-2026-12-10-mochi-sft2-step404731-frontierscience-olympiad-fc2574d7cf378d81debb735a148cb0ac-261fe732011b-a1",
    "frontierscience-research": "policy-marin-2026-12-10-mochi-sft2-step404731-frontierscience-research-b797d5e39d22db274e4b3d2f3b6b5dc1-261fe732011b-a1",
    "genomeqa": "policy-marin-2026-12-10-mochi-sft2-step404731-genomeqa-da8094a993afcc7322460481feae692a-fb309f94f982-a1",
    "gpqa-diamond": "policy-marin-2026-12-10-mochi-sft2-step404731-gpqa-diamond-ad982772e82d9b3e1e6ee0ba9f741397-261fe732011b-a1",
    "ifbench": "policy-marin-2026-12-10-mochi-sft2-step404731-ifbench-b1a7de4540be9aa2598a903bc7eb1cab-261fe732011b-a1",
    "imo-answerbench": "policy-marin-2026-12-10-mochi-sft2-step404731-imo-answerbench-f297dffe05c56700c2df24f4d77bbaa0-261fe732011b-a1",
    "imo-proofbench": "policy-marin-2026-12-10-mochi-sft2-step404731-imo-proofbench-e29d77f8165d61040b4aadfdfc965f77-fb309f94f982-a1",
    "livecodebench": "policy-marin-2026-12-10-mochi-sft2-step404731-livecodebench-bf8c09013c94cbe5d86d2a5009099603-261fe732011b-a1",
    "longbench-v2": "policy-marin-2026-12-10-mochi-sft2-step404731-longbench-v2-c25c48a592679cd9dc152a23ec4064e3-261fe732011b-a1",
    "multichallenge": "policy-marin-2026-12-10-mochi-sft2-step404731-multichallenge-5e7f6721093624cf5f7d84e8eb3eea4a-261fe732011b-a1",
    "pdbthink": "policy-marin-2026-12-10-mochi-sft2-step404731-pdbthink-be7f3ee9f9f0d2dabe04a8f11d6ecfbe-261fe732011b-a1",
    "physics-verified": "policy-marin-2026-12-10-mochi-sft2-step404731-physics-verified-55c61d5f8d75f8b2b589665f7cdbd3ad-fb309f94f982-a1",
    "supergpqa-2500": "policy-marin-2026-12-10-mochi-sft2-step404731-supergpqa-2500-8cc0e4c62257aa49bdb405950f7d225f-fb309f94f982-a1",
}

# Held-out validation benchmarks (never used to fit linear probes; covers science, math, bio, IF).
VAL_BENCHMARKS = frozenset({"gpqa-diamond", "imo-proofbench", "ifbench", "pdbthink"})

RNG_SEED = 20261228


def _read_s3_bytes(url: str) -> bytes:
    fs, path = fs_factory.url_to_fs(url)
    with fs.open(path, "rb") as f:
        return f.read()


def _write_s3_bytes(url: str, data: bytes) -> None:
    fs, path = fs_factory.url_to_fs(url)
    parent = os.path.dirname(path)
    if parent:
        try:
            fs.makedirs(parent, exist_ok=True)
        except Exception:
            pass
    with fs.open(path, "wb") as f:
        f.write(data)


def _download_tokenizer(hf_s3_dir: str, local_dir: Path) -> Any:
    """Download only tokenizer files from the in-region S3 checkpoint directory."""
    local_dir.mkdir(parents=True, exist_ok=True)
    fs, base = fs_factory.url_to_fs(hf_s3_dir.rstrip("/"))
    tok_files = (
        "tokenizer.json",
        "tokenizer_config.json",
        "special_tokens_map.json",
        "chat_template.jinja",
    )
    for fname in tok_files:
        remote = f"{base}/{fname}"
        if fs.exists(remote):
            with fs.open(remote, "rb") as src, open(local_dir / fname, "wb") as dst:
                dst.write(src.read())
    tok = AutoTokenizer.from_pretrained(str(local_dir), local_files_only=True)
    return tok


def _extract_tokens_from_blob(raw_obj: dict[str, Any]) -> tuple[list[int], list[int], list[dict[str, Any]] | None]:
    """Try extracting exact rolloutengine prompt_token_ids & response_token_ids from a result_blob."""
    convs = raw_obj.get("conversations") or []
    if not convs:
        return [], [], None
    conv = convs[-1]
    p_ids = conv.get("prompt_token_ids") or []
    r_ids = conv.get("response_token_ids") or []
    messages = conv.get("messages")
    if (not p_ids or not r_ids) and conv.get("steps"):
        step0 = conv["steps"][0]
        turn = step0.get("turn") or {}
        if not p_ids:
            p_ids = turn.get("prompt_token_ids") or []
        if not r_ids:
            r_ids = turn.get("response_token_ids") or []
    return list(p_ids), list(r_ids), messages


def _reconstruct_tokens(
    tokenizer: Any,
    sample: dict[str, Any],
    raw_obj: dict[str, Any] | None,
) -> tuple[list[int], list[int], str, list[dict[str, Any]]]:
    """Return (prompt_ids, response_ids, source_tag, prompt_messages)."""
    prompt_messages = sample.get("prompt_messages") or []
    if not prompt_messages and sample.get("prompt_text"):
        prompt_messages = [{"role": "user", "content": str(sample["prompt_text"])}]

    if raw_obj is not None:
        p_ids, r_ids, blob_msgs = _extract_tokens_from_blob(raw_obj)
        if not prompt_messages and blob_msgs:
            prompt_messages = [m for m in blob_msgs if m.get("role") != "assistant"]
        if p_ids and r_ids:
            return p_ids, r_ids, "exact_rollout", prompt_messages

    # Fallback: render prompt with Mochi's exact chat template (enable_thinking=True).
    if prompt_messages:
        try:
            rendered = tokenizer.apply_chat_template(
                prompt_messages,
                add_generation_prompt=True,
                enable_thinking=True,
                tokenize=True,
            )
            if isinstance(rendered, Mapping) or hasattr(rendered, "input_ids"):
                rendered = rendered["input_ids"]
            prompt_ids = [int(t) for t in rendered]
        except Exception:
            prompt_text = "\n\n".join(str(m.get("content") or "") for m in prompt_messages)
            prompt_ids = [int(t) for t in tokenizer(prompt_text, add_special_tokens=True)["input_ids"]]
    else:
        prompt_ids = [int(t) for t in tokenizer(str(sample.get("prompt_text") or ""), add_special_tokens=True)["input_ids"]]

    # Raw assistant response text.
    resp_text = ""
    if raw_obj is not None:
        convs = raw_obj.get("conversations") or []
        if convs and convs[-1].get("steps"):
            turn = (convs[-1]["steps"][0] or {}).get("turn") or {}
            raw_msg = (turn.get("metadata") or {}).get("evaluation_raw_message") or turn.get("message") or {}
            if isinstance(raw_msg, dict):
                reasoning = raw_msg.get("reasoning_content") or raw_msg.get("reasoning") or ""
                content = raw_msg.get("content") or ""
                if reasoning and content:
                    resp_text = f"<think>\n{reasoning}\n</think>\n{content}"
                elif reasoning:
                    resp_text = f"<think>\n{reasoning}"
                else:
                    resp_text = content
    if not resp_text:
        resp_text = str(sample.get("output") or "")
    resp_ids = [int(t) for t in tokenizer(resp_text, add_special_tokens=False)["input_ids"]]
    assert prompt_ids and isinstance(prompt_ids[0], int), f"Invalid prompt_ids: {prompt_ids[:5]}"
    return prompt_ids, resp_ids, "retokenized", prompt_messages


def _period_bucket(period: int) -> str:
    if period <= 16:
        return "p_1_16"
    if period <= 64:
        return "p_17_64"
    if period <= 256:
        return "p_65_256"
    if period <= 2048:
        return "p_257_2048"
    return "p_gt_2048"


def _eval_window_len(prompt_len: int, onset_resp: int, period: int, resp_len: int) -> int:
    """Compute teacher-forced evaluation length covering prompt + pre-onset + 4..6 loop repeats."""
    post_need = min(max(6 * period, 1024), max(4 * period, 2048))
    return min(prompt_len + resp_len, prompt_len + onset_resp + post_need)


def scan_benchmark(
    benchmark: str,
    run_id: str,
    verdicts_by_uid: dict[str, dict[str, Any]],
    tokenizer: Any,
    *,
    max_eval_len: int,
    max_scan_per_bench: int | None,
) -> dict[str, Any]:
    """Scan one Mochi SFT2 FineStore benchmark archive and collect strict-loop & control candidates."""
    t0 = time.monotonic()
    rec = read_record(f"{EVAL_ROOT}/{run_id}/record.json")
    reader = ReadView(rec.results_path)
    attempts = terminal_attempts(reader)
    scores_map = benchmark_scores(reader, include_trials=True)
    _, bench_score = max(scores_map.items(), key=lambda kv: kv[1].coverage.n_scored)
    primary_trials = bench_score.primary_trials or {}

    samples_by_key: dict[tuple[str, str], dict[str, Any]] = {}
    for row in logical_samples(reader):
        samples_by_key[(row["trial_id"], row["doc_id"])] = row

    scored_keys = [k for k, a in sorted(attempts.items()) if a.get("outcome") in SCORED_OUTCOMES]
    rng = random.Random(RNG_SEED + hash(benchmark) % 100_000)

    # For very large benchmarks (e.g. genomeqa 4693, supergpqa 2500), keep ALL #115-judged trials
    # plus a stratified random sample up to max_scan_per_bench so Stage 1 finishes in minutes.
    if max_scan_per_bench is not None and len(scored_keys) > max_scan_per_bench:
        judged_keys = []
        len_keys = []
        pass_keys = []
        other_keys = []
        for k in scored_keys:
            a = attempts[k]
            uid = f"mochi_sft2|{benchmark}|{k[1]}|t{k[2]}"
            if uid in verdicts_by_uid:
                judged_keys.append(k)
            elif a.get("stop_reason") == "length":
                len_keys.append(k)
            else:
                p_entry = primary_trials.get(k)
                if p_entry is not None and float(p_entry[0]) >= 1.0 - 1e-9:
                    pass_keys.append(k)
                else:
                    other_keys.append(k)
        rng.shuffle(len_keys)
        rng.shuffle(pass_keys)
        rng.shuffle(other_keys)
        rem = max(0, max_scan_per_bench - len(judged_keys))
        take_len = min(len(len_keys), rem // 2)
        take_pass = min(len(pass_keys), (rem - take_len) * 2 // 3)
        take_other = min(len(other_keys), rem - take_len - take_pass)
        selected_keys = judged_keys + len_keys[:take_len] + pass_keys[:take_pass] + other_keys[:take_other]
    else:
        selected_keys = scored_keys

    # Batch-read result_blobs for selected trials to get exact rolloutengine token IDs when present.
    blob_names = [
        attempts[k]["result_blob"]
        for k in selected_keys
        if attempts[k].get("result_blob")
    ]
    blobs: dict[str, bytes] = {}
    chunk_size = 256
    for i in range(0, len(blob_names), chunk_size):
        chunk = blob_names[i : i + chunk_size]
        try:
            blobs.update(reader.read_blobs(chunk))
        except Exception as exc:
            print(f"[{benchmark}] read_blobs chunk {i} failed: {exc}", file=sys.stderr, flush=True)

    strict_candidates: list[dict[str, Any]] = []
    control_candidates: list[dict[str, Any]] = []
    rambling_candidates: list[dict[str, Any]] = []

    token_sources: Counter[str] = Counter()
    period_buckets: Counter[str] = Counter()
    onset_positions: list[int] = []
    periods_all: list[int] = []
    n_scanned = 0
    n_exact_strict = 0
    n_strict_within_len = 0
    n_retok_mismatch = 0

    for k in selected_keys:
        attempt = attempts[k]
        dataset, source_row, trial_num = k
        trial_id_str = f"{dataset}/{trial_num}/{attempt['retry']}"
        sample = samples_by_key.get((trial_id_str, attempt["task_id"]))
        if sample is None:
            continue
        n_scanned += 1
        uid = f"mochi_sft2|{benchmark}|{source_row}|t{trial_num}"
        verdict = verdicts_by_uid.get(uid)

        raw_obj = None
        bname = attempt.get("result_blob")
        if bname and bname in blobs:
            try:
                raw_obj = json.loads(blobs[bname])
            except Exception:
                raw_obj = None

        prompt_ids, resp_ids, tok_source, prompt_messages = _reconstruct_tokens(tokenizer, sample, raw_obj)
        token_sources[tok_source] += 1
        if not resp_ids:
            continue

        comp_tok = attempt.get("completion_tokens")
        len_diff = abs(len(resp_ids) - int(comp_tok)) if comp_tok is not None else 0
        if tok_source == "retokenized" and comp_tok and len_diff > max(64, 0.1 * int(comp_tok)):
            n_retok_mismatch += 1

        grading = sample.get("grading") or {}
        p_entry = primary_trials.get(k)
        score_val = float(p_entry[0]) if p_entry is not None else float(grading.get("score") or 0.0)
        passed = bool(grading["passed"]) if isinstance(grading.get("passed"), bool) else bool(score_val >= 1.0 - 1e-9)
        stop_reason = attempt.get("stop_reason")

        match: StrictLoopMatch | None = detect_strict_loop(
            resp_ids,
            max_period=4096,
            min_repeats=3.0,
            min_run_tokens=64,
        )

        if match is not None:
            n_exact_strict += 1
            period_buckets[_period_bucket(match.period)] += 1
            onset_positions.append(match.onset_resp)
            periods_all.append(match.period)

            eval_len = _eval_window_len(len(prompt_ids), match.onset_resp, match.period, len(resp_ids))
            # Need at least max(256, 2*period) pre-onset response tokens for clean pre-onset baseline.
            min_pre_onset = max(256, min(2 * match.period, 1024))
            if eval_len <= max_eval_len and match.onset_resp >= min_pre_onset:
                n_strict_within_len += 1
                unit_preview = tokenizer.decode(
                    resp_ids[match.onset_resp : match.onset_resp + min(match.period, 80)],
                    skip_special_tokens=False,
                )
                strict_candidates.append(
                    {
                        "uid": uid,
                        "benchmark": benchmark,
                        "split": "val" if benchmark in VAL_BENCHMARKS else "train",
                        "role": "strict_loop",
                        "source_row": source_row,
                        "trial_num": trial_num,
                        "run_id": run_id,
                        "score": score_val,
                        "passed": passed,
                        "stop_reason": stop_reason,
                        "audit_label": verdict.get("final_label") if verdict else None,
                        "token_source": tok_source,
                        "token_len_diff": len_diff,
                        "prompt_len": len(prompt_ids),
                        "resp_len": len(resp_ids),
                        "eval_len": eval_len,
                        "onset_resp": match.onset_resp,
                        "onset_abs": len(prompt_ids) + match.onset_resp,
                        "proto_start_abs": len(prompt_ids) + match.proto_start_resp,
                        "period": match.period,
                        "period_bucket": _period_bucket(match.period),
                        "run_len": match.run_len,
                        "n_repeats": match.n_repeats,
                        "reaches_end": match.reaches_end,
                        "loop_unit_preview": unit_preview[:300],
                        "prompt_messages": prompt_messages,
                        "eval_token_ids": (prompt_ids + resp_ids)[:eval_len],
                    }
                )
        else:
            audit_label = verdict.get("final_label") if verdict else None
            max_small_run = max_exact_periodic_run(resp_ids, max_period=1024)
            # Pure rambling loop candidate (LLM-judged rambling_loop, OR length-stopped non-verbatim fallback).
            is_rambling = (audit_label == "rambling_loop") or (
                not verdicts_by_uid and stop_reason == "length" and not passed and len(resp_ids) >= 4096
            )
            if is_rambling and max_small_run < 32 and len(prompt_ids) + 512 <= max_eval_len:
                eval_len = min(len(prompt_ids) + len(resp_ids), max_eval_len)
                rambling_candidates.append(
                    {
                        "uid": uid,
                        "benchmark": benchmark,
                        "split": "val" if benchmark in VAL_BENCHMARKS else "train",
                        "role": "rambling_loop",
                        "source_row": source_row,
                        "trial_num": trial_num,
                        "run_id": run_id,
                        "score": score_val,
                        "passed": passed,
                        "stop_reason": stop_reason,
                        "audit_label": audit_label,
                        "token_source": tok_source,
                        "token_len_diff": len_diff,
                        "prompt_len": len(prompt_ids),
                        "resp_len": len(resp_ids),
                        "eval_len": eval_len,
                        "prompt_messages": prompt_messages,
                        "eval_token_ids": (prompt_ids + resp_ids)[:eval_len],
                    }
                )
            # Clean non-loop control candidate: no periodic repeat >= 32, not length-stopped, not flagged.
            elif (
                max_small_run < 32
                and stop_reason != "length"
                and stop_reason != "total_turn_timeout"
                and audit_label not in ("strict_loop", "rambling_loop")
                and len(resp_ids) >= 512
            ):
                control_candidates.append(
                    {
                        "uid": uid,
                        "benchmark": benchmark,
                        "split": "val" if benchmark in VAL_BENCHMARKS else "train",
                        "role": "non_loop_control",
                        "source_row": source_row,
                        "trial_num": trial_num,
                        "run_id": run_id,
                        "score": score_val,
                        "passed": passed,
                        "stop_reason": stop_reason,
                        "audit_label": audit_label,
                        "token_source": tok_source,
                        "token_len_diff": len_diff,
                        "prompt_len": len(prompt_ids),
                        "resp_len": len(resp_ids),
                        "total_len": len(prompt_ids) + len(resp_ids),
                        "prompt_messages": prompt_messages,
                        "full_token_ids": prompt_ids + resp_ids,
                    }
                )

    elapsed = round(time.monotonic() - t0, 1)
    print(
        f"[{benchmark}] scanned={n_scanned}/{len(scored_keys)} strict={n_exact_strict} "
        f"(eligible={n_strict_within_len}) controls={len(control_candidates)} "
        f"rambling={len(rambling_candidates)} sources={dict(token_sources)} ({elapsed}s)",
        file=sys.stderr,
        flush=True,
    )
    return {
        "benchmark": benchmark,
        "run_id": run_id,
        "n_scored": len(scored_keys),
        "n_scanned": n_scanned,
        "n_exact_strict": n_exact_strict,
        "n_strict_within_len": n_strict_within_len,
        "n_controls": len(control_candidates),
        "n_rambling": len(rambling_candidates),
        "n_retok_mismatch": n_retok_mismatch,
        "token_sources": dict(token_sources),
        "period_buckets": dict(period_buckets),
        "onset_quantiles": (
            {
                "p10": int(np.percentile(onset_positions, 10)),
                "p25": int(np.percentile(onset_positions, 25)),
                "p50": int(np.percentile(onset_positions, 50)),
                "p75": int(np.percentile(onset_positions, 75)),
                "p90": int(np.percentile(onset_positions, 90)),
            }
            if onset_positions
            else None
        ),
        "period_quantiles": (
            {
                "p10": int(np.percentile(periods_all, 10)),
                "p25": int(np.percentile(periods_all, 25)),
                "p50": int(np.percentile(periods_all, 50)),
                "p75": int(np.percentile(periods_all, 75)),
                "p90": int(np.percentile(periods_all, 90)),
            }
            if periods_all
            else None
        ),
        "strict_candidates": strict_candidates,
        "control_candidates": control_candidates,
        "rambling_candidates": rambling_candidates,
    }


def select_matched_pairs(
    bench_result: dict[str, Any],
    *,
    max_pairs: int,
    max_eval_len: int,
    rng: random.Random,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Select period-stratified strict-loop traces and 1-to-1 length-matched controls for one benchmark."""
    stricts = list(bench_result["strict_candidates"])
    controls = list(bench_result["control_candidates"])
    if not stricts or not controls:
        return [], []

    # Prioritize: exact_rollout tokens, LLM-judged strict_loop, reaches_end, then diverse period buckets.
    by_bucket: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for s in stricts:
        by_bucket[s["period_bucket"]].append(s)
    for b_list in by_bucket.values():
        rng.shuffle(b_list)
        b_list.sort(
            key=lambda x: (
                0 if x["token_source"] == "exact_rollout" else 1,
                0 if x["audit_label"] == "strict_loop" else 1,
                0 if x["reaches_end"] else 1,
            )
        )

    # Round-robin across period buckets so we sample short, medium, long, and >2048 periods evenly.
    chosen_strict: list[dict[str, Any]] = []
    bucket_order = ["p_1_16", "p_17_64", "p_65_256", "p_257_2048", "p_gt_2048"]
    while len(chosen_strict) < max_pairs:
        progressed = False
        for b in bucket_order:
            if by_bucket[b] and len(chosen_strict) < max_pairs:
                chosen_strict.append(by_bucket[b].pop(0))
                progressed = True
        if not progressed:
            break

    # Greedy 1-to-1 length matching (harder/longer strict traces matched first, preferring passed controls).
    chosen_strict.sort(key=lambda x: -x["eval_len"])
    used_ctrl: set[int] = set()
    pairs_strict: list[dict[str, Any]] = []
    pairs_ctrl: list[dict[str, Any]] = []

    for s in chosen_strict:
        target_resp = s["eval_len"] - s["prompt_len"]
        target_onset = s["onset_resp"]
        best_idx = None
        best_cost = float("inf")
        for idx, c in enumerate(controls):
            if idx in used_ctrl:
                continue
            # Require control response to have at least enough room for pre-onset + 256 tokens post-pseudo-onset.
            if c["resp_len"] < max(512, min(target_onset + 256, 1024)):
                continue
            # Length ratio cost + small penalty if control failed or is much shorter than target onset.
            len_ratio_err = abs(np.log((c["resp_len"] + 1) / (target_resp + 1)))
            short_onset_pen = 2.0 if c["resp_len"] < target_onset + 256 else 0.0
            fail_pen = 0.0 if c["passed"] else 0.3
            source_pen = 0.0 if c["token_source"] == "exact_rollout" else 0.5
            cost = len_ratio_err + short_onset_pen + fail_pen + source_pen
            if cost < best_cost:
                best_cost = cost
                best_idx = idx
        if best_idx is None:
            continue
        used_ctrl.add(best_idx)
        c = controls[best_idx]
        pair_id = f"{s['benchmark']}_pair_{len(pairs_strict):03d}"

        # Match control pseudo-onset to strict trace's onset_resp (clamped safely inside control response).
        ctrl_eval_len = min(c["total_len"], max_eval_len, c["prompt_len"] + max(target_resp, min(c["resp_len"], target_onset + 1024)))
        ctrl_resp_kept = ctrl_eval_len - c["prompt_len"]
        min_ctrl_onset = max(256, min(2 * s["period"], ctrl_resp_kept // 2))
        max_ctrl_onset = max(min_ctrl_onset, ctrl_resp_kept - 256)
        ctrl_onset_resp = int(min(max(target_onset, min_ctrl_onset), max_ctrl_onset))

        s_rec = dict(s)
        s_rec["pair_id"] = pair_id
        s_rec["paired_uid"] = c["uid"]

        c_rec = {
            "uid": c["uid"],
            "pair_id": pair_id,
            "paired_uid": s["uid"],
            "benchmark": c["benchmark"],
            "split": c["split"],
            "role": "non_loop_control",
            "source_row": c["source_row"],
            "trial_num": c["trial_num"],
            "run_id": c["run_id"],
            "score": c["score"],
            "passed": c["passed"],
            "stop_reason": c["stop_reason"],
            "audit_label": c["audit_label"],
            "token_source": c["token_source"],
            "token_len_diff": c["token_len_diff"],
            "prompt_len": c["prompt_len"],
            "resp_len": c["resp_len"],
            "eval_len": ctrl_eval_len,
            "onset_resp": ctrl_onset_resp,
            "onset_abs": c["prompt_len"] + ctrl_onset_resp,
            "proto_start_abs": max(c["prompt_len"], c["prompt_len"] + ctrl_onset_resp - s["period"]),
            "period": s["period"],
            "period_bucket": s["period_bucket"],
            "run_len": 0,
            "n_repeats": 0.0,
            "reaches_end": False,
            "loop_unit_preview": "",
            "prompt_messages": c["prompt_messages"],
            "eval_token_ids": c["full_token_ids"][:ctrl_eval_len],
        }
        pairs_strict.append(s_rec)
        pairs_ctrl.append(c_rec)

    return pairs_strict, pairs_ctrl


def main() -> int:
    parser = argparse.ArgumentParser(description="Build frozen matched Mochi SFT2 strict-loop trace set.")
    parser.add_argument("--out-prefix", default=OUT_S3_PREFIX)
    parser.add_argument("--max-eval-len", type=int, default=24576)
    parser.add_argument("--max-pairs-per-bench", type=int, default=14)
    parser.add_argument("--max-scan-per-bench", type=int, default=600)
    parser.add_argument("--max-rambling", type=int, default=32)
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()

    t_start = time.monotonic()
    tok_dir = Path("/tmp/mochi_sft2_tokenizer")
    print(f"Downloading tokenizer from {MOCHI_SFT2_HF_S3} -> {tok_dir}", file=sys.stderr, flush=True)
    tokenizer = _download_tokenizer(MOCHI_SFT2_HF_S3, tok_dir)

    print(f"Checking #115 stage2 verdicts at {STAGE2_VERDICTS_S3}", file=sys.stderr, flush=True)
    verdicts_by_uid: dict[str, dict[str, Any]] = {}
    try:
        verdicts_raw = gzip.decompress(_read_s3_bytes(STAGE2_VERDICTS_S3)).decode("utf-8")
        for line in verdicts_raw.splitlines():
            if not line.strip():
                continue
            obj = json.loads(line)
            verdicts_by_uid[obj["uid"]] = obj
        print(f"Loaded {len(verdicts_by_uid)} #115 LLM verdicts for mochi_sft2", file=sys.stderr, flush=True)
    except FileNotFoundError:
        print(f"Stage2 verdicts not found at {STAGE2_VERDICTS_S3}; checking parent dir...", file=sys.stderr, flush=True)
        try:
            fs_audit, p_audit = fs_factory.url_to_fs("s3://marin-us-east-02a/marin/experiments/mochi-loop-audit")
            print(f"Audit dir listing: {fs_audit.ls(p_audit)[:20]}", file=sys.stderr, flush=True)
        except Exception as exc:
            print(f"Audit dir listing unavailable ({exc}); continuing with exact token-level detection.", file=sys.stderr, flush=True)

    bench_results: list[dict[str, Any]] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
        futs = {
            pool.submit(
                scan_benchmark,
                bench,
                run_id,
                verdicts_by_uid,
                tokenizer,
                max_eval_len=args.max_eval_len,
                max_scan_per_bench=args.max_scan_per_bench,
            ): bench
            for bench, run_id in sorted(SFT2_CHAT_RUNS.items())
        }
        for fut in concurrent.futures.as_completed(futs):
            bench_results.append(fut.result())
    bench_results.sort(key=lambda r: r["benchmark"])

    rng = random.Random(RNG_SEED)
    all_strict: list[dict[str, Any]] = []
    all_ctrl: list[dict[str, Any]] = []
    all_rambling: list[dict[str, Any]] = []
    bench_census: list[dict[str, Any]] = []

    for res in bench_results:
        s_list, c_list = select_matched_pairs(
            res,
            max_pairs=args.max_pairs_per_bench,
            max_eval_len=args.max_eval_len,
            rng=rng,
        )
        all_strict.extend(s_list)
        all_ctrl.extend(c_list)
        all_rambling.extend(res["rambling_candidates"])
        bench_census.append(
            {
                "benchmark": res["benchmark"],
                "split": "val" if res["benchmark"] in VAL_BENCHMARKS else "train",
                "run_id": res["run_id"],
                "n_scored": res["n_scored"],
                "n_scanned": res["n_scanned"],
                "n_exact_strict": res["n_exact_strict"],
                "n_strict_within_len": res["n_strict_within_len"],
                "n_controls_pool": res["n_controls"],
                "n_rambling_pool": res["n_rambling"],
                "n_pairs_selected": len(s_list),
                "token_sources": res["token_sources"],
                "n_retok_mismatch": res["n_retok_mismatch"],
                "period_buckets": res["period_buckets"],
                "onset_quantiles": res["onset_quantiles"],
                "period_quantiles": res["period_quantiles"],
            }
        )

    rng.shuffle(all_rambling)
    chosen_rambling = all_rambling[: args.max_rambling]
    for idx, r in enumerate(chosen_rambling):
        r["pair_id"] = f"rambling_{idx:03d}"
        r["paired_uid"] = None
        r["onset_resp"] = r["resp_len"] // 2
        r["onset_abs"] = r["prompt_len"] + r["onset_resp"]
        r["proto_start_abs"] = r["prompt_len"]
        r["period"] = 64
        r["period_bucket"] = "rambling"
        r["run_len"] = 0
        r["n_repeats"] = 0.0
        r["reaches_end"] = False
        r["loop_unit_preview"] = ""

    # Combine into deterministic trace_set.jsonl.gz
    full_records = all_strict + all_ctrl + chosen_rambling
    for idx, rec in enumerate(full_records):
        rec["trace_idx"] = idx

    jsonl_bytes = ("\n".join(json.dumps(r, ensure_ascii=False) for r in full_records) + "\n").encode("utf-8")
    gz_bytes = gzip.compress(jsonl_bytes, compresslevel=5)
    sha256_jsonl = hashlib.sha256(jsonl_bytes).hexdigest()

    # Build a compact intervention prompt bank (prompts from strict-loop trials + matched controls)
    # for Step 4 generation measurements without re-reading FineStore archives.
    prompt_bank = [
        {
            "uid": r["uid"],
            "pair_id": r["pair_id"],
            "benchmark": r["benchmark"],
            "split": r["split"],
            "baseline_role": r["role"],
            "baseline_score": r["score"],
            "baseline_passed": r["passed"],
            "baseline_period": r["period"],
            "baseline_onset_resp": r["onset_resp"],
            "source_row": r["source_row"],
            "run_id": r["run_id"],
            "prompt_messages": r["prompt_messages"],
        }
        for r in (all_strict + all_ctrl)
    ]
    prompt_gz = gzip.compress(
        ("\n".join(json.dumps(p, ensure_ascii=False) for p in prompt_bank) + "\n").encode("utf-8"),
        compresslevel=5,
    )

    out_prefix = args.out_prefix.rstrip("/")
    _write_s3_bytes(f"{out_prefix}/trace_set.jsonl.gz", gz_bytes)
    _write_s3_bytes(f"{out_prefix}/prompts_for_intervention.jsonl.gz", prompt_gz)

    # Summary statistics for manifest
    selected_periods = [r["period"] for r in all_strict]
    selected_onsets = [r["onset_resp"] for r in all_strict]
    selected_strict_lens = [r["eval_len"] for r in all_strict]
    selected_ctrl_lens = [r["eval_len"] for r in all_ctrl]

    manifest = {
        "version": "v1",
        "checkpoint": "mochi_sft2_step404731",
        "checkpoint_s3": MOCHI_SFT2_HF_S3,
        "trace_set_s3": f"{out_prefix}/trace_set.jsonl.gz",
        "prompts_s3": f"{out_prefix}/prompts_for_intervention.jsonl.gz",
        "trace_set_sha256_uncompressed": sha256_jsonl,
        "trace_set_gz_bytes": len(gz_bytes),
        "elapsed_sec": round(time.monotonic() - t_start, 1),
        "max_eval_len": args.max_eval_len,
        "val_benchmarks": sorted(VAL_BENCHMARKS),
        "counts": {
            "total_traces": len(full_records),
            "strict_loop": len(all_strict),
            "non_loop_control": len(all_ctrl),
            "rambling_loop": len(chosen_rambling),
            "train_pairs": sum(1 for r in all_strict if r["split"] == "train"),
            "val_pairs": sum(1 for r in all_strict if r["split"] == "val"),
            "total_eval_tokens": sum(r["eval_len"] for r in full_records),
        },
        "selected_period_buckets": dict(Counter(r["period_bucket"] for r in all_strict)),
        "selected_token_sources": dict(Counter(r["token_source"] for r in full_records)),
        "selected_strict_stats": {
            "period_p10_p50_p90": (
                [int(np.percentile(selected_periods, q)) for q in (10, 50, 90)] if selected_periods else []
            ),
            "onset_resp_p10_p50_p90": (
                [int(np.percentile(selected_onsets, q)) for q in (10, 50, 90)] if selected_onsets else []
            ),
            "eval_len_p10_p50_p90": (
                [int(np.percentile(selected_strict_lens, q)) for q in (10, 50, 90)] if selected_strict_lens else []
            ),
            "ctrl_eval_len_p10_p50_p90": (
                [int(np.percentile(selected_ctrl_lens, q)) for q in (10, 50, 90)] if selected_ctrl_lens else []
            ),
        },
        "sample_strict_previews": [
            {
                "pair_id": r["pair_id"],
                "benchmark": r["benchmark"],
                "period": r["period"],
                "onset_resp": r["onset_resp"],
                "run_len": r["run_len"],
                "n_repeats": r["n_repeats"],
                "token_source": r["token_source"],
                "unit": r["loop_unit_preview"][:140],
            }
            for r in all_strict[:12]
        ],
        "benchmarks": bench_census,
    }
    manifest_bytes = json.dumps(manifest, indent=2, ensure_ascii=False).encode("utf-8")
    _write_s3_bytes(f"{out_prefix}/manifest.json", manifest_bytes)

    out_dir = os.environ.get("IRIS_OUTPUT_DIR")
    if out_dir:
        Path(out_dir).mkdir(parents=True, exist_ok=True)
        (Path(out_dir) / "manifest.json").write_bytes(manifest_bytes)

    print("STEP1_MANIFEST_BEGIN")
    print(manifest_bytes.decode("utf-8"))
    print("STEP1_MANIFEST_END")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
