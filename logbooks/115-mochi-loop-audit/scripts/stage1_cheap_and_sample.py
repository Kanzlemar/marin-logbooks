#!/usr/bin/env python3
"""Stage 1: In-region discovery, full cheap-signal audit, and stratified sampling for mochi-loop-audit.

Runs inside a cw-us-east-02a CPU Iris job. Reads sealed marin-2026-12-10 FineStore archives
from s3://marin-us-east-02a/marin/evals, computes cheap loop/rambling signals on EVERY scored trial,
writes compact summaries to $IRIS_OUTPUT_DIR and durable S3, and writes stratified judge inputs
per checkpoint for Stage 2.
"""

from __future__ import annotations

import concurrent.futures
import gzip
import json
import math
import os
import random
import re
import sys
import time
import traceback
import zlib
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import rigging.filesystem.factory as fs_factory
from evalrecords.records import RunStatus, list_run_dirs, read_record
from evalrecords.rollout_results import (
    SCORED_OUTCOMES,
    benchmark_scores,
    logical_samples,
    terminal_attempts,
)
from finestore.reader import ReadView

POLICY = "marin-2026-12-10"
EVAL_ROOT = "s3://marin-us-east-02a/marin/evals"
OUT_S3_PREFIX = "s3://marin-us-east-02a/marin/experiments/mochi-loop-audit/stage1"

EVALS = (
    "gpqa-diamond",
    "arc-agi-2",
    "simpleqa-verified",
    "facts-grounding-v2",
    "imo-answerbench",
    "imo-proofbench",
    "genomeqa",
    "physics-verified",
    "pdbthink",
    "frontierscience-olympiad",
    "frontierscience-research",
    "ifbench",
    "livecodebench",
    "mrcr",
    "longbench-v2",
    "multichallenge",
    "supergpqa-2500",
    "tb2",
    "ds-1000",
    "ot-tblite",
    "swebench-multilingual",
    "swebench-pro-hard",
    "swebench-science",
)

AGENTIC_EVALS = frozenset(
    {
        "tb2",
        "ds-1000",
        "ot-tblite",
        "swebench-multilingual",
        "swebench-pro-hard",
        "swebench-science",
    }
)

# Model slugs in s3://marin-us-east-02a/marin/evals policy run directory names.
CHECKPOINTS: dict[str, tuple[str, ...]] = {
    "mochi_sft1": ("mochi-sft-step400407",),
    "mochi_sft2": ("mochi-sft2-step404731",),
    "big_mochi_rl200": ("mochi-sft-step400407-big-mochi-rl-step200",),
    "launch27": ("mochi-launch27-step50",),
    "launch28": ("mochi-launch28-step24",),
    "snowball_v02": ("snowball-arm-a-doom-rlvr-step40", "together-snowball-arm-a-doom-rlvr-step40"),
}

# Reference headline scores (fractions in [0, 1]) from sealed reports to pick exact canonical runs
# when multiple succeeded runs exist for a (checkpoint, benchmark) pair.
REFERENCE_SCORES: dict[str, dict[str, float]] = {
    # From marin-logbooks #115 sealed comment (2026-12-26)
    "mochi_sft1": {
        "gpqa-diamond": 0.7270,
        "arc-agi-2": 0.0440,
        "simpleqa-verified": 0.2310,
        "facts-grounding-v2": 0.3520,
        "imo-answerbench": 0.5520,
        "imo-proofbench": 0.3190,
        "genomeqa": 0.2640,
        "physics-verified": 0.6790,
        "pdbthink": 0.4940,
        "frontierscience-olympiad": 0.5200,
        "frontierscience-research": 0.1000,
        "ifbench": 0.4670,
        "livecodebench": 0.5720,
        "mrcr": 0.3670,
        "longbench-v2": 0.4310,
        "multichallenge": 0.2370,
        "supergpqa-2500": 0.4700,
        "tb2": 0.2250,
        "ds-1000": 0.6000,
        "ot-tblite": 0.4190,
        "swebench-multilingual": 0.2300,
        "swebench-pro-hard": 0.2160,
        "swebench-science": 0.0000,
    },
    # From marin-logbooks #181 / mochi-sft2 STATUS.md (Dec BF16 sealed 2026-12-25)
    "mochi_sft2": {
        "gpqa-diamond": 0.7273,
        "arc-agi-2": 0.0472,
        "simpleqa-verified": 0.1660,
        "facts-grounding-v2": 0.3914,
        "imo-answerbench": 0.6830,
        "imo-proofbench": 0.4815,
        "genomeqa": 0.1600,
        "physics-verified": 0.6711,
        "pdbthink": 0.4678,
        "frontierscience-olympiad": 0.5300,
        "frontierscience-research": 0.0667,
        "ifbench": 0.5133,
        "livecodebench": 0.8265,
        "mrcr": 0.3850,
        "longbench-v2": 0.4732,
        "multichallenge": 0.3534,
        "supergpqa-2500": 0.5416,
        "tb2": 0.2765,
        "ds-1000": 0.5900,
        "ot-tblite": 0.4687,
        "swebench-multilingual": 0.4300,
        "swebench-pro-hard": 0.3333,
        "swebench-science": 0.1780,
    },
    # From marin-logbooks 13731-big-mochi-evals/evidence/matrix.csv
    "big_mochi_rl200": {
        "tb2": 0.2584,
        "swebench-pro-hard": 0.2745,
        "swebench-science": 0.0847,
        "gpqa-diamond": 0.8384,
        "supergpqa-2500": 0.5672,
        "arc-agi-2": 0.1083,
        "genomeqa": 0.4213,
        "pdbthink": 0.6082,
        "frontierscience-olympiad": 0.6500,
        "frontierscience-research": 0.0667,
        "imo-proofbench": 0.3446,
        "facts-grounding-v2": 0.2418,
        "simpleqa-verified": 0.2200,
        "mrcr": 0.3702,
        "ds-1000": 0.6100,
        "swebench-multilingual": 0.4800,
        "ot-tblite": 0.4724,
        "multichallenge": 0.2218,
        "longbench-v2": 0.5070,
        "ifbench": 0.6567,
        "physics-verified": 0.7492,
        "livecodebench": 0.8919,
        "imo-answerbench": 0.8233,
    },
    # From marin-logbooks #115 sealed comment (2026-12-26)
    "launch27": {
        "gpqa-diamond": 0.7390,
        "arc-agi-2": 0.0610,
        "simpleqa-verified": 0.2450,
        "facts-grounding-v2": 0.3460,
        "imo-answerbench": 0.6060,
        "imo-proofbench": 0.3180,
        "genomeqa": 0.2910,
        "physics-verified": 0.7210,
        "pdbthink": 0.5230,
        "frontierscience-olympiad": 0.6100,
        "frontierscience-research": 0.0830,
        "ifbench": 0.5130,
        "livecodebench": 0.6420,
        "mrcr": 0.3620,
        "longbench-v2": 0.4530,
        "multichallenge": 0.2330,
        "supergpqa-2500": 0.4920,
        "tb2": 0.2250,
        "ds-1000": 0.6300,
        "ot-tblite": 0.4780,
        "swebench-multilingual": 0.3800,
        "swebench-pro-hard": 0.2160,
        "swebench-science": 0.0850,
    },
    # From marin-logbooks #115 sealed comment (2026-12-26)
    "launch28": {
        "gpqa-diamond": 0.7070,
        "arc-agi-2": 0.0560,
        "simpleqa-verified": 0.2180,
        "facts-grounding-v2": 0.3470,
        "imo-answerbench": 0.5980,
        "imo-proofbench": 0.3520,
        "genomeqa": 0.2640,
        "physics-verified": 0.6990,
        "pdbthink": 0.5320,
        "frontierscience-olympiad": 0.5000,
        "frontierscience-research": 0.0830,
        "ifbench": 0.4930,
        "livecodebench": 0.6090,
        "mrcr": 0.3680,
        "longbench-v2": 0.4510,
        "multichallenge": 0.2370,
        "supergpqa-2500": 0.4870,
        "tb2": 0.2430,
        "ds-1000": 0.6000,
        "ot-tblite": 0.4590,
        "swebench-multilingual": 0.2200,
        "swebench-pro-hard": 0.2160,
        "swebench-science": 0.0420,
    },
    # From snowball-v02-card STEP0-PAIRED.md
    "snowball_v02": {
        "arc-agi-2": 0.0208,
        "facts-grounding-v2": 0.2371,
        "frontierscience-olympiad": 0.3600,
        "frontierscience-research": 0.0167,
        "genomeqa": 0.2908,
        "gpqa-diamond": 0.7020,
        "ifbench": 0.5233,
        "imo-answerbench": 0.7888,
        "imo-proofbench": 0.4345,
        "livecodebench": 0.8057,
        "longbench-v2": 0.4314,
        "mrcr": 0.2842,
        "multichallenge": 0.3872,
        "pdbthink": 0.2697,
        "physics-verified": 0.5797,
        "simpleqa-verified": 0.0840,
        "supergpqa-2500": 0.4280,
        "ds-1000": 0.4450,
        "ot-tblite": 0.3055,
        "swebench-multilingual": 0.3300,
        "swebench-pro-hard": 0.0784,
        "swebench-science": 0.0763,
        "tb2": 0.1434,
    },
}

RUN_RE = re.compile(
    r"^policy-"
    + re.escape(POLICY)
    + r"-(?P<rest>.+)-(?P<digest>[0-9a-f]{32})-(?P<commit>[0-9a-f]{12})(?P<dirty>-dirty[0-9a-f]+)?-a(?P<attempt>\d+)$"
)

RESTART_RE = re.compile(
    r"\b(?:wait|let\s+me\s+re-?check|actually|hmm+)\b",
    re.IGNORECASE,
)

# Limits for judge_context (same layout as loop_judge.py; safe for GLM-5.3-Flash context window).
CONTEXT_LIMIT = 240_000
CONTEXT_HEAD = 100_000
CONTEXT_TAIL = 100_000
TASK_LIMIT = 16_000

SAMPLE_TARGET_PER_FAMILY = 30
QUOTA_LENGTH_OR_TIMEOUT = 16
QUOTA_FAILED_NON_LEN = 9
QUOTA_PASSED = 5
RNG_SEED = 20261228


def _compute_ngram_metrics(words: list[str], n: int = 8) -> dict[str, Any]:
    """Fast O(N) n-gram repetition metrics over whitespace-tokenized lowercased words."""
    num_words = len(words)
    if num_words < n:
        return {
            "max_ngram8_count": 0,
            "max_ngram8_consec_run_words": 0,
            "ngram8_distinct_ratio": None,
        }
    total_grams = num_words - n + 1
    counts: Counter[tuple[str, ...]] = Counter()
    # Track last occurrence position to detect periodic verbatim runs quickly.
    last_pos: dict[tuple[str, ...], int] = {}
    # For each period p, track active streak of consecutive matching positions.
    active_period_streak: dict[int, tuple[int, int]] = {}  # period -> (last_idx, streak_len)
    max_consec_words = 0

    # Cap periodic scan to last 12,000 words for speed; full text is scanned for counts/distinct.
    periodic_start = max(0, num_words - 12_000)

    for i in range(total_grams):
        gram = tuple(words[i : i + n])
        counts[gram] += 1
        if i >= periodic_start:
            prev = last_pos.get(gram)
            last_pos[gram] = i
            if prev is not None:
                period = i - prev
                if 1 <= period <= 512:
                    prev_i, streak = active_period_streak.get(period, (-2, 0))
                    if prev_i == i - 1:
                        streak += 1
                    else:
                        streak = 1
                    active_period_streak[period] = (i, streak)
                    # Require at least 4 consecutive copies of the period (3 * period matching steps)
                    if streak >= 3 * period:
                        run_words = streak + n - 1 + period
                        if run_words > max_consec_words:
                            max_consec_words = run_words

    max_count = counts.most_common(1)[0][1] if counts else 0
    distinct_ratio = (len(counts) / total_grams) if num_words >= 64 else None
    return {
        "max_ngram8_count": max_count,
        "max_ngram8_consec_run_words": max_consec_words,
        "ngram8_distinct_ratio": round(distinct_ratio, 5) if distinct_ratio is not None else None,
    }


def compute_cheap_signals(
    text: str,
    completion_tokens: int | None,
    stop_reason: str | None,
    any_turn_length_stop: bool = False,
    num_turns: int = 1,
    max_repeated_action: int = 0,
) -> dict[str, Any]:
    raw_bytes = text.encode("utf-8", errors="replace")
    n_bytes = len(raw_bytes)
    words = text.lower().split()
    n_words = len(words)
    approx_tokens = completion_tokens if (completion_tokens is not None and completion_tokens > 0) else max(1, int(round(n_words * 1.33)))

    zlib_ratio = None
    if n_bytes >= 256:
        zlib_ratio = round(len(zlib.compress(raw_bytes, level=6)) / n_bytes, 5)

    tail_zlib_ratio = None
    if n_bytes >= 2048:
        tail = raw_bytes[-8192:]
        tail_zlib_ratio = round(len(zlib.compress(tail, level=6)) / len(tail), 5)

    ngram_info = _compute_ngram_metrics(words, n=8)
    restart_matches = RESTART_RE.findall(text)
    restart_count = len(restart_matches)
    restart_per_1k_tok = round(restart_count / (approx_tokens / 1000.0), 4) if approx_tokens >= 50 else 0.0

    is_length_stop = stop_reason == "length"
    is_timeout_stop = stop_reason == "total_turn_timeout"

    # Deterministic strict-loop heuristic (cross-check alongside LLM judge).
    cheap_strict = bool(
        (tail_zlib_ratio is not None and tail_zlib_ratio < 0.12)
        or (ngram_info["ngram8_distinct_ratio"] is not None and ngram_info["ngram8_distinct_ratio"] < 0.45)
        or (ngram_info["max_ngram8_consec_run_words"] >= 120)
        or (max_repeated_action >= 4)
    )

    return {
        "response_chars": len(text),
        "response_words": n_words,
        "completion_tokens": completion_tokens,
        "approx_tokens": approx_tokens,
        "stop_reason": stop_reason,
        "is_length_stop": is_length_stop,
        "any_turn_length_stop": bool(is_length_stop or any_turn_length_stop),
        "is_timeout_stop": is_timeout_stop,
        "num_turns": num_turns,
        "max_repeated_action": max_repeated_action,
        "zlib_ratio": zlib_ratio,
        "tail_zlib_ratio": tail_zlib_ratio,
        "max_ngram8_count": ngram_info["max_ngram8_count"],
        "max_ngram8_consec_run_words": ngram_info["max_ngram8_consec_run_words"],
        "ngram8_distinct_ratio": ngram_info["ngram8_distinct_ratio"],
        "restart_count": restart_count,
        "restart_per_1k_tok": restart_per_1k_tok,
        "cheap_strict_loop": cheap_strict,
    }


def _extract_agentic_from_blob(raw: dict[str, Any]) -> dict[str, Any]:
    """Reconstruct full multi-turn text, conversation messages, action repeats, and turn stops."""
    conversations = raw.get("conversations") or []
    assistant_chunks: list[str] = []
    conv_lines: list[str] = []
    action_counts: Counter[str] = Counter()
    any_turn_length = False
    num_turns = 0
    task_text = ""

    for conv in conversations:
        messages = conv.get("messages") or []
        steps = conv.get("steps") or []
        if not task_text:
            for msg in messages:
                if msg.get("role") in ("user", "system") and msg.get("content"):
                    task_text += f"[{msg['role']}] {msg['content']}\n"

        if steps:
            for step_idx, step in enumerate(steps):
                turn = step.get("turn") or {}
                num_turns += 1
                if turn.get("stop_reason") == "length":
                    any_turn_length = True
                raw_msg = (turn.get("metadata") or {}).get("evaluation_raw_message") or turn.get("message") or {}
                if isinstance(raw_msg, dict):
                    reasoning = raw_msg.get("reasoning_content") or raw_msg.get("reasoning") or ""
                    content = raw_msg.get("content") or ""
                    tool_calls = raw_msg.get("tool_calls") or []
                else:
                    reasoning = ""
                    content = str(raw_msg)
                    tool_calls = []

                parts = []
                if reasoning:
                    parts.append(f"<think>\n{reasoning}\n</think>")
                if content:
                    parts.append(content)
                if tool_calls:
                    tc_str = json.dumps(tool_calls, sort_keys=True, ensure_ascii=False)
                    parts.append(f"[tool_calls] {tc_str}")
                    action_sig = tc_str
                else:
                    action_sig = " ".join(content.split())

                if action_sig and len(action_sig) > 5:
                    action_counts[action_sig] += 1

                turn_text = "\n".join(parts)
                assistant_chunks.append(turn_text)
                conv_lines.append(f"[assistant turn {step_idx + 1} stop={turn.get('stop_reason')}] {turn_text}")

                observations = step.get("observations") or []
                for obs in observations:
                    if isinstance(obs, dict):
                        obs_content = obs.get("content") or json.dumps(obs, ensure_ascii=False)
                    else:
                        obs_content = str(obs)
                    if len(obs_content) > 4000:
                        obs_content = obs_content[:2000] + "\n...[obs truncated]...\n" + obs_content[-1500:]
                    conv_lines.append(f"[environment] {obs_content}")
        else:
            for msg in messages:
                role = msg.get("role", "?")
                content = msg.get("content") or ""
                reasoning = msg.get("reasoning_content") or ""
                if role == "assistant":
                    num_turns += 1
                    full = f"<think>\n{reasoning}\n</think>\n{content}" if reasoning else content
                    assistant_chunks.append(full)
                    conv_lines.append(f"[assistant] {full}")
                else:
                    if len(content) > 4000:
                        content = content[:2000] + "\n...[truncated]...\n" + content[-1500:]
                    conv_lines.append(f"[{role}] {content}")

    full_assistant = "\n\n".join(assistant_chunks)
    conversation_str = "\n\n".join(conv_lines)
    max_rep_action = action_counts.most_common(1)[0][1] if action_counts else 0
    return {
        "task_text": task_text,
        "assistant_text": full_assistant,
        "conversation_str": conversation_str,
        "any_turn_length_stop": any_turn_length,
        "num_turns": num_turns,
        "max_repeated_action": max_rep_action,
    }


def _format_judge_context(task_text: str, conversation: str, stop_reason: str | None, verifier: str) -> str:
    if len(conversation) > CONTEXT_LIMIT:
        conversation = (
            conversation[:CONTEXT_HEAD]
            + "\n\n[... middle elided for length ...]\n\n"
            + conversation[-CONTEXT_TAIL:]
        )
    return (
        "\n\n".join(
            (
                f"=== TASK ===\n{(task_text or '(not recorded)')[:TASK_LIMIT]}",
                f"=== RECORDED CONVERSATION ===\n{conversation}",
                f"=== HOW THE EPISODE ENDED ===\n{stop_reason or '(unknown)'}",
                f"=== VERIFIER OUTPUT ===\n{(verifier or '(none)')[:4000]}",
            )
        )
        + "\n"
    )


def _format_chat_task(sample: dict[str, Any]) -> str:
    if sample.get("prompt_text"):
        return str(sample["prompt_text"])
    msgs = sample.get("prompt_messages") or []
    parts = [f"[{m.get('role', 'user')}] {m.get('content', '')}" for m in msgs]
    return "\n\n".join(parts)


def discover_canonical_runs() -> tuple[dict[tuple[str, str], dict[str, Any]], list[str]]:
    """Find the canonical sealed marin-2026-12-10 run per (checkpoint, benchmark)."""
    names = list_run_dirs(EVAL_ROOT)
    print(f"Listed {len(names)} run dirs in {EVAL_ROOT}", file=sys.stderr, flush=True)

    candidates_by_key: dict[tuple[str, str], list[tuple[str, int, bool]]] = defaultdict(list)
    for name in names:
        m = RUN_RE.match(name)
        if not m:
            continue
        rest = m["rest"]
        for ckpt, slugs in CHECKPOINTS.items():
            for slug in slugs:
                if not rest.startswith(slug + "-"):
                    continue
                ev = rest[len(slug) + 1 :]
                if ev in EVALS:
                    candidates_by_key[(ckpt, ev)].append((name, int(m["attempt"]), bool(m["dirty"])))

    selected: dict[tuple[str, str], dict[str, Any]] = {}
    errors: list[str] = []

    def resolve_one(item: tuple[tuple[str, str], list[tuple[str, int, bool]]]):
        (ckpt, ev), cands = item
        ref = REFERENCE_SCORES.get(ckpt, {}).get(ev)
        scored_cands = []
        for name, attempt, dirty in cands:
            try:
                rec = read_record(f"{EVAL_ROOT}/{name}/record.json")
            except Exception as exc:
                errors.append(f"read_record {name}: {exc}")
                continue
            if rec.status != RunStatus.SUCCEEDED:
                continue
            # Extract stored headline metric value if available
            stored_vals = []
            for task_metrics in (rec.metrics or {}).values():
                if isinstance(task_metrics, dict):
                    for k, v in task_metrics.items():
                        if isinstance(v, (int, float)) and not k.endswith("_stderr") and not k.endswith("_count") and not k.endswith("_fraction"):
                            stored_vals.append(float(v))
            dist = min((abs(v - ref) for v in stored_vals), default=1.0) if ref is not None else 0.0
            created = str(getattr(rec, "created_at", ""))
            # Prefer closest match to published reference score, then non-dirty, then newest created_at
            scored_cands.append((dist, 1 if dirty else 0, created, name, rec.results_path, stored_vals))

        if not scored_cands:
            errors.append(f"NO SUCCEEDED RECORD for ({ckpt}, {ev}) among {len(cands)} dirs")
            return None

        # Sort: smallest distance to ref (within 0.005 tolerance treat as tie), prefer non-dirty, newest created_at
        min_dist = min(c[0] for c in scored_cands)
        near = [c for c in scored_cands if c[0] <= min_dist + 0.005]
        near.sort(key=lambda c: c[2][:19], reverse=True)
        near.sort(key=lambda c: (c[1], round(c[0], 3)))
        best = near[0]

        dist, dirty_flag, created, name, results_path, stored_vals = best
        return (
            (ckpt, ev),
            {
                "checkpoint": ckpt,
                "benchmark": ev,
                "run_id": name,
                "results_path": results_path,
                "created_at": created,
                "dirty": bool(dirty_flag),
                "ref_score": ref,
                "ref_dist": round(dist, 5),
                "n_candidates": len(scored_cands),
            },
        )

    with concurrent.futures.ThreadPoolExecutor(max_workers=24) as pool:
        for res in pool.map(resolve_one, sorted(candidates_by_key.items())):
            if res is not None:
                selected[res[0]] = res[1]

    for ckpt in CHECKPOINTS:
        for ev in EVALS:
            if (ckpt, ev) not in selected:
                errors.append(f"MISSING ({ckpt}, {ev})")

    return selected, errors


def process_one_archive(meta: dict[str, Any]) -> dict[str, Any]:
    """Scan one (checkpoint, benchmark) archive: compute cheap signals on ALL trials and pick stratified sample."""
    t0 = time.monotonic()
    ckpt = meta["checkpoint"]
    ev = meta["benchmark"]
    results_path = meta["results_path"]
    run_id = meta["run_id"]
    is_agentic = ev in AGENTIC_EVALS

    reader = ReadView(results_path)
    attempts = terminal_attempts(reader)
    scores_map = benchmark_scores(reader, include_trials=True)
    bench_name, bench_score = max(scores_map.items(), key=lambda kv: kv[1].coverage.n_scored)
    primary_metric = bench_score.protocol.primary_metric
    primary_trials = bench_score.primary_trials or {}

    samples_by_key: dict[tuple[str, str], dict[str, Any]] = {}
    for row in logical_samples(reader):
        samples_by_key[(row["trial_id"], row["doc_id"])] = row

    # For agentic benchmarks, batch-read all scored result blobs so we get full multi-turn trajectories!
    blobs: dict[str, bytes] = {}
    if is_agentic:
        blob_names = [
            a["result_blob"]
            for a in attempts.values()
            if a.get("outcome") in SCORED_OUTCOMES and a.get("result_blob")
        ]
        if blob_names:
            blobs = reader.read_blobs(blob_names)

    trials: list[dict[str, Any]] = []
    # Also retain raw data needed to build judge_context ONLY for selected sample (keep memory bounded).
    trial_blobs_cache: dict[str, dict[str, Any]] = {}

    for key, attempt in sorted(attempts.items()):
        outcome = attempt.get("outcome")
        if outcome not in SCORED_OUTCOMES:
            continue
        dataset, source_row, trial_num = key
        retry = attempt["retry"]
        task_id = attempt["task_id"]
        trial_id_str = f"{dataset}/{trial_num}/{retry}"
        sample = samples_by_key.get((trial_id_str, task_id))
        if sample is None:
            continue

        # Primary score & pass status
        grading = sample.get("grading") or {}
        p_entry = primary_trials.get(key)
        if p_entry is not None:
            score_val = float(p_entry[0])
        else:
            score_val = float(grading["score"]) if grading.get("score") is not None else 0.0
        if isinstance(grading.get("passed"), bool):
            passed = bool(grading["passed"])
        else:
            passed = bool(score_val >= 1.0 - 1e-9)

        stop_reason = attempt.get("stop_reason")
        comp_tok = attempt.get("completion_tokens")

        if is_agentic and attempt.get("result_blob") in blobs:
            raw_obj = json.loads(blobs[attempt["result_blob"]])
            ag = _extract_agentic_from_blob(raw_obj)
            assistant_text = ag["assistant_text"]
            cheap = compute_cheap_signals(
                assistant_text,
                completion_tokens=comp_tok,
                stop_reason=stop_reason,
                any_turn_length_stop=ag["any_turn_length_stop"],
                num_turns=ag["num_turns"],
                max_repeated_action=ag["max_repeated_action"],
            )
            uid = f"{ckpt}|{ev}|{source_row}|t{trial_num}"
            trial_blobs_cache[uid] = {
                "task_text": ag["task_text"],
                "conversation_str": ag["conversation_str"],
                "assistant_text": assistant_text,
                "verifier": str(grading.get("detail") or "")[:2000],
            }
        else:
            assistant_text = str(sample.get("output") or "")
            if not assistant_text and (comp_tok or 0) > 0 and attempt.get("result_blob"):
                try:
                    raw_blob = reader.read_blob(attempt["result_blob"])
                    if raw_blob:
                        ag = _extract_agentic_from_blob(json.loads(raw_blob))
                        assistant_text = ag["assistant_text"]
                except Exception:
                    pass
            cheap = compute_cheap_signals(
                assistant_text,
                completion_tokens=comp_tok,
                stop_reason=stop_reason,
                any_turn_length_stop=False,
                num_turns=1,
                max_repeated_action=0,
            )
            uid = f"{ckpt}|{ev}|{source_row}|t{trial_num}"
            trial_blobs_cache[uid] = {
                "task_text": _format_chat_task(sample),
                "conversation_str": None,  # build lazily if sampled
                "assistant_text": assistant_text,
                "verifier": str(grading.get("detail") or "")[:2000],
            }

        # Stratum assignment (disjoint partition of all scored trials):
        # L: length_stop OR timeout_stop (or any_turn_length_stop in agentic)
        # F: failed (not passed) and not in L
        # P: passed and not in L
        if cheap["is_length_stop"] or cheap["is_timeout_stop"] or cheap["any_turn_length_stop"]:
            stratum = "L"
        elif not passed:
            stratum = "F"
        else:
            stratum = "P"

        trials.append(
            {
                "uid": uid,
                "checkpoint": ckpt,
                "benchmark": ev,
                "run_id": run_id,
                "dataset": dataset,
                "source_row": source_row,
                "task_id": task_id,
                "trial_id": trial_id_str,
                "outcome": str(outcome),
                "score": round(score_val, 5),
                "passed": passed,
                "stratum": stratum,
                **cheap,
            }
        )

    # Stratified sampling per (checkpoint, benchmark)
    rng = random.Random(f"{RNG_SEED}:{ckpt}:{ev}")
    by_stratum: dict[str, list[dict[str, Any]]] = {"L": [], "F": [], "P": []}
    for t in trials:
        by_stratum[t["stratum"]].append(t)

    stratum_sizes = {s: len(by_stratum[s]) for s in ("L", "F", "P")}
    n_total = len(trials)
    target = min(SAMPLE_TARGET_PER_FAMILY, n_total)

    # Initial quotas: oversample L, then F, then P; redistribute unused slots
    quotas = {"L": min(QUOTA_LENGTH_OR_TIMEOUT, stratum_sizes["L"]), "F": min(QUOTA_FAILED_NON_LEN, stratum_sizes["F"]), "P": min(QUOTA_PASSED, stratum_sizes["P"])}
    remaining = target - sum(quotas.values())
    for s in ("L", "F", "P"):
        if remaining <= 0:
            break
        cap = stratum_sizes[s] - quotas[s]
        add = min(remaining, cap)
        quotas[s] += add
        remaining -= add

    sampled_judge_records: list[dict[str, Any]] = []
    for s in ("L", "F", "P"):
        pool_items = list(by_stratum[s])
        rng.shuffle(pool_items)
        chosen = pool_items[: quotas[s]]
        for t in chosen:
            uid = t["uid"]
            cache = trial_blobs_cache[uid]
            conv = cache["conversation_str"]
            if conv is None:
                conv = f"[user] {cache['task_text'][:TASK_LIMIT]}\n\n[assistant] {cache['assistant_text']}"
            jctx = _format_judge_context(cache["task_text"], conv, t["stop_reason"], cache["verifier"])
            atext = cache["assistant_text"]
            sampled_judge_records.append(
                {
                    "uid": uid,
                    "checkpoint": ckpt,
                    "benchmark": ev,
                    "run_id": run_id,
                    "source_row": t["source_row"],
                    "task_id": t["task_id"],
                    "trial_id": t["trial_id"],
                    "stratum": s,
                    "stratum_N": stratum_sizes[s],
                    "stratum_n": quotas[s],
                    "family_N": n_total,
                    "score": t["score"],
                    "passed": t["passed"],
                    "stop_reason": t["stop_reason"],
                    "is_length_stop": t["is_length_stop"],
                    "any_turn_length_stop": t["any_turn_length_stop"],
                    "is_timeout_stop": t["is_timeout_stop"],
                    "approx_tokens": t["approx_tokens"],
                    "zlib_ratio": t["zlib_ratio"],
                    "tail_zlib_ratio": t["tail_zlib_ratio"],
                    "max_ngram8_count": t["max_ngram8_count"],
                    "max_ngram8_consec_run_words": t["max_ngram8_consec_run_words"],
                    "ngram8_distinct_ratio": t["ngram8_distinct_ratio"],
                    "restart_count": t["restart_count"],
                    "restart_per_1k_tok": t["restart_per_1k_tok"],
                    "max_repeated_action": t["max_repeated_action"],
                    "cheap_strict_loop": t["cheap_strict_loop"],
                    "judge_context": jctx,
                    "excerpt_head": atext[:1500],
                    "excerpt_tail": atext[-4500:],
                }
            )

    # Free blob cache
    trial_blobs_cache.clear()

    # Aggregate cheap signals for this (checkpoint, benchmark) cell
    def _quantiles(vals: list[float]) -> dict[str, float | None]:
        if not vals:
            return {"mean": None, "p50": None, "p90": None}
        sv = sorted(vals)
        m = len(sv)
        return {
            "mean": round(sum(sv) / m, 4),
            "p50": round(sv[m // 2], 4),
            "p90": round(sv[min(m - 1, int(0.9 * m))], 4),
        }

    n_failed = sum(1 for t in trials if not t["passed"])
    n_len = sum(1 for t in trials if t["is_length_stop"])
    n_any_len = sum(1 for t in trials if t["any_turn_length_stop"])
    n_timeout = sum(1 for t in trials if t["is_timeout_stop"])
    n_cheap_strict = sum(1 for t in trials if t["cheap_strict_loop"])
    n_cheap_strict_failed = sum(1 for t in trials if t["cheap_strict_loop"] and not t["passed"])
    n_len_failed = sum(1 for t in trials if t["is_length_stop"] and not t["passed"])

    cell_summary = {
        "checkpoint": ckpt,
        "benchmark": ev,
        "is_agentic": is_agentic,
        "run_id": run_id,
        "results_path": results_path,
        "primary_metric": primary_metric,
        "official_score": round(float(bench_score.metrics.get(primary_metric, 0.0)), 5),
        "n_scored": n_total,
        "n_passed": n_total - n_failed,
        "n_failed": n_failed,
        "stratum_sizes": stratum_sizes,
        "sample_quotas": quotas,
        "n_sampled": len(sampled_judge_records),
        "length_stop_count": n_len,
        "length_stop_rate": round(n_len / n_total, 5) if n_total else 0.0,
        "any_turn_length_stop_count": n_any_len,
        "any_turn_length_stop_rate": round(n_any_len / n_total, 5) if n_total else 0.0,
        "timeout_stop_count": n_timeout,
        "timeout_stop_rate": round(n_timeout / n_total, 5) if n_total else 0.0,
        "cheap_strict_count": n_cheap_strict,
        "cheap_strict_rate": round(n_cheap_strict / n_total, 5) if n_total else 0.0,
        "cheap_strict_share_of_failures": round(n_cheap_strict_failed / n_failed, 5) if n_failed else 0.0,
        "length_stop_share_of_failures": round(n_len_failed / n_failed, 5) if n_failed else 0.0,
        "tokens": _quantiles([float(t["approx_tokens"]) for t in trials]),
        "zlib_ratio": _quantiles([float(t["zlib_ratio"]) for t in trials if t["zlib_ratio"] is not None]),
        "tail_zlib_ratio": _quantiles([float(t["tail_zlib_ratio"]) for t in trials if t["tail_zlib_ratio"] is not None]),
        "max_ngram8_consec_run_words": _quantiles([float(t["max_ngram8_consec_run_words"]) for t in trials]),
        "ngram8_distinct_ratio": _quantiles(
            [float(t["ngram8_distinct_ratio"]) for t in trials if t["ngram8_distinct_ratio"] is not None]
        ),
        "restart_per_1k_tok": _quantiles([float(t["restart_per_1k_tok"]) for t in trials]),
        "elapsed_sec": round(time.monotonic() - t0, 2),
    }
    print(
        f"[DONE] {ckpt:16s} {ev:25s} N={n_total:5d} len={n_len:4d} ({cell_summary['length_stop_rate']*100:5.1f}%) "
        f"strict={n_cheap_strict:4d} ({cell_summary['cheap_strict_rate']*100:4.1f}%) "
        f"sampled={len(sampled_judge_records):2d} ({cell_summary['elapsed_sec']}s)",
        file=sys.stderr,
        flush=True,
    )
    return {
        "cell_summary": cell_summary,
        "sampled_judge_records": sampled_judge_records,
    }


def _write_s3_bytes(path: str, data: bytes) -> None:
    fs, resolved = fs_factory.url_to_fs(path)
    parent = os.path.dirname(resolved)
    if parent:
        try:
            fs.makedirs(parent, exist_ok=True)
        except Exception:
            pass
    with fs.open(resolved, "wb") as f:
        f.write(data)


def main() -> int:
    t_start = time.monotonic()
    selected, disc_errors = discover_canonical_runs()
    print(
        f"Discovered {len(selected)}/{len(CHECKPOINTS) * len(EVALS)} canonical runs (errors={len(disc_errors)})",
        file=sys.stderr,
        flush=True,
    )
    for err in disc_errors:
        print(f"DISCOVERY WARNING: {err}", file=sys.stderr, flush=True)

    cell_summaries: list[dict[str, Any]] = []
    judge_inputs_by_ckpt: dict[str, list[dict[str, Any]]] = defaultdict(list)
    proc_errors: list[str] = []

    with concurrent.futures.ThreadPoolExecutor(max_workers=12) as pool:
        future_map = {pool.submit(process_one_archive, meta): key for key, meta in sorted(selected.items())}
        for fut in concurrent.futures.as_completed(future_map):
            key = future_map[fut]
            try:
                res = fut.result()
                cell_summaries.append(res["cell_summary"])
                ckpt = key[0]
                judge_inputs_by_ckpt[ckpt].extend(res["sampled_judge_records"])
            except Exception as exc:
                msg = f"ERROR processing {key}: {type(exc).__name__}: {exc}"
                proc_errors.append(msg)
                print(msg, file=sys.stderr, flush=True)
                traceback.print_exc()

    cell_summaries.sort(key=lambda r: (r["checkpoint"], r["benchmark"]))

    # Per-checkpoint macro and micro rollups of cheap signals
    ckpt_rollups: dict[str, Any] = {}
    for ckpt in CHECKPOINTS:
        rows = [r for r in cell_summaries if r["checkpoint"] == ckpt]
        n_fam = len(rows)
        if not rows:
            continue
        tot_n = sum(r["n_scored"] for r in rows)
        tot_fail = sum(r["n_failed"] for r in rows)
        tot_len = sum(r["length_stop_count"] for r in rows)
        tot_any_len = sum(r["any_turn_length_stop_count"] for r in rows)
        tot_to = sum(r["timeout_stop_count"] for r in rows)
        tot_strict = sum(r["cheap_strict_count"] for r in rows)
        ckpt_rollups[ckpt] = {
            "n_families": n_fam,
            "total_scored_trials": tot_n,
            "total_failed_trials": tot_fail,
            "total_sampled_for_judge": len(judge_inputs_by_ckpt[ckpt]),
            "macro_length_stop_rate": round(sum(r["length_stop_rate"] for r in rows) / n_fam, 5),
            "micro_length_stop_rate": round(tot_len / tot_n, 5) if tot_n else 0.0,
            "macro_any_turn_length_stop_rate": round(sum(r["any_turn_length_stop_rate"] for r in rows) / n_fam, 5),
            "micro_any_turn_length_stop_rate": round(tot_any_len / tot_n, 5) if tot_n else 0.0,
            "macro_timeout_stop_rate": round(sum(r["timeout_stop_rate"] for r in rows) / n_fam, 5),
            "micro_timeout_stop_rate": round(tot_to / tot_n, 5) if tot_n else 0.0,
            "macro_cheap_strict_rate": round(sum(r["cheap_strict_rate"] for r in rows) / n_fam, 5),
            "micro_cheap_strict_rate": round(tot_strict / tot_n, 5) if tot_n else 0.0,
            "macro_median_tokens": round(
                sum((r["tokens"]["p50"] or 0.0) for r in rows) / n_fam, 1
            ),
            "macro_mean_restart_per_1k": round(
                sum((r["restart_per_1k_tok"]["mean"] or 0.0) for r in rows) / n_fam, 3
            ),
        }

    summary = {
        "policy": POLICY,
        "eval_root": EVAL_ROOT,
        "elapsed_sec": round(time.monotonic() - t_start, 2),
        "discovery_errors": disc_errors,
        "processing_errors": proc_errors,
        "checkpoint_rollups": ckpt_rollups,
        "cells": cell_summaries,
        "selected_runs": {f"{k[0]}|{k[1]}": v for k, v in sorted(selected.items())},
    }

    summary_bytes = json.dumps(summary, indent=2, ensure_ascii=False).encode("utf-8")
    _write_s3_bytes(f"{OUT_S3_PREFIX}/stage1_summary.json", summary_bytes)

    for ckpt, items in sorted(judge_inputs_by_ckpt.items()):
        items.sort(key=lambda x: (x["benchmark"], x["stratum"], x["uid"]))
        buf = "\n".join(json.dumps(x, ensure_ascii=False) for x in items).encode("utf-8")
        gz_bytes = gzip.compress(buf, compresslevel=5)
        out_path = f"{OUT_S3_PREFIX}/judge_inputs_{ckpt}.jsonl.gz"
        _write_s3_bytes(out_path, gz_bytes)
        print(
            f"Wrote {out_path}: {len(items)} sampled trials ({len(gz_bytes) / 1e6:.2f} MB gz)",
            file=sys.stderr,
            flush=True,
        )

    out_dir = os.environ.get("IRIS_OUTPUT_DIR")
    if out_dir:
        Path(out_dir).mkdir(parents=True, exist_ok=True)
        (Path(out_dir) / "stage1_summary.json").write_bytes(summary_bytes)

    print("STAGE1_SUMMARY_BEGIN")
    print(json.dumps({"checkpoint_rollups": ckpt_rollups, "discovery_errors": disc_errors, "processing_errors": proc_errors}, indent=2))
    print("STAGE1_SUMMARY_END")
    return 0 if not proc_errors else 1


if __name__ == "__main__":
    raise SystemExit(main())
