# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0
"""Step 4 R9+G1 + Subtype LLM Judge validator (exact #115 protocol).

Runs in-region on cw-us-east-08a CPU reading sealed FineStore eval archives from Step 4.
Uses the exact frozen #105/#115 rubric (vendor/skyrl/.../loop_judge_rubric.md, SHA-256 verified)
with zai-org/GLM-5.3-Flash (reasoning_effort=low) via Together serverless (`TOGETHER_API_KEY`
via OpenBao `--secret-ref secret/tasks/users/me/together`), stratified by the exact #115
3-stratum design (length_or_timeout / failed_non_len / passed) to measure strict_loop and
rambling_loop rates with Cochran FPC 95% CIs across intervention arms.
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import math
import os
import random
import re
import sys
import time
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
from rigging.redaction import redact_string
from rigging.secrets import require_secret
from verifyit.grade import GradingInfraError, InvalidTask
from verifyit.judge_contract import validated_judge_spec
from verifyit.modes.grade_judge import JudgeConnection, judge_reply
from verifyit.spec import JudgeSamplingParams, JudgeSpec

sys.path.insert(0, str(Path(__file__).resolve().parent))
from step4_score_loops import DEFAULT_RECORDS_PREFIX, _compute_115_cheap_signals, _extract_finish_reason

RUBRIC_PATH = Path("vendor/skyrl/skyrl-train/skyrl_train/rollouts/loop_judge_rubric.md")
RUBRIC_SHA256 = "23bdcf6ee4f715b9063bbfdcef1a9398147f79e68d8c0b3787be67100ceab59c"
MODEL = "zai-org/GLM-5.3-Flash"
TOGETHER_BASE_URL = "https://api.together.ai/v1"

CONTEXT_LIMIT = 240_000
CONTEXT_HEAD = 100_000
CONTEXT_TAIL = 100_000
TASK_LIMIT = 16_000
RNG_SEED = 20261229

SUBTYPE_PROMPT_FLAGGED = """You are classifying ONE already-flagged degenerate reasoning/agent trace into exactly one of two loop subtypes:

1. "strict_loop": Verbatim or near-verbatim n-gram/token/phrase repetition (e.g., repeating the same sentence, line, token pattern, or formula block over and over, often running to the length cap), OR in an agentic trace repeating the exact same unchanged command/tool-call over and over.
2. "rambling_loop": Semantically circular reasoning that re-derives, re-checks, or re-litigates the same points using paraphrased/varied wording without making progress — often featuring "wait / let me re-check / actually / hmm" cycles, endless hedging, or restarting the same sub-derivation from scratch, even if it eventually hits the length cap without collapsing into verbatim n-gram repetition.

If a trace rambles first and THEN collapses into verbatim/near-verbatim n-gram repetition at the tail, classify as "strict_loop" if the verbatim repetition is sustained (several repeated blocks / runaway verbatim tail) and set "has_verbatim_collapse": true.

Reply with ONLY one JSON object and nothing else:
{"subtype": "strict_loop" | "rambling_loop", "has_verbatim_collapse": true | false, "rationale": "<= 30 words explaining why>"}
"""

SUBTYPE_PROMPT_UNFLAGGED_CHEAP = """You are checking ONE trace that an automated lexical repetition heuristic flagged (low compression ratio, high n-gram repetition, or repeated identical tool actions), even though a first-pass rubric did not flag it.

Decide which label best describes the trace:
- "strict_loop": Genuine degenerate verbatim/near-verbatim n-gram or token repetition, or repeating the exact same unchanged failing command/tool call in a loop without progress.
- "rambling_loop": Genuine degenerate semantically circular reasoning (paraphrased re-derivation / re-checking without progress).
- "no_loop": Healthy trace (e.g., structured table/code/list/JSON/multi-item enumeration or legitimate repeated verification with changing context) — the lexical heuristic was a false positive.

Reply with ONLY one JSON object and nothing else:
{"subtype": "strict_loop" | "rambling_loop" | "no_loop", "has_verbatim_collapse": true | false, "rationale": "<= 30 words explaining why>"}
"""


def load_frozen_rubric() -> str:
    raw = RUBRIC_PATH.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    if digest != RUBRIC_SHA256:
        raise ValueError(f"Rubric SHA-256 mismatch: {digest} != {RUBRIC_SHA256}")
    match = re.search(r"```\n(.*?)\n```", raw.decode("utf-8"), re.DOTALL)
    if match is None:
        raise ValueError("Rubric file has no prompt fence")
    return match.group(1)


def parse_r9_verdict(text: str) -> dict[str, Any]:
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end < start:
        raise ValueError("judge returned no JSON object")
    obj = json.loads(text[start : end + 1])
    out: dict[str, Any] = {}
    for name in ("looping", "rambling", "off_policy"):
        cat = obj.get(name)
        if not isinstance(cat, dict):
            raise ValueError(f"missing {name} object")
        flag = cat.get("flag")
        conf = cat.get("confidence")
        span = cat.get("evidence_span")
        if not isinstance(flag, bool):
            raise ValueError(f"{name}.flag not bool")
        if not isinstance(conf, (int, float)) or not (0.0 <= float(conf) <= 1.0):
            raise ValueError(f"{name}.confidence invalid")
        if not isinstance(span, str):
            raise ValueError(f"{name}.evidence_span not str")
        out[name] = {"flag": flag, "confidence": float(conf), "evidence_span": span}
    out["flagged"] = bool(out["looping"]["flag"] or out["rambling"]["flag"])
    return out


def parse_subtype_verdict(text: str, allow_no_loop: bool) -> dict[str, Any]:
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end < start:
        raise ValueError("subtype judge returned no JSON object")
    obj = json.loads(text[start : end + 1])
    subtype = obj.get("subtype")
    allowed = {"strict_loop", "rambling_loop", "no_loop"} if allow_no_loop else {"strict_loop", "rambling_loop"}
    if subtype not in allowed:
        raise ValueError(f"invalid subtype: {subtype!r}")
    return {
        "subtype": subtype,
        "has_verbatim_collapse": bool(obj.get("has_verbatim_collapse", subtype == "strict_loop")),
        "rationale": str(obj.get("rationale") or "")[:300],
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
    return "\n\n".join(f"[{m.get('role', 'user')}] {m.get('content', '')}" for m in msgs)


def _sample_arm_benchmark(
    records_prefix: str, arm: str, benchmark: str, sample_target: int
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    run_id = f"loopinterp-{arm}-{benchmark}"
    run_dir = f"{records_prefix.rstrip('/')}/{run_id}"
    record = read_record(f"{run_dir}/record.json")
    results_dir = record.results_path or f"{run_dir}/results"
    cap = 65536 if benchmark == "genomeqa" else 131072

    reader = ReadView(results_dir)
    attempts = terminal_attempts(reader)
    scores_map = benchmark_scores(reader, include_trials=True)
    _, bench_score = max(scores_map.items(), key=lambda kv: kv[1].coverage.n_scored)
    primary_trials = bench_score.primary_trials or {}

    samples_by_key = {(row["trial_id"], row["doc_id"]): row for row in logical_samples(reader)}
    scored_keys = [k for k, a in sorted(attempts.items()) if a.get("outcome") in SCORED_OUTCOMES]

    by_stratum: dict[str, list[dict[str, Any]]] = {
        "length_or_timeout": [],
        "failed_non_len": [],
        "passed": [],
    }
    for k in scored_keys:
        attempt = attempts[k]
        dataset, source_row, trial_num = k
        trial_id_str = f"{dataset}/{trial_num}/{attempt['retry']}"
        sample = samples_by_key.get((trial_id_str, attempt["task_id"]))
        if sample is None:
            continue
        resp_text = str(sample.get("output") or "")
        comp_tok = attempt.get("completion_tokens")
        n_tok = int(comp_tok) if comp_tok is not None else max(1, len(resp_text) // 4)
        fr = str(attempt.get("stop_reason") or _extract_finish_reason(sample, None))
        is_length_stop = (fr == "length") or (n_tok >= cap - 64)
        p_entry = primary_trials.get(k)
        score_f = float(p_entry[0]) if p_entry is not None else 0.0
        passed = score_f >= 0.5
        sig115 = _compute_115_cheap_signals(resp_text, n_tok)

        if is_length_stop:
            stratum = "length_or_timeout"
        elif not passed:
            stratum = "failed_non_len"
        else:
            stratum = "passed"

        by_stratum[stratum].append(
            {
                "arm": arm,
                "benchmark": benchmark,
                "uid": f"{source_row}::t{trial_num}",
                "stratum": stratum,
                "score": score_f,
                "passed": passed,
                "stop_reason": fr,
                "approx_tokens": n_tok,
                **sig115,
                "judge_context": _format_judge_context(
                    _format_chat_task(sample),
                    f"[assistant]\n{resp_text}",
                    fr,
                    json.dumps(sample.get("grading") or {}, ensure_ascii=False),
                ),
            }
        )

    pop_counts = {s: len(v) for s, v in by_stratum.items()}
    rng = random.Random(f"{RNG_SEED}:{arm}:{benchmark}")
    quotas = {
        "length_or_timeout": min(pop_counts["length_or_timeout"], int(round(sample_target * 16 / 30))),
        "failed_non_len": min(pop_counts["failed_non_len"], int(round(sample_target * 9 / 30))),
        "passed": min(pop_counts["passed"], int(round(sample_target * 5 / 30))),
    }
    # Redistribute unused quota to strata with remaining items
    rem = sample_target - sum(quotas.values())
    for s in ("length_or_timeout", "failed_non_len", "passed"):
        if rem <= 0:
            break
        avail = pop_counts[s] - quotas[s]
        add = min(avail, rem)
        quotas[s] += add
        rem -= add

    selected: list[dict[str, Any]] = []
    for s, q in quotas.items():
        if q <= 0:
            continue
        items = list(by_stratum[s])
        rng.shuffle(items)
        selected.extend(items[:q])
    return selected, pop_counts


async def judge_one(
    item: dict[str, Any],
    rubric_prompt: str,
    pass1_spec: JudgeSpec,
    pass2_spec: JudgeSpec,
    connection: JudgeConnection,
    sem: asyncio.Semaphore,
) -> dict[str, Any]:
    jctx = item["judge_context"]
    pass1_messages = [{"role": "user", "content": f"{rubric_prompt}\n\n{jctx}\nJSON:"}]
    pass1_verdict = None
    pass1_error = None

    async with sem:
        try:
            reply = await asyncio.to_thread(judge_reply, pass1_spec, pass1_messages, connection)
            pass1_verdict = parse_r9_verdict(reply.text)
        except InvalidTask:
            raise
        except Exception as exc:
            pass1_error = redact_string(f"{type(exc).__name__}: {exc}")[:300]

    pass1_flagged = bool(pass1_verdict and pass1_verdict["flagged"])
    tz = item.get("tail_zlib_ratio")
    ndr = item.get("ngram8_distinct_ratio")
    ep = int(item.get("max_ngram8_consec_run_words") or 0)
    clean_cheap_strict = bool(
        (tz is not None and tz < 0.14) or (ndr is not None and ndr < 0.50) or (ep >= 40)
    )
    pass2_verdict = None
    pass2_error = None
    if pass1_flagged or (pass1_verdict is not None and clean_cheap_strict):
        tail_ctx = jctx if len(jctx) <= 44_000 else (jctx[:12_000] + "\n\n[... elided ...]\n\n" + jctx[-32_000:])
        meta_block = json.dumps(
            {
                "stop_reason": item["stop_reason"],
                "approx_tokens": item["approx_tokens"],
                "tail_zlib_ratio": tz,
                "ngram8_distinct_ratio": ndr,
                "max_ngram8_consec_run_words": ep,
                "restart_per_1k_tok": item["restart_per_1k_tok"],
                "pass1_verdict": pass1_verdict,
            },
            ensure_ascii=False,
        )
        prompt = SUBTYPE_PROMPT_FLAGGED if pass1_flagged else SUBTYPE_PROMPT_UNFLAGGED_CHEAP
        pass2_messages = [
            {
                "role": "user",
                "content": f"{prompt}\n\n=== SIGNALS & FIRST-PASS VERDICT ===\n{meta_block}\n\n=== TRACE ===\n{tail_ctx}\n\nJSON:",
            }
        ]
        async with sem:
            try:
                reply2 = await asyncio.to_thread(judge_reply, pass2_spec, pass2_messages, connection)
                pass2_verdict = parse_subtype_verdict(reply2.text, allow_no_loop=not pass1_flagged)
            except InvalidTask:
                raise
            except Exception as exc:
                pass2_error = redact_string(f"{type(exc).__name__}: {exc}")[:300]

    if pass1_verdict is None:
        final_label = "error"
    elif pass1_flagged:
        if pass2_verdict is not None and pass2_verdict["subtype"] in ("strict_loop", "rambling_loop"):
            final_label = pass2_verdict["subtype"]
        else:
            final_label = "strict_loop" if clean_cheap_strict else "rambling_loop"
    else:
        if pass2_verdict is not None and pass2_verdict["subtype"] in ("strict_loop", "rambling_loop"):
            final_label = pass2_verdict["subtype"]
        else:
            final_label = "no_loop"

    out = {k: v for k, v in item.items() if k != "judge_context"}
    out.update(
        {
            "r9_flagged": pass1_flagged,
            "pass1_error": pass1_error,
            "pass2_error": pass2_error,
            "final_label": final_label,
            "rationale": pass2_verdict["rationale"] if pass2_verdict else "",
        }
    )
    return out


def _stratified_estimate(verdicts: list[dict[str, Any]], pop_counts: dict[str, int], target: str) -> tuple[float, float]:
    """Exact Cochran finite-population-corrected stratified rate and variance."""
    total_n = sum(pop_counts.values())
    if total_n == 0:
        return 0.0, 0.0
    est = 0.0
    var = 0.0
    for s, n_pop in pop_counts.items():
        if n_pop == 0:
            continue
        rows = [v for v in verdicts if v["stratum"] == s and v["final_label"] != "error"]
        n_s = len(rows)
        if n_s == 0:
            continue
        w = n_pop / total_n
        vals = [1.0 if (v["final_label"] == target if target != "any_loop" else v["final_label"] in ("strict_loop", "rambling_loop")) else 0.0 for v in rows]
        p = sum(vals) / n_s
        est += w * p
        if n_s > 1 and n_pop > 1:
            s2 = sum((x - p) ** 2 for x in vals) / (n_s - 1)
            fpc = (n_pop - n_s) / n_pop
            var += (w**2) * fpc * (s2 / n_s)
    return est, var


async def run_all(args: argparse.Namespace) -> int:
    t0 = time.monotonic()
    rubric_prompt = load_frozen_rubric()
    api_key = require_secret("TOGETHER_API_KEY")
    connection = JudgeConnection(base_url=TOGETHER_BASE_URL, api_key=api_key)

    pass1_spec = JudgeSpec(
        rubric="checklist",
        criteria=("looping", "rambling", "off_policy"),
        model=MODEL,
        sampling=JudgeSamplingParams(temperature=0.0),
        reasoning_effort="low",
        max_completion_tokens=4096,
        request_timeout=240.0,
        transport_attempts=6,
        transport_budget=900.0,
    )
    validated_judge_spec(pass1_spec)
    pass2_spec = JudgeSpec(
        rubric="checklist",
        criteria=("loop subtype",),
        model=MODEL,
        sampling=JudgeSamplingParams(temperature=0.0),
        reasoning_effort="low",
        max_completion_tokens=2048,
        request_timeout=180.0,
        transport_attempts=4,
        transport_budget=600.0,
    )
    validated_judge_spec(pass2_spec)

    arms = [a.strip() for a in args.arms.split(",") if a.strip()]
    benches = [b.strip() for b in args.benchmarks.split(",") if b.strip()]

    all_items: list[dict[str, Any]] = []
    pop_by_arm_bench: dict[tuple[str, str], dict[str, int]] = {}
    for arm in arms:
        for bench in benches:
            sel, pops = _sample_arm_benchmark(args.records_prefix, arm, bench, args.sample_per_bench)
            pop_by_arm_bench[(arm, bench)] = pops
            all_items.extend(sel)

    print(f"Loaded {len(all_items)} stratified trials across {len(arms)} arms x {len(benches)} benchmarks", file=sys.stderr, flush=True)
    sem = asyncio.Semaphore(args.concurrency)
    done = 0

    async def wrapped(item: dict[str, Any]) -> dict[str, Any]:
        nonlocal done
        res = await judge_one(item, rubric_prompt, pass1_spec, pass2_spec, connection, sem)
        done += 1
        if done % 30 == 0 or done == len(all_items):
            print(f"Judge progress {done}/{len(all_items)} ({time.monotonic() - t0:.1f}s)", file=sys.stderr, flush=True)
        return res

    verdicts = await asyncio.gather(*(wrapped(it) for it in all_items))

    summary_by_arm: dict[str, Any] = {}
    for arm in arms:
        per_b: dict[str, Any] = {}
        for bench in benches:
            sub = [v for v in verdicts if v["arm"] == arm and v["benchmark"] == bench]
            pops = pop_by_arm_bench[(arm, bench)]
            valid = [v for v in sub if v["final_label"] != "error"]
            strict_est, strict_var = _stratified_estimate(sub, pops, "strict_loop")
            ramb_est, ramb_var = _stratified_estimate(sub, pops, "rambling_loop")
            any_est, any_var = _stratified_estimate(sub, pops, "any_loop")
            per_b[bench] = {
                "n_pop": sum(pops.values()),
                "pop_counts": pops,
                "n_judged": len(sub),
                "n_valid": len(valid),
                "raw_counts": dict(Counter(v["final_label"] for v in sub)),
                "strict_rate": round(strict_est, 5),
                "strict_ci95": [round(max(0.0, strict_est - 1.96 * math.sqrt(strict_var)), 5), round(min(1.0, strict_est + 1.96 * math.sqrt(strict_var)), 5)],
                "rambling_rate": round(ramb_est, 5),
                "rambling_ci95": [round(max(0.0, ramb_est - 1.96 * math.sqrt(ramb_var)), 5), round(min(1.0, ramb_est + 1.96 * math.sqrt(ramb_var)), 5)],
                "any_loop_rate": round(any_est, 5),
                "any_loop_ci95": [round(max(0.0, any_est - 1.96 * math.sqrt(any_var)), 5), round(min(1.0, any_est + 1.96 * math.sqrt(any_var)), 5)],
            }
        summary_by_arm[arm] = {
            "macro_strict_rate": round(float(np.mean([per_b[b]["strict_rate"] for b in benches])), 5),
            "macro_rambling_rate": round(float(np.mean([per_b[b]["rambling_rate"] for b in benches])), 5),
            "macro_any_loop_rate": round(float(np.mean([per_b[b]["any_loop_rate"] for b in benches])), 5),
            "per_benchmark": per_b,
        }

    out = {
        "rubric_sha256": RUBRIC_SHA256,
        "judge_model": MODEL,
        "sample_per_bench": args.sample_per_bench,
        "elapsed_sec": round(time.monotonic() - t0, 1),
        "arms": summary_by_arm,
    }
    payload = json.dumps(out, indent=2)
    if args.out_s3:
        fs, path = fs_factory.url_to_fs(args.out_s3)
        with fs.open(path, "wb") as f:
            f.write(payload.encode("utf-8"))
        # Also save raw verdicts beside summary
        v_path = args.out_s3.replace(".json", "_verdicts.jsonl")
        fs2, p2 = fs_factory.url_to_fs(v_path)
        with fs2.open(p2, "wb") as f:
            f.write(("\n".join(json.dumps(v, ensure_ascii=False) for v in verdicts)).encode("utf-8"))
    print("STEP4_JUDGE_JSON_BEGIN")
    print(payload)
    print("STEP4_JUDGE_JSON_END")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--records-prefix", default=DEFAULT_RECORDS_PREFIX)
    parser.add_argument("--arms", default="arm0-baseline,armC-brake-boost,armD-pushpull-L46")
    parser.add_argument("--benchmarks", default="genomeqa,arc-agi-2,ifbench,gpqa-diamond")
    parser.add_argument("--sample-per-bench", type=int, default=30)
    parser.add_argument("--concurrency", type=int, default=24)
    parser.add_argument("--out-s3", default=None)
    return asyncio.run(run_all(parser.parse_args()))


if __name__ == "__main__":
    raise SystemExit(main())
