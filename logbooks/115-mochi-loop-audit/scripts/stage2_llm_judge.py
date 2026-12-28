#!/usr/bin/env python3
"""Stage 2: In-region LLM loop-judge runner on Together serverless for one checkpoint.

Reuses the exact frozen #105 R9+G1 rubric (vendor/skyrl/.../loop_judge_rubric.md, SHA-256 verified)
and verifyit JudgeSpec/judge_reply with zai-org/GLM-5.3-Flash (reasoning_effort=low).
Pass 1 produces exact #105-comparable verdicts (looping / rambling / off_policy).
Pass 2 classifies flagged (and cheap-strict-triggered) traces into mutually exclusive
strict_loop vs rambling_loop (matching the audit definitions).
"""

from __future__ import annotations

import argparse
import asyncio
import gzip
import hashlib
import json
import os
import re
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

import rigging.filesystem.factory as fs_factory
from rigging.redaction import redact_string
from rigging.secrets import require_secret
from verifyit.grade import GradingInfraError, InvalidTask
from verifyit.judge_contract import validated_judge_spec
from verifyit.modes.grade_judge import JudgeConnection, judge_reply
from verifyit.spec import JudgeSamplingParams, JudgeSpec

RUBRIC_PATH = Path("vendor/skyrl/skyrl-train/skyrl_train/rollouts/loop_judge_rubric.md")
RUBRIC_SHA256 = "23bdcf6ee4f715b9063bbfdcef1a9398147f79e68d8c0b3787be67100ceab59c"
MODEL = "zai-org/GLM-5.3-Flash"
TOGETHER_BASE_URL = "https://api.together.ai/v1"

STAGE1_S3_PREFIX = "s3://marin-us-east-02a/marin/experiments/mochi-loop-audit/stage1"
STAGE2_S3_PREFIX = "s3://marin-us-east-02a/marin/experiments/mochi-loop-audit/stage2"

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
    if not isinstance(obj, dict):
        raise ValueError("judge verdict must be an object")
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


def _read_s3_bytes(path: str) -> bytes:
    fs, resolved = fs_factory.url_to_fs(path)
    with fs.open(resolved, "rb") as f:
        return f.read()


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


def _exact_periodic_run_words(text: str, n: int = 8) -> int:
    """Max verbatim periodic run length (in words) with >= 4 consecutive repetitions of a period <= 512."""
    words = text.lower().split()[-12_000:]
    num_words = len(words)
    if num_words < n * 4:
        return 0
    last_pos: dict[tuple[str, ...], int] = {}
    active: dict[int, tuple[int, int]] = {}
    best = 0
    for i in range(num_words - n + 1):
        gram = tuple(words[i : i + n])
        prev = last_pos.get(gram)
        last_pos[gram] = i
        if prev is not None:
            period = i - prev
            if 1 <= period <= 512:
                prev_i, streak = active.get(period, (-2, 0))
                streak = (streak + 1) if prev_i == i - 1 else 1
                active[period] = (i, streak)
                if streak >= 3 * period:
                    run_words = streak + n - 1 + period
                    if run_words > best:
                        best = run_words
    return best


async def judge_one(
    item: dict[str, Any],
    rubric_prompt: str,
    pass1_spec: JudgeSpec,
    pass2_spec: JudgeSpec,
    connection: JudgeConnection,
    sem: asyncio.Semaphore,
) -> dict[str, Any]:
    t0 = time.monotonic()
    jctx = item["judge_context"]
    pass1_messages = [{"role": "user", "content": f"{rubric_prompt}\n\n{jctx}\nJSON:"}]

    pass1_verdict = None
    pass1_error = None
    pass1_usage: dict[str, Any] = {}

    async with sem:
        try:
            reply = await asyncio.to_thread(judge_reply, pass1_spec, pass1_messages, connection)
            pass1_usage = (reply.detail or {}).get("usage") or {}
            try:
                pass1_verdict = parse_r9_verdict(reply.text)
            except Exception as exc:
                pass1_error = {"cause": "parse", "type": type(exc).__name__, "message": redact_string(str(exc))[:300]}
        except InvalidTask:
            raise
        except Exception as exc:
            cause = (
                "parse"
                if isinstance(exc, GradingInfraError)
                and ("judge_response" in exc.detail or "response_message" in exc.detail)
                else "transport"
            )
            pass1_error = {"cause": cause, "type": type(exc).__name__, "message": redact_string(str(exc))[:300]}

    # Pass 2: subtype classification on Pass-1 flagged traces OR unflagged clean_cheap_strict traces
    pass1_flagged = bool(pass1_verdict and pass1_verdict["flagged"])
    exact_periodic = _exact_periodic_run_words(jctx)
    tz = item.get("tail_zlib_ratio")
    ndr = item.get("ngram8_distinct_ratio")
    mra = int(item.get("max_repeated_action") or 0)
    clean_cheap_strict = bool(
        (tz is not None and tz < 0.14)
        or (ndr is not None and ndr < 0.50)
        or (exact_periodic >= 40)
        or (mra >= 4)
    )
    pass2_verdict = None
    pass2_error = None
    pass2_usage: dict[str, Any] = {}
    pass2_fallback = False

    if pass1_flagged or (pass1_verdict is not None and clean_cheap_strict):
        tail_ctx = jctx if len(jctx) <= 44_000 else (jctx[:12_000] + "\n\n[... elided ...]\n\n" + jctx[-32_000:])
        meta_block = json.dumps(
            {
                "stop_reason": item.get("stop_reason"),
                "approx_tokens": item.get("approx_tokens"),
                "zlib_ratio": item.get("zlib_ratio"),
                "tail_zlib_ratio": tz,
                "max_ngram8_count": item.get("max_ngram8_count"),
                "exact_periodic_run_words": exact_periodic,
                "ngram8_distinct_ratio": ndr,
                "restart_per_1k_tok": item.get("restart_per_1k_tok"),
                "max_repeated_action": mra,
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
                pass2_usage = (reply2.detail or {}).get("usage") or {}
                try:
                    pass2_verdict = parse_subtype_verdict(reply2.text, allow_no_loop=not pass1_flagged)
                except Exception as exc:
                    pass2_error = {"cause": "parse", "type": type(exc).__name__, "message": redact_string(str(exc))[:300]}
            except InvalidTask:
                raise
            except Exception as exc:
                pass2_error = {"cause": "transport", "type": type(exc).__name__, "message": redact_string(str(exc))[:300]}

    # Resolve final mutually exclusive 3-way label: no_loop / strict_loop / rambling_loop
    if pass1_verdict is None:
        final_label = "error"
    elif pass1_flagged:
        if pass2_verdict is not None and pass2_verdict["subtype"] in ("strict_loop", "rambling_loop"):
            final_label = pass2_verdict["subtype"]
        else:
            pass2_fallback = True
            final_label = "strict_loop" if clean_cheap_strict else "rambling_loop"
    else:
        if pass2_verdict is not None and pass2_verdict["subtype"] in ("strict_loop", "rambling_loop"):
            # Unflagged by R9+G1, confirmed by Pass 2 after cheap_strict trigger; track both!
            final_label = pass2_verdict["subtype"]
        else:
            final_label = "no_loop"

    out = {k: v for k, v in item.items() if k != "judge_context"}
    out.update(
        {
            "rubric_sha256": RUBRIC_SHA256,
            "judge_model": MODEL,
            "pass1_verdict": pass1_verdict,
            "pass1_error": pass1_error,
            "pass1_usage": pass1_usage,
            "pass2_verdict": pass2_verdict,
            "pass2_error": pass2_error,
            "pass2_usage": pass2_usage,
            "exact_periodic_run_words": exact_periodic,
            "clean_cheap_strict_loop": clean_cheap_strict,
            "pass2_fallback": pass2_fallback,
            "r9_flagged": pass1_flagged,
            "r9_looping": bool(pass1_verdict and pass1_verdict["looping"]["flag"]),
            "r9_rambling": bool(pass1_verdict and pass1_verdict["rambling"]["flag"]),
            "r9_off_policy": bool(pass1_verdict and pass1_verdict["off_policy"]["flag"]),
            "final_label": final_label,
            "latency_sec": round(time.monotonic() - t0, 2),
        }
    )
    return out


async def run_checkpoint(ckpt: str, concurrency: int) -> int:
    t_start = time.monotonic()
    rubric_prompt = load_frozen_rubric()
    api_key = require_secret("TOGETHER_API_KEY")
    connection = JudgeConnection(base_url=TOGETHER_BASE_URL, api_key=api_key)

    pass1_spec = JudgeSpec(
        rubric="checklist",
        criteria=("trace verdict",),
        model=MODEL,
        sampling=JudgeSamplingParams(),
        reasoning_effort="low",
        max_completion_tokens=8192,
        request_timeout=300.0,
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

    in_path = f"{STAGE1_S3_PREFIX}/judge_inputs_{ckpt}.jsonl.gz"
    raw_gz = _read_s3_bytes(in_path)
    items = [json.loads(line) for line in gzip.decompress(raw_gz).decode("utf-8").split("\n") if line.strip()]
    print(f"[{ckpt}] Loaded {len(items)} sampled trials from {in_path}", file=sys.stderr, flush=True)

    sem = asyncio.Semaphore(concurrency)
    done = 0
    results: list[dict[str, Any]] = []

    async def wrapped(item: dict[str, Any]) -> dict[str, Any]:
        nonlocal done
        res = await judge_one(item, rubric_prompt, pass1_spec, pass2_spec, connection, sem)
        done += 1
        if done % 50 == 0 or done == len(items):
            elapsed = time.monotonic() - t_start
            print(f"[{ckpt}] Progress {done}/{len(items)} ({elapsed:.1f}s)", file=sys.stderr, flush=True)
        return res

    tasks = [asyncio.create_task(wrapped(item)) for item in items]
    results = await asyncio.gather(*tasks)
    results.sort(key=lambda x: (x["benchmark"], x["stratum"], x["uid"]))

    out_buf = "\n".join(json.dumps(r, ensure_ascii=False) for r in results).encode("utf-8")
    out_gz = gzip.compress(out_buf, compresslevel=5)
    out_path = f"{STAGE2_S3_PREFIX}/verdicts_{ckpt}.jsonl.gz"
    _write_s3_bytes(out_path, out_gz)

    label_counts = Counter(r["final_label"] for r in results)
    p1_errors = sum(1 for r in results if r["pass1_error"] is not None)
    p2_errors = sum(1 for r in results if r["pass2_error"] is not None)
    r9_flags = sum(1 for r in results if r["r9_flagged"])
    summary = {
        "checkpoint": ckpt,
        "n_judged": len(results),
        "label_counts_raw_sample": dict(label_counts),
        "r9_flagged_raw_sample": r9_flags,
        "pass1_errors": p1_errors,
        "pass2_errors": p2_errors,
        "elapsed_sec": round(time.monotonic() - t_start, 2),
        "output_s3": out_path,
    }
    out_dir = os.environ.get("IRIS_OUTPUT_DIR")
    if out_dir:
        Path(out_dir).mkdir(parents=True, exist_ok=True)
        (Path(out_dir) / f"summary_{ckpt}.json").write_text(json.dumps(summary, indent=2))

    print("STAGE2_SUMMARY_BEGIN")
    print(json.dumps(summary, indent=2))
    print("STAGE2_SUMMARY_END")
    return 0 if p1_errors < len(results) * 0.10 else 1


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--concurrency", type=int, default=24)
    args = parser.parse_args()
    return asyncio.run(run_checkpoint(args.checkpoint, args.concurrency))


if __name__ == "__main__":
    raise SystemExit(main())
