# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""In-region four-variant agentic macro-BPB scorer for marin-logbooks#193.

Serves one Snowball (4xH100 on cw-rno2a) or Mochi (16xGB200 on cw-us-east-08a) checkpoint via
Marin's remote_inference (keeping vLLM compilation and CUDA graphs enabled), scores all six
decontaminated domain trace sets via /v1/completions prompt_logprobs=0, and computes:
  - Variant A: whole-trace assistant BPB (macro over 6 domains, matching Paloma / Levanter macro BPB)
  - Variant B: decisive-token BPB (in-trace B1 and observation-only without thinking B2)
  - Variant C: action-choice loss via Data Belay's gold_choice_bits (-log2 softmax(ll)[gold]) + acc/acc_norm
  - Variant D: failure-minus-success BPB gap (on whole-trace, decisive, and obs-only decisive)
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
from typing import Any

import httpx
import numpy as np
import pyarrow.parquet as pq
from iris.rpc import job_pb2
from marin.evaluation.hardware import default_platform
from marin.evaluation.model_config import load_model_config
from marin.evaluation.serving_config import inference_config_for_model
from marin.inference.iris import remote_inference
from rigging.filesystem.s3_compat import configure_coreweave_s3
from rigging.filesystem.storage_path import StoragePath, prefix_join

from experiments.data_belay.accuracy import gold_choice_bits
from experiments.evaluation.fleet import MARIN_EVAL_HARDWARE

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger("amb193.score_checkpoint")

REPO_ROOT = Path(__file__).resolve().parents[3]
SNOWBALL_YAML = REPO_ROOT / "experiments/evaluation/serve/models/open-athena/Marin-Snowball-67B-A2B-v0.1.yaml"
MOCHI_YAML = REPO_ROOT / "experiments/evaluation/serve/models/open-athena/Mochi-SFT-step400407.yaml"
SCORES_JSON = REPO_ROOT / "logbooks/193-agentic-macro-bpb/data/december_scores.json"

TOKENIZER_REPO = "marin-community/marin-tokenizer-tools"
TOKENIZER_REVISION = "3f6879acdaf3dae7874b2d48c7d11b9d8c6faf09"
DOMAINS = (
    "swe_repair",
    "terminal",
    "browsing_search",
    "tool_schemas",
    "math_code",
    "long_context_retrieval",
)

LN2 = math.log(2.0)


def sum_span_nll(prompt_logprobs: list[dict[str, Any] | None], token_ids: list[int], spans: list[list[int]]) -> tuple[float, int]:
    """Sum exact NLL (-log P(x_j | x_<j)) over token spans [ts, te).

    Token position 0 (BOS) has prompt_logprobs[0] = None and is skipped.
    """
    nll = 0.0
    n_tok = 0
    for ts, te in spans:
        start = max(1, int(ts))
        end = min(len(token_ids), int(te))
        for j in range(start, end):
            entry = prompt_logprobs[j]
            if entry is None:
                raise ValueError(f"Missing prompt_logprobs at position {j} (len={len(token_ids)})")
            tok_key = str(token_ids[j])
            if tok_key not in entry:
                raise KeyError(f"Token {tok_key} missing from prompt_logprobs[{j}] keys={list(entry.keys())[:5]}")
            nll -= float(entry[tok_key]["logprob"])
            n_tok += 1
    return nll, n_tok


def fetch_prompt_logprobs(
    client: httpx.Client,
    base_url: str,
    model_id: str,
    token_ids: list[int],
    *,
    max_attempts: int = 6,
) -> list[dict[str, Any] | None]:
    body = {
        "model": model_id,
        "prompt": token_ids,
        "max_tokens": 1,
        "temperature": 0.0,
        "prompt_logprobs": 0,
    }
    for attempt in range(max_attempts):
        try:
            r = client.post(f"{base_url.rstrip('/')}/completions", json=body, timeout=1800.0)
            r.raise_for_status()
            plp = r.json()["choices"][0]["prompt_logprobs"]
            if len(plp) != len(token_ids):
                raise RuntimeError(f"prompt_logprobs length mismatch: {len(plp)} != {len(token_ids)}")
            return plp
        except Exception as exc:
            if attempt == max_attempts - 1:
                raise
            wait_s = min(60, 5 * (attempt + 1))
            logger.warning("Retry %d/%d (len=%d): %r", attempt + 1, max_attempts, len(token_ids), exc)
            time.sleep(wait_s)
    raise AssertionError("unreachable")


def score_choice_question(
    client: httpx.Client,
    base_url: str,
    model_id: str,
    q: dict[str, Any],
) -> dict[str, Any]:
    """Score one Variant C question (1 gold + 5 plausible wrong actions) using Data Belay's gold_choice_bits."""
    prefix_ids: list[int] = q["prefix_ids"]
    choice_ids_list: list[list[int]] = q["choice_ids"]
    choice_bytes: list[int] = q["choice_bytes"]
    gold = int(q["gold_index"])
    plen = len(prefix_ids)

    lls = []
    tot_tokens = 0
    for c_ids in choice_ids_list:
        seq = prefix_ids + c_ids
        plp = fetch_prompt_logprobs(client, base_url, model_id, seq)
        nll, _ = sum_span_nll(plp, seq, [[plen, len(seq)]])
        lls.append(-nll)
        tot_tokens += len(seq)

    scores = np.asarray(lls, dtype=np.float64)
    lengths = np.asarray(choice_bytes, dtype=np.float64)
    norm_scores = scores / np.maximum(lengths, 1.0)
    return {
        "question_id": q["question_id"],
        "domain": q["domain"],
        "gold_index": gold,
        "num_choices": len(lls),
        "choice_bits": gold_choice_bits(scores, gold),
        "choice_bits_norm": gold_choice_bits(norm_scores, gold),
        "acc": int(int(np.argmax(scores)) == gold),
        "acc_norm": int(int(np.argmax(norm_scores)) == gold),
        "gold_ll": float(scores[gold]),
        "gold_bpb": float(-scores[gold] / (LN2 * max(lengths[gold], 1.0))),
        "scored_tokens": tot_tokens,
    }


def score_trace_row(
    client: httpx.Client,
    base_url: str,
    model_id: str,
    row: dict[str, Any],
) -> dict[str, Any]:
    """Score one trace for Variant A (whole assistant), B1 (decisive in-trace), B2 (decisive obs-only), and breakdowns."""
    input_ids: list[int] = row["input_ids"]
    plp = fetch_prompt_logprobs(client, base_url, model_id, input_ids)

    asst_spans = json.loads(row["assistant_spans"])
    dec_spans = json.loads(row["decisive_spans"])
    tc_spans = json.loads(row["tool_call_spans"])
    fa_spans = json.loads(row["final_answer_spans"])
    th_spans = json.loads(row["thinking_spans"])

    asst_nll, asst_toks = sum_span_nll(plp, input_ids, asst_spans)
    dec_nll, dec_toks = sum_span_nll(plp, input_ids, dec_spans)
    tc_nll, tc_toks = sum_span_nll(plp, input_ids, tc_spans)
    fa_nll, fa_toks = sum_span_nll(plp, input_ids, fa_spans)
    th_nll, th_toks = sum_span_nll(plp, input_ids, th_spans)

    scored_tokens = len(input_ids)

    # Variant B2: observation-only (no-think) decisive tokens.
    if row["has_thinking"]:
        nt_ids: list[int] = row["nothink_input_ids"]
        nt_spans = json.loads(row["nothink_decisive_spans"])
        nt_plp = fetch_prompt_logprobs(client, base_url, model_id, nt_ids)
        nt_dec_nll, nt_dec_toks = sum_span_nll(nt_plp, nt_ids, nt_spans)
        nt_dec_bytes = int(row["nothink_decisive_bytes"])
        scored_tokens += len(nt_ids)
    else:
        nt_dec_nll = dec_nll
        nt_dec_toks = dec_toks
        nt_dec_bytes = int(row["decisive_bytes"])

    def _bpb(nll_val: float, n_bytes: int) -> float | None:
        return (nll_val / (LN2 * n_bytes)) if n_bytes > 0 else None

    return {
        "trace_id": row["trace_id"],
        "domain": row["domain"],
        "passed": bool(row["passed"]),
        "grade": float(row["grade"]),
        "has_thinking": bool(row["has_thinking"]),
        "n_tokens": len(input_ids),
        "scored_tokens": scored_tokens,
        "assistant_nll": asst_nll,
        "assistant_tokens": asst_toks,
        "assistant_bytes": int(row["assistant_bytes"]),
        "assistant_bpb": _bpb(asst_nll, int(row["assistant_bytes"])),
        "decisive_nll": dec_nll,
        "decisive_tokens": dec_toks,
        "decisive_bytes": int(row["decisive_bytes"]),
        "decisive_bpb": _bpb(dec_nll, int(row["decisive_bytes"])),
        "decisive_nothink_nll": nt_dec_nll,
        "decisive_nothink_tokens": nt_dec_toks,
        "decisive_nothink_bytes": nt_dec_bytes,
        "decisive_nothink_bpb": _bpb(nt_dec_nll, nt_dec_bytes),
        "tool_call_nll": tc_nll,
        "tool_call_tokens": tc_toks,
        "tool_call_bytes": int(row["tool_call_bytes"]),
        "final_answer_nll": fa_nll,
        "final_answer_tokens": fa_toks,
        "final_answer_bytes": int(row["final_answer_bytes"]),
        "thinking_nll": th_nll,
        "thinking_tokens": th_toks,
        "thinking_bytes": int(row["thinking_bytes"]),
    }


def aggregate_metrics(
    trace_results: list[dict[str, Any]],
    choice_results: list[dict[str, Any]],
) -> dict[str, Any]:
    """Compute per-domain metrics and equal-weight 6-domain Paloma-style macro metrics."""
    by_dom_traces: dict[str, list[dict[str, Any]]] = {d: [] for d in DOMAINS}
    for r in trace_results:
        by_dom_traces[r["domain"]].append(r)

    by_dom_choices: dict[str, list[dict[str, Any]]] = {d: [] for d in DOMAINS}
    for r in choice_results:
        by_dom_choices[r["domain"]].append(r)

    def _agg_bpb(rows: list[dict[str, Any]], nll_key: str, byte_key: str) -> float | None:
        tot_nll = sum(r[nll_key] for r in rows)
        tot_b = sum(r[byte_key] for r in rows)
        return (tot_nll / (LN2 * tot_b)) if tot_b > 0 else None

    def _mean(vals: list[float | None]) -> float | None:
        xs = [v for v in vals if v is not None]
        return float(np.mean(xs)) if xs else None

    per_domain: dict[str, dict[str, Any]] = {}
    for d in DOMAINS:
        tr = by_dom_traces[d]
        ch = by_dom_choices[d]
        tr_pass = [r for r in tr if r["passed"]]
        tr_fail = [r for r in tr if not r["passed"]]

        # Byte-weighted domain BPBs (Paloma / Levanter exact formula: sum(nll) / (ln2 * sum(bytes))).
        whole_all = _agg_bpb(tr, "assistant_nll", "assistant_bytes")
        whole_pass = _agg_bpb(tr_pass, "assistant_nll", "assistant_bytes")
        whole_fail = _agg_bpb(tr_fail, "assistant_nll", "assistant_bytes")

        dec_all = _agg_bpb(tr, "decisive_nll", "decisive_bytes")
        dec_pass = _agg_bpb(tr_pass, "decisive_nll", "decisive_bytes")
        dec_fail = _agg_bpb(tr_fail, "decisive_nll", "decisive_bytes")

        dec_nt_all = _agg_bpb(tr, "decisive_nothink_nll", "decisive_nothink_bytes")
        dec_nt_pass = _agg_bpb(tr_pass, "decisive_nothink_nll", "decisive_nothink_bytes")
        dec_nt_fail = _agg_bpb(tr_fail, "decisive_nothink_nll", "decisive_nothink_bytes")

        # Trace-mean BPBs (equal weight per trace, for comparison & gap).
        whole_gap = (whole_fail - whole_pass) if (whole_fail is not None and whole_pass is not None) else None
        dec_gap = (dec_fail - dec_pass) if (dec_fail is not None and dec_pass is not None) else None
        dec_nt_gap = (dec_nt_fail - dec_nt_pass) if (dec_nt_fail is not None and dec_nt_pass is not None) else None

        whole_trmean_gap = (
            (_mean([r["assistant_bpb"] for r in tr_fail]) - _mean([r["assistant_bpb"] for r in tr_pass]))
            if tr_fail and tr_pass
            else None
        )
        dec_trmean_gap = (
            (_mean([r["decisive_bpb"] for r in tr_fail]) - _mean([r["decisive_bpb"] for r in tr_pass]))
            if tr_fail and tr_pass
            else None
        )

        per_domain[d] = {
            "n_traces": len(tr),
            "n_pass": len(tr_pass),
            "n_fail": len(tr_fail),
            "n_choices": len(ch),
            "whole_assistant_bpb": whole_all,
            "whole_assistant_bpb_pass": whole_pass,
            "whole_assistant_bpb_fail": whole_fail,
            "decisive_bpb": dec_all,
            "decisive_bpb_pass": dec_pass,
            "decisive_bpb_fail": dec_fail,
            "decisive_nothink_bpb": dec_nt_all,
            "decisive_nothink_bpb_pass": dec_nt_pass,
            "decisive_nothink_bpb_fail": dec_nt_fail,
            "tool_call_bpb": _agg_bpb(tr, "tool_call_nll", "tool_call_bytes"),
            "final_answer_bpb": _agg_bpb(tr, "final_answer_nll", "final_answer_bytes"),
            "thinking_bpb": _agg_bpb(tr, "thinking_nll", "thinking_bytes"),
            "fail_minus_success_whole_bpb": whole_gap,
            "fail_minus_success_decisive_bpb": dec_gap,
            "fail_minus_success_decisive_nothink_bpb": dec_nt_gap,
            "fail_minus_success_whole_trmean_bpb": whole_trmean_gap,
            "fail_minus_success_decisive_trmean_bpb": dec_trmean_gap,
            "action_choice_bits": _mean([r["choice_bits"] for r in ch]),
            "action_choice_bits_norm": _mean([r["choice_bits_norm"] for r in ch]),
            "action_choice_acc": _mean([float(r["acc"]) for r in ch]),
            "action_choice_acc_norm": _mean([float(r["acc_norm"]) for r in ch]),
            "action_choice_gold_bpb": _mean([r["gold_bpb"] for r in ch]),
        }

    macro_keys = (
        "whole_assistant_bpb",
        "whole_assistant_bpb_pass",
        "whole_assistant_bpb_fail",
        "decisive_bpb",
        "decisive_bpb_pass",
        "decisive_bpb_fail",
        "decisive_nothink_bpb",
        "decisive_nothink_bpb_pass",
        "decisive_nothink_bpb_fail",
        "tool_call_bpb",
        "final_answer_bpb",
        "thinking_bpb",
        "fail_minus_success_whole_bpb",
        "fail_minus_success_decisive_bpb",
        "fail_minus_success_decisive_nothink_bpb",
        "fail_minus_success_whole_trmean_bpb",
        "fail_minus_success_decisive_trmean_bpb",
        "action_choice_bits",
        "action_choice_bits_norm",
        "action_choice_acc",
        "action_choice_acc_norm",
        "action_choice_gold_bpb",
    )
    macro = {k: _mean([per_domain[d][k] for d in DOMAINS]) for k in macro_keys}
    return {"macro": macro, "per_domain": per_domain}


def load_checkpoint_spec(checkpoint_id: str) -> dict[str, Any]:
    data = json.loads(SCORES_JSON.read_text())
    for c in data["checkpoints"]:
        if c["id"] == checkpoint_id:
            return c
    raise ValueError(f"Unknown checkpoint_id {checkpoint_id!r}")


def build_model_config(spec: dict[str, Any], *, disable_prefix_caching: bool = False):
    family = spec["family"]
    base_yaml = SNOWBALL_YAML if family == "snowball" else MOCHI_YAML
    base = load_model_config(base_yaml)

    extra_args = tuple(base.serve.vllm_extra_args)
    if disable_prefix_caching and "--no-enable-prefix-caching" not in extra_args:
        extra_args = (*extra_args, "--no-enable-prefix-caching")

    model = replace(
        base,
        name=spec["id"],
        location=spec["weights"],
        revision=spec.get("revision"),
        tokenizer=TOKENIZER_REPO,
        tokenizer_revision=TOKENIZER_REVISION,
        serve=replace(base.serve, vllm_extra_args=extra_args),
    )
    return model


def load_parquet_rows(path: str, limit: int | None = None) -> list[dict[str, Any]]:
    with StoragePath(path).open("rb") as f:
        table = pq.read_table(f)
    if limit is not None and table.num_rows > limit:
        table = table.slice(0, limit)
    return table.to_pylist()


def main() -> None:
    parser = argparse.ArgumentParser(description="Score one checkpoint on all four agentic macro-BPB variants.")
    parser.add_argument("--checkpoint-id", required=True)
    parser.add_argument("--dataset-root", required=True)
    parser.add_argument("--output-path", required=True)
    parser.add_argument("--concurrency", type=int, default=None)
    parser.add_argument("--max-traces-per-domain", type=int, default=None)
    parser.add_argument("--max-choices-per-domain", type=int, default=None)
    parser.add_argument("--disable-prefix-caching", action="store_true")
    parser.add_argument("--priority", choices=("interactive", "batch"), default="interactive")
    args = parser.parse_args()

    configure_coreweave_s3()
    spec = load_checkpoint_spec(args.checkpoint_id)
    family = spec["family"]
    target_cluster = spec["cluster"]
    conc = args.concurrency or (16 if family == "snowball" else 32)
    priority_val = (
        job_pb2.PRIORITY_BAND_INTERACTIVE if args.priority == "interactive" else job_pb2.PRIORITY_BAND_BATCH
    )

    logger.info(
        "Scoring %s (family=%s, cluster=%s, weights=%s, conc=%d, disable_prefix_caching=%s)",
        spec["id"],
        family,
        target_cluster,
        spec["weights"],
        conc,
        args.disable_prefix_caching,
    )

    # Load all six domains' pre-tokenized traces and choice questions up front (before spinning up GPUs).
    all_traces: list[dict[str, Any]] = []
    all_choices: list[dict[str, Any]] = []
    for d in DOMAINS:
        tr = load_parquet_rows(prefix_join(args.dataset_root, f"traces/{d}.parquet"), args.max_traces_per_domain)
        ch = load_parquet_rows(prefix_join(args.dataset_root, f"choices/{d}.parquet"), args.max_choices_per_domain)
        all_traces.extend(tr)
        all_choices.extend(ch)
        logger.info("Loaded domain %s: %d traces, %d choice Qs", d, len(tr), len(ch))

    # Sort traces longest-first so stragglers run early and concurrency stays balanced.
    all_traces.sort(key=lambda r: -int(r["n_tokens"]))

    model = build_model_config(spec, disable_prefix_caching=args.disable_prefix_caching)
    accelerator = replace(MARIN_EVAL_HARDWARE.select(model, default_platform(model), None), target_cluster=target_cluster)
    inference = inference_config_for_model(
        model,
        accelerator,
        env_vars={},
        priority=priority_val,
        api_model=model.name,
        secret_refs=("secret/tasks/users/me/hf",),
    )

    t0 = time.time()
    with remote_inference(inference) as session:
        session.wait_until_ready()
        t_ready = time.time()
        startup_seconds = t_ready - t0
        endpoint = session.model.endpoint
        logger.info("Serving ready in %.1fs at %s (model=%s)", startup_seconds, endpoint.base_url, endpoint.model)

        limits = httpx.Limits(max_connections=max(64, conc * 4), max_keepalive_connections=max(32, conc * 2))
        with httpx.Client(limits=limits, timeout=1800.0) as client:
            # Pass 1 & 2: score all traces (Variants A, B1, B2, D).
            t_tr_start = time.time()
            trace_results: list[dict[str, Any]] = []
            with ThreadPoolExecutor(max_workers=conc) as pool:
                for idx, res in enumerate(
                    pool.map(lambda r: score_trace_row(client, endpoint.base_url, endpoint.model, r), all_traces),
                    start=1,
                ):
                    trace_results.append(res)
                    if idx % 100 == 0 or idx == len(all_traces):
                        logger.info(
                            "Traces: %d/%d done in %.1fs",
                            idx,
                            len(all_traces),
                            time.time() - t_tr_start,
                        )
            t_tr_end = time.time()

            # Pass 3: score all Variant C action-choice questions.
            t_ch_start = time.time()
            choice_results: list[dict[str, Any]] = []
            with ThreadPoolExecutor(max_workers=conc) as pool:
                for idx, res in enumerate(
                    pool.map(lambda q: score_choice_question(client, endpoint.base_url, endpoint.model, q), all_choices),
                    start=1,
                ):
                    choice_results.append(res)
                    if idx % 100 == 0 or idx == len(all_choices):
                        logger.info(
                            "Choices: %d/%d done in %.1fs",
                            idx,
                            len(all_choices),
                            time.time() - t_ch_start,
                        )
            t_ch_end = time.time()

    total_seconds = time.time() - t0
    gpu_count = accelerator.gpu_count * (
        inference.iris.serving_geometry.task_count if inference.iris.serving_geometry is not None else 1
    )
    agg = aggregate_metrics(trace_results, choice_results)

    output = {
        "checkpoint_id": spec["id"],
        "family": family,
        "cluster": target_cluster,
        "weights": spec["weights"],
        "revision": spec.get("revision"),
        "dataset_root": args.dataset_root,
        "disable_prefix_caching": args.disable_prefix_caching,
        "timing": {
            "startup_seconds": round(startup_seconds, 1),
            "trace_scoring_seconds": round(t_tr_end - t_tr_start, 1),
            "choice_scoring_seconds": round(t_ch_end - t_ch_start, 1),
            "total_seconds": round(total_seconds, 1),
            "gpu_type": accelerator.gpu_type,
            "total_gpus": gpu_count,
            "gpu_hours": round(gpu_count * total_seconds / 3600.0, 4),
            "scoring_gpu_hours": round(gpu_count * (t_ch_end - t_tr_start) / 3600.0, 4),
            "trace_tokens_scored": sum(r["scored_tokens"] for r in trace_results),
            "choice_tokens_scored": sum(r["scored_tokens"] for r in choice_results),
        },
        "macro": agg["macro"],
        "per_domain": agg["per_domain"],
        "traces": trace_results,
        "choices": choice_results,
    }

    StoragePath(args.output_path).write_text(json.dumps(output, indent=1))
    logger.info("Saved scores to %s", args.output_path)
    print("=== MACRO SUMMARY ===")
    print(json.dumps({"checkpoint_id": spec["id"], "timing": output["timing"], "macro": output["macro"]}, indent=2))


if __name__ == "__main__":
    main()
