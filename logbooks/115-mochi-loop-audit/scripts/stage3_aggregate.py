#!/usr/bin/env python3
"""Stage 3 (v2): Exact Cochran FPC stratified aggregation of Stage 1 cheap signals + Stage 2 LLM verdicts.

Runs in-region on cw-us-east-02a. Computes unbiased stratified population estimates and 95% CIs
(exact Cochran finite-population-corrected variance; Wilson upper bound on single-family 0-count cells),
failure-attribution shares (excluding passed stratum P), strict-vs-rambling diagnostics, per-family
hotspots, and verbatim trimmed excerpts.
"""

from __future__ import annotations

import gzip
import json
import math
import os
import re
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import rigging.filesystem.factory as fs_factory

STAGE1_S3_PREFIX = "s3://marin-us-east-02a/marin/experiments/mochi-loop-audit/stage1"
STAGE2_S3_PREFIX = "s3://marin-us-east-02a/marin/experiments/mochi-loop-audit/stage2"
STAGE3_S3_PREFIX = "s3://marin-us-east-02a/marin/experiments/mochi-loop-audit/stage3"

CHECKPOINT_ORDER = (
    "mochi_sft1",
    "mochi_sft2",
    "big_mochi_rl200",
    "launch27",
    "launch28",
    "snowball_v02",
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

Z = 1.959963984540054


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


def _wilson_ci(k: int, n: int) -> dict[str, float]:
    if n <= 0:
        return {"rate": 0.0, "ci_low": 0.0, "ci_high": 0.0}
    p = k / n
    denom = 1.0 + Z * Z / n
    center = (p + Z * Z / (2 * n)) / denom
    half = Z * math.sqrt((p * (1 - p) + Z * Z / (4 * n)) / n) / denom
    return {
        "rate": round(p, 5),
        "ci_low": round(max(0.0, center - half), 5),
        "ci_high": round(min(1.0, center + half), 5),
    }


def _stratified_estimate(
    strata: list[tuple[int, int, int]], denom: int
) -> tuple[float, float, dict[str, float]]:
    """Exact Cochran stratified estimator for sum_h (N_h * k_h / n_h) / denom.

    Returns (point_rate, variance_of_rate, {"rate", "ci_low", "ci_high"}).
    Uses exact FPC (1 - n_h / N_h). For a single cell where observed variance is 0 and not all
    units were sampled, adds a conservative Wilson-style half-width for the individual cell CI
    while returning the exact unbiased Cochran variance for multi-family rollups.
    """
    if denom <= 0:
        return 0.0, 0.0, {"rate": 0.0, "ci_low": 0.0, "ci_high": 0.0}

    total_est = 0.0
    var_total = 0.0
    any_unsampled = False
    n_eff_total = 0
    for N_h, n_h, k_h in strata:
        if N_h <= 0 or n_h <= 0:
            continue
        p_h = k_h / n_h
        total_est += N_h * p_h
        fpc = max(0.0, 1.0 - n_h / N_h)
        if fpc > 0:
            any_unsampled = True
            n_eff_total += n_h
        if n_h > 1:
            s2_h = (n_h / (n_h - 1)) * p_h * (1.0 - p_h)
        else:
            s2_h = p_h * (1.0 - p_h)
        var_total += (N_h ** 2) * fpc * (s2_h / n_h)

    rate = min(1.0, max(0.0, total_est / denom))
    var_rate = var_total / (denom ** 2)
    se = math.sqrt(max(0.0, var_rate))

    if se == 0.0 and any_unsampled and n_eff_total > 0:
        # Non-degenerate single-cell CI when k_h is all 0 or all n_h
        w = _wilson_ci(round(rate * n_eff_total), n_eff_total)
        ci_low, ci_high = w["ci_low"], w["ci_high"]
    else:
        ci_low = max(0.0, rate - Z * se)
        ci_high = min(1.0, rate + Z * se)

    return rate, var_rate, {
        "rate": round(rate, 5),
        "ci_low": round(ci_low, 5),
        "ci_high": round(ci_high, 5),
    }


def _combine_macro(items: list[tuple[float, float]]) -> dict[str, float]:
    """Combine independent per-family (rate, var_rate) pairs with equal weights."""
    m = len(items)
    if m == 0:
        return {"rate": 0.0, "ci_low": 0.0, "ci_high": 0.0}
    mean_rate = sum(r for r, _ in items) / m
    var_mean = sum(v for _, v in items) / (m * m)
    se = math.sqrt(max(0.0, var_mean))
    return {
        "rate": round(mean_rate, 5),
        "ci_low": round(max(0.0, mean_rate - Z * se), 5),
        "ci_high": round(min(1.0, mean_rate + Z * se), 5),
    }


def _trim_excerpt(text: str, max_chars: int = 850) -> str:
    cleaned = re.sub(r"\n{3,}", "\n\n", (text or "").strip())
    if len(cleaned) <= max_chars:
        return cleaned
    return cleaned[-max_chars:]


def select_excerpts(verdicts: list[dict[str, Any]], ckpt: str) -> list[dict[str, Any]]:
    picked: list[dict[str, Any]] = []
    used_uids: set[str] = set()
    used_benches: set[str] = set()

    def _pick_best(label: str, require_cheap_strict: bool | None = None) -> dict[str, Any] | None:
        cands = []
        for v in verdicts:
            if v["uid"] in used_uids or v["final_label"] != label:
                continue
            if require_cheap_strict is not None and bool(v.get("clean_cheap_strict_loop")) != require_cheap_strict:
                continue
            p1 = v.get("pass1_verdict") or {}
            conf = max(
                float((p1.get("looping") or {}).get("confidence") or 0.0),
                float((p1.get("rambling") or {}).get("confidence") or 0.0),
            )
            span = (p1.get("rambling") or {}).get("evidence_span") or (p1.get("looping") or {}).get("evidence_span") or ""
            tail = v.get("excerpt_tail") or ""
            if len(tail.strip()) < 100:
                continue
            is_new = 1 if (v["benchmark"] not in used_benches) else 0
            score = (
                is_new,
                1 if not v.get("passed") else 0,
                1 if (v.get("is_length_stop") or v.get("any_turn_length_stop")) else 0,
                round(conf, 2),
                min(len(span), 150),
                v.get("restart_count", 0) if label == "rambling_loop" else v.get("exact_periodic_run_words", 0),
            )
            cands.append((score, v))
        if not cands:
            return None
        cands.sort(key=lambda x: x[0], reverse=True)
        return cands[0][1]

    # Pick 1 strong rambling_loop, 1 strong strict_loop (with lexical confirmation), and 1 more distinct family
    slots = [
        ("rambling_loop", None),
        ("strict_loop", True),
        ("rambling_loop", None),
    ]
    for target_label, req_cs in slots:
        chosen = _pick_best(target_label, req_cs) or _pick_best(target_label, None) or _pick_best(
            "strict_loop" if target_label == "rambling_loop" else "rambling_loop", None
        )
        if chosen is None:
            continue
        used_uids.add(chosen["uid"])
        used_benches.add(chosen["benchmark"])
        p1 = chosen.get("pass1_verdict") or {}
        p2 = chosen.get("pass2_verdict") or {}
        picked.append(
            {
                "checkpoint": ckpt,
                "benchmark": chosen["benchmark"],
                "run_id": chosen["run_id"],
                "source_row": chosen["source_row"],
                "task_id": chosen["task_id"],
                "trial_id": chosen["trial_id"],
                "final_label": chosen["final_label"],
                "clean_cheap_strict_loop": bool(chosen.get("clean_cheap_strict_loop")),
                "stop_reason": chosen["stop_reason"],
                "passed": chosen["passed"],
                "score": chosen["score"],
                "approx_tokens": chosen["approx_tokens"],
                "zlib_ratio": chosen["zlib_ratio"],
                "tail_zlib_ratio": chosen["tail_zlib_ratio"],
                "exact_periodic_run_words": chosen.get("exact_periodic_run_words", 0),
                "max_ngram8_count": chosen.get("max_ngram8_count", 0),
                "ngram8_distinct_ratio": chosen.get("ngram8_distinct_ratio"),
                "restart_per_1k_tok": chosen["restart_per_1k_tok"],
                "r9_looping": chosen["r9_looping"],
                "r9_rambling": chosen["r9_rambling"],
                "r9_evidence_span": (p1.get("rambling") or {}).get("evidence_span") or (p1.get("looping") or {}).get("evidence_span") or "",
                "subtype_rationale": p2.get("rationale") or "",
                "excerpt_tail": _trim_excerpt(chosen.get("excerpt_tail") or "", max_chars=850),
            }
        )
    return picked


def main() -> int:
    stage1 = json.loads(_read_s3_bytes(f"{STAGE1_S3_PREFIX}/stage1_summary.json").decode("utf-8"))

    metrics_defs = {
        "strict_loop": lambda r: r["final_label"] == "strict_loop",
        "rambling_loop": lambda r: r["final_label"] == "rambling_loop",
        "any_loop": lambda r: r["final_label"] in ("strict_loop", "rambling_loop"),
        "no_loop": lambda r: r["final_label"] == "no_loop",
        "r9_flagged": lambda r: bool(r["r9_flagged"]),
        "r9_looping": lambda r: bool(r["r9_looping"]),
        "r9_rambling": lambda r: bool(r["r9_rambling"]),
        "r9_off_policy": lambda r: bool(r["r9_off_policy"]),
        "clean_cheap_strict": lambda r: bool(r.get("clean_cheap_strict_loop")),
        "strict_and_lexical": lambda r: r["final_label"] == "strict_loop" and bool(r.get("clean_cheap_strict_loop")),
        "strict_non_lexical": lambda r: r["final_label"] == "strict_loop" and (not bool(r.get("clean_cheap_strict_loop"))),
    }

    report: dict[str, Any] = {
        "policy": stage1["policy"],
        "eval_root": stage1["eval_root"],
        "checkpoints": {},
        "per_family": {},
        "excerpts": {},
        "strict_diagnostics": {},
        "selected_runs": stage1["selected_runs"],
    }

    for ckpt in CHECKPOINT_ORDER:
        v_path = f"{STAGE2_S3_PREFIX}/verdicts_{ckpt}.jsonl.gz"
        raw_gz = _read_s3_bytes(v_path)
        verdicts = [json.loads(line) for line in gzip.decompress(raw_gz).decode("utf-8").split("\n") if line.strip()]
        by_bench: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for v in verdicts:
            by_bench[v["benchmark"]].append(v)

        ckpt_cells = sorted([c for c in stage1["cells"] if c["checkpoint"] == ckpt], key=lambda c: c["benchmark"])

        fam_rates: dict[str, list[tuple[str, float, float]]] = defaultdict(list)
        micro_strata: dict[str, list[tuple[int, int, int]]] = defaultdict(list)
        fam_fail_attr: dict[str, list[tuple[str, float, float]]] = defaultdict(list)
        micro_fail_strata: dict[str, list[tuple[int, int, int]]] = defaultdict(list)

        total_judged = 0
        total_p1_err = 0
        total_p2_err = 0
        total_p2_fallback = 0
        total_p2_promoted = 0
        p1_err_by_bench: dict[str, int] = defaultdict(int)
        p1_err_causes: dict[str, int] = defaultdict(int)
        agree_tp = agree_fp = agree_fn = agree_tn = 0
        strict_nonlex_samples: list[dict[str, Any]] = []
        strict_lex_samples: list[dict[str, Any]] = []

        for cell in ckpt_cells:
            ev = cell["benchmark"]
            N_f = cell["n_scored"]
            N_fail = cell["n_failed"]
            stratum_sizes = cell["stratum_sizes"]
            rows = by_bench.get(ev, [])
            valid_rows = [r for r in rows if r["final_label"] != "error"]
            total_judged += len(valid_rows)
            total_p1_err += sum(1 for r in rows if r.get("pass1_error") is not None)
            total_p2_err += sum(1 for r in rows if r.get("pass2_error") is not None)
            total_p2_fallback += sum(1 for r in rows if r.get("pass2_fallback"))
            total_p2_promoted += sum(
                1 for r in valid_rows if (not r.get("r9_flagged")) and r["final_label"] in ("strict_loop", "rambling_loop")
            )
            for r in rows:
                err = r.get("pass1_error")
                if err is not None:
                    p1_err_by_bench[ev] += 1
                    key_msg = f"{err.get('cause')}:{err.get('type')}:{(err.get('message') or '')[:90]}"
                    p1_err_causes[key_msg] += 1

            for r in valid_rows:
                cs = bool(r.get("clean_cheap_strict_loop"))
                ls = r["final_label"] == "strict_loop"
                if cs and ls:
                    agree_tp += 1
                    if len(strict_lex_samples) < 4:
                        strict_lex_samples.append({
                            "benchmark": ev,
                            "stop_reason": r["stop_reason"],
                            "tail_zlib": r["tail_zlib_ratio"],
                            "ngram8_dist": r["ngram8_distinct_ratio"],
                            "exact_per": r.get("exact_periodic_run_words"),
                            "rationale": (r.get("pass2_verdict") or {}).get("rationale", ""),
                            "tail": _trim_excerpt(r.get("excerpt_tail", ""), 300),
                        })
                elif cs and not ls:
                    agree_fp += 1
                elif not cs and ls:
                    agree_fn += 1
                    if len(strict_nonlex_samples) < 4:
                        strict_nonlex_samples.append({
                            "benchmark": ev,
                            "stop_reason": r["stop_reason"],
                            "tail_zlib": r["tail_zlib_ratio"],
                            "ngram8_dist": r["ngram8_distinct_ratio"],
                            "exact_per": r.get("exact_periodic_run_words"),
                            "rationale": (r.get("pass2_verdict") or {}).get("rationale", ""),
                            "tail": _trim_excerpt(r.get("excerpt_tail", ""), 300),
                        })
                else:
                    agree_tn += 1

            by_s: dict[str, list[dict[str, Any]]] = {"L": [], "F": [], "P": []}
            for r in valid_rows:
                by_s[r["stratum"]].append(r)

            fam_metrics_out: dict[str, Any] = {}
            for mname, pred in metrics_defs.items():
                strata = []
                for s in ("L", "F", "P"):
                    N_h = int(stratum_sizes.get(s, 0))
                    s_rows = by_s[s]
                    n_h = len(s_rows)
                    k_h = sum(1 for r in s_rows if pred(r))
                    strata.append((N_h, n_h, k_h))
                rate, var_rate, ci_obj = _stratified_estimate(strata, N_f)
                fam_metrics_out[mname] = ci_obj
                fam_rates[mname].append((ev, rate, var_rate))
                micro_strata[mname].extend(strata)

            # Failure attribution: ONLY over L and F (stratum P has failed==0 identically!)
            fail_attr_out: dict[str, Any] = {}
            for mname in ("strict_loop", "rambling_loop", "any_loop", "r9_flagged", "strict_and_lexical"):
                pred = metrics_defs[mname]
                f_strata = []
                for s in ("L", "F"):
                    N_h = int(stratum_sizes.get(s, 0))
                    s_rows = by_s[s]
                    n_h = len(s_rows)
                    k_h = sum(1 for r in s_rows if (not r["passed"]) and pred(r))
                    f_strata.append((N_h, n_h, k_h))
                rate, var_rate, ci_obj = _stratified_estimate(f_strata, N_fail)
                fail_attr_out[mname] = ci_obj
                if N_fail > 0:
                    fam_fail_attr[mname].append((ev, rate, var_rate))
                micro_fail_strata[mname].extend(f_strata)

            report["per_family"][f"{ckpt}|{ev}"] = {
                "checkpoint": ckpt,
                "benchmark": ev,
                "is_agentic": ev in AGENTIC_EVALS,
                "run_id": cell["run_id"],
                "official_score": cell["official_score"],
                "n_scored": N_f,
                "n_failed": N_fail,
                "n_judged": len(valid_rows),
                "stratum_sizes": stratum_sizes,
                "stratum_judged": {s: len(by_s[s]) for s in ("L", "F", "P")},
                "length_stop": _wilson_ci(cell["length_stop_count"], N_f),
                "any_turn_length_stop": _wilson_ci(cell["any_turn_length_stop_count"], N_f),
                "timeout_stop": _wilson_ci(cell["timeout_stop_count"], N_f),
                "tokens_p50": cell["tokens"]["p50"],
                "tokens_p90": cell["tokens"]["p90"],
                "zlib_p50": cell["zlib_ratio"]["p50"],
                "tail_zlib_p50": cell["tail_zlib_ratio"]["p50"],
                "ngram8_dist_p50": cell["ngram8_distinct_ratio"]["p50"],
                "restart_per_1k_mean": cell["restart_per_1k_tok"]["mean"],
                "judge_rates": fam_metrics_out,
                "failure_attribution": fail_attr_out,
            }

        n_fam = len(ckpt_cells)
        tot_n = sum(c["n_scored"] for c in ckpt_cells)
        tot_fail = sum(c["n_failed"] for c in ckpt_cells)
        tot_len = sum(c["length_stop_count"] for c in ckpt_cells)
        tot_any_len = sum(c["any_turn_length_stop_count"] for c in ckpt_cells)
        tot_to = sum(c["timeout_stop_count"] for c in ckpt_cells)

        macro_all, macro_chat, macro_agent, micro_all = {}, {}, {}, {}
        for mname in metrics_defs:
            macro_all[mname] = _combine_macro([(r, v) for _, r, v in fam_rates[mname]])
            macro_chat[mname] = _combine_macro([(r, v) for ev, r, v in fam_rates[mname] if ev not in AGENTIC_EVALS])
            macro_agent[mname] = _combine_macro([(r, v) for ev, r, v in fam_rates[mname] if ev in AGENTIC_EVALS])
            _, _, micro_all[mname] = _stratified_estimate(micro_strata[mname], tot_n)

        fail_attr_macro, fail_attr_micro = {}, {}
        for mname in ("strict_loop", "rambling_loop", "any_loop", "r9_flagged", "strict_and_lexical"):
            fail_attr_macro[mname] = _combine_macro([(r, v) for _, r, v in fam_fail_attr[mname]])
            _, _, fail_attr_micro[mname] = _stratified_estimate(micro_fail_strata[mname], tot_fail)

        report["checkpoints"][ckpt] = {
            "n_families": n_fam,
            "total_scored_trials": tot_n,
            "total_failed_trials": tot_fail,
            "total_judged_valid": total_judged,
            "pass1_errors": total_p1_err,
            "pass1_error_by_bench": dict(sorted(p1_err_by_bench.items())),
            "pass1_error_causes": dict(sorted(p1_err_causes.items(), key=lambda kv: -kv[1])[:5]),
            "pass2_errors": total_p2_err,
            "pass2_fallbacks": total_p2_fallback,
            "pass2_promoted_from_unflagged": total_p2_promoted,
            "macro_23_score": round(sum(c["official_score"] for c in ckpt_cells) / n_fam, 5),
            "macro_length_stop_rate": round(sum(c["length_stop_rate"] for c in ckpt_cells) / n_fam, 5),
            "micro_length_stop": _wilson_ci(tot_len, tot_n),
            "macro_any_turn_length_stop_rate": round(sum(c["any_turn_length_stop_rate"] for c in ckpt_cells) / n_fam, 5),
            "micro_any_turn_length_stop": _wilson_ci(tot_any_len, tot_n),
            "macro_timeout_stop_rate": round(sum(c["timeout_stop_rate"] for c in ckpt_cells) / n_fam, 5),
            "micro_timeout_stop": _wilson_ci(tot_to, tot_n),
            "macro_median_tokens": round(sum((c["tokens"]["p50"] or 0.0) for c in ckpt_cells) / n_fam, 1),
            "macro_p90_tokens": round(sum((c["tokens"]["p90"] or 0.0) for c in ckpt_cells) / n_fam, 1),
            "macro_median_zlib": round(sum((c["zlib_ratio"]["p50"] or 0.0) for c in ckpt_cells) / n_fam, 4),
            "macro_median_tail_zlib": round(sum((c["tail_zlib_ratio"]["p50"] or 0.0) for c in ckpt_cells) / n_fam, 4),
            "macro_mean_restart_per_1k": round(sum((c["restart_per_1k_tok"]["mean"] or 0.0) for c in ckpt_cells) / n_fam, 3),
            "judge_macro_all": macro_all,
            "judge_macro_chat": macro_chat,
            "judge_macro_agent": macro_agent,
            "judge_micro_all": micro_all,
            "failure_attribution_macro": fail_attr_macro,
            "failure_attribution_micro": fail_attr_micro,
            "cheap_vs_llm_strict_confusion": {
                "tp": agree_tp,
                "fp": agree_fp,
                "fn": agree_fn,
                "tn": agree_tn,
            },
        }
        report["strict_diagnostics"][ckpt] = {
            "strict_lex_samples": strict_lex_samples,
            "strict_nonlex_samples": strict_nonlex_samples,
        }
        report["excerpts"][ckpt] = select_excerpts(verdicts, ckpt)

    out_bytes = json.dumps(report, indent=2, ensure_ascii=False).encode("utf-8")
    _write_s3_bytes(f"{STAGE3_S3_PREFIX}/final_report_v2.json", out_bytes)

    out_dir = os.environ.get("IRIS_OUTPUT_DIR")
    if out_dir:
        Path(out_dir).mkdir(parents=True, exist_ok=True)
        (Path(out_dir) / "final_report_v2.json").write_bytes(out_bytes)

    # Emit compact single-line JSON blocks so iris task logs captures every number cleanly!
    print("CHECKPOINTS_JSON:" + json.dumps(report["checkpoints"], separators=(",", ":")))
    print("DIAGNOSTICS_JSON:" + json.dumps(report["strict_diagnostics"], separators=(",", ":")))
    for ckpt in CHECKPOINT_ORDER:
        print(f"EXCERPTS_JSON_{ckpt}:" + json.dumps(report["excerpts"][ckpt], separators=(",", ":")))
    for ckpt in CHECKPOINT_ORDER:
        fams = {k.split("|")[1]: v for k, v in report["per_family"].items() if k.startswith(ckpt + "|")}
        print(f"PER_FAMILY_JSON_{ckpt}:" + json.dumps(fams, separators=(",", ":")))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
