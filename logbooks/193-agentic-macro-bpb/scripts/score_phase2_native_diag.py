# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Milestone 4 diagnostic scorer: test native tool-call format (Hypothesis a) and short-think budget
(Hypothesis b) on C10's exact K=6 hard-distractor choice bank (#193).

For each of the 827 mid+late 5-domain questions (exact C10 pool: gold + 5 hard distractors),
scores BOTH:
  - Mode A (`native_nothink`): passes structured `prefix_messages`, `tools`, and `choice_messages`
    directly to vLLM `/tokenize` so each model's own Jinja chat_template renders both the history
    and the candidate action in its native tool-call format (Gemma 4 `<|call:...|>`, GPT-OSS Harmony,
    GLM-4.7 `<arg_key>`, K2 native, Qwen3.6 native), with no generated thought.
  - Mode B (`native_short_think`): first generates a short deterministic thought (`max_tokens=256`,
    `temperature=0.0`) per question via `/v1/chat/completions`, extracts the model's own reasoning
    via vLLM's reasoning_parser, and scores the exact same K=6 native candidate actions conditioned
    on `(prefix + short_thought)`.

Logs exact decoded sample prompts on question 0 for both modes to verify zero template breakage.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import copy
from dataclasses import replace
import json
import logging
from pathlib import Path
import sys
import time
from typing import Any

import httpx
import pyarrow.parquet as pq
from iris.rpc import job_pb2
from rigging.filesystem.s3_compat import configure_coreweave_s3
from rigging.filesystem.storage_path import StoragePath, prefix_join

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from analyze_phase2_variants import select_candidate_positions
from score_phase2_choices import (
    _sanitize_messages_for_chat_template,
    fetch_prompt_logprobs,
    sum_suffix_ll,
)

from experiments.evaluation.fleet import MARIN_EVAL_HARDWARE
from marin.evaluation.hardware import default_platform
from marin.evaluation.model_config import load_model_config
from marin.evaluation.serving_config import inference_config_for_model
from marin.inference.iris import remote_inference

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger("amb193.score_native_diag")

REPO_ROOT = Path(__file__).resolve().parents[3]
FIVE_DOMAINS = (
    "swe_repair",
    "terminal",
    "browsing_search",
    "math_code",
    "long_context_retrieval",
)
SENTINEL_TEXT = "__AMB193_ACTION_BOUNDARY_SENTINEL__"


def _root_url(base_url: str) -> str:
    root = base_url.rstrip("/")
    return root[:-3] if root.endswith("/v1") else root


def post_tokenize(
    client: httpx.Client,
    base_url: str,
    model_id: str,
    *,
    messages: list[dict[str, Any]] | None = None,
    tools: list[dict[str, Any]] | None = None,
    prompt: str | None = None,
    add_generation_prompt: bool = False,
    chat_template_kwargs: dict[str, Any] | None = None,
    max_retries: int = 4,
) -> list[int]:
    payload: dict[str, Any] = {"model": model_id}
    if messages is not None:
        payload["messages"] = messages
        payload["add_generation_prompt"] = add_generation_prompt
        if tools:
            payload["tools"] = tools
        if chat_template_kwargs:
            payload["chat_template_kwargs"] = chat_template_kwargs
    else:
        assert prompt is not None
        payload["prompt"] = prompt
    url = f"{_root_url(base_url)}/tokenize"
    last_err: Exception | None = None
    for attempt in range(max_retries):
        try:
            resp = client.post(url, json=payload, timeout=120.0)
            resp.raise_for_status()
            return [int(t) for t in resp.json()["tokens"]]
        except Exception as exc:
            last_err = exc
            if attempt + 1 < max_retries:
                time.sleep(min(2.0**attempt, 10.0))
    raise RuntimeError(f"/tokenize failed: {last_err}")


def post_detokenize(
    client: httpx.Client,
    base_url: str,
    model_id: str,
    token_ids: list[int],
) -> str:
    url = f"{_root_url(base_url)}/detokenize"
    try:
        resp = client.post(url, json={"model": model_id, "tokens": token_ids}, timeout=60.0)
        resp.raise_for_status()
        return str(resp.json().get("prompt") or "")
    except Exception:
        return ""


def _parse_args_value(raw_args: Any, *, as_dict: bool) -> Any:
    if as_dict:
        if isinstance(raw_args, dict):
            return raw_args
        if isinstance(raw_args, str):
            try:
                parsed = json.loads(raw_args)
                if isinstance(parsed, dict):
                    return parsed
                return {"value": parsed}
            except Exception:
                return {"raw": raw_args}
        return {"value": raw_args}
    else:
        if isinstance(raw_args, str):
            return raw_args
        return json.dumps(raw_args, ensure_ascii=False)


def prepare_native_messages(
    messages: list[dict[str, Any]],
    *,
    args_as_dict: bool,
    add_empty_reasoning: bool = False,
) -> list[dict[str, Any]]:
    """Normalize structured conversation messages for strict native Jinja chat templates."""
    out: list[dict[str, Any]] = []
    has_active_tool_call = False
    for idx, m in enumerate(messages):
        role = m["role"]
        content = m.get("content") or ""
        tcs = m.get("tool_calls") or []
        if role == "system" and idx > 0:
            # Strict templates disallow mid-conversation system turns.
            out.append({"role": "user", "content": content})
            has_active_tool_call = False
            continue
        if role == "tool" and not has_active_tool_call:
            # Prefix truncation can leave an orphaned leading tool response with no preceding assistant tool call.
            # Convert only orphaned tool responses to user text so strict templates (e.g. gpt-oss Harmony) accept them.
            name = m.get("name") or "tool"
            out.append({"role": "user", "content": f'<tool_response name="{name}">{content}</tool_response>'})
            continue
        entry: dict[str, Any] = {"role": role, "content": content}
        if role == "assistant" and add_empty_reasoning:
            entry["reasoning"] = ""
        if role == "assistant" and tcs:
            norm_tcs = []
            for c_idx, tc in enumerate(tcs):
                fn = tc.get("function") or {}
                norm_tcs.append(
                    {
                        "id": tc.get("id") or f"call_{idx}_{c_idx}",
                        "type": "function",
                        "function": {
                            "name": fn.get("name") or tc.get("name") or "tool",
                            "arguments": _parse_args_value(fn.get("arguments", "{}"), as_dict=args_as_dict),
                        },
                    }
                )
            entry["tool_calls"] = norm_tcs
            has_active_tool_call = True
        elif role == "tool":
            entry["name"] = m.get("name") or "tool"
            entry["tool_call_id"] = m.get("tool_call_id") or f"call_{idx}"
        else:
            has_active_tool_call = False
        out.append(entry)
    return out


def prepare_choice_message(
    choice_msg: dict[str, Any],
    *,
    args_as_dict: bool,
    thought_field: str | None = None,
    thought_text: str | None = None,
    add_empty_reasoning: bool = False,
) -> dict[str, Any]:
    """Build a single structured assistant candidate message."""
    entry: dict[str, Any] = {"role": "assistant", "content": choice_msg.get("content") or ""}
    if add_empty_reasoning:
        entry["reasoning"] = ""
    tcs = choice_msg.get("tool_calls") or []
    if tcs:
        norm_tcs = []
        for c_idx, tc in enumerate(tcs):
            fn = tc.get("function") or {}
            norm_tcs.append(
                {
                    "id": tc.get("id") or f"call_cand_{c_idx}",
                    "type": "function",
                    "function": {
                        "name": fn.get("name") or tc.get("name") or "tool",
                        "arguments": _parse_args_value(fn.get("arguments", "{}"), as_dict=args_as_dict),
                    },
                }
            )
        entry["tool_calls"] = norm_tcs
    if thought_field and thought_text:
        entry[thought_field] = thought_text
    return entry


def prepare_tools(raw_tools: list[dict[str, Any]] | None) -> list[dict[str, Any]] | None:
    """Normalize tool definitions into OpenAI function-tool schema."""
    if not raw_tools:
        return None
    out: list[dict[str, Any]] = []
    for t in raw_tools:
        if not isinstance(t, dict):
            continue
        if t.get("type") == "function" and isinstance(t.get("function"), dict):
            fn = copy.deepcopy(t["function"])
            fn.setdefault("description", "")
            fn.setdefault("parameters", {"type": "object", "properties": {}})
            out.append({"type": "function", "function": fn})
        elif "name" in t:
            out.append(
                {
                    "type": "function",
                    "function": {
                        "name": t["name"],
                        "description": t.get("description", ""),
                        "parameters": t.get("parameters") or {"type": "object", "properties": {}},
                    },
                }
            )
    return out or None


def lcp_len(a: list[int], b: list[int]) -> int:
    lim = min(len(a), len(b))
    i = 0
    while i < lim and a[i] == b[i]:
        i += 1
    return i


def probe_native_capabilities(
    client: httpx.Client,
    base_url: str,
    model_id: str,
    sample_q: dict[str, Any],
    thinking_off_kwargs: dict[str, Any] | None,
) -> dict[str, Any]:
    """Probe vLLM /tokenize on a real tool-call question to lock exact native formatting config."""
    raw_prefix = json.loads(sample_q["prefix_messages_json"])
    raw_tools = prepare_tools(json.loads(sample_q.get("tools_json") or "[]"))
    raw_choices = json.loads(sample_q["choice_messages_json"])
    sample_choice = raw_choices[int(sample_q["gold_index"])]

    best_cfg: dict[str, Any] | None = None
    for add_empty_reasoning in (False, True):
        for use_tools in (True, False):
            for args_as_dict in (True, False):
                try:
                    p_msgs = prepare_native_messages(
                        raw_prefix, args_as_dict=args_as_dict, add_empty_reasoning=add_empty_reasoning
                    )
                    c_msg = prepare_choice_message(
                        sample_choice, args_as_dict=args_as_dict, add_empty_reasoning=add_empty_reasoning
                    )
                    s_msg: dict[str, Any] = {"role": "assistant", "content": SENTINEL_TEXT}
                    if add_empty_reasoning:
                        s_msg["reasoning"] = ""
                    t_arg = raw_tools if use_tools else None
                    s_ids = post_tokenize(
                        client, base_url, model_id, messages=p_msgs + [s_msg], tools=t_arg, add_generation_prompt=False
                    )
                    c_ids = post_tokenize(
                        client, base_url, model_id, messages=p_msgs + [c_msg], tools=t_arg, add_generation_prompt=False
                    )
                    start = lcp_len(s_ids, c_ids)
                    if 0 < start < len(c_ids):
                        tail_txt = post_detokenize(client, base_url, model_id, c_ids[max(0, start - 20) :])
                        best_cfg = {
                            "use_tools": use_tools,
                            "args_as_dict": args_as_dict,
                            "add_empty_reasoning": add_empty_reasoning,
                            "sample_tail_default": tail_txt,
                        }
                        break
                except Exception as exc:
                    logger.info(
                        "Probe (empty_r=%s, tools=%s, args_dict=%s) failed: %s",
                        add_empty_reasoning,
                        use_tools,
                        args_as_dict,
                        exc,
                    )
            if best_cfg is not None:
                break
        if best_cfg is not None:
            break

    if best_cfg is None:
        raise RuntimeError(f"Could not find working native /tokenize config for {model_id}")

    add_empty_r = bool(best_cfg["add_empty_reasoning"])
    # Test if thinking_off_kwargs works cleanly on Mode A.
    use_think_off = False
    if thinking_off_kwargs:
        try:
            p_msgs = prepare_native_messages(
                raw_prefix, args_as_dict=best_cfg["args_as_dict"], add_empty_reasoning=add_empty_r
            )
            c_msg = prepare_choice_message(
                sample_choice, args_as_dict=best_cfg["args_as_dict"], add_empty_reasoning=add_empty_r
            )
            t_arg = raw_tools if best_cfg["use_tools"] else None
            c_ids_off = post_tokenize(
                client,
                base_url,
                model_id,
                messages=p_msgs + [c_msg],
                tools=t_arg,
                add_generation_prompt=False,
                chat_template_kwargs=thinking_off_kwargs,
            )
            best_cfg["sample_tail_think_off"] = post_detokenize(client, base_url, model_id, c_ids_off[-80:])
            use_think_off = True
        except Exception as exc:
            logger.info("thinking_off_kwargs probe failed (%s); ignoring.", exc)
    best_cfg["use_think_off_kwargs"] = use_think_off

    # Test which assistant field renders thought text in Mode B (`reasoning_content` vs `thinking` vs `reasoning`).
    thought_field: str | None = None
    marker = "AMB193_THOUGHT_PROBE_MARKER"
    p_msgs = prepare_native_messages(raw_prefix, args_as_dict=best_cfg["args_as_dict"], add_empty_reasoning=add_empty_r)
    t_arg = raw_tools if best_cfg["use_tools"] else None
    for cand_field in ("reasoning_content", "thinking", "reasoning"):
        try:
            c_msg_t = prepare_choice_message(
                sample_choice,
                args_as_dict=best_cfg["args_as_dict"],
                thought_field=cand_field,
                thought_text=marker,
                add_empty_reasoning=add_empty_r,
            )
            c_ids_t = post_tokenize(
                client, base_url, model_id, messages=p_msgs + [c_msg_t], tools=t_arg, add_generation_prompt=False
            )
            decoded = post_detokenize(client, base_url, model_id, c_ids_t[-120:])
            if marker in decoded:
                thought_field = cand_field
                best_cfg["sample_tail_with_thought"] = decoded
                break
        except Exception as exc:
            logger.info("Thought field probe %s failed: %s", cand_field, exc)
    best_cfg["thought_field"] = thought_field

    logger.info("Native capability probe for %s: %s", model_id, json.dumps(best_cfg, ensure_ascii=False))
    return best_cfg


def generate_short_thought(
    client: httpx.Client,
    base_url: str,
    model_id: str,
    prefix_msgs: list[dict[str, Any]],
    tools: list[dict[str, Any]] | None,
    *,
    think_budget: int,
    max_retries: int = 4,
) -> tuple[str, int]:
    """Generate a deterministic short thought (<=think_budget tokens) via /v1/chat/completions."""
    payload: dict[str, Any] = {
        "model": model_id,
        "messages": prefix_msgs,
        "max_tokens": think_budget,
        "temperature": 0.0,
    }
    if tools:
        payload["tools"] = tools
    url = f"{base_url.rstrip('/')}/chat/completions"
    last_err: Exception | None = None
    for attempt in range(max_retries):
        try:
            resp = client.post(url, json=payload, timeout=300.0)
            resp.raise_for_status()
            data = resp.json()
            msg = data["choices"][0]["message"]
            thought = msg.get("reasoning_content") or msg.get("reasoning") or ""
            comp_toks = int((data.get("usage") or {}).get("completion_tokens") or 0)
            return str(thought).strip(), comp_toks
        except Exception as exc:
            last_err = exc
            if attempt + 1 < max_retries:
                time.sleep(min(2.0**attempt, 10.0))
    logger.warning("Short-thought generation failed (%s); using empty thought.", last_err)
    return "", 0


def build_native_choice_seqs(
    client: httpx.Client,
    base_url: str,
    model_id: str,
    p_msgs: list[dict[str, Any]],
    t_arg: list[dict[str, Any]] | None,
    choice_msgs: list[dict[str, Any]],
    *,
    args_as_dict: bool,
    max_seq_len: int,
    chat_template_kwargs: dict[str, Any] | None = None,
    thought_field: str | None = None,
    thought_text: str | None = None,
    add_empty_reasoning: bool = False,
) -> tuple[list[tuple[list[int], int, int]], bool]:
    """Tokenize (prefix + choice_k) natively and return (full_ids, action_start_idx, native_bytes)."""
    sentinel_msg: dict[str, Any] = {"role": "assistant", "content": SENTINEL_TEXT}
    if add_empty_reasoning:
        sentinel_msg["reasoning"] = ""
    if thought_field and thought_text:
        sentinel_msg[thought_field] = thought_text
    sentinel_ids = post_tokenize(
        client,
        base_url,
        model_id,
        messages=p_msgs + [sentinel_msg],
        tools=t_arg,
        add_generation_prompt=False,
        chat_template_kwargs=chat_template_kwargs,
    )
    seqs: list[tuple[list[int], int, int]] = []
    for c_raw in choice_msgs:
        c_msg = prepare_choice_message(
            c_raw,
            args_as_dict=args_as_dict,
            thought_field=thought_field,
            thought_text=thought_text,
            add_empty_reasoning=add_empty_reasoning,
        )
        full_ids = post_tokenize(
            client,
            base_url,
            model_id,
            messages=p_msgs + [c_msg],
            tools=t_arg,
            add_generation_prompt=False,
            chat_template_kwargs=chat_template_kwargs,
        )
        start_idx = lcp_len(sentinel_ids, full_ids)
        if start_idx <= 0 or start_idx >= len(full_ids):
            # Fallback if a choice is empty/identical to sentinel prefix
            start_idx = max(1, len(full_ids) - 1)
        action_str = post_detokenize(client, base_url, model_id, full_ids[start_idx:])
        native_bytes = max(1, len(action_str.encode("utf-8")))
        if len(full_ids) + 4 > max_seq_len:
            drop = len(full_ids) + 4 - max_seq_len
            full_ids = full_ids[drop:]
            start_idx = max(1, start_idx - drop)
        seqs.append((full_ids, start_idx, native_bytes))
    return seqs, True


def score_question_diag(
    client: httpx.Client,
    base_url: str,
    model_id: str,
    q: dict[str, Any],
    *,
    cap: dict[str, Any],
    max_seq_len: int,
    thinking_off_kwargs: dict[str, Any] | None,
    think_budget: int,
    run_short_think: bool,
) -> dict[str, Any]:
    """Score C10's exact K=6 hard choices under Mode A (native) and Mode B (native + short think)."""
    gold_idx = int(q["gold_index"])
    c10_idxs = sorted(
        select_candidate_positions(
            q["choice_tiers"], q["choice_tier_ranks"], gold_idx, pool_recipe="hard_only", k=6
        )
    )
    raw_prefix = json.loads(q["prefix_messages_json"])
    raw_tools = prepare_tools(json.loads(q.get("tools_json") or "[]")) if cap["use_tools"] else None
    all_choice_msgs = json.loads(q["choice_messages_json"])
    sel_choice_msgs = [all_choice_msgs[i] for i in c10_idxs]
    add_empty_r = bool(cap.get("add_empty_reasoning", False))
    p_msgs = prepare_native_messages(raw_prefix, args_as_dict=cap["args_as_dict"], add_empty_reasoning=add_empty_r)

    # Mode A: Native tool-call format, NO generated thought.
    mode_a_kwargs = thinking_off_kwargs if cap.get("use_think_off_kwargs") else None
    used_native_a = True
    try:
        seqs_a, _ = build_native_choice_seqs(
            client,
            base_url,
            model_id,
            p_msgs,
            raw_tools,
            sel_choice_msgs,
            args_as_dict=cap["args_as_dict"],
            max_seq_len=max_seq_len,
            chat_template_kwargs=mode_a_kwargs,
            add_empty_reasoning=add_empty_r,
        )
    except Exception as exc:
        logger.warning("Native Mode A failed on %s (%s); trying without tools.", q["question_id"], exc)
        used_native_a = False
        seqs_a, _ = build_native_choice_seqs(
            client,
            base_url,
            model_id,
            p_msgs,
            None,
            sel_choice_msgs,
            args_as_dict=cap["args_as_dict"],
            max_seq_len=max_seq_len,
            chat_template_kwargs=mode_a_kwargs,
            add_empty_reasoning=add_empty_r,
        )

    tot_tokens = 0
    lls_a: list[float] = []
    toks_a: list[int] = []
    native_bytes_a: list[int] = []
    for full_ids, start_idx, n_bytes in seqs_a:
        plp = fetch_prompt_logprobs(client, base_url, model_id, full_ids)
        ll, n_tok = sum_suffix_ll(plp, full_ids, start_idx)
        lls_a.append(ll)
        toks_a.append(n_tok)
        native_bytes_a.append(n_bytes)
        tot_tokens += len(full_ids)

    # Mode B: Native tool-call format + deterministic short think budget (<=think_budget tokens).
    thought_text = ""
    thought_comp_toks = 0
    lls_b: list[float] = []
    toks_b: list[int] = []
    native_bytes_b: list[int] = []
    used_thought_b = False
    if run_short_think:
        thought_text, thought_comp_toks = generate_short_thought(
            client,
            base_url,
            model_id,
            p_msgs,
            raw_tools if used_native_a else None,
            think_budget=think_budget,
        )
        t_field = cap.get("thought_field")
        if thought_text and t_field:
            used_thought_b = True
            seqs_b, _ = build_native_choice_seqs(
                client,
                base_url,
                model_id,
                p_msgs,
                raw_tools if used_native_a else None,
                sel_choice_msgs,
                args_as_dict=cap["args_as_dict"],
                max_seq_len=max_seq_len,
                chat_template_kwargs=None,
                thought_field=t_field,
                thought_text=thought_text,
                add_empty_reasoning=add_empty_r,
            )
            for full_ids, start_idx, n_bytes in seqs_b:
                plp = fetch_prompt_logprobs(client, base_url, model_id, full_ids)
                ll, n_tok = sum_suffix_ll(plp, full_ids, start_idx)
                lls_b.append(ll)
                toks_b.append(n_tok)
                native_bytes_b.append(n_bytes)
                tot_tokens += len(full_ids)
        elif thought_text:
            # Fallback if template doesn't render thought_field on assistant turn:
            # splice generated thought between prefix_gen_ids and native action tokens.
            used_thought_b = True
            pref_gen_ids = post_tokenize(
                client,
                base_url,
                model_id,
                messages=p_msgs,
                tools=raw_tools if used_native_a else None,
                add_generation_prompt=True,
            )
            thought_ids = post_tokenize(client, base_url, model_id, prompt=thought_text + "\n</think>\n")
            if len(thought_ids) >= 2 and pref_gen_ids and thought_ids[0] == pref_gen_ids[0]:
                thought_ids = thought_ids[1:]
            for full_ids_a, start_idx_a, n_bytes_a in seqs_a:
                act_ids = full_ids_a[start_idx_a:]
                full_ids = pref_gen_ids + thought_ids + act_ids
                start_idx = len(pref_gen_ids) + len(thought_ids)
                if len(full_ids) + 4 > max_seq_len:
                    drop = len(full_ids) + 4 - max_seq_len
                    full_ids = full_ids[drop:]
                    start_idx = max(1, start_idx - drop)
                plp = fetch_prompt_logprobs(client, base_url, model_id, full_ids)
                ll, n_tok = sum_suffix_ll(plp, full_ids, start_idx)
                lls_b.append(ll)
                toks_b.append(n_tok)
                native_bytes_b.append(n_bytes_a)
                tot_tokens += len(full_ids)
        else:
            # Model produced empty thought -> reuse Mode A scores directly.
            lls_b = list(lls_a)
            toks_b = list(toks_a)
            native_bytes_b = list(native_bytes_a)

    return {
        "question_id": q["question_id"],
        "domain": q["domain"],
        "split": q["split"],
        "pool_task_key": q["pool_task_key"],
        "is_decisive": bool(q["is_decisive"]),
        "kind": q["kind"],
        "turn_third": q["turn_third"],
        "gold_index": gold_idx,
        "scored_indices": c10_idxs,
        "choice_bytes": [int(q["choice_bytes"][i]) for i in c10_idxs],
        "choice_tiers": [q["choice_tiers"][i] for i in c10_idxs],
        "choice_tier_ranks": [int(q["choice_tier_ranks"][i]) for i in c10_idxs],
        "native_nothink": {
            "choice_lls": lls_a,
            "choice_tokens": toks_a,
            "native_bytes": native_bytes_a,
            "used_tools": used_native_a,
        },
        "native_short_think": {
            "choice_lls": lls_b,
            "choice_tokens": toks_b,
            "native_bytes": native_bytes_b,
            "thought_chars": len(thought_text),
            "thought_comp_tokens": thought_comp_toks,
            "used_thought": used_thought_b,
        },
        "scored_tokens": tot_tokens,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Milestone 4 native tool-format & short-think diagnostic scorer.")
    parser.add_argument("--model-yaml", required=True)
    parser.add_argument("--model-name", required=True)
    parser.add_argument("--target-cluster", required=True)
    parser.add_argument("--dataset-root", required=True)
    parser.add_argument("--output-path", required=True)
    parser.add_argument("--priority", choices=("interactive", "batch"), default="interactive")
    parser.add_argument("--concurrency", type=int, default=12)
    parser.add_argument("--think-budget", type=int, default=256)
    parser.add_argument("--skip-short-think", action="store_true")
    args = parser.parse_args()

    configure_coreweave_s3()
    yaml_path = Path(args.model_yaml)
    if not yaml_path.is_absolute():
        yaml_path = REPO_ROOT / yaml_path
    model = load_model_config(yaml_path)
    max_seq_len = int(getattr(model.serve, "max_model_len", None) or 32768)
    thinking_off_kwargs = None
    if getattr(model, "generation", None) and getattr(model.generation, "thinking_off_template_kwargs", None):
        thinking_off_kwargs = dict(model.generation.thinking_off_template_kwargs)
    else:
        # Gemma 4 and Qwen 3.6 accept enable_thinking=False even when not listed in generation config.
        thinking_off_kwargs = {"enable_thinking": False}

    # Load exact 827 mid+late 5-domain C10 questions.
    all_questions: list[dict[str, Any]] = []
    for d in FIVE_DOMAINS:
        path = prefix_join(args.dataset_root, f"choices/{d}.parquet")
        with StoragePath(path).open("rb") as f:
            rows = pq.read_table(f).to_pylist()
        rows = [r for r in rows if r.get("is_decisive", True) and r.get("turn_third") in ("mid", "late")]
        all_questions.extend(rows)
        logger.info("Loaded %s: %d mid+late questions", d, len(rows))
    all_questions.sort(key=lambda r: -int(r["prefix_tokens"]))

    # Find a tool-call question to probe native tool rendering.
    probe_q = next((q for q in all_questions if q.get("kind") == "tool_call"), all_questions[0])

    priority_val = (
        job_pb2.PRIORITY_BAND_INTERACTIVE if args.priority == "interactive" else job_pb2.PRIORITY_BAND_BATCH
    )
    accelerator = replace(
        MARIN_EVAL_HARDWARE.select(model, default_platform(model), None),
        target_cluster=args.target_cluster,
    )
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
        startup_seconds = time.time() - t0
        endpoint = session.model.endpoint
        base_url = endpoint.base_url.rstrip("/")
        api_model_name = endpoint.model
        logger.info("Server ready at %s in %.1fs (%s)", base_url, startup_seconds, args.model_name)

        limits = httpx.Limits(max_connections=args.concurrency + 8, max_keepalive_connections=args.concurrency + 4)
        with httpx.Client(limits=limits, timeout=600.0) as client:
            cap = probe_native_capabilities(client, base_url, api_model_name, probe_q, thinking_off_kwargs)

            t_score0 = time.time()
            results: list[dict[str, Any]] = []
            failed: list[dict[str, str]] = []
            with ThreadPoolExecutor(max_workers=args.concurrency) as pool:
                futs = {
                    pool.submit(
                        score_question_diag,
                        client,
                        base_url,
                        api_model_name,
                        q,
                        cap=cap,
                        max_seq_len=max_seq_len,
                        thinking_off_kwargs=thinking_off_kwargs,
                        think_budget=args.think_budget,
                        run_short_think=not args.skip_short_think,
                    ): q["question_id"]
                    for q in all_questions
                }
                done = 0
                for fut in as_completed(futs):
                    qid = futs[fut]
                    try:
                        results.append(fut.result())
                    except Exception as exc:
                        logger.error("Failed question %s: %s", qid, exc)
                        failed.append({"question_id": qid, "error": str(exc)})
                    done += 1
                    if done % 200 == 0 or done == len(futs):
                        logger.info(
                            "Scored %d/%d questions (%.1fs, failed=%d)",
                            done,
                            len(futs),
                            time.time() - t_score0,
                            len(failed),
                        )
            scoring_seconds = time.time() - t_score0

    total_seconds = time.time() - t0
    total_gpus = accelerator.gpu_count * (
        inference.iris.serving_geometry.task_count if inference.iris.serving_geometry is not None else 1
    )
    total_tokens = sum(int(r["scored_tokens"]) for r in results)

    if len(failed) > max(10, int(0.05 * len(all_questions))):
        raise RuntimeError(f"Too many failures ({len(failed)}/{len(all_questions)}) for {args.model_name}")

    doc = {
        "version": "v2_milestone4_native_diag",
        "model_id": args.model_name,
        "catalog_name": model.name,
        "weights": model.location,
        "revision": model.revision,
        "target_cluster": args.target_cluster,
        "think_budget": args.think_budget,
        "native_capability": cap,
        "n_scored": len(results),
        "n_failed": len(failed),
        "failed": failed[:50],
        "timing": {
            "startup_seconds": round(startup_seconds, 1),
            "scoring_seconds": round(scoring_seconds, 1),
            "total_seconds": round(total_seconds, 1),
            "gpu_type": accelerator.gpu_type,
            "total_gpus": total_gpus,
            "gpu_hours": round(total_seconds * total_gpus / 3600.0, 4),
            "tokens_scored": total_tokens,
        },
        "questions": results,
    }
    StoragePath(args.output_path).write_text(json.dumps(doc))
    logger.info(
        "Wrote %s: %d scored (%d failed), %.1fM tok, %.1fs total (%.3f GPU-hr)",
        args.output_path,
        len(results),
        len(failed),
        total_tokens / 1e6,
        total_seconds,
        doc["timing"]["gpu_hours"],
    )


if __name__ == "__main__":
    main()
