# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Score any Marin or external open-weight model on the Phase 2 Variant C choice bank (#193).

Supports two scoring modes:
  1. Marin checkpoints (`--checkpoint-id <id>` from december_scores.json): uses Marin pre-tokenized
     `prefix_ids` and `choice_ids` directly (100% bit-identical to v1 MARIN_CHAT_TEMPLATE).
  2. External open-weight models (`--model-yaml <path>` or `--model-id <id>`): renders structured
     `prefix_messages` + `choice_messages` through the running vLLM server's `/tokenize` endpoint
     (respecting `--tokenizer-mode deepseek_v41`, `mistral`, `glm5_next`, etc.) with clean fallback
     to a plain-text transcript renderer if a model's chat template rejects tool messages.

For every question, saves the full vector of per-choice log-likelihoods (`choice_lls`), token counts,
canonical UTF-8 byte lengths, and distractor tier metadata so all scoring rules (acc, acc_norm,
z-scored choice bits, per-model temperature bits, pairwise win-rate, MRR, margin), pool sizes K,
and distractor recipes can be analyzed cleanly offline without rerunning GPUs.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import replace
import json
import logging
from pathlib import Path
import time
from typing import Any

import httpx
import pyarrow.parquet as pq
from iris.rpc import job_pb2
from rigging.filesystem.s3_compat import configure_coreweave_s3
from rigging.filesystem.storage_path import StoragePath, prefix_join

from experiments.evaluation.fleet import MARIN_EVAL_HARDWARE
from marin.evaluation.hardware import default_platform
from marin.evaluation.model_config import load_model_config
from marin.evaluation.serving_config import inference_config_for_model
from marin.inference.iris import remote_inference
from marin.inference.vllm_release import load_vllm_gpu_release

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger("amb193.score_phase2_choices")

REPO_ROOT = Path(__file__).resolve().parents[3]
SCORES_JSON = REPO_ROOT / "logbooks/193-agentic-macro-bpb/data/december_scores.json"
SNOWBALL_YAML = REPO_ROOT / "experiments/evaluation/serve/models/open-athena/Marin-Snowball-67B-A2B-v0.1.yaml"
MOCHI_YAML = REPO_ROOT / "experiments/evaluation/serve/models/open-athena/Mochi-SFT-step400407.yaml"
TOKENIZER_REPO = "marin-community/marin-tokenizer-tools"
TOKENIZER_REVISION = "3f6879acdaf3dae7874b2d48c7d11b9d8c6faf09"

ALL_DOMAINS = (
    "swe_repair",
    "terminal",
    "browsing_search",
    "tool_schemas",
    "math_code",
    "long_context_retrieval",
)


def fetch_prompt_logprobs(
    client: httpx.Client,
    base_url: str,
    model_id: str,
    token_ids: list[int],
    *,
    max_retries: int = 6,
) -> list[dict[str, Any] | None]:
    """Request exact prompt logprobs for token_ids via vLLM OpenAI /v1/completions."""
    payload = {
        "model": model_id,
        "prompt": token_ids,
        "max_tokens": 1,
        "temperature": 0.0,
        "prompt_logprobs": 0,
    }
    url = f"{base_url.rstrip('/')}/completions"
    last_err: Exception | None = None
    for attempt in range(max_retries):
        try:
            resp = client.post(url, json=payload, timeout=1800.0)
            resp.raise_for_status()
            data = resp.json()
            choice = data["choices"][0]
            plp = choice.get("prompt_logprobs")
            if plp is None:
                raise RuntimeError("vLLM returned prompt_logprobs=None")
            if len(plp) != len(token_ids):
                raise RuntimeError(f"prompt_logprobs length mismatch: {len(plp)} != {len(token_ids)}")
            return plp
        except Exception as exc:
            last_err = exc
            if attempt + 1 < max_retries:
                time.sleep(min(2.0**attempt, 30.0))
    raise RuntimeError(f"prompt_logprobs failed after {max_retries} attempts: {last_err}")


def sum_suffix_ll(
    plp: list[dict[str, Any] | None],
    token_ids: list[int],
    start_idx: int,
) -> tuple[float, int]:
    """Return total log-likelihood (<=0) and token count for token_ids[start_idx:]."""
    total_ll = 0.0
    n_tok = 0
    s = max(1, start_idx)
    e = min(len(token_ids), len(plp))
    for i in range(s, e):
        entry = plp[i]
        if not entry:
            continue
        tok_key = str(token_ids[i])
        if tok_key in entry:
            lp = entry[tok_key]["logprob"]
        else:
            first = next(iter(entry.values()))
            lp = first["logprob"] if isinstance(first, dict) else float(first)
        total_ll += float(lp)
        n_tok += 1
    return total_ll, n_tok


def _format_plain_transcript(prefix_messages: list[dict[str, Any]], action_text: str | None = None) -> str:
    """Universal plain-text fallback renderer when a model's chat template rejects tool roles/calls."""
    parts: list[str] = []
    for m in prefix_messages:
        role = m["role"].upper()
        body = (m.get("content") or "").strip()
        tcs = m.get("tool_calls") or []
        if tcs:
            tc_lines = []
            for tc in tcs:
                fn = tc.get("function") or {}
                tc_lines.append(f'<tool_call>{{"name": {json.dumps(fn.get("name", ""))}, "arguments": {fn.get("arguments", "{}")}}}</tool_call>')
            tc_str = "\n".join(tc_lines)
            body = f"{body}\n{tc_str}".strip() if body else tc_str
        parts.append(f"### {role}\n{body}\n")
    parts.append("### ASSISTANT\n")
    if action_text is not None:
        parts.append(action_text)
    return "\n".join(parts)


def tokenize_via_server(
    client: httpx.Client,
    base_url: str,
    model_id: str,
    *,
    prompt: str | None = None,
    messages: list[dict[str, Any]] | None = None,
    add_generation_prompt: bool = False,
    max_retries: int = 4,
) -> list[int]:
    """Call vLLM /tokenize endpoint with either raw prompt or chat messages."""
    payload: dict[str, Any] = {"model": model_id}
    if messages is not None:
        payload["messages"] = messages
        payload["add_generation_prompt"] = add_generation_prompt
    else:
        assert prompt is not None
        payload["prompt"] = prompt
    root_url = base_url.rstrip("/")
    if root_url.endswith("/v1"):
        root_url = root_url[:-3]
    last_err: Exception | None = None
    for attempt in range(max_retries):
        try:
            resp = client.post(f"{root_url}/tokenize", json=payload, timeout=120.0)
            resp.raise_for_status()
            data = resp.json()
            return [int(t) for t in data["tokens"]]
        except Exception as exc:
            last_err = exc
            if attempt + 1 < max_retries:
                time.sleep(min(2.0**attempt, 15.0))
    raise RuntimeError(f"/tokenize failed after {max_retries} attempts: {last_err}")


def _sanitize_messages_for_chat_template(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Convert tool calls/responses into clean chat messages compatible with strict Jinja templates."""
    out: list[dict[str, Any]] = []
    for m in messages:
        role = m["role"]
        content = m.get("content") or ""
        tcs = m.get("tool_calls") or []
        if role == "assistant" and tcs:
            tc_str = "\n".join(
                f'<tool_call>\n{{"name": {json.dumps(c["function"]["name"])}, "arguments": {c["function"]["arguments"]}}}\n</tool_call>'
                for c in tcs
            )
            merged = f"{content}\n{tc_str}".strip() if content else tc_str
            out.append({"role": "assistant", "content": merged})
        elif role == "tool":
            name = m.get("name") or "tool"
            out.append({"role": "user", "content": f'<tool_response name="{name}">{content}</tool_response>'})
        elif role in ("system", "user", "assistant"):
            out.append({"role": role, "content": content})
        else:
            out.append({"role": "user", "content": content})
    return out


def build_external_choice_sequences(
    client: httpx.Client,
    base_url: str,
    model_id: str,
    prefix_messages: list[dict[str, Any]],
    choice_canonical_texts: list[str],
    max_seq_len: int,
    *,
    use_chat_template: bool,
) -> tuple[list[tuple[list[int], int]], bool]:
    """Tokenize (prefix + action_k) via vLLM /tokenize and find exact action start index.

    Returns list of (full_token_ids, action_start_idx) and whether chat template succeeded.
    """
    if use_chat_template:
        try:
            chat_prefix = _sanitize_messages_for_chat_template(prefix_messages)
            prefix_ids = tokenize_via_server(
                client, base_url, model_id, messages=chat_prefix, add_generation_prompt=True
            )
            # Tokenize prefix + action by appending the canonical action text to the rendered prompt?
            # Even cleaner: tokenize each choice via prompt = rendered_prefix + action, or chat_prefix + [assistant].
            # Using chat_prefix + [assistant] can insert a <think> token before the action on thinking-default models;
            # therefore we append the canonical action text directly after the generation prompt!
            # Wait: vLLM /tokenize accepts `messages` with `add_generation_prompt=True` to get exact prefix_ids,
            # and we tokenize each action independently as a plain continuation, OR we detokenize/re-tokenize.
            # Safest tokenizer-exact method across deepseek_v41 / mistral / glm5_next / hf:
            # tokenize `prefix_ids` (from chat template) and tokenize `action_text` with `prompt=action_text`
            # (stripping leading BOS if present), then concatenate!
            bos_probe = tokenize_via_server(client, base_url, model_id, prompt="a")
            bos_tok = bos_probe[0] if len(bos_probe) >= 2 else None
            seqs: list[tuple[list[int], int]] = []
            for act_text in choice_canonical_texts:
                act_ids = tokenize_via_server(client, base_url, model_id, prompt=act_text)
                if bos_tok is not None and len(act_ids) >= 2 and act_ids[0] == bos_tok:
                    act_ids = act_ids[1:]
                if not act_ids:
                    act_ids = [bos_probe[-1]]
                p_trim = prefix_ids
                if len(p_trim) + len(act_ids) + 4 > max_seq_len:
                    keep = max(32, max_seq_len - len(act_ids) - 4)
                    p_trim = p_trim[-keep:]
                seqs.append((p_trim + act_ids, len(p_trim)))
            return seqs, True
        except Exception as exc:
            logger.warning("Chat-template /tokenize failed (%s); falling back to plain transcript.", exc)

    # Plain-text transcript fallback (works on every vLLM server/tokenizer).
    prefix_text = _format_plain_transcript(prefix_messages, action_text=None)
    prefix_ids = tokenize_via_server(client, base_url, model_id, prompt=prefix_text)
    seqs = []
    for act_text in choice_canonical_texts:
        full_ids = tokenize_via_server(client, base_url, model_id, prompt=prefix_text + act_text)
        # Longest common prefix to handle BPE merges across the boundary cleanly.
        lcp = 0
        lim = min(len(prefix_ids), len(full_ids))
        while lcp < lim and prefix_ids[lcp] == full_ids[lcp]:
            lcp += 1
        start_idx = max(1, min(lcp, len(full_ids) - 1))
        if len(full_ids) + 4 > max_seq_len:
            drop = len(full_ids) + 4 - max_seq_len
            full_ids = full_ids[drop:]
            start_idx = max(1, start_idx - drop)
        seqs.append((full_ids, start_idx))
    return seqs, False


def select_trunc_indices(q: dict[str, Any], k_trunc: int = 6) -> list[int]:
    """Pick a deterministic 6-choice mixed subset (gold + up to 2 near_miss, 1 same_trace, 1 hard, 1 easy) for trunc ablation."""
    gold = int(q["gold_index"])
    tiers = q["choice_tiers"]
    ranks = q["choice_tier_ranks"]
    picked = [gold]
    # Ordered preference for mixed-difficulty 6-choice pool.
    desired = [("near_miss", 0), ("same_trace", 0), ("hard_domain", 0), ("easy_domain", 0), ("near_miss", 1), ("same_trace", 1), ("hard_domain", 1), ("easy_domain", 1)]
    for want_t, want_r in desired:
        if len(picked) >= k_trunc:
            break
        for i, (t, r) in enumerate(zip(tiers, ranks, strict=True)):
            if i not in picked and t == want_t and int(r) == want_r:
                picked.append(i)
                break
    for i in range(len(tiers)):
        if len(picked) >= k_trunc:
            break
        if i not in picked:
            picked.append(i)
    return sorted(picked)


def score_question(
    client: httpx.Client,
    base_url: str,
    model_id: str,
    q: dict[str, Any],
    *,
    is_marin_tokenizer: bool,
    max_seq_len: int,
    use_chat_template: bool,
    score_trunc: bool,
    choice_indices: list[int] | None = None,
) -> dict[str, Any]:
    """Score all selected choices of one question sequentially (maximizing vLLM prefix-cache reuse)."""
    n_all = int(q["num_choices"])
    idxs = choice_indices if choice_indices is not None else list(range(n_all))

    if is_marin_tokenizer:
        prefix_ids: list[int] = q["prefix_ids"]
        all_cids: list[list[int]] = q["choice_ids"]
        seqs = []
        for idx in idxs:
            cids = all_cids[idx]
            p_trim = prefix_ids
            if len(p_trim) + len(cids) + 4 > max_seq_len:
                p_trim = p_trim[-(max_seq_len - len(cids) - 4) :]
            seqs.append((p_trim + cids, len(p_trim)))
        used_ct = True
    else:
        prefix_msgs = json.loads(q["prefix_messages_json"])
        texts = [q["choice_canonical_texts"][idx] for idx in idxs]
        seqs, used_ct = build_external_choice_sequences(
            client, base_url, model_id, prefix_msgs, texts, max_seq_len, use_chat_template=use_chat_template
        )

    choice_lls: list[float] = []
    choice_toks: list[int] = []
    tot_tokens = 0
    for full_ids, start_idx in seqs:
        plp = fetch_prompt_logprobs(client, base_url, model_id, full_ids)
        ll, n_tok = sum_suffix_ll(plp, full_ids, start_idx)
        choice_lls.append(ll)
        choice_toks.append(n_tok)
        tot_tokens += len(full_ids)

    # Optional paired truncated-context (<=4k) scoring on questions whose full prefix > 4k tokens.
    trunc_indices: list[int] = []
    trunc_lls: list[float] = []
    if score_trunc and q.get("has_trunc_prefix"):
        trunc_indices = select_trunc_indices(q, k_trunc=6)
        if is_marin_tokenizer:
            t_pref: list[int] = q["trunc_prefix_ids"]
            all_cids = q["choice_ids"]
            t_seqs = [(t_pref + all_cids[i], len(t_pref)) for i in trunc_indices]
        else:
            t_msgs = json.loads(q["trunc_prefix_messages_json"])
            t_texts = [q["choice_canonical_texts"][i] for i in trunc_indices]
            t_seqs, _ = build_external_choice_sequences(
                client, base_url, model_id, t_msgs, t_texts, max_seq_len, use_chat_template=used_ct
            )
        for full_ids, start_idx in t_seqs:
            plp = fetch_prompt_logprobs(client, base_url, model_id, full_ids)
            ll, _ = sum_suffix_ll(plp, full_ids, start_idx)
            trunc_lls.append(ll)
            tot_tokens += len(full_ids)

    return {
        "question_id": q["question_id"],
        "domain": q["domain"],
        "split": q["split"],
        "pool_task_key": q["pool_task_key"],
        "is_primary": bool(q["is_primary"]),
        "is_decisive": bool(q["is_decisive"]),
        "kind": q["kind"],
        "turn_frac": float(q["turn_frac"]),
        "turn_third": q["turn_third"],
        "prefix_tokens": int(q["prefix_tokens"]),
        "has_trunc_prefix": bool(q.get("has_trunc_prefix")),
        "gold_index": int(q["gold_index"]),
        "scored_indices": idxs,
        "choice_lls": choice_lls,
        "choice_tokens": choice_toks,
        "choice_bytes": [int(q["choice_bytes"][i]) for i in idxs],
        "choice_tiers": [q["choice_tiers"][i] for i in idxs],
        "choice_tier_ranks": [int(q["choice_tier_ranks"][i]) for i in idxs],
        "trunc_indices": trunc_indices,
        "trunc_lls": trunc_lls,
        "used_chat_template": used_ct,
        "scored_tokens": tot_tokens,
    }


def load_marin_checkpoint_model(checkpoint_id: str):
    data = json.loads(SCORES_JSON.read_text())
    spec = next((c for c in data["checkpoints"] if c["id"] == checkpoint_id), None)
    if spec is None:
        raise ValueError(f"Unknown Marin checkpoint_id {checkpoint_id!r}")
    base_yaml = SNOWBALL_YAML if spec["family"] == "snowball" else MOCHI_YAML
    base = load_model_config(base_yaml)
    model = replace(
        base,
        name=spec["id"],
        location=spec["weights"],
        revision=spec.get("revision"),
        tokenizer=TOKENIZER_REPO,
        tokenizer_revision=TOKENIZER_REVISION,
    )
    return model, spec["family"], spec["cluster"], spec["weights"], spec.get("revision")


def main() -> None:
    parser = argparse.ArgumentParser(description="Score a model on Phase 2 Variant C choice bank (#193).")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--checkpoint-id", help="Snowball/Mochi checkpoint id from december_scores.json")
    group.add_argument("--model-yaml", help="Path to Marin serving YAML for an external model")
    parser.add_argument("--model-name", help="Override output model id (defaults to checkpoint-id or YAML name)")
    parser.add_argument("--target-cluster", help="Target Iris cluster (e.g. cw-rno2a, cw-us-east-02a, cw-us-west-01a, cw-us-east-08a)")
    parser.add_argument("--dataset-root", required=True)
    parser.add_argument("--output-path", required=True)
    parser.add_argument("--domains", nargs="+", default=list(ALL_DOMAINS))
    parser.add_argument("--priority", choices=("interactive", "batch"), default="interactive")
    parser.add_argument("--concurrency", type=int, default=16)
    parser.add_argument("--score-trunc", action="store_true", help="Also score paired <=4k truncated-context subset")
    parser.add_argument("--decisive-only", action="store_true", help="Skip non-decisive intermediate-turn ablation rows")
    parser.add_argument("--turn-thirds", nargs="+", default=None, help="Optional filter on turn_third (e.g. mid late)")
    parser.add_argument("--max-choices", type=int, default=None, help="Optional cap on choices per question (preserving gold + mixed tiers)")
    parser.add_argument("--plain-transcript", action="store_true", help="Force plain-text transcript rendering instead of chat template")
    parser.add_argument("--vllm-release-path", default=None, help="Optional Marin vLLM GPU release manifest JSON path")
    parser.add_argument("--vllm-env", action="append", default=[], help="Extra KEY=VALUE env vars for vLLM worker")
    parser.add_argument("--max-questions-per-domain", type=int, default=None)
    args = parser.parse_args()

    configure_coreweave_s3()
    is_marin = args.checkpoint_id is not None
    if is_marin:
        model, family, default_cluster, weights, revision = load_marin_checkpoint_model(args.checkpoint_id)
        model_id = args.model_name or args.checkpoint_id
        target_cluster = args.target_cluster or default_cluster
    else:
        yaml_path = Path(args.model_yaml)
        if not yaml_path.is_absolute():
            yaml_path = REPO_ROOT / yaml_path
        model = load_model_config(yaml_path)
        family = "external"
        model_id = args.model_name or model.name
        weights = model.location
        revision = model.revision
        if not args.target_cluster:
            raise ValueError("--target-cluster is required when using --model-yaml")
        target_cluster = args.target_cluster

    priority_val = (
        job_pb2.PRIORITY_BAND_INTERACTIVE if args.priority == "interactive" else job_pb2.PRIORITY_BAND_BATCH
    )
    max_seq_len = int(getattr(model.serve, "max_model_len", None) or 32768)

    # Load all choice questions before spinning up GPUs.
    all_questions: list[dict[str, Any]] = []
    for d in args.domains:
        path = prefix_join(args.dataset_root, f"choices/{d}.parquet")
        with StoragePath(path).open("rb") as f:
            rows = pq.read_table(f).to_pylist()
        if args.decisive_only:
            rows = [r for r in rows if r.get("is_decisive", True)]
        if args.turn_thirds:
            allowed_thirds = set(args.turn_thirds)
            rows = [r for r in rows if r.get("turn_third") in allowed_thirds]
        if args.max_questions_per_domain is not None:
            rows = rows[: args.max_questions_per_domain]
        all_questions.extend(rows)
        logger.info("Loaded domain %s: %d questions", d, len(rows))

    # Sort longest-prefix-first so stragglers start early.
    all_questions.sort(key=lambda r: -int(r["prefix_tokens"]))

    accelerator = replace(
        MARIN_EVAL_HARDWARE.select(model, default_platform(model), None),
        target_cluster=target_cluster,
    )
    extra_env = dict(item.split("=", 1) for item in args.vllm_env)
    inference = inference_config_for_model(
        model,
        accelerator,
        env_vars=extra_env,
        priority=priority_val,
        api_model=model.name,
        secret_refs=("secret/tasks/users/me/hf",),
    )
    if args.vllm_release_path:
        rp = Path(args.vllm_release_path)
        if not rp.is_absolute():
            rp = REPO_ROOT / rp
        inference = replace(inference, engine=replace(inference.engine, release=load_vllm_gpu_release(rp)))

    t0 = time.time()
    with remote_inference(inference) as session:
        session.wait_until_ready()
        t_ready = time.time()
        startup_seconds = t_ready - t0
        endpoint = session.model.endpoint
        base_url = endpoint.base_url.rstrip("/")
        api_model_name = endpoint.model
        logger.info("Server ready at %s in %.1fs (model=%s, cluster=%s)", base_url, startup_seconds, model_id, target_cluster)

        limits = httpx.Limits(max_connections=args.concurrency + 8, max_keepalive_connections=args.concurrency + 4)
        results: list[dict[str, Any]] = []
        failed: list[dict[str, str]] = []

        # Probe /tokenize once for external models to decide chat-template vs plain fallback cleanly.
        use_ct = not args.plain_transcript
        if not is_marin and use_ct and all_questions:
            with httpx.Client(limits=limits, timeout=120.0) as probe_client:
                try:
                    _ = tokenize_via_server(
                        probe_client,
                        base_url,
                        api_model_name,
                        messages=[{"role": "user", "content": "hello"}],
                        add_generation_prompt=True,
                    )
                    logger.info("Server /tokenize chat-template probe succeeded for %s", model_id)
                except Exception as exc:
                    logger.warning("Server /tokenize chat-template probe failed (%s); using plain transcript", exc)
                    use_ct = False

        t_score0 = time.time()
        with httpx.Client(limits=limits, timeout=600.0) as client:
            with ThreadPoolExecutor(max_workers=args.concurrency) as pool:
                futs = {}
                for q in all_questions:
                    c_idxs = select_trunc_indices(q, k_trunc=args.max_choices) if args.max_choices else None
                    fut = pool.submit(
                        score_question,
                        client,
                        base_url,
                        api_model_name,
                        q,
                        is_marin_tokenizer=is_marin,
                        max_seq_len=max_seq_len,
                        use_chat_template=use_ct,
                        score_trunc=args.score_trunc,
                        choice_indices=c_idxs,
                    )
                    futs[fut] = q["question_id"]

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
                        logger.info("Scored %d/%d questions (%.1fs, failed=%d)", done, len(futs), time.time() - t_score0, len(failed))

        scoring_seconds = time.time() - t_score0

    total_seconds = time.time() - t0
    total_gpus = accelerator.gpu_count * (
        inference.iris.serving_geometry.task_count if inference.iris.serving_geometry is not None else 1
    )
    gpu_type = accelerator.gpu_type
    total_tokens = sum(int(r["scored_tokens"]) for r in results)

    output_doc = {
        "version": "v2_phase2_choices",
        "model_id": model_id,
        "catalog_name": model.name,
        "family": family,
        "weights": weights,
        "revision": revision,
        "target_cluster": target_cluster,
        "dataset_root": args.dataset_root,
        "domains": list(args.domains),
        "is_marin_tokenizer": is_marin,
        "used_chat_template": use_ct,
        "n_scored": len(results),
        "n_failed": len(failed),
        "failed": failed[:50],
        "timing": {
            "startup_seconds": round(startup_seconds, 1),
            "scoring_seconds": round(scoring_seconds, 1),
            "total_seconds": round(total_seconds, 1),
            "gpu_type": gpu_type,
            "total_gpus": total_gpus,
            "gpu_hours": round(total_seconds * total_gpus / 3600.0, 4),
            "scoring_gpu_hours": round(scoring_seconds * total_gpus / 3600.0, 4),
            "tokens_scored": total_tokens,
        },
        "questions": results,
    }
    if len(failed) > max(10, int(0.05 * len(all_questions))):
        raise RuntimeError(
            f"Too many failed questions ({len(failed)}/{len(all_questions)}) for {model_id}; refusing to save partial score file."
        )
    StoragePath(args.output_path).write_text(json.dumps(output_doc))
    logger.info(
        "Wrote %s: %d scored (%d failed), %.1fM tok, %.1fs total (%.3f GPU-hr)",
        args.output_path,
        len(results),
        len(failed),
        total_tokens / 1e6,
        total_seconds,
        output_doc["timing"]["gpu_hours"],
    )


if __name__ == "__main__":
    main()
