"""Stratified 400-task teacher solvability audit on surplus #155/#188 teacher routes.

Runs at <=1 concurrent request per replica across live local cluster teacher servers:
- East (cw-us-east-02a):
  - Inkling 2 Small (/serve/teacher-inkling, MRCR 88.7)
  - Mistral 5 Flash (/serve/teacher-mistral-02a-v96-3/4/5, /serve/teacher-mistral)
  - Muse Spark Open (/serve/teacher-muse, /serve/teacher-muse-02a-v96-1/2/3)
- West (cw-us-west-01a):
  - DeepSeek V4.1 Flash (/serve/teacher-deepseek-west-188, -qc-0830, -0830-1/2, -west)

GLM-5.3 is excluded (retired 2026-12-28 10:45). Kimi is excluded.

Grades every teacher reply with verifyit ExactSpec, classifies failures (wrong ordinal,
distractor, format miss, truncation, error), writes per-row results + difficulty signal
to S3, and supports merging east+west outputs into a unified summary + all-fail audit.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import re
import time
from collections import Counter, defaultdict
from dataclasses import dataclass
from typing import Any

import httpx
import pyarrow as pa
import pyarrow.parquet as pq
from iris.client.client import iris_ctx
from rigging.filesystem.factory import open_url
from verifyit.modes.extract import extract_boxed
from verifyit.modes.grade_exact import grade_exact_candidate
from verifyit.spec import EmptyOutputPolicy, ExactSpec

DEFAULT_SAMPLE_URL = "s3://marin-us-east-02a/marin/rl-data/lc-ordinality/2026.12.28-v1/teacher_sample_400.parquet"
DEFAULT_OUT_PREFIX = "s3://marin-us-east-02a/marin/rl-data/lc-ordinality/2026.12.28-v1"
STRONG_TEACHERS = frozenset({"inkling_2_small", "mistral_5_flash", "deepseek_v4_1_flash"})


@dataclass
class TeacherRoute:
    label: str
    aliases: tuple[str, ...]
    max_concurrency_per_replica: int = 1
    max_total_concurrency: int = 4


TEACHER_ROUTES: tuple[TeacherRoute, ...] = (
    TeacherRoute("inkling_2_small", ("/serve/teacher-inkling",), max_concurrency_per_replica=1, max_total_concurrency=4),
    TeacherRoute(
        "mistral_5_flash",
        ("/serve/teacher-mistral-02a-v96-3", "/serve/teacher-mistral-02a-v96-4", "/serve/teacher-mistral-02a-v96-5", "/serve/teacher-mistral"),
        max_concurrency_per_replica=1,
        max_total_concurrency=4,
    ),
    TeacherRoute(
        "muse_spark_open",
        ("/serve/teacher-muse", "/serve/teacher-muse-02a-v96-1", "/serve/teacher-muse-02a-v96-2", "/serve/teacher-muse-02a-v96-3"),
        max_concurrency_per_replica=1,
        max_total_concurrency=4,
    ),
    TeacherRoute(
        "deepseek_v4_1_flash",
        (
            "/serve/teacher-deepseek-west-188",
            "/serve/teacher-deepseek-west-qc-0830",
            "/serve/teacher-deepseek-west-0830-1",
            "/serve/teacher-deepseek-west-0830-2",
            "/serve/teacher-deepseek-west",
        ),
        max_concurrency_per_replica=1,
        max_total_concurrency=3,
    ),
)


def grade_reply(expected: list[str], ignore_case: bool, reply: str) -> tuple[float, str | None]:
    spec = ExactSpec(
        expected=tuple(expected),
        ignore_case=ignore_case,
        ignore_whitespace=True,
        ordered=True,
        strip_outer_whitespace=True,
        substring=False,
        empty_output=EmptyOutputPolicy.ZERO,
    )
    boxed = extract_boxed(reply)
    candidates = [boxed, reply] if boxed is not None else [reply]
    res = grade_exact_candidate(spec, candidates[0])
    if res.reward or len(candidates) == 1:
        return res.reward, boxed
    fallback = grade_exact_candidate(spec, candidates[1])
    return fallback.reward, boxed


def discover_local_replicas(route: TeacherRoute) -> list[tuple[str, str, int]]:
    """Return list of (base_url, served_model_id, max_model_len) for reachable local replicas."""
    client = iris_ctx().client
    assert client is not None, "Must run inside an Iris task"
    addresses: list[str] = []
    for alias in route.aliases:
        try:
            eps = client.list_endpoints(alias)
        except Exception as exc:
            print(f"[DISCOVER] {route.label} alias={alias} error: {exc}")
            continue
        for ep in eps:
            if ep.name == alias and ep.address not in addresses:
                addresses.append(ep.address)

    live: list[tuple[str, str, int]] = []
    with httpx.Client(timeout=15.0) as http:
        for addr in addresses:
            base = addr.rstrip("/")
            if not base.endswith("/v1"):
                base = f"{base}/v1"
            try:
                r = http.get(f"{base}/models")
                r.raise_for_status()
                data = r.json().get("data") or []
                if not data:
                    continue
                m = data[0]
                model_id = m.get("id") or ""
                max_len = int(m.get("max_model_len") or 131072)
                live.append((base, model_id, max_len))
            except Exception as exc:
                print(f"[DISCOVER] {route.label} replica unreachable ({type(exc).__name__})")
    return live


def classify_error(
    row: dict[str, Any],
    content: str,
    boxed: str | None,
    finish_reason: str | None,
    error: str | None,
    has_reasoning: bool = False,
) -> tuple[str, int | None]:
    if error:
        return f"error:{error[:40]}", None
    if not (content or "").strip():
        if finish_reason == "length":
            return "reasoning_truncated" if has_reasoning else "empty_or_truncated", None
        return "empty", None
    expected = json.loads(row["expected_json"])
    ignore_case = bool(row["ignore_case"])
    all_inst = json.loads(row["all_instance_answers_json"])
    distractors = json.loads(row["distractor_answers_json"])
    cand = (boxed if boxed is not None else content).strip()

    def eq(a: str, b: str) -> bool:
        return a.strip().casefold() == b.strip().casefold() if ignore_case else a.strip() == b.strip()

    # Check if exact gold appears in unboxed text (format miss)
    gold = row["gold_answer"]
    if boxed is None and (gold.casefold() in content.casefold() if ignore_case else gold in content):
        return "format_miss_unboxed_gold", None

    # Check if candidate matches another instance (wrong ordinal)
    for idx, inst in enumerate(all_inst):
        if eq(cand, inst):
            return "wrong_ordinal", idx + 1

    # Check if candidate matches a near-miss distractor
    for dist in distractors:
        if eq(cand, dist):
            return "copied_distractor", None

    if finish_reason == "length":
        return "truncated", None
    if row["task_type"] == "count" and cand.isdigit():
        diff = int(cand) - int(expected[0])
        return f"wrong_count_delta_{diff:+d}", None
    return "wrong_other", None


async def run_teacher(
    route: TeacherRoute,
    replicas: list[tuple[str, str, int]],
    rows: list[dict[str, Any]],
    max_tokens: int,
) -> list[dict[str, Any]]:
    conc = min(route.max_total_concurrency, len(replicas) * route.max_concurrency_per_replica)
    sem = asyncio.Semaphore(conc)
    print(f"[START] {route.label}: {len(replicas)} replica(s), concurrency={conc}, max_len={min(r[2] for r in replicas)}")

    results: list[dict[str, Any]] = [{} for _ in range(len(rows))]
    done_count = 0
    solved_count = 0
    t0 = time.time()

    limits = httpx.Limits(max_connections=conc + 4, max_keepalive_connections=conc + 2)
    timeout = httpx.Timeout(connect=30.0, read=600.0, write=120.0, pool=60.0)

    async with httpx.AsyncClient(limits=limits, timeout=timeout) as http:
        async def eval_one(i: int, row: dict[str, Any]) -> None:
            nonlocal done_count, solved_count
            base, model_id, max_len = replicas[i % len(replicas)]
            ptoks = int(row["prompt_tokens"])
            if ptoks > max_len - 2048:
                results[i] = {
                    "teacher": route.label,
                    "model_id": model_id,
                    "task_id": row["task_id"],
                    "status": "over_context_window",
                    "reward": None,
                    "finish_reason": None,
                    "boxed": None,
                    "content_tail": "",
                    "error_class": "over_context_window",
                    "chosen_ordinal": None,
                    "latency_s": 0.0,
                    "completion_tokens": None,
                }
                done_count += 1
                return

            req_max_tokens = min(max_tokens, max(512, max_len - int(ptoks * 1.15) - 512))
            messages = json.loads(row["messages_json"])
            expected = json.loads(row["expected_json"])
            ignore_case = bool(row["ignore_case"])

            async with sem:
                req_t0 = time.time()
                content = ""
                reasoning = ""
                finish_reason = None
                comp_toks = None
                err_msg = None
                cur_max_tokens = req_max_tokens
                for attempt in range(3):
                    try:
                        resp = await http.post(
                            f"{base}/chat/completions",
                            json={
                                "model": model_id,
                                "messages": messages,
                                "temperature": 0.0,
                                "max_tokens": cur_max_tokens,
                            },
                        )
                        if resp.status_code == 400 and any(
                            w in resp.text.lower() for w in ("context", "maximum", "too long", "token")
                        ):
                            m_in = re.search(r"(\d+)\s+input\s+tokens", resp.text, re.IGNORECASE)
                            if m_in:
                                rem = max_len - int(m_in.group(1)) - 128
                                if rem >= 512 and rem < cur_max_tokens and attempt < 2:
                                    cur_max_tokens = rem
                                    continue
                            elif cur_max_tokens > 1024 and attempt == 0:
                                cur_max_tokens = max(1024, cur_max_tokens // 2)
                                continue
                            err_msg = "context_overflow_400"
                            break
                        resp.raise_for_status()
                        payload = resp.json()
                        choice = (payload.get("choices") or [{}])[0]
                        msg = choice.get("message") or {}
                        content = msg.get("content") or ""
                        reasoning = msg.get("reasoning_content") or msg.get("reasoning") or ""
                        finish_reason = choice.get("finish_reason")
                        usage = payload.get("usage") or {}
                        comp_toks = usage.get("completion_tokens")
                        err_msg = None
                        break
                    except Exception as exc:
                        err_msg = f"{type(exc).__name__}: {str(exc)[:120]}"
                        if attempt < 2:
                            await asyncio.sleep(2.0 * (attempt + 1))
                latency = time.time() - req_t0

            if err_msg == "context_overflow_400":
                results[i] = {
                    "teacher": route.label,
                    "model_id": model_id,
                    "task_id": row["task_id"],
                    "status": "over_context_window",
                    "reward": None,
                    "finish_reason": None,
                    "boxed": None,
                    "content_tail": "",
                    "error_class": "over_context_window",
                    "chosen_ordinal": None,
                    "latency_s": round(latency, 2),
                    "completion_tokens": comp_toks,
                }
            elif err_msg is not None:
                results[i] = {
                    "teacher": route.label,
                    "model_id": model_id,
                    "task_id": row["task_id"],
                    "status": "error",
                    "reward": None,
                    "finish_reason": finish_reason,
                    "boxed": None,
                    "content_tail": "",
                    "error_class": f"error:{err_msg[:50]}",
                    "chosen_ordinal": None,
                    "latency_s": round(latency, 2),
                    "completion_tokens": comp_toks,
                }
            else:
                reward, boxed = grade_reply(expected, ignore_case, content)
                if reward >= 1.0:
                    err_cls, chosen_ord = "correct", None
                    solved_count += 1
                else:
                    err_cls, chosen_ord = classify_error(
                        row, content, boxed, finish_reason, None, has_reasoning=bool(reasoning.strip())
                    )
                if content.strip():
                    tail_txt = content[-400:].strip()
                elif reasoning.strip():
                    tail_txt = f"[reasoning_tail] {reasoning[-360:].strip()}"
                else:
                    tail_txt = ""
                results[i] = {
                    "teacher": route.label,
                    "model_id": model_id,
                    "task_id": row["task_id"],
                    "status": "ok",
                    "reward": float(reward),
                    "finish_reason": finish_reason,
                    "boxed": boxed[:200] if boxed is not None else None,
                    "content_tail": tail_txt,
                    "error_class": err_cls,
                    "chosen_ordinal": chosen_ord,
                    "latency_s": round(latency, 2),
                    "completion_tokens": comp_toks,
                }

            done_count += 1
            if done_count % 50 == 0 or done_count == len(rows):
                elapsed = time.time() - t0
                print(
                    f"[PROGRESS] {route.label}: {done_count}/{len(rows)} "
                    f"solved={solved_count} ({elapsed:.0f}s)"
                )

        await asyncio.gather(*(eval_one(i, row) for i, row in enumerate(rows)))
    return results


def pos_bucket(row: dict[str, Any]) -> str:
    ord_val = row["target_ordinal"]
    n = row["num_instances"]
    if ord_val is None:
        return "n/a"
    if ord_val == 1:
        return "1st"
    if ord_val == n:
        return "last"
    if ord_val <= (n + 1) // 2:
        return "early_mid"
    return "late_mid"


def inst_bucket(n: int) -> str:
    if n == 2:
        return "2"
    if n <= 4:
        return "3-4"
    if n <= 8:
        return "5-8"
    if n <= 12:
        return "9-12"
    return "13-16"


def summarize_teacher(label: str, rows: list[dict[str, Any]], res_list: list[dict[str, Any]]) -> dict[str, Any]:
    by_id = {r["task_id"]: r for r in res_list}
    ok_pairs = [(row, by_id[row["task_id"]]) for row in rows if by_id[row["task_id"]]["status"] == "ok"]
    over_ctx = sum(1 for r in res_list if r["status"] == "over_context_window")
    errors = sum(1 for r in res_list if r["status"] == "error")

    def rate(pairs):
        if not pairs:
            return {"n": 0, "rate": None}
        s = sum(1 for _, res in pairs if (res["reward"] or 0.0) >= 1.0)
        return {"n": len(pairs), "solved": s, "rate": round(s / len(pairs), 4)}

    def group_rates(key_fn):
        groups = defaultdict(list)
        for row, res in ok_pairs:
            groups[key_fn(row)].append((row, res))
        return {k: rate(v) for k, v in sorted(groups.items())}

    err_counts = Counter(res["error_class"] for _, res in ok_pairs if (res["reward"] or 0.0) < 1.0)
    return {
        "teacher": label,
        "evaluated": len(ok_pairs),
        "over_context_window": over_ctx,
        "errors": errors,
        "overall": rate(ok_pairs),
        "by_regime": group_rates(lambda r: r["regime"]),
        "by_task_type": group_rates(lambda r: r["task_type"]),
        "by_format": group_rates(lambda r: r["format"]),
        "by_length_bucket": group_rates(lambda r: r["length_bucket"]),
        "by_instance_bucket": group_rates(lambda r: inst_bucket(r["num_instances"])),
        "by_position": group_rates(pos_bucket),
        "by_category": group_rates(lambda r: r["category"]),
        "error_classes": dict(err_counts.most_common()),
    }


def write_and_print_report(
    sample_url: str,
    out_prefix: str,
    output_tag: str,
    rows: list[dict[str, Any]],
    flat_results: list[dict[str, Any]],
) -> None:
    by_teacher: dict[str, list[dict[str, Any]]] = defaultdict(list)
    by_task: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for res in flat_results:
        by_teacher[res["teacher"]].append(res)
        by_task[res["task_id"]].append(res)

    summaries = {label: summarize_teacher(label, rows, res_list) for label, res_list in sorted(by_teacher.items())}

    # Aggregate difficulty signal per task & identify all-teacher / all-strong-teacher failures.
    difficulty_rows: list[dict[str, Any]] = []
    all_fail_diagnostics: list[dict[str, Any]] = []
    all_strong_fail_diagnostics: list[dict[str, Any]] = []
    for row in rows:
        tid = row["task_id"]
        t_res = by_task[tid]
        ok_res = [r for r in t_res if r["status"] == "ok"]
        strong_ok = [r for r in ok_res if r["teacher"] in STRONG_TEACHERS]
        n_ok = len(ok_res)
        n_solved = sum(1 for r in ok_res if (r["reward"] or 0.0) >= 1.0)
        n_strong_ok = len(strong_ok)
        n_strong_solved = sum(1 for r in strong_ok if (r["reward"] or 0.0) >= 1.0)
        solve_rate = round(n_solved / n_ok, 4) if n_ok else None
        strong_solve_rate = round(n_strong_solved / n_strong_ok, 4) if n_strong_ok else None
        difficulty_rows.append(
            {
                "task_id": tid,
                "regime": row["regime"],
                "format": row["format"],
                "task_type": row["task_type"],
                "domain": row["domain"],
                "category": row["category"],
                "length_bucket": row["length_bucket"],
                "prompt_tokens": row["prompt_tokens"],
                "num_instances": row["num_instances"],
                "target_ordinal": row["target_ordinal"],
                "n_teachers_evaluated": n_ok,
                "n_teachers_solved": n_solved,
                "teacher_solve_rate": solve_rate,
                "n_strong_evaluated": n_strong_ok,
                "n_strong_solved": n_strong_solved,
                "strong_teacher_solve_rate": strong_solve_rate,
                "per_teacher_json": json.dumps(
                    {
                        r["teacher"]: {
                            "status": r["status"],
                            "reward": r["reward"],
                            "boxed": r["boxed"],
                            "error_class": r["error_class"],
                            "chosen_ordinal": r["chosen_ordinal"],
                        }
                        for r in t_res
                    }
                ),
            }
        )
        need_diag_all = n_ok >= min(2, len(by_teacher)) and n_solved == 0
        need_diag_strong = n_strong_ok >= 1 and n_strong_solved == 0
        if need_diag_all or need_diag_strong:
            msgs = json.loads(row["messages_json"])
            last_user = msgs[-1]["content"]
            question_tail = last_user[-700:] if len(last_user) > 700 else last_user
            diag = {
                "task_id": tid,
                "regime": row["regime"],
                "format": row["format"],
                "domain": row["domain"],
                "category": row["category"],
                "task_type": row["task_type"],
                "placement": row["placement"],
                "length_bucket": row["length_bucket"],
                "prompt_tokens": row["prompt_tokens"],
                "num_instances": row["num_instances"],
                "target_ordinal": row["target_ordinal"],
                "gold_answer": row["gold_answer"],
                "all_instance_answers": json.loads(row["all_instance_answers_json"]),
                "question_tail": question_tail,
                "teachers": {
                    r["teacher"]: {
                        "status": r["status"],
                        "reward": r["reward"],
                        "boxed": r["boxed"],
                        "error_class": r["error_class"],
                        "chosen_ordinal": r["chosen_ordinal"],
                        "finish_reason": r["finish_reason"],
                        "tail": r["content_tail"][-240:],
                    }
                    for r in t_res
                },
            }
            if need_diag_all:
                all_fail_diagnostics.append(diag)
            if need_diag_strong:
                all_strong_fail_diagnostics.append(diag)

    summary_payload = {
        "sample_url": sample_url,
        "output_tag": output_tag,
        "n_tasks": len(rows),
        "teachers": summaries,
        "all_evaluated_teachers_failed_count": len(all_fail_diagnostics),
        "all_strong_teachers_failed_count": len(all_strong_fail_diagnostics),
        "all_fail_by_regime": dict(Counter(d["regime"] for d in all_fail_diagnostics)),
        "all_fail_by_category": dict(Counter(d["category"] for d in all_fail_diagnostics)),
        "all_fail_by_task_type": dict(Counter(d["task_type"] for d in all_fail_diagnostics)),
        "all_fail_by_length_bucket": dict(Counter(d["length_bucket"] for d in all_fail_diagnostics)),
        "all_strong_fail_by_regime": dict(Counter(d["regime"] for d in all_strong_fail_diagnostics)),
        "all_strong_fail_by_category": dict(Counter(d["category"] for d in all_strong_fail_diagnostics)),
        "all_strong_fail_by_task_type": dict(Counter(d["task_type"] for d in all_strong_fail_diagnostics)),
        "all_strong_fail_by_length_bucket": dict(Counter(d["length_bucket"] for d in all_strong_fail_diagnostics)),
        "all_fail_diagnostics": all_fail_diagnostics,
        "all_strong_fail_diagnostics": all_strong_fail_diagnostics,
    }

    suffix = f"_{output_tag}" if output_tag else ""
    raw_url = f"{out_prefix}/teacher_audit{suffix}_raw.parquet"
    diff_url = f"{out_prefix}/teacher_audit{suffix}_difficulty.parquet"
    sum_url = f"{out_prefix}/teacher_audit{suffix}_summary.json"
    with open_url(raw_url, "wb") as h:
        pq.write_table(pa.Table.from_pylist(flat_results), h)
    with open_url(diff_url, "wb") as h:
        pq.write_table(pa.Table.from_pylist(difficulty_rows), h)
    with open_url(sum_url, "w") as h:
        h.write(json.dumps(summary_payload, indent=2))
    print(f"[WROTE] {raw_url}\n[WROTE] {diff_url}\n[WROTE] {sum_url}")

    print("\n================ TEACHER SOLVABILITY SUMMARY ================")
    for label, s in summaries.items():
        print(f"\n--- {label}: overall={s['overall']} over_ctx={s['over_context_window']} errors={s['errors']} ---")
        print("  by_regime:", s["by_regime"])
        print("  by_task_type:", s["by_task_type"])
        print("  by_format:", s["by_format"])
        print("  by_length_bucket:", s["by_length_bucket"])
        print("  by_instance_bucket:", s["by_instance_bucket"])
        print("  by_position:", s["by_position"])
        print("  error_classes:", s["error_classes"])
        print("  by_category:", s["by_category"])

    print(
        f"\n================ ALL-STRONG-TEACHER FAILURES ({len(all_strong_fail_diagnostics)}) "
        f"| ALL-EVALUATED FAILURES ({len(all_fail_diagnostics)}) ================"
    )
    print("all_strong_fail by_regime:", summary_payload["all_strong_fail_by_regime"])
    print("all_strong_fail by_category:", summary_payload["all_strong_fail_by_category"])
    print("all_strong_fail by_task_type:", summary_payload["all_strong_fail_by_task_type"])
    print("all_strong_fail by_length_bucket:", summary_payload["all_strong_fail_by_length_bucket"])
    for idx, diag in enumerate(all_strong_fail_diagnostics):
        print(
            f"\nFAIL[{idx}] {diag['task_id']} | {diag['regime']}/{diag['format']}/{diag['category']}/{diag['task_type']} "
            f"| len={diag['length_bucket']}({diag['prompt_tokens']}) n={diag['num_instances']} ord={diag['target_ordinal']}"
        )
        print(f"  gold={diag['gold_answer']!r} all={diag['all_instance_answers']}")
        print(f"  q_tail={diag['question_tail'][-260:]!r}")
        for tname, tinfo in diag["teachers"].items():
            print(
                f"  {tname}: status={tinfo['status']} r={tinfo['reward']} boxed={tinfo['boxed']!r} "
                f"cls={tinfo['error_class']} ord={tinfo['chosen_ordinal']} finish={tinfo['finish_reason']} tail={tinfo['tail']!r}"
            )


async def run_all(args: argparse.Namespace) -> None:
    with open_url(args.sample_url, "rb") as handle:
        rows = pq.read_table(handle).to_pylist()
    if args.limit:
        rows = rows[: args.limit]
    print(f"[LOAD] {len(rows)} tasks from {args.sample_url}")

    if args.merge_tags:
        tags = [t.strip() for t in args.merge_tags.split(",") if t.strip()]
        dedup: dict[tuple[str, str], dict[str, Any]] = {}
        for tag in tags:
            url = f"{args.out_prefix}/teacher_audit_{tag}_raw.parquet"
            with open_url(url, "rb") as handle:
                part = pq.read_table(handle).to_pylist()
            print(f"[MERGE] loaded {len(part)} rows from {url}")
            for rec in part:
                dedup[(rec["teacher"], rec["task_id"])] = rec
        write_and_print_report(args.sample_url, args.out_prefix, args.output_tag, rows, list(dedup.values()))
        return

    wanted = {t.strip() for t in args.teachers.split(",") if t.strip()} if args.teachers else None
    selected_routes = [r for r in TEACHER_ROUTES if wanted is None or r.label in wanted]
    if not selected_routes:
        raise ValueError(f"No teacher routes matched --teachers={args.teachers!r}")

    active_routes: list[tuple[TeacherRoute, list[tuple[str, str, int]]]] = []
    for route in selected_routes:
        replicas = discover_local_replicas(route)
        if replicas:
            print(f"[ROUTE OK] {route.label}: {len(replicas)} replica(s), model={replicas[0][1]}, max_len={replicas[0][2]}")
            active_routes.append((route, replicas))
        else:
            print(f"[ROUTE SKIP] {route.label}: no live local replicas")

    if not active_routes:
        raise RuntimeError(f"No live local teacher routes found for {[r.label for r in selected_routes]}")

    # Run all active teachers concurrently (each capped at <=1 req/replica)
    all_teacher_results = await asyncio.gather(
        *(run_teacher(route, replicas, rows, args.max_tokens) for route, replicas in active_routes)
    )

    flat_results = [res for res_list in all_teacher_results for res in res_list]
    write_and_print_report(args.sample_url, args.out_prefix, args.output_tag, rows, flat_results)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--sample-url", default=DEFAULT_SAMPLE_URL)
    parser.add_argument("--out-prefix", default=DEFAULT_OUT_PREFIX)
    parser.add_argument("--teachers", default="", help="Comma-separated subset of teacher route labels to run")
    parser.add_argument("--output-tag", default="", help="Optional tag suffix for output files (e.g. east, west)")
    parser.add_argument("--merge-tags", default="", help="Comma-separated tags to merge instead of running inference")
    parser.add_argument("--max-tokens", type=int, default=8192)
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()
    asyncio.run(run_all(args))


if __name__ == "__main__":
    main()
