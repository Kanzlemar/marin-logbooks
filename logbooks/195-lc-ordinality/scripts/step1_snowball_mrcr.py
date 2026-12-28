"""Step 1: Per-ordinal MRCR failure analysis on Snowball v0.1 and v0.2 + #162 lcemix probe.

Runs in-region on CoreWeave (cw-us-east-02a). Discovers and inspects December-policy
MRCR runs for Snowball v0.1 and Snowball v0.2, runs per-bin, per-needle, per-ordinal,
and all-turn failure classification (matching the mrcr-mochi-vs-inkling methodology),
writes bounded extracts to private object storage, and inspects #162's 2026.12.23-r4
mix manifest and document cache layout for Step 2.
"""

from __future__ import annotations

import json
import re
from collections import Counter, defaultdict
from difflib import SequenceMatcher

import pyarrow as pa
import pyarrow.parquet as pq
from finestore.reader import ReadView
from rigging.filesystem.factory import open_url, url_to_fs

EVAL_ROOT = "s3://marin-us-east-02a/marin/evals"
OUT_ROOT = "s3://marin-us-east-02a/marin/evals/_analysis/lc-ordinality"
LCEMIX_R4 = "s3://marin-us-east-02a/marin/lcemix/mix/2026.12.23-r4"

NONCE_RE = re.compile(r"Prepend\s+(\S+)\s+to\s+the\s+(\d+)(?:st|nd|rd|th)")
DESCRIPTOR_RE = re.compile(r"to the \d+(?:st|nd|rd|th) \(1 indexed\) (.+?)\.", re.S)
THINK_BLOCK_RE = re.compile(r"<\|start_think\|>.*?<\|end_think\|>", re.S)
END_THINK_TAG = "<|end_think|>"


def norm(text: str | None) -> str:
    return re.sub(r"\s+", " ", text or "").strip()


def strip_thinking(text: str) -> tuple[str, bool]:
    """Strip closed <|start_think|>...<|end_think|> reasoning spans if present in stored output."""
    has_think = "<|start_think|>" in text or END_THINK_TAG in text
    if END_THINK_TAG in text:
        after = text.rsplit(END_THINK_TAG, 1)[-1]
        return after.lstrip(), has_think
    cleaned = THINK_BLOCK_RE.sub("", text).lstrip()
    return cleaned, has_think


def similarity(a: str, b: str) -> float:
    a, b = norm(a), norm(b)
    if not a or not b:
        return 0.0
    if len(a) > 20000 or len(b) > 20000:
        a, b = a[:20000], b[:20000]
    matcher = SequenceMatcher(None, a, b)
    if matcher.quick_ratio() < 0.70:
        return matcher.quick_ratio()
    return matcher.ratio()


def exact_mrcr_sim(output: str, nonce: str | None, expected: str) -> float:
    """Match MRCR's grade_nonce_similarity on a candidate output string."""
    cleaned = output.lstrip()
    if nonce:
        if not cleaned.startswith(nonce):
            return 0.0
        cleaned = cleaned.removeprefix(nonce)
    if len(cleaned) > 20000 or len(expected) > 20000:
        cleaned, expected = cleaned[:20000], expected[:20000]
    return SequenceMatcher(None, cleaned, expected).ratio()


def parse_question(text: str) -> tuple[str | None, int | None, str | None]:
    nonce_match = NONCE_RE.search(text)
    descriptor_match = DESCRIPTOR_RE.search(text)
    nonce = nonce_match.group(1) if nonce_match else None
    ordinal = int(nonce_match.group(2)) if nonce_match else None
    descriptor = descriptor_match.group(1).strip() if descriptor_match else None
    return nonce, ordinal, descriptor


def discover_snowball_mrcr_runs() -> list[dict]:
    fs, path = url_to_fs(EVAL_ROOT)
    entries = fs.ls(path, detail=False)
    candidates = []
    for entry in entries:
        name = entry.rstrip("/").rsplit("/", 1)[-1]
        low = name.lower()
        if not low.startswith("policy-marin-2026-12-"):
            continue
        if "mrcr" not in low:
            continue
        if "snowball" not in low and "v0.2" not in low and "v02" not in low:
            continue
        candidates.append(name)
    candidates.sort()
    print(f"== DISCOVERED {len(candidates)} December Snowball MRCR candidate dirs ==")
    records = []
    for run_id in candidates:
        rec_url = f"{EVAL_ROOT}/{run_id}/record.json"
        try:
            with open_url(rec_url, "r") as handle:
                rec = json.loads(handle.read())
        except Exception as exc:
            print(f"  [SKIP] {run_id}: failed to read record.json ({exc})")
            continue
        status = rec.get("status")
        model = rec.get("model") or {}
        eval_info = rec.get("evaluation") or {}
        metrics = rec.get("metrics") or rec.get("summary") or {}
        timing = rec.get("timing") or {}
        finished = timing.get("finished_at") or timing.get("ended_at") or rec.get("updated_at") or ""
        info = {
            "run_id": run_id,
            "status": status,
            "model": model,
            "serving": rec.get("serving"),
            "evaluation": eval_info,
            "metrics": metrics,
            "finished": finished,
            "git_commit": (rec.get("code") or {}).get("git_commit") or rec.get("commit"),
        }
        records.append(info)
        print(
            f"  RUN {run_id}\n"
            f"    status={status} finished={finished} model={json.dumps(model)[:240]}\n"
            f"    metrics={json.dumps(metrics)[:240]}"
        )
    return records


def pick_runs(records: list[dict]) -> dict[str, dict]:
    """Select the latest succeeded December-policy MRCR run for Snowball v0.1 and v0.2."""
    succeeded = [r for r in records if r.get("status") == "succeeded"]

    def pick_matching(predicate):
        matches = [r for r in succeeded if predicate(r)]
        if not matches:
            return None
        matches.sort(key=lambda r: (str(r.get("finished") or ""), r["run_id"]))
        return matches[-1]

    selected = {}
    v01 = pick_matching(lambda r: "marin-snowball-67b-a2b-v0.1-mrcr-" in r["run_id"])
    if v01:
        selected["snowball_v0.1"] = v01

    # Prefer an explicit v0.2 slug if present, else the pinned v0.2 anchor (snowball-arm-a-doom-rlvr-step40).
    v02 = pick_matching(
        lambda r: ("v0.2" in r["run_id"].lower() or "v02" in r["run_id"].lower())
        and "sft" not in r["run_id"].lower()
    )
    if v02 is None:
        v02 = pick_matching(lambda r: "snowball-arm-a-doom-rlvr-step40-mrcr-" in r["run_id"])
    if v02:
        selected["snowball_v0.2"] = v02

    # Also inspect v0.2 SFT (packed-sft-262k-2026-12-17) as optional reference if succeeded.
    v02_sft = pick_matching(lambda r: "snowball-67b-a2b-packed-sft-262k-2026-12-17-mrcr-" in r["run_id"])
    if v02_sft:
        selected["snowball_v0.2_sft"] = v02_sft

    print("== SELECTED RUNS ==")
    for label, rec in selected.items():
        print(f"  {label}: {rec['run_id']}")
        print(f"    serving={json.dumps(rec.get('serving'))[:500]}")
        print(f"    eval={json.dumps(rec.get('evaluation'))[:500]}")
    return selected


def analyze_run(label: str, run_id: str) -> list[dict]:
    view = ReadView(f"{EVAL_ROOT}/{run_id}/results")

    selections: dict[str, list[dict]] = defaultdict(list)
    for row in view.iter_rows(
        "evaluation_selection",
        columns=(
            "dataset",
            "source_row",
            "status",
            "reason",
            "prompt_tokens",
            "max_tokens",
            "reference_tokens",
            "rank",
            "context_window",
        ),
    ):
        selections[row["source_row"]].append(row)

    attempts: dict[str, dict] = {}
    for row in view.iter_rows(
        "evaluation_attempts",
        columns=(
            "task_id",
            "trial",
            "retry",
            "phase",
            "outcome",
            "stop_reason",
            "prompt_tokens",
            "completion_tokens",
        ),
    ):
        if row["phase"] != "finished":
            continue
        key = row["task_id"]
        if key not in attempts or row["retry"] > attempts[key]["retry"]:
            attempts[key] = row

    all_sel = [s for lst in selections.values() for s in lst]
    sel_statuses = Counter((s["status"], s["reason"]) for s in all_sel)
    print(f"== SELECTIONS {label} total={len(all_sel)} {sel_statuses.most_common(6)}")

    rows = []
    for sample in view.iter_rows(
        "samples",
        columns=("task", "doc_id", "trial_id", "output", "metrics", "prompt_messages", "doc"),
    ):
        metrics = dict(sample["metrics"] or {})
        score = metrics.get("accuracy")
        if score is None:
            continue
        doc = json.loads(sample["doc"] or "{}")
        source_row = doc.get("source")
        cell = (doc.get("groups") or {}).get("cell") or ""
        bin_text, _, needle_text = cell.partition("_")
        messages = sample["prompt_messages"] or []
        last_user = next((m.get("content") or "" for m in reversed(messages) if m.get("role") == "user"), "")
        nonce, ordinal, descriptor = parse_question(last_user)

        candidates: list[tuple[int, str]] = []
        for idx in range(1, len(messages) - 1):
            if messages[idx].get("role") != "user":
                continue
            if descriptor and descriptor.lower() not in (messages[idx].get("content") or "").lower():
                continue
            if messages[idx + 1].get("role") == "assistant":
                candidates.append((idx + 1, messages[idx + 1].get("content") or ""))

        raw_output = sample["output"] or ""
        cleaned_output, has_think = strip_thinking(raw_output)
        # Prefer whichever matches nonce if raw vs stripped differs
        eval_output = cleaned_output if (nonce and cleaned_output.startswith(nonce)) else raw_output.lstrip()
        stripped = eval_output.removeprefix(nonce) if (nonce and eval_output.startswith(nonce)) else eval_output

        expected = candidates[ordinal - 1][1] if ordinal and 0 < ordinal <= len(candidates) else None
        requested_ratio = exact_mrcr_sim(eval_output, nonce, expected) if expected is not None else None

        needle_best_idx: int | None = None
        needle_best_ratio = 0.0
        for pos, (_, content) in enumerate(candidates):
            val = similarity(stripped, content)
            if val > needle_best_ratio:
                needle_best_idx, needle_best_ratio = pos, val

        overall_best_idx: int | None = None
        overall_best_ratio = 0.0
        for idx, msg in enumerate(messages):
            if msg.get("role") != "assistant" or idx < 2:
                continue
            val = similarity(stripped, msg.get("content") or "")
            if val > overall_best_ratio:
                overall_best_idx, overall_best_ratio = idx, val

        attempt = attempts.get(sample["doc_id"], {})
        sel_rows = selections.get(source_row, [])
        sel = next((s for s in sel_rows if s["status"] == "selected"), sel_rows[0] if sel_rows else {})
        prefix_hit = bool(metrics.get("prefix_hit_rate"))
        requested_index = (ordinal - 1) if ordinal else None
        overall_best_is_needle = any(overall_best_idx == idx for idx, _ in candidates)

        if not prefix_hit:
            kind = "nonce_missing"
        elif needle_best_idx is not None and needle_best_idx == requested_index and needle_best_ratio >= 0.85:
            kind = "right_instance"
        elif needle_best_idx is not None and needle_best_idx != requested_index and needle_best_ratio >= 0.85:
            kind = "wrong_ordinal"
        elif overall_best_ratio >= 0.85 and not overall_best_is_needle:
            kind = "wrong_request_type"
        elif attempt.get("stop_reason") == "length":
            kind = "truncated"
        elif needle_best_ratio >= 0.4:
            kind = "partial_right_instance"
        elif overall_best_ratio >= 0.4:
            kind = "partial_other_turn"
        else:
            kind = "regenerated_or_hallucinated"

        rows.append(
            {
                "model": label,
                "run_id": run_id,
                "doc_id": sample["doc_id"],
                "source_row": source_row,
                "bin": bin_text,
                "needles": needle_text,
                "ordinal": ordinal,
                "requested_index": requested_index,
                "candidate_count": len(candidates),
                "score": float(score),
                "prefix_hit": prefix_hit,
                "has_think": has_think,
                "prompt_tokens": sel.get("prompt_tokens"),
                "max_tokens": sel.get("max_tokens"),
                "completion_tokens": attempt.get("completion_tokens"),
                "stop_reason": attempt.get("stop_reason"),
                "output_chars": len(raw_output),
                "requested_ratio": requested_ratio,
                "needle_best_index": needle_best_idx,
                "needle_best_ratio": needle_best_ratio,
                "overall_best_index": overall_best_idx,
                "overall_best_ratio": overall_best_ratio,
                "overall_best_is_needle": overall_best_is_needle,
                "kind": kind,
                "output_head": norm(raw_output)[:500],
                "expected_head": norm(expected)[:300] if expected else None,
            }
        )
    return rows


def print_report(label: str, rows: list[dict]) -> None:
    n = len(rows)
    mean_score = sum(r["score"] for r in rows) / n if n else 0.0
    prefix_rate = sum(r["prefix_hit"] for r in rows) / n if n else 0.0
    think_rate = sum(r["has_think"] for r in rows) / n if n else 0.0
    comp_toks = sorted(r["completion_tokens"] for r in rows if r["completion_tokens"] is not None)
    mean_comp = sum(comp_toks) / len(comp_toks) if comp_toks else 0.0
    med_comp = comp_toks[len(comp_toks) // 2] if comp_toks else 0
    cand_mismatch = sum(1 for r in rows if r["candidate_count"] != int(r["needles"].replace("needle", "")))
    compared = [r for r in rows if r["requested_ratio"] is not None]
    loose_match = (
        sum(1 for r in compared if abs(r["requested_ratio"] - r["score"]) <= 0.02) / len(compared) if compared else 0.0
    )

    print(f"\n================ {label} (n={n}) ================")
    print(
        f"OVERALL mean={mean_score:.4f} prefix_hit={prefix_rate:.4f} has_think={think_rate:.4f} "
        f"mean_comp_tok={mean_comp:.1f} med_comp_tok={med_comp} cand_mismatch={cand_mismatch} "
        f"score_repro_within_0.02={loose_match:.4f}"
    )
    print("STOP_REASONS:", Counter(r["stop_reason"] for r in rows).most_common())
    print("MAX_TOKENS:", Counter(r["max_tokens"] for r in rows).most_common(6))

    print("\n-- BY BIN x NEEDLES (mean score / n) --")
    by_bn = defaultdict(list)
    for r in rows:
        by_bn[(r["bin"], r["needles"])].append(r["score"])
    bins = sorted({r["bin"] for r in rows}, key=lambda b: int(b or 0))
    for b in bins:
        parts = []
        for nd in ("2needle", "4needle", "8needle"):
            vals = by_bn.get((b, nd), [])
            parts.append(f"{nd}={sum(vals)/len(vals):.3f}({len(vals)})" if vals else f"{nd}=NA")
        all_b = [r["score"] for r in rows if r["bin"] == b]
        parts.append(f"ALL={sum(all_b)/len(all_b):.3f}({len(all_b)})")
        print(f"  bin={b}: " + "  ".join(parts))

    print("-- BY NEEDLES --")
    for nd in ("2needle", "4needle", "8needle"):
        vals = [r["score"] for r in rows if r["needles"] == nd]
        if vals:
            print(f"  {nd}: mean={sum(vals)/len(vals):.3f} ge90={sum(v>=0.9 for v in vals)/len(vals):.3f} n={len(vals)}")

    print("\n-- BY NEEDLES x REQUESTED ORDINAL (mean / ge90 / n) --")
    by_no = defaultdict(list)
    for r in rows:
        by_no[(r["needles"], r["ordinal"])].append(r["score"])
    for nd in ("2needle", "4needle", "8needle"):
        k = int(nd.replace("needle", ""))
        cells = []
        for o in range(1, k + 1):
            vals = by_no.get((nd, o), [])
            if vals:
                mean = sum(vals) / len(vals)
                ge90 = sum(v >= 0.9 for v in vals) / len(vals)
                cells.append(f"{o}:{mean:.3f}/g90={ge90:.3f}(n={len(vals)})")
            else:
                cells.append(f"{o}:NA")
        print(f"  {nd}: " + " | ".join(cells))

    failures = [r for r in rows if r["score"] <= 0.5]
    print(f"\n-- FAILURE CLASSES (score <= 0.5: {len(failures)}/{n} = {len(failures)/n:.1%}) --")
    for k_name, cnt in Counter(r["kind"] for r in failures).most_common():
        print(f"  {k_name}: {cnt} ({cnt/len(failures):.1%})" if failures else f"  {k_name}: {cnt}")

    wrong = [r for r in failures if r["kind"] == "wrong_ordinal"]
    print("-- WRONG-ORDINAL CHOSEN POSITION --")
    for nd in ("2needle", "4needle", "8needle"):
        sub = [r for r in wrong if r["needles"] == nd]
        k = int(nd.replace("needle", ""))
        if not sub:
            continue
        first_share = sum(1 for r in sub if r["needle_best_index"] == 0) / len(sub)
        last_share = sum(1 for r in sub if r["needle_best_index"] == k - 1) / len(sub)
        mean_sel = sum(r["needle_best_index"] + 1 for r in sub) / len(sub)
        dist = sorted(Counter(r["needle_best_index"] + 1 for r in sub).items())
        print(f"  {nd} (n={len(sub)}): first={first_share:.3f} last={last_share:.3f} mean_pos={mean_sel:.2f} dist={dist}")


def probe_lcemix_r4() -> None:
    print("\n================ LCEMIX 2026.12.23-r4 PROBE ================")
    fs, path = url_to_fs(LCEMIX_R4)
    print("Files under mix/2026.12.23-r4:", fs.ls(path, detail=False))

    for fname in ("data-262k.json", "SUMMARY.md"):
        url = f"{LCEMIX_R4}/{fname}"
        try:
            with open_url(url, "r") as handle:
                content = handle.read()
            if fname.endswith(".json"):
                parsed = json.loads(content)
                print(f"\n-- {fname} keys={list(parsed.keys())} --")
                if "components" in parsed:
                    comps = parsed["components"]
                    print(f"  components count={len(comps)}")
                    if isinstance(comps, dict):
                        items = list(comps.items())
                    else:
                        items = list(enumerate(comps))
                    for k, v in items[:15]:
                        print(f"    {k}: {json.dumps(v)[:300]}")
                    # Group by source prefix / cache path structure
                    sample_paths = []
                    for k, v in items:
                        if isinstance(v, dict):
                            p = v.get("cache_dir") or v.get("path") or v.get("source") or ""
                            if p:
                                sample_paths.append((str(k), str(p)))
                    print(f"  total component paths={len(sample_paths)}")
                    for k, p in sample_paths[:10]:
                        print(f"    path[{k}] = {p}")
                else:
                    print(content[:1500])
            else:
                print(f"\n-- {fname} (first 2000 chars) --")
                print(content[:2000])
        except Exception as exc:
            print(f"  Could not read {url}: {exc}")

    # Also list top-level prefixes under s3://marin-us-east-02a/marin/lcemix/
    fs2, root_path = url_to_fs("s3://marin-us-east-02a/marin/lcemix")
    print("\nTop-level s3://marin-us-east-02a/marin/lcemix/:", fs2.ls(root_path, detail=False))


def main() -> None:
    records = discover_snowball_mrcr_runs()
    selected = pick_runs(records)

    all_rows: list[dict] = []
    for label, rec in selected.items():
        rows = analyze_run(label, rec["run_id"])
        print_report(label, rows)
        all_rows.extend(rows)

    if all_rows:
        table = pa.Table.from_pylist(all_rows)
        out_url = f"{OUT_ROOT}/snowball_mrcr_per_row.parquet"
        with open_url(out_url, "wb") as handle:
            pq.write_table(table, handle)
        print(f"\n== WROTE {len(all_rows)} rows to {out_url} ==")

    probe_lcemix_r4()


if __name__ == "__main__":
    main()
