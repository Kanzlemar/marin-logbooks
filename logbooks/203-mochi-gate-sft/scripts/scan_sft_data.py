# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0
"""Item 3: Audit SFT1 and SFT2 data mixes for loop-teaching content.

Runs in-region on cw-us-east-08a CPU. Reads Levanter TreeCache stores directly via
CacheLedger + TreeStore and measures per source in SFT2 (7 components) and SFT1
(216 stores grouped by family + top individual stores):
  1. Verbatim repeated spans via the exact #198 period detector (`detect_strict_loop`,
     max_period=4096, min_repeats=3.0, min_run_tokens=64), broken down by:
     - full-document vs assistant-only spans
     - terminal (`reaches_end`) vs mid-trace repeats
     - period buckets (`P <= 64`, `65..2048`, `P > 2048`)
     - fraction of tokens inside verbatim repeated spans
  2. Length truncation indicators:
     - missing proper EOT/EOS ending token (`128009` / `128001`)
     - unclosed `<|start_think|>` (`128002`) without matching `<|end_think|>` (`128003`)
     - docs at/near standard truncation caps (16k, 32k, 64k, 128k, 256k)
  3. Exact duplicates, prompt-prefix duplicates (same first 128 tokens), and
     near-duplicates (MinHash Jaccard >= 0.80 over 16-token shingles) within each source,
     plus effective epochs/passes across the training run.
  4. Schema audit confirming whether SFT1 caches carry `assistant_masks` or only `input_ids`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import rigging.filesystem.factory as fs_factory
from levanter.store.cache import CacheLedger, TreeCache
from rigging.filesystem.s3_compat import configure_coreweave_s3

sys.path.insert(0, str(Path(__file__).resolve().parent))
from loop_onset import detect_strict_loop

SFT2_MANIFEST_URI = "s3://marin-us-east-08a/marin/experiments/mochi-sft2/manifests/ricardo-lean-repair-books/data.json"
SFT1_STORES_JSON = Path("/app/experiments/grug/moe_hero_ep/hero_sft_stores_2026_09_29.json")
OUT_S3_DEFAULT = "s3://marin-us-east-08a/marin/experiments/mochi-gate-sft/data_audit"

# Mochi pinned tokenizer special token IDs
BOS_ID = 128000
EOS_ID = 128001
START_THINK_ID = 128002
END_THINK_ID = 128003
MSG_START_ID = 128006
MSG_END_HEADER_ID = 128007
EOT_ID = 128009
ASSISTANT_PREFIX = (128006, 78191, 128007, 198)

# SFT2 realized passes (4,324 steps * 32 * 262,144 = 36,272,340,992 total positions)
SFT2_TOTAL_TRAIN_TOKENS = 4324 * 32 * 262_144
SFT1_TOTAL_TRAIN_TOKENS = 6916 * 176 * 262_144

# Deterministic 64-hash MinHash coefficients (mod 2^61 - 1)
_MERSENNE = (1 << 61) - 1
_RNG = np.random.default_rng(20261229)
_MH_A = _RNG.integers(1, _MERSENNE - 1, size=32, dtype=np.uint64)
_MH_B = _RNG.integers(0, _MERSENNE - 1, size=32, dtype=np.uint64)


def _read_bytes(uri: str) -> bytes:
    fs, path = fs_factory.url_to_fs(uri)
    with fs.open(path, "rb") as f:
        return f.read()


def _write_bytes(uri: str, data: bytes) -> None:
    fs, path = fs_factory.url_to_fs(uri)
    parent = os.path.dirname(path)
    if parent:
        try:
            fs.makedirs(parent, exist_ok=True)
        except Exception:
            pass
    with fs.open(path, "wb") as f:
        f.write(data)


def _extract_assistant_tokens(ids: np.ndarray, mask: np.ndarray | None) -> np.ndarray:
    """Return concatenated assistant tokens from `assistant_masks` or by scanning chat headers."""
    if mask is not None and mask.shape == ids.shape:
        return ids[mask > 0]
    # Fallback: scan for ASSISTANT_PREFIX = (128006, 78191, 128007, 198) until next 128006/128009/128001
    n = int(ids.size)
    if n < 8:
        return np.empty(0, dtype=ids.dtype)
    starts = np.where(ids[:-3] == ASSISTANT_PREFIX[0])[0]
    spans: list[np.ndarray] = []
    for s in starts:
        if (
            ids[s + 1] == ASSISTANT_PREFIX[1]
            and ids[s + 2] == ASSISTANT_PREFIX[2]
            and ids[s + 3] == ASSISTANT_PREFIX[3]
        ):
            body_start = int(s) + 4
            # Find next EOT or MSG_START
            tail = ids[body_start:]
            ends = np.where((tail == EOT_ID) | (tail == MSG_START_ID) | (tail == EOS_ID))[0]
            body_end = body_start + int(ends[0]) if ends.size > 0 else n
            if body_end > body_start:
                spans.append(ids[body_start:body_end])
    if not spans:
        return np.empty(0, dtype=ids.dtype)
    return np.concatenate(spans)


def _minhash_signature(ids: np.ndarray, k: int = 16) -> np.ndarray | None:
    """32-hash MinHash over k-token shingles (subsampled stride for very long docs)."""
    n = int(ids.size)
    if n < k:
        return None
    stride = max(1, (n - k + 1) // 2048)
    m = (n - k) // stride + 1
    idx = np.arange(m, dtype=np.int64) * stride
    with np.errstate(over="ignore"):
        h = np.zeros(m, dtype=np.uint64)
        mult = np.uint64(1_000_003)
        bias = np.uint64(17)
        for off in range(k):
            h = h * mult + (ids[idx + off].astype(np.uint64) + bias)
    # 32 permutations via (a * h + b) mod 2^64 (fast universal hashing)
    with np.errstate(over="ignore"):
        vals = h[:, None] * _MH_A[None, :] + _MH_B[None, :]
    return vals.min(axis=0)  # [32] uint64


def _count_near_dups(sigs: list[np.ndarray | None], jaccard_thresh: float = 0.80) -> int:
    """LSH (8 bands x 4 hashes) + exact MinHash Jaccard verification."""
    valid_idx = [i for i, s in enumerate(sigs) if s is not None]
    if len(valid_idx) < 2:
        return 0
    buckets: dict[tuple[int, bytes], list[int]] = defaultdict(list)
    for i in valid_idx:
        sig = sigs[i]
        assert sig is not None
        for b in range(8):
            key = (b, sig[b * 4 : (b + 1) * 4].tobytes())
            buckets[key].append(i)
    dup_flags = [False] * len(sigs)
    seen_pairs: set[tuple[int, int]] = set()
    for members in buckets.values():
        if len(members) < 2:
            continue
        # Cap huge buckets (e.g. boilerplate) by marking all members after verifying against first
        if len(members) > 64:
            ref = sigs[members[0]]
            for m in members[1:]:
                if np.mean(ref == sigs[m]) >= jaccard_thresh:
                    dup_flags[members[0]] = True
                    dup_flags[m] = True
            continue
        for ii in range(len(members)):
            a = members[ii]
            for jj in range(ii + 1, len(members)):
                b_idx = members[jj]
                pair = (a, b_idx) if a < b_idx else (b_idx, a)
                if pair in seen_pairs:
                    continue
                seen_pairs.add(pair)
                if np.mean(sigs[a] == sigs[b_idx]) >= jaccard_thresh:
                    dup_flags[a] = True
                    dup_flags[b_idx] = True
    return sum(dup_flags)


def _check_near_power_cap(length: int) -> str | None:
    for cap, label in (
        (16384, "16k"),
        (32768, "32k"),
        (65536, "64k"),
        (131072, "128k"),
        (262144, "256k"),
    ):
        if abs(length - cap) <= 64:
            return label
    return None


def _analyze_one_doc(args: tuple[np.ndarray, np.ndarray | None, bool]) -> dict[str, Any]:
    ids, mask, is_chat = args
    n = int(ids.size)
    if n == 0:
        return {"empty": True}

    exact_h = hashlib.blake2b(ids.tobytes(), digest_size=16).digest()
    pref_h = hashlib.blake2b(ids[: min(128, n)].tobytes(), digest_size=16).digest()
    sig = _minhash_signature(ids)

    last_tok = int(ids[-1])
    missing_eot = int(last_tok not in (EOT_ID, EOS_ID))
    unclosed_think = int(int(np.sum(ids == START_THINK_ID)) > int(np.sum(ids == END_THINK_ID)))
    cap_lbl = _check_near_power_cap(n)

    m_full = detect_strict_loop(ids, max_period=4096, min_repeats=3.0, min_run_tokens=64)
    full_hit = m_full is not None
    full_run = int(m_full.run_len) if m_full is not None else 0
    full_tail = int(m_full.reaches_end) if m_full is not None else 0
    full_period = int(m_full.period) if m_full is not None else 0

    asst_tokens = 0
    asst_hit = False
    asst_run = 0
    asst_tail = 0
    asst_period = 0
    if is_chat:
        asst = _extract_assistant_tokens(ids, mask)
        asst_tokens = int(asst.size)
        if asst_tokens >= 65:
            m_asst = detect_strict_loop(asst, max_period=4096, min_repeats=3.0, min_run_tokens=64)
            if m_asst is not None:
                asst_hit = True
                asst_run = int(m_asst.run_len)
                asst_tail = int(m_asst.reaches_end)
                asst_period = int(m_asst.period)

    return {
        "empty": False,
        "n": n,
        "exact_h": exact_h,
        "pref_h": pref_h,
        "sig": sig,
        "missing_eot": missing_eot,
        "unclosed_think": unclosed_think,
        "cap_lbl": cap_lbl,
        "full_hit": full_hit,
        "full_run": full_run,
        "full_tail": full_tail,
        "full_period": full_period,
        "asst_tokens": asst_tokens,
        "asst_hit": asst_hit,
        "asst_run": asst_run,
        "asst_tail": asst_tail,
        "asst_period": asst_period,
    }


def scan_cache(
    name: str,
    cache_dir: str,
    *,
    max_docs: int,
    seed: int = 42,
    is_chat: bool = True,
    pool: ProcessPoolExecutor | None = None,
) -> dict[str, Any]:
    t0 = time.monotonic()
    ledger = CacheLedger.load(cache_dir)
    total_rows = int(ledger.total_num_rows)
    fields = sorted(ledger.field_counts.keys())
    total_tokens = int(ledger.field_counts.get("input_ids", 0))
    has_asst_mask = "assistant_masks" in ledger.field_counts

    exemplar: dict[str, np.ndarray] = {"input_ids": np.zeros((0,), dtype=np.int32)}
    if has_asst_mask:
        exemplar["assistant_masks"] = np.zeros((0,), dtype=np.int32)

    cache = TreeCache.load_from_ledger(cache_dir, exemplar, ledger)
    if total_rows <= max_docs:
        indices = list(range(total_rows))
    else:
        rng = np.random.default_rng(seed + (zlib_crc(name) & 0xFFFF))
        indices = sorted(rng.choice(total_rows, size=max_docs, replace=False).tolist())

    # Batch-read sampled rows in chunks of 128
    docs: list[tuple[np.ndarray, np.ndarray | None, bool]] = []
    chunk = 128
    for i in range(0, len(indices), chunk):
        batch = cache.get_batch_sync(indices[i : i + chunk])
        for row in batch:
            ids = np.asarray(row["input_ids"], dtype=np.int64)
            mask = np.asarray(row["assistant_masks"], dtype=np.int32) if has_asst_mask else None
            docs.append((ids, mask, is_chat))

    n_docs = len(docs)
    lengths = np.asarray([int(ids.size) for ids, _, _ in docs], dtype=np.int64)
    sampled_tokens = int(lengths.sum())

    if pool is not None:
        doc_stats = list(pool.map(_analyze_one_doc, docs, chunksize=16))
    else:
        doc_stats = [_analyze_one_doc(d) for d in docs]

    # Aggregate metrics
    full_strict = 0
    full_tail = 0
    full_p_le64 = 0
    full_p_65_2048 = 0
    full_p_gt2048 = 0
    full_loop_tokens = 0
    full_loop_doc_tokens = 0

    asst_strict = 0
    asst_tail = 0
    asst_p_le64 = 0
    asst_p_65_2048 = 0
    asst_p_gt2048 = 0
    asst_tokens_total = 0
    asst_loop_tokens = 0

    missing_eot = 0
    unclosed_think = 0
    at_power_cap = Counter()
    ge_16k = 0
    ge_32k = 0
    ge_64k = 0

    exact_hashes: Counter[bytes] = Counter()
    prefix128_hashes: Counter[bytes] = Counter()
    sigs: list[np.ndarray | None] = []

    for st in doc_stats:
        if st["empty"]:
            sigs.append(None)
            continue
        n = st["n"]
        exact_hashes[st["exact_h"]] += 1
        prefix128_hashes[st["pref_h"]] += 1
        sigs.append(st["sig"])

        missing_eot += st["missing_eot"]
        unclosed_think += st["unclosed_think"]
        if st["cap_lbl"] is not None:
            at_power_cap[st["cap_lbl"]] += 1
        if n >= 16384:
            ge_16k += 1
        if n >= 32768:
            ge_32k += 1
        if n >= 65536:
            ge_64k += 1

        if st["full_hit"]:
            full_strict += 1
            full_loop_tokens += st["full_run"]
            full_loop_doc_tokens += n
            full_tail += st["full_tail"]
            p = st["full_period"]
            if p <= 64:
                full_p_le64 += 1
            elif p <= 2048:
                full_p_65_2048 += 1
            else:
                full_p_gt2048 += 1

        if is_chat:
            asst_tokens_total += st["asst_tokens"]
            if st["asst_hit"]:
                asst_strict += 1
                asst_loop_tokens += st["asst_run"]
                asst_tail += st["asst_tail"]
                p = st["asst_period"]
                if p <= 64:
                    asst_p_le64 += 1
                elif p <= 2048:
                    asst_p_65_2048 += 1
                else:
                    asst_p_gt2048 += 1

    exact_dup_docs = sum(c for c in exact_hashes.values() if c > 1)
    exact_excess_docs = sum(c - 1 for c in exact_hashes.values() if c > 1)
    prefix128_dup_docs = sum(c for c in prefix128_hashes.values() if c > 1)
    near_dup_docs = _count_near_dups(sigs, jaccard_thresh=0.80)

    def _frac(x: int, denom: int = n_docs) -> float:
        return round(x / denom, 5) if denom > 0 else 0.0

    return {
        "name": name,
        "cache_dir": cache_dir,
        "total_rows": total_rows,
        "total_tokens": total_tokens,
        "fields": fields,
        "has_assistant_masks": has_asst_mask,
        "sampled_docs": n_docs,
        "sampled_tokens": sampled_tokens,
        "asst_token_frac": round(asst_tokens_total / sampled_tokens, 4) if sampled_tokens > 0 and is_chat else None,
        "len_p50": int(np.median(lengths)) if n_docs else 0,
        "len_p90": int(np.percentile(lengths, 90)) if n_docs else 0,
        "len_p99": int(np.percentile(lengths, 99)) if n_docs else 0,
        "len_max": int(lengths.max()) if n_docs else 0,
        "full_strict_loop_docs": full_strict,
        "full_strict_loop_frac": _frac(full_strict),
        "full_tail_loop_frac": _frac(full_tail),
        "full_period_buckets": {"p_le_64": full_p_le64, "p_65_2048": full_p_65_2048, "p_gt_2048": full_p_gt2048},
        "full_loop_tok_share": round(full_loop_tokens / sampled_tokens, 6) if sampled_tokens > 0 else 0.0,
        "full_loop_doc_tok_share": round(full_loop_doc_tokens / sampled_tokens, 5) if sampled_tokens > 0 else 0.0,
        "asst_strict_loop_docs": asst_strict if is_chat else None,
        "asst_strict_loop_frac": _frac(asst_strict) if is_chat else None,
        "asst_tail_loop_frac": _frac(asst_tail) if is_chat else None,
        "asst_period_buckets": (
            {"p_le_64": asst_p_le64, "p_65_2048": asst_p_65_2048, "p_gt_2048": asst_p_gt2048} if is_chat else None
        ),
        "asst_loop_tok_share": (
            round(asst_loop_tokens / asst_tokens_total, 6) if is_chat and asst_tokens_total > 0 else None
        ),
        "missing_eot_eos_frac": _frac(missing_eot),
        "unclosed_think_frac": _frac(unclosed_think),
        "at_power_cap_counts": dict(at_power_cap),
        "ge_16k_frac": _frac(ge_16k),
        "ge_32k_frac": _frac(ge_32k),
        "ge_64k_frac": _frac(ge_64k),
        "exact_dup_doc_frac": _frac(exact_dup_docs),
        "exact_excess_dup_frac": _frac(exact_excess_docs),
        "prefix128_dup_doc_frac": _frac(prefix128_dup_docs),
        "near_dup_minhash80_frac": _frac(near_dup_docs),
        "elapsed_sec": round(time.monotonic() - t0, 1),
    }


def zlib_crc(s: str) -> int:
    import zlib

    return zlib.crc32(s.encode("utf-8"))


def _sft1_family(store_name: str) -> str:
    parts = store_name.split("/")
    if parts[0] == "nemotron_sft_v3" and len(parts) >= 2:
        return f"nemotron_sft_v3/{parts[1]}"
    if parts[0] == "open_swe_traces":
        return "open_swe_traces"
    if parts[0].startswith("openthoughts"):
        return "openthoughts"
    return parts[0]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--sft2-docs-per-source", type=int, default=2000)
    parser.add_argument("--sft1-top-stores", type=int, default=25)
    parser.add_argument("--sft1-docs-per-store", type=int, default=400)
    parser.add_argument("--out-s3", default=OUT_S3_DEFAULT)
    args = parser.parse_args()
    configure_coreweave_s3()
    t0 = time.monotonic()

    # 1. Scan all 7 SFT2 components
    manifest = json.loads(_read_bytes(SFT2_MANIFEST_URI).decode("utf-8"))
    sft2_weights: dict[str, float] = manifest["train_weights"]
    sft2_components: dict[str, dict[str, Any]] = manifest["components"]
    print(f"[sft2] Scanning {len(sft2_components)} components (up to {args.sft2_docs_per_source} docs each)...", flush=True)

    sft2_results: list[dict[str, Any]] = []
    with ProcessPoolExecutor(max_workers=24) as ppool:
        for comp_name in sorted(sft2_components):
            comp = sft2_components[comp_name]
            cache_dir = comp["cache_dir"]
            is_chat = comp.get("format", {}).get("type", "text") != "text"
            weight = float(sft2_weights.get(comp_name, 0.0))
            res = scan_cache(
                comp_name,
                cache_dir,
                max_docs=args.sft2_docs_per_source,
                is_chat=is_chat,
                pool=ppool,
            )
            res["mix_weight"] = round(weight, 5)
            res["effective_epochs"] = round(SFT2_TOTAL_TRAIN_TOKENS * weight / max(1, res["total_tokens"]), 3)
            sft2_results.append(res)
            print(
                f"  [sft2] {comp_name:36s} | w={weight*100:5.2f}% ep={res['effective_epochs']:4.2f}x | "
                f"rows={res['total_rows']:7d} fields={res['fields']} | "
                f"full_loop={res['full_strict_loop_frac']*100:5.2f}% (tail={res['full_tail_loop_frac']*100:4.2f}%) "
                f"asst_loop={(res['asst_strict_loop_frac'] or 0)*100:5.2f}% | "
                f"no_eot={res['missing_eot_eos_frac']*100:4.2f}% unclosed_think={res['unclosed_think_frac']*100:4.2f}% | "
                f"near_dup={res['near_dup_minhash80_frac']*100:5.2f}% pref128_dup={res['prefix128_dup_doc_frac']*100:5.2f}%",
                flush=True,
            )

        # 2. Scan SFT1 stores (top N by packed_sequences, covering ~80% of all SFT1 tokens + family aggregation)
        sft1_raw = json.loads(SFT1_STORES_JSON.read_text())["stores"]
        total_sft1_packed = sum(int(v["packed_sequences"]) for v in sft1_raw.values())
        ranked_sft1 = sorted(sft1_raw.items(), key=lambda kv: -int(kv[1]["packed_sequences"]))
        selected_sft1 = ranked_sft1[: args.sft1_top_stores]
        covered_packed = sum(int(v["packed_sequences"]) for _, v in selected_sft1)
        print(
            f"\n[sft1] Scanning top {len(selected_sft1)}/{len(sft1_raw)} stores "
            f"({covered_packed}/{total_sft1_packed} = {covered_packed/total_sft1_packed*100:.1f}% of SFT1 packed seqs)...",
            flush=True,
        )

        sft1_results: list[dict[str, Any]] = []
        for sname, srec in selected_sft1:
            cdir = srec["cache_path"].rstrip("/") + "/train"
            res = scan_cache(sname, cdir, max_docs=args.sft1_docs_per_store, is_chat=True, pool=ppool)
            res["packed_sequences"] = int(srec["packed_sequences"])
            res["sft1_packed_share"] = round(int(srec["packed_sequences"]) / total_sft1_packed, 5)
            res["family"] = _sft1_family(sname)
            sft1_results.append(res)
            print(
                f"  [sft1] {res['name'][:44]:44s} | share={res['sft1_packed_share']*100:5.2f}% "
                f"fields={res['fields']} | full_loop={res['full_strict_loop_frac']*100:5.2f}% "
                f"(tail={res['full_tail_loop_frac']*100:4.2f}%) asst_loop={(res['asst_strict_loop_frac'] or 0)*100:5.2f}% | "
                f"no_eot={res['missing_eot_eos_frac']*100:4.2f}% unclosed_think={res['unclosed_think_frac']*100:4.2f}% | "
                f"near_dup={res['near_dup_minhash80_frac']*100:5.2f}%",
                flush=True,
            )

    # Compute token/weight-weighted summaries for SFT1 and SFT2
    def _weighted_summary(rows: list[dict[str, Any]], weight_key: str) -> dict[str, float]:
        w_sum = sum(float(r[weight_key]) for r in rows)
        if w_sum <= 0:
            return {}
        out: dict[str, float] = {"weight_covered": round(w_sum, 4)}
        for k in (
            "full_strict_loop_frac",
            "full_tail_loop_frac",
            "full_loop_tok_share",
            "full_loop_doc_tok_share",
            "missing_eot_eos_frac",
            "unclosed_think_frac",
            "ge_16k_frac",
            "ge_32k_frac",
            "exact_dup_doc_frac",
            "prefix128_dup_doc_frac",
            "near_dup_minhash80_frac",
        ):
            out[k] = round(sum(float(r[weight_key]) * float(r[k]) for r in rows) / w_sum, 5)
        chat_rows = [r for r in rows if r.get("asst_strict_loop_frac") is not None]
        cw_sum = sum(float(r[weight_key]) for r in chat_rows)
        if cw_sum > 0:
            out["asst_strict_loop_frac"] = round(
                sum(float(r[weight_key]) * float(r["asst_strict_loop_frac"]) for r in chat_rows) / cw_sum, 5
            )
            out["asst_tail_loop_frac"] = round(
                sum(float(r[weight_key]) * float(r["asst_tail_loop_frac"]) for r in chat_rows) / cw_sum, 5
            )
        return out

    report = {
        "sft2_summary_weighted": _weighted_summary(sft2_results, "mix_weight"),
        "sft2_sft_only_weighted": _weighted_summary(
            [r for r in sft2_results if not r["name"].startswith("replay/")], "mix_weight"
        ),
        "sft1_summary_weighted": _weighted_summary(sft1_results, "sft1_packed_share"),
        "sft2_sources": sft2_results,
        "sft1_sources": sft1_results,
        "elapsed_sec": round(time.monotonic() - t0, 1),
    }

    out_s3 = args.out_s3.rstrip("/")
    payload = json.dumps(report, indent=2).encode("utf-8")
    _write_bytes(f"{out_s3}/sft_data_audit_v1.json", payload)
    out_dir = os.environ.get("IRIS_OUTPUT_DIR")
    if out_dir:
        Path(out_dir).mkdir(parents=True, exist_ok=True)
        (Path(out_dir) / "sft_data_audit_v1.json").write_bytes(payload)

    print("\n=== WEIGHTED MIX SUMMARIES ===", flush=True)
    print("SFT1 (top 25 stores weighted):", json.dumps(report["sft1_summary_weighted"], indent=2), flush=True)
    print("SFT2 (all 7 components):     ", json.dumps(report["sft2_summary_weighted"], indent=2), flush=True)
    print("SFT2 (90% SFT slices only):  ", json.dumps(report["sft2_sft_only_weighted"], indent=2), flush=True)
    print(f"[done] Saved {out_s3}/sft_data_audit_v1.json in {time.monotonic() - t0:.1f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
