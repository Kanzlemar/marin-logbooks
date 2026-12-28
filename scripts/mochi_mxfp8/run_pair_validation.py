#!/usr/bin/env python3
# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Wait for BF16 & MXFP8 vLLM endpoints, collect logprobs + greedy outputs, and compare."""

from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from validate_mxfp8 import _write_json, collect_server_outputs, compare_outputs


def _wait_ready(base_url: str, label: str) -> str:
    url = base_url.rstrip("/") + "/v1/models"
    t0 = time.monotonic()
    while True:
        try:
            with urllib.request.urlopen(url, timeout=15.0) as resp:
                data = json.loads(resp.read().decode("utf-8"))
                model_id = data["data"][0]["id"]
                print(f"[{label}] Ready after {time.monotonic() - t0:.1f}s: model={model_id}", flush=True)
                return model_id
        except Exception as exc:
            print(f"[{label}] Waiting for {url} ({time.monotonic() - t0:.0f}s): {exc}", flush=True)
            time.sleep(10.0)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ref-url", required=True)
    parser.add_argument("--cand-url", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--greedy-max-tokens", type=int, default=64)
    args = parser.parse_args()

    ref_model = _wait_ready(args.ref_url, "BF16")
    cand_model = _wait_ready(args.cand_url, "MXFP8")

    print("Collecting BF16 reference outputs...", flush=True)
    t0 = time.monotonic()
    ref_out = collect_server_outputs(args.ref_url, model_name=ref_model, greedy_max_tokens=args.greedy_max_tokens)
    print(f"BF16 collection done in {time.monotonic() - t0:.1f}s", flush=True)

    print("Collecting MXFP8 candidate outputs...", flush=True)
    t1 = time.monotonic()
    cand_out = collect_server_outputs(args.cand_url, model_name=cand_model, greedy_max_tokens=args.greedy_max_tokens)
    print(f"MXFP8 collection done in {time.monotonic() - t1:.1f}s", flush=True)

    report = compare_outputs(ref_out, cand_out)

    out_base = args.out_dir.rstrip("/")
    _write_json(f"{out_base}/bf16_outputs.json", ref_out)
    _write_json(f"{out_base}/mxfp8_outputs.json", cand_out)
    _write_json(f"{out_base}/validation_report.json", report)

    summary = {k: v for k, v in report.items() if k != "per_prompt"}
    print("=== VALIDATION SUMMARY ===", flush=True)
    print(json.dumps(summary, indent=2), flush=True)
    print("=== PER-PROMPT ===", flush=True)
    for row in report["per_prompt"]:
        print(
            f"  {row['id']:20s} tf_tok={row['num_tf_tokens']:3d} "
            f"mean_abs={row['mean_abs_lp_diff']:.5f} max_abs={row['max_abs_lp_diff']:.5f} "
            f"kl={row['mean_topk_kl']:.6f} exact={row['greedy_exact_match']} "
            f"pref={row['greedy_prefix_match_tokens']:2d} tok_match={row['greedy_token_match_rate']:.3f}",
            flush=True,
        )


if __name__ == "__main__":
    main()
