# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0
"""Assemble trained F1 SAE slices (and optional F2 probe gates) into a vLLM hook .npz on S3."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import rigging.filesystem.factory as fs_factory

SAE_PREFIX = "s3://marin-us-east-08a/marin/experiments/mochi-loop-v2/f1_sae"
HOOKS_PREFIX = "s3://marin-us-east-08a/marin/experiments/mochi-loop-v2/hooks"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--hook-name", required=True, help="e.g. mochi-sft2-armF1-sae-clamp")
    parser.add_argument(
        "--slices",
        required=True,
        help="Comma-separated layer:slice_filename:top_k:alpha:thresh_mode (e.g. 45:L45_d16384_k64_top32_slice.npz:16:1.0:p99)",
    )
    parser.add_argument("--sae-prefix", default=SAE_PREFIX)
    parser.add_argument("--hooks-prefix", default=HOOKS_PREFIX)
    parser.add_argument("--f2-hook-s3", default=None, help="Optional F2 hook .npz on S3 to combine or gate F1")
    parser.add_argument("--gate-f1-with-f2", action="store_true", help="Multiply F1 SAE clamp by F2 probe sigmoid")
    args = parser.parse_args()

    tmp = Path("/tmp/f1_build_hook")
    tmp.mkdir(parents=True, exist_ok=True)
    sfs, spfx = fs_factory.url_to_fs(args.sae_prefix.rstrip("/"))
    hfs, hpfx = fs_factory.url_to_fs(args.hooks_prefix.rstrip("/"))

    payload: dict[str, Any] = {}
    f1_layers: list[int] = []
    f2_layers: list[int] = []

    f2_arrays: dict[str, np.ndarray] = {}
    if args.f2_hook_s3:
        ffs, fpth = fs_factory.url_to_fs(args.f2_hook_s3)
        lp = tmp / "f2.npz"
        ffs.get_file(fpth, str(lp))
        with np.load(lp, allow_pickle=False) as d:
            f2_spec = json.loads(str(d["spec_json"].item()))
            if not args.gate_f1_with_f2:
                f2_layers = list(f2_spec.get("f2_layers", []))
                for k in d.files:
                    if k != "spec_json":
                        payload[k] = d[k].copy()
            for k in d.files:
                if k != "spec_json":
                    f2_arrays[k] = d[k].copy()

    summary: list[dict[str, Any]] = []
    for item in [x.strip() for x in args.slices.split(",") if x.strip()]:
        parts = item.split(":")
        L = int(parts[0])
        fname = parts[1]
        top_k = int(parts[2])
        alpha = float(parts[3])
        tmode = parts[4] if len(parts) > 4 else "p99"

        lp = tmp / fname
        sfs.get_file(f"{spfx}/{fname}", str(lp))
        with np.load(lp) as d:
            k_use = min(top_k, d["w_enc"].shape[0])
            pfx = f"f1_L{L}_"
            payload[pfx + "w_enc"] = d["w_enc"][:k_use].astype(np.float32)
            payload[pfx + "b_enc"] = d["b_enc"][:k_use].astype(np.float32)
            payload[pfx + "w_dec"] = d["w_dec"][:, :k_use].astype(np.float32)
            payload[pfx + "b_dec"] = d["b_dec"].astype(np.float32)
            if tmode == "p99":
                thresh = d["thresh_p99"][:k_use].astype(np.float32)
            elif tmode == "p95":
                thresh = d["thresh_p95"][:k_use].astype(np.float32)
            elif tmode == "zero":
                thresh = np.zeros(k_use, dtype=np.float32)
            else:
                raise ValueError(f"Unknown thresh_mode {tmode!r}")
            payload[pfx + "thresh"] = thresh
            payload[pfx + "alpha"] = np.full(k_use, alpha, dtype=np.float32)
            if args.gate_f1_with_f2 and f"f2_L{L + 1}_w" in f2_arrays:
                payload[pfx + "gate_w"] = f2_arrays[f"f2_L{L + 1}_w"]
                payload[pfx + "gate_b"] = f2_arrays[f"f2_L{L + 1}_b"]
                payload[pfx + "gate_sharpness"] = f2_arrays[f"f2_L{L + 1}_sharpness"]
            f1_layers.append(L)
            summary.append({"layer": L, "slice": fname, "k_use": k_use, "alpha": alpha, "thresh_mode": tmode})

    spec = {"name": args.hook_name, "f2_layers": sorted(set(f2_layers)), "f1_layers": sorted(set(f1_layers)), "summary": summary}
    payload["spec_json"] = np.array(json.dumps(spec))
    out_local = tmp / f"{args.hook_name}.npz"
    np.savez(out_local, **payload)
    hfs.put_file(str(out_local), f"{hpfx}/{args.hook_name}.npz")
    print(f"Published {args.hooks_prefix}/{args.hook_name}.npz ({out_local.stat().st_size / 1e6:.2f} MB)")
    print(json.dumps(spec, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
