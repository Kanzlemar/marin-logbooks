# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0
"""Collect single-token residual activations for Arm F1 (SAEs) and Arm F2 (single-token probes).

Runs under torchrun on 4x gb200-4x (16 GPUs, NVLink domain, TP=1, PP=1, CP=1, EP=16, BF16,
torch.no_grad()), streaming Mochi SFT2 (step-404731) from S3 via RemoteSafetensorsTensorStore.

Over all 372 frozen traces in #198 traces/v2 (170 strict, 170 matched controls, 32 rambling),
samples up to 704 unique token positions per trace spanning:
  0: pre_far (96), 1: pre_256 (96), 2: pre_128 (64), 3: pre_64 (64),
  4: onset_1st (96), 5: in_loop (128), 6: uniform_bg (160)
and records post-layer residual activations at 8 target layers:
  (34, 35, 39, 42, 43, 44, 45, 46)
covering:
  - F1 SAE layers: L35, L39, L43, L44, L45, L46
  - F2 probe input layers: L34 (-> L35), L42 (-> L43), L45 (-> L46)

Saves per-layer fp16 matrices [N_tokens, 6144] and token_meta.npz to S3.
"""

from __future__ import annotations

import argparse
import gzip
import json
import math
import os
import time
from pathlib import Path
from typing import Any

import megatron.core.parallel_state as mpu
import numpy as np
import skyrl_train.models.grug_megatron_bridge  # noqa: F401
import torch
import torch.distributed as dist
from megatron.bridge import AutoBridge
from megatron.core import tensor_parallel
from megatron.core.transformer.enums import AttnBackend
from megatron.core.transformer.module import Float16Module
from skyrl_train.distributed.megatron.remote_model import install_remote_hf_state, make_prefetch_hook
from skyrl_train.io import io
from skyrl_train.workers.megatron.bridge_provider_config import configure_bridge_provider

TARGET_LAYERS = (34, 35, 39, 42, 43, 44, 45, 46)
LAYER_TO_SLOT = {L: i for i, L in enumerate(TARGET_LAYERS)}
WINDOW_NAMES = ("pre_far", "pre_256", "pre_128", "pre_64", "onset_1st", "in_loop", "uniform_bg")
ROLE_TO_ID = {"non_loop_control": 0, "strict_loop": 1, "rambling_loop": 2}
SPLIT_TO_ID = {"train": 0, "val": 1}


def _read_s3_bytes(uri: str) -> bytes:
    with io.open_file(uri, "rb") as f:
        return f.read()


def _write_s3_bytes(uri: str, data: bytes) -> None:
    with io.open_file(uri, "wb") as f:
        f.write(data)


def _clamp_window(start: int, end: int, lo: int, hi: int, max_len: int) -> np.ndarray:
    a = max(lo, min(start, hi - 1))
    b = max(a + 1, min(end, hi))
    if b - a > max_len:
        idx = np.linspace(a, b - 1, num=max_len, dtype=np.int64)
        return np.unique(idx)
    return np.arange(a, b, dtype=np.int64)


def sample_trace_positions(rec: dict[str, Any]) -> tuple[np.ndarray, np.ndarray]:
    """Return (positions [K], window_ids [K]) for one trace, keeping unique positions (priority to loop windows)."""
    prompt_len = int(rec["prompt_len"])
    eval_len = int(rec["eval_len"])
    onset = int(rec["onset_abs"])
    period = max(1, int(rec["period"]))

    lo = min(prompt_len, max(0, eval_len - 2))
    hi = max(lo + 1, eval_len - 1)

    far_end = max(lo + 128, onset - max(3 * period, 1024))
    far_start = max(lo, far_end - 128)
    w0 = _clamp_window(far_start, far_start + 128, lo, hi, 96)
    w1 = _clamp_window(onset - 256, onset - 128, lo, hi, 96)
    w2 = _clamp_window(onset - 128, onset - 64, lo, hi, 64)
    w3 = _clamp_window(onset - 64, onset, lo, hi, 64)
    w4 = _clamp_window(onset, onset + max(period, 96), lo, hi, 96)
    in_start = min(onset + max(period, 128), max(onset, hi - 128))
    w5 = _clamp_window(in_start, hi, lo, hi, 128)
    w6 = _clamp_window(lo, hi, lo, hi, 160)

    # Deduplicate while preserving the most specific window label (loop windows win over uniform_bg)
    pos_to_wid: dict[int, int] = {}
    for wid, arr in enumerate((w6, w0, w1, w2, w3, w4, w5)):
        real_wid = 6 if wid == 0 else wid - 1
        for p in arr.tolist():
            pos_to_wid[p] = real_wid
    items = sorted(pos_to_wid.items())
    positions = np.asarray([p for p, _ in items], dtype=np.int64)
    win_ids = np.asarray([w for _, w in items], dtype=np.int8)
    return positions, win_ids


class TokenResidualRecorder:
    def __init__(self, model: torch.nn.Module) -> None:
        self.active = False
        self.pos_t: torch.Tensor | None = None
        self.captured: dict[int, np.ndarray] = {}
        layers = model.decoder.layers
        for L in TARGET_LAYERS:
            self._hook_layer(L, layers[L])

    def _hook_layer(self, layer_idx: int, layer: torch.nn.Module) -> None:
        recorder = self

        def hook(_module, _inputs, outputs):
            if not recorder.active or recorder.pos_t is None:
                return
            hidden = outputs[0] if isinstance(outputs, tuple) else outputs
            # hidden: [S, B=1, D]
            sel = hidden[:, 0, :].index_select(0, recorder.pos_t).to(torch.float16).cpu().numpy()
            recorder.captured[layer_idx] = sel

        layer.register_forward_hook(hook)

    def start(self, positions: np.ndarray, device: torch.device) -> None:
        self.captured = {}
        self.pos_t = torch.as_tensor(positions, dtype=torch.long, device=device)
        self.active = True

    def stop(self) -> np.ndarray:
        self.active = False
        # Stack [len(TARGET_LAYERS), K, 6144] fp16
        return np.stack([self.captured[L] for L in TARGET_LAYERS], axis=0)


def load_mochi_megatron(model_source_uri: str, local_metadata_dir: str, ep_size: int) -> tuple[torch.nn.Module, Any]:
    bridge = AutoBridge.from_hf_pretrained(local_metadata_dir, trust_remote_code=True)
    remote_state = install_remote_hf_state(bridge, model_source_uri, local_metadata_dir)
    provider = bridge.to_megatron_provider()
    configure_bridge_provider(
        provider,
        tensor_model_parallel_size=1,
        pipeline_model_parallel_size=1,
        context_parallel_size=1,
        expert_model_parallel_size=ep_size,
        expert_tensor_parallel_size=1,
        bf16=True,
    )
    provider.attention_backend = AttnBackend.flash
    provider.parallel_output = False
    provider.recompute_granularity = None
    provider.recompute_method = None
    provider.recompute_num_layers = None
    provider.register_pre_wrap_hook(make_prefetch_hook(bridge, remote_state.store), prepend=True)
    provider.finalize()
    try:
        chunk = provider.provide_distributed_model(wrap_with_ddp=False, bf16=True)[0]
    finally:
        remote_state.store.close()
    model = chunk.module if isinstance(chunk, Float16Module) else chunk
    model.eval()
    return model, bridge.hf_pretrained.config


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--traces-s3", required=True)
    parser.add_argument("--model-source-uri", required=True)
    parser.add_argument("--local-metadata-dir", required=True)
    parser.add_argument("--out-prefix", required=True)
    parser.add_argument("--max-traces", type=int, default=0)
    parser.add_argument("--pad-multiple", type=int, default=64)
    args = parser.parse_args()

    local_rank = int(os.environ["LOCAL_RANK"])
    rank = int(os.environ["RANK"])
    world_size = int(os.environ["WORLD_SIZE"])
    torch.cuda.set_device(local_rank)
    device = torch.device("cuda", local_rank)

    dist.init_process_group(backend="nccl")
    mpu.initialize_model_parallel(
        tensor_model_parallel_size=1,
        pipeline_model_parallel_size=1,
        context_parallel_size=1,
        expert_model_parallel_size=world_size,
        expert_tensor_parallel_size=1,
    )
    tensor_parallel.model_parallel_cuda_manual_seed(42)

    t0 = time.monotonic()
    raw_gz = _read_s3_bytes(args.traces_s3)
    traces = [json.loads(line) for line in gzip.decompress(raw_gz).decode("utf-8").splitlines() if line.strip()]
    if args.max_traces > 0:
        traces = traces[: args.max_traces]

    benches = sorted({r["benchmark"] for r in traces})
    bench_to_id = {b: i for i, b in enumerate(benches)}
    traces.sort(key=lambda r: (int(r["eval_len"]), int(r["trace_idx"])))
    n_real = len(traces)
    n_batches = math.ceil(n_real / world_size)

    if rank == 0:
        print(f"[f1_collect] n_traces={n_real} batches={n_batches} target_layers={TARGET_LAYERS}", flush=True)

    model, hf_config = load_mochi_megatron(args.model_source_uri, args.local_metadata_dir, ep_size=world_size)
    dist.barrier()
    if rank == 0:
        print(f"[f1_collect] Mochi loaded in {time.monotonic() - t0:.1f}s", flush=True)

    recorder = TokenResidualRecorder(model)
    raw_pad = getattr(hf_config, "pad_token_id", None)
    if raw_pad is None:
        raw_eos = getattr(hf_config, "eos_token_id", 0)
        raw_pad = raw_eos[0] if isinstance(raw_eos, (list, tuple)) else (raw_eos or 0)
    pad_id = int(raw_pad)

    out_prefix = args.out_prefix.rstrip("/")
    local_dir = Path("/tmp/f1_shards")
    local_dir.mkdir(parents=True, exist_ok=True)

    for b in range(n_batches):
        idx = b * world_size + rank
        is_dummy = idx >= n_real
        rec = traces[-1] if is_dummy else traces[idx]
        shard_uri = f"{out_prefix}/shards/batch_{b:03d}_rank_{rank:02d}.npz"

        local_exists = 1 if (is_dummy or io.exists(shard_uri)) else 0
        exists_t = torch.tensor([local_exists], device=device, dtype=torch.int32)
        dist.all_reduce(exists_t, op=dist.ReduceOp.MIN)
        if int(exists_t.item()) == 1:
            continue

        batch_recs = traces[b * world_size : min(n_real, (b + 1) * world_size)]
        raw_max_len = max(int(r["eval_len"]) for r in batch_recs)
        padded_len = int(math.ceil(raw_max_len / args.pad_multiple) * args.pad_multiple)

        toks = list(rec["eval_token_ids"])
        if len(toks) < padded_len:
            toks = toks + [pad_id] * (padded_len - len(toks))
        input_ids = torch.tensor([toks], dtype=torch.long, device=device)
        position_ids = torch.arange(padded_len, dtype=torch.long, device=device).unsqueeze(0)

        t_b = time.monotonic()
        if not is_dummy:
            pos_arr, wid_arr = sample_trace_positions(rec)
            recorder.start(pos_arr, device)
        else:
            recorder.active = False

        with torch.no_grad():
            logits = model(input_ids=input_ids, position_ids=position_ids, attention_mask=None)
            del logits

        torch.cuda.synchronize(device)
        if not is_dummy:
            acts = recorder.stop()  # [8, K, 6144] fp16
            k_n = int(pos_arr.size)
            lf = local_dir / f"b{b:03d}_r{rank:02d}.npz"
            np.savez(
                lf,
                acts=acts,
                pos=pos_arr.astype(np.int32),
                win_id=wid_arr.astype(np.int8),
                trace_idx=np.full(k_n, int(rec["trace_idx"]), dtype=np.int32),
                role_id=np.full(k_n, ROLE_TO_ID.get(rec["role"], 0), dtype=np.int8),
                split_id=np.full(k_n, SPLIT_TO_ID.get(rec["split"], 0), dtype=np.int8),
                bench_id=np.full(k_n, bench_to_id[rec["benchmark"]], dtype=np.int16),
                period=np.full(k_n, int(rec["period"]), dtype=np.int32),
            )
            _write_s3_bytes(shard_uri, lf.read_bytes())
            lf.unlink(missing_ok=True)
        else:
            recorder.active = False

        dist.barrier()
        if rank == 0:
            print(f"[f1_collect] batch {b + 1}/{n_batches} done (padded={padded_len}, {time.monotonic() - t_b:.1f}s)", flush=True)

    # Rank 0 merges into one clean fp16 .npy per layer + token_meta.npz
    dist.barrier()
    if rank == 0:
        print(f"[f1_collect] Merging {n_real} trace shards on rank 0...", flush=True)
        per_layer_chunks: dict[int, list[np.ndarray]] = {L: [] for L in TARGET_LAYERS}
        meta_cols: dict[str, list[np.ndarray]] = {
            k: [] for k in ("pos", "win_id", "trace_idx", "role_id", "split_id", "bench_id", "period")
        }
        for b in range(n_batches):
            for r in range(world_size):
                idx = b * world_size + r
                if idx >= n_real:
                    continue
                shard_uri = f"{out_prefix}/shards/batch_{b:03d}_rank_{r:02d}.npz"
                tp = local_dir / f"m_{b}_{r}.npz"
                tp.write_bytes(_read_s3_bytes(shard_uri))
                with np.load(tp) as d:
                    acts = d["acts"]  # [8, K, 6144]
                    for slot, L in enumerate(TARGET_LAYERS):
                        per_layer_chunks[L].append(acts[slot].copy())
                    for k in meta_cols:
                        meta_cols[k].append(d[k].copy())
                tp.unlink(missing_ok=True)

        meta_merged = {k: np.concatenate(v, axis=0) for k, v in meta_cols.items()}
        n_tok = int(meta_merged["pos"].size)
        mp = local_dir / "token_meta.npz"
        np.savez_compressed(mp, **meta_merged)
        _write_s3_bytes(f"{out_prefix}/token_meta.npz", mp.read_bytes())
        mp.unlink(missing_ok=True)

        for L in TARGET_LAYERS:
            arr = np.concatenate(per_layer_chunks[L], axis=0)  # [N_tok, 6144] fp16
            per_layer_chunks[L].clear()
            lp = local_dir / f"layer_{L:02d}.npy"
            np.save(lp, arr)
            _write_s3_bytes(f"{out_prefix}/layer_{L:02d}.npy", lp.read_bytes())
            print(f"[f1_collect] Uploaded layer_{L:02d}.npy shape={arr.shape} ({lp.stat().st_size / 1e9:.2f} GB)", flush=True)
            lp.unlink(missing_ok=True)
            del arr

        summary = {
            "n_traces": n_real,
            "n_tokens": n_tok,
            "target_layers": list(TARGET_LAYERS),
            "window_names": list(WINDOW_NAMES),
            "role_to_id": ROLE_TO_ID,
            "split_to_id": SPLIT_TO_ID,
            "benchmarks": benches,
            "elapsed_sec": round(time.monotonic() - t0, 1),
        }
        _write_s3_bytes(f"{out_prefix}/meta.json", json.dumps(summary, indent=2).encode("utf-8"))
        print(f"[f1_collect] COMPLETE: {json.dumps(summary)}", flush=True)

    dist.barrier()
    mpu.destroy_model_parallel()
    dist.destroy_process_group()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
