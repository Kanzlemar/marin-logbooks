# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0
"""Teacher-forced Megatron forward pass across Mochi lineage checkpoints on the frozen #198 trace set.

Adapted from logbooks/198-mochi-loop-interp/scripts/step2_megatron_forward.py so attn_metrics
has the exact same [N, 6, 48, 48, 10] schema as #198 activations/v2 (allowing direct bit-exact
comparison with Mochi SFT2 step-404731), while also recording pre-sigmoid attn_gate logits
(mean & std) and skipping heavy residual/expert dumps to keep storage compact and fast.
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
import torch.nn.functional as F
from megatron.bridge import AutoBridge
from megatron.core import tensor_parallel
from megatron.core.transformer.enums import AttnBackend
from megatron.core.transformer.module import Float16Module
from skyrl_train.distributed.megatron.remote_model import install_remote_hf_state, make_prefetch_hook
from skyrl_train.io import io
from skyrl_train.models.grug_moe import grug_long_layer_flags
from skyrl_train.workers.megatron.bridge_provider_config import configure_bridge_provider

WINDOW_NAMES = ("pre_far", "pre_256", "pre_128", "pre_64", "onset_1st", "in_loop")
NUM_WINDOWS = len(WINDOW_NAMES)
NUM_ATTN_METRICS = 10
ATTN_METRIC_NAMES = (
    "mass_p_minus_1",
    "mass_p",
    "mass_p_pm1",
    "mass_harmonics_copy",
    "mass_harmonics_match",
    "mass_ctrl",
    "attn_entropy",
    "attn_sink",
    "attn_gate",
    "attn_out_norm",
)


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
        b = a + max_len
    return np.arange(a, b, dtype=np.int64)


def build_trace_windows(rec: dict[str, Any]) -> tuple[list[np.ndarray], np.ndarray, list[np.ndarray]]:
    prompt_len = int(rec["prompt_len"])
    eval_len = int(rec["eval_len"])
    onset = int(rec["onset_abs"])
    period = max(1, int(rec["period"]))

    lo = min(prompt_len, max(0, eval_len - 2))
    hi = max(lo + 1, eval_len - 1)

    far_end = max(lo + 128, onset - max(3 * period, 1024))
    far_start = max(lo, far_end - 128)
    w0 = _clamp_window(far_start, far_start + 128, lo, hi, 128)
    w1 = _clamp_window(onset - 256, onset - 128, lo, hi, 128)
    w2 = _clamp_window(onset - 128, onset - 64, lo, hi, 64)
    w3 = _clamp_window(onset - 64, onset, lo, hi, 64)
    w4_len = min(max(period, 32), 128)
    w4 = _clamp_window(onset, onset + w4_len, lo, hi, 128)
    in_start = min(onset + max(period, 128), max(onset, hi - 128))
    w5 = _clamp_window(in_start, in_start + 128, lo, hi, 128)

    win_abs = [w0, w1, w2, w3, w4, w5]
    q_union = np.unique(np.concatenate(win_abs))
    win_in_union = [np.searchsorted(q_union, w) for w in win_abs]
    return win_abs, q_union, win_in_union


def _control_offsets(period: int) -> tuple[int, int, int]:
    forbidden = {period, max(1, period - 1), period + 1, 2 * period, max(1, 2 * period - 1)}
    raw = [max(1, period // 2), period + 7, max(1, period - 7 if period > 10 else period + 13)]
    out: list[int] = []
    for d in raw:
        while d in forbidden or d in out or d <= 0:
            d += 1
        out.append(d)
    return (out[0], out[1], out[2])


class LineageGateRecorder:
    """Forward-hook collector for per-head attention metrics, attn_gate (post-sigmoid & raw logit), and out_norm."""

    def __init__(
        self,
        model: torch.nn.Module,
        *,
        num_layers: int,
        num_heads: int,
        sliding_window: int,
        global_every: int,
    ):
        self.model = model
        self.num_layers = num_layers
        self.num_heads = num_heads
        self.sliding_window = sliding_window
        self.long_flags = grug_long_layer_flags(num_layers, global_every)

        self.active = False
        self.real_len = 0
        self.period = 1
        self.win_abs_t: list[torch.Tensor] = []
        self.q_union_t: torch.Tensor | None = None
        self.win_in_union_t: list[torch.Tensor] = []

        self.attn_metrics = np.zeros((NUM_WINDOWS, num_layers, num_heads, NUM_ATTN_METRICS), dtype=np.float32)
        self.gate_logit_mean = np.zeros((NUM_WINDOWS, num_layers, num_heads), dtype=np.float32)
        self.gate_logit_std = np.zeros((NUM_WINDOWS, num_layers, num_heads), dtype=np.float32)

        self._install_hooks()

    def set_trace(self, rec: dict[str, Any], device: torch.device) -> None:
        win_abs, q_union, win_in_union = build_trace_windows(rec)
        self.real_len = int(rec["eval_len"])
        self.period = max(1, int(rec["period"]))
        self.win_abs_t = [torch.as_tensor(w, dtype=torch.long, device=device) for w in win_abs]
        self.q_union_t = torch.as_tensor(q_union, dtype=torch.long, device=device)
        self.win_in_union_t = [torch.as_tensor(w, dtype=torch.long, device=device) for w in win_in_union]

        self.attn_metrics.fill(0.0)
        self.gate_logit_mean.fill(0.0)
        self.gate_logit_std.fill(0.0)
        self.active = True

    def _install_hooks(self) -> None:
        layers = self.model.decoder.layers
        assert len(layers) == self.num_layers, f"Expected {self.num_layers} layers, got {len(layers)}"
        for layer_idx, layer in enumerate(layers):
            self._wrap_attention(layer_idx, layer.self_attention)

    def _wrap_attention(self, layer_idx: int, attn: torch.nn.Module) -> None:
        orig_core = attn._run_core_attention
        orig_gate = attn._apply_head_gate
        is_long = self.long_flags[layer_idx]
        recorder = self

        def wrapped_core(query, key, value, attention_mask, *args, **kwargs):
            out = orig_core(query, key, value, attention_mask, *args, **kwargs)
            if recorder.active:
                recorder._record_attention_probs(
                    layer_idx, query, key, attn.core_attention.softmax_scale, is_long=is_long
                )
            return out

        def wrapped_gate(core_attn_out, gate):
            gated = orig_gate(core_attn_out, gate)
            if recorder.active:
                recorder._record_head_gate(layer_idx, gated, gate, attn.hidden_size_per_attention_head)
            return gated

        attn._run_core_attention = wrapped_core
        attn._apply_head_gate = wrapped_gate

    @torch.no_grad()
    def _record_attention_probs(
        self,
        layer_idx: int,
        query: torch.Tensor,
        key: torch.Tensor,
        softmax_scale: float,
        *,
        is_long: bool,
    ) -> None:
        real_len = self.real_len
        q_union = self.q_union_t
        assert q_union is not None
        n_q = int(q_union.numel())
        if n_q == 0:
            return

        q_sub = query[:, 0].index_select(0, q_union)
        k_all = key[:real_len, 0]
        n_h = q_sub.shape[1]
        n_kv = k_all.shape[1]
        k_exp = k_all.repeat_interleave(n_h // n_kv, dim=1) if n_kv != n_h else k_all

        p = self.period
        ctrl_offsets = _control_offsets(p)
        device = q_sub.device
        k_pos = torch.arange(real_len, device=device, dtype=torch.long)

        per_q = torch.zeros((n_q, n_h, 8), device=device, dtype=torch.float32)

        chunk = 128
        for start in range(0, n_q, chunk):
            end = min(start + chunk, n_q)
            qc = q_sub[start:end].float()
            qp = q_union[start:end]
            c = end - start

            scores = torch.einsum("qhd,khd->hqk", qc, k_exp.float()) * float(softmax_scale)
            allowed = k_pos.unsqueeze(0) <= qp.unsqueeze(1)
            if not is_long:
                allowed = allowed & (k_pos.unsqueeze(0) >= (qp.unsqueeze(1) - (self.sliding_window - 1)))
            scores = scores.masked_fill(~allowed.unsqueeze(0), float("-inf"))
            probs = torch.softmax(scores, dim=-1)

            row_idx = torch.arange(c, device=device)

            def gather_offset(offset: int) -> torch.Tensor:
                tgt = qp - offset
                valid = (tgt >= 0) & (tgt <= qp)
                if not is_long:
                    valid = valid & (offset <= self.sliding_window - 1)
                safe_tgt = tgt.clamp(0, real_len - 1)
                vals = probs[:, row_idx, safe_tgt].transpose(0, 1)
                return vals * valid.unsqueeze(1).to(vals.dtype)

            m_pm1 = gather_offset(p - 1)
            m_p = gather_offset(p)
            m_pp1 = gather_offset(p + 1)

            max_span = int(qp.max().item()) if is_long else min(int(qp.max().item()), self.sliding_window - 1)
            max_m = min(32, max(1, (max_span + 1) // p))
            harm_copy = m_pm1.clone()
            harm_match = m_p.clone()
            for m in range(2, max_m + 1):
                harm_copy = harm_copy + gather_offset(m * p - 1)
                harm_match = harm_match + gather_offset(m * p)

            m_ctrl = (
                gather_offset(ctrl_offsets[0]) + gather_offset(ctrl_offsets[1]) + gather_offset(ctrl_offsets[2])
            ) / 3.0
            ent = -(probs * torch.log(probs.clamp_min(1e-12))).sum(dim=-1).transpose(0, 1)
            sink = probs[:, :, 0].transpose(0, 1)

            per_q[start:end, :, 0] = m_pm1
            per_q[start:end, :, 1] = m_p
            per_q[start:end, :, 2] = m_pm1 + m_p + m_pp1
            per_q[start:end, :, 3] = harm_copy
            per_q[start:end, :, 4] = harm_match
            per_q[start:end, :, 5] = m_ctrl
            per_q[start:end, :, 6] = ent
            per_q[start:end, :, 7] = sink

        for w_idx, u_idx in enumerate(self.win_in_union_t):
            self.attn_metrics[w_idx, layer_idx, :, :8] = per_q.index_select(0, u_idx).mean(dim=0).cpu().numpy()

    @torch.no_grad()
    def _record_head_gate(
        self,
        layer_idx: int,
        gated_out: torch.Tensor,
        gate: torch.Tensor,
        head_dim: int,
    ) -> None:
        raw_logit = gate[:, 0, :].float()  # [S, H]
        g_val = 2.0 * torch.sigmoid(raw_logit)
        out_heads = gated_out[:, 0, :].view(-1, self.num_heads, head_dim).float()
        out_norm = out_heads.norm(dim=-1)
        for w_idx, pos in enumerate(self.win_abs_t):
            gl = raw_logit.index_select(0, pos)
            self.gate_logit_mean[w_idx, layer_idx, :] = gl.mean(dim=0).cpu().numpy()
            self.gate_logit_std[w_idx, layer_idx, :] = gl.std(dim=0, unbiased=False).cpu().numpy()
            self.attn_metrics[w_idx, layer_idx, :, 8] = g_val.index_select(0, pos).mean(dim=0).cpu().numpy()
            self.attn_metrics[w_idx, layer_idx, :, 9] = out_norm.index_select(0, pos).mean(dim=0).cpu().numpy()


@torch.no_grad()
def compute_lm_head_stats(
    logits: torch.Tensor,
    token_ids: torch.Tensor,
    win_abs_t: list[torch.Tensor],
) -> tuple[np.ndarray, np.ndarray]:
    if logits.ndim == 3 and logits.shape[0] == 1:
        seq_logits = logits[0]
    elif logits.ndim == 3 and logits.shape[1] == 1:
        seq_logits = logits[:, 0, :]
    else:
        raise ValueError(f"Unexpected logits shape: {tuple(logits.shape)}")

    next_lp = np.zeros(NUM_WINDOWS, dtype=np.float32)
    next_ent = np.zeros(NUM_WINDOWS, dtype=np.float32)
    for w_idx, pos in enumerate(win_abs_t):
        w_logits = seq_logits.index_select(0, pos).float()
        log_probs = F.log_softmax(w_logits, dim=-1)
        targets = token_ids.index_select(0, pos + 1)
        chosen_lp = log_probs.gather(-1, targets.unsqueeze(-1)).squeeze(-1)
        ent = -(log_probs.exp() * log_probs).sum(dim=-1)
        next_lp[w_idx] = float(chosen_lp.mean().item())
        next_ent[w_idx] = float(ent.mean().item())
    return next_lp, next_ent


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
    parser = argparse.ArgumentParser(description="Lineage teacher-forced Megatron forward passes on GB200.")
    parser.add_argument("--traces-s3", required=True)
    parser.add_argument("--model-source-uri", required=True)
    parser.add_argument("--local-metadata-dir", required=True)
    parser.add_argument("--out-prefix", required=True)
    parser.add_argument("--ckpt-label", required=True)
    parser.add_argument("--max-traces", type=int, default=0)
    parser.add_argument("--pad-multiple", type=int, default=128)
    args = parser.parse_args()

    local_rank = int(os.environ["LOCAL_RANK"])
    rank = int(os.environ["RANK"])
    world_size = int(os.environ["WORLD_SIZE"])
    torch.cuda.set_device(local_rank)
    device = torch.device("cuda", local_rank)

    dist.init_process_group(backend="nccl", init_method="env://")
    mpu.initialize_model_parallel(
        tensor_model_parallel_size=1,
        pipeline_model_parallel_size=1,
        context_parallel_size=1,
        expert_model_parallel_size=world_size,
        expert_tensor_parallel_size=1,
    )
    tensor_parallel.model_parallel_cuda_manual_seed(0)

    t0 = time.monotonic()
    if rank == 0:
        print(f"[gatesft:{args.ckpt_label}] world_size={world_size} loading traces from {args.traces_s3}", flush=True)

    raw_gz = _read_s3_bytes(args.traces_s3)
    traces = [json.loads(line) for line in gzip.decompress(raw_gz).decode("utf-8").splitlines() if line.strip()]
    if args.max_traces > 0:
        traces = traces[: args.max_traces]
    traces.sort(key=lambda r: (int(r["eval_len"]), int(r["trace_idx"])))
    n_real = len(traces)
    n_batches = math.ceil(n_real / world_size)

    model, hf_config = load_mochi_megatron(args.model_source_uri, args.local_metadata_dir, ep_size=world_size)
    dist.barrier()
    if rank == 0:
        mem_gb = torch.cuda.memory_allocated(device) / (1024**3)
        print(
            f"[gatesft:{args.ckpt_label}] Loaded in {time.monotonic() - t0:.1f}s "
            f"(rank0 GPU mem={mem_gb:.1f} GiB, layers={hf_config.num_hidden_layers}, "
            f"heads={hf_config.num_attention_heads}, max_pos={hf_config.max_position_embeddings})",
            flush=True,
        )

    recorder = LineageGateRecorder(
        model,
        num_layers=int(hf_config.num_hidden_layers),
        num_heads=int(hf_config.num_attention_heads),
        sliding_window=int(hf_config.sliding_window),
        global_every=int(getattr(hf_config, "global_every", 4)),
    )

    raw_pad = getattr(hf_config, "pad_token_id", None)
    if raw_pad is None:
        raw_eos = getattr(hf_config, "eos_token_id", 0)
        raw_pad = raw_eos[0] if isinstance(raw_eos, (list, tuple)) else (raw_eos or 0)
    pad_id = int(raw_pad)
    out_prefix = args.out_prefix.rstrip("/")
    local_shard_dir = Path("/tmp/gatesft_shards")
    local_shard_dir.mkdir(parents=True, exist_ok=True)

    for b in range(n_batches):
        idx = b * world_size + rank
        is_dummy = idx >= n_real
        rec = traces[-1] if is_dummy else traces[idx]
        shard_uri = f"{out_prefix}/shards/batch_{b:03d}_rank_{rank:02d}.npz"

        local_exists = 1 if (is_dummy or io.exists(shard_uri)) else 0
        exists_t = torch.tensor([local_exists], device=device, dtype=torch.int32)
        dist.all_reduce(exists_t, op=dist.ReduceOp.MIN)
        if int(exists_t.item()) == 1:
            if rank == 0:
                print(f"[gatesft:{args.ckpt_label}] batch {b + 1}/{n_batches}: already on S3, skipping", flush=True)
            continue

        batch_start = b * world_size
        batch_recs = traces[batch_start : min(n_real, batch_start + world_size)]
        raw_max_len = max(int(r["eval_len"]) for r in batch_recs)
        padded_len = int(math.ceil(raw_max_len / args.pad_multiple) * args.pad_multiple)

        toks = list(rec["eval_token_ids"])
        if len(toks) < padded_len:
            toks = toks + [pad_id] * (padded_len - len(toks))
        input_ids = torch.tensor([toks], dtype=torch.long, device=device)
        position_ids = torch.arange(padded_len, dtype=torch.long, device=device).unsqueeze(0)

        t_b = time.monotonic()
        if not is_dummy:
            recorder.set_trace(rec, device)
        else:
            recorder.active = False

        with torch.no_grad():
            logits = model(input_ids=input_ids, position_ids=position_ids, attention_mask=None)
            if not is_dummy:
                next_lp, next_ent = compute_lm_head_stats(logits, input_ids[0], recorder.win_abs_t)
            del logits

        recorder.active = False
        torch.cuda.synchronize(device)

        if not is_dummy:
            local_file = local_shard_dir / f"batch_{b:03d}_rank_{rank:02d}.npz"
            np.savez_compressed(
                local_file,
                trace_idx=np.int32(rec["trace_idx"]),
                attn_metrics=recorder.attn_metrics,
                gate_logit_mean=recorder.gate_logit_mean,
                gate_logit_std=recorder.gate_logit_std,
                next_logprob=next_lp,
                next_entropy=next_ent,
            )
            _write_s3_bytes(shard_uri, local_file.read_bytes())
            local_file.unlink(missing_ok=True)

        dist.barrier()
        if rank == 0:
            peak_gb = torch.cuda.max_memory_allocated(device) / (1024**3)
            print(
                f"[gatesft:{args.ckpt_label}] batch {b + 1}/{n_batches} done "
                f"(padded_len={padded_len}, {time.monotonic() - t_b:.1f}s, peak={peak_gb:.1f} GiB)",
                flush=True,
            )

    dist.barrier()

    if rank == 0:
        n_l = int(hf_config.num_hidden_layers)
        n_h = int(hf_config.num_attention_heads)
        meta_by_idx = {
            int(r["trace_idx"]): {k: v for k, v in r.items() if k not in ("eval_token_ids", "prompt_messages")}
            for r in traces
        }
        ordered_indices = sorted(meta_by_idx)
        slot_of = {tidx: i for i, tidx in enumerate(ordered_indices)}

        all_attn = np.zeros((n_real, NUM_WINDOWS, n_l, n_h, NUM_ATTN_METRICS), dtype=np.float32)
        all_gl_mean = np.zeros((n_real, NUM_WINDOWS, n_l, n_h), dtype=np.float32)
        all_gl_std = np.zeros((n_real, NUM_WINDOWS, n_l, n_h), dtype=np.float32)
        all_lp = np.zeros((n_real, NUM_WINDOWS), dtype=np.float32)
        all_ent = np.zeros((n_real, NUM_WINDOWS), dtype=np.float32)

        loaded = 0
        for b in range(n_batches):
            for r in range(world_size):
                idx = b * world_size + r
                if idx >= n_real:
                    continue
                shard_uri = f"{out_prefix}/shards/batch_{b:03d}_rank_{r:02d}.npz"
                tmp_p = local_shard_dir / f"merge_{b}_{r}.npz"
                tmp_p.write_bytes(_read_s3_bytes(shard_uri))
                with np.load(tmp_p) as d:
                    s = slot_of[int(d["trace_idx"])]
                    all_attn[s] = d["attn_metrics"]
                    all_gl_mean[s] = d["gate_logit_mean"]
                    all_gl_std[s] = d["gate_logit_std"]
                    all_lp[s] = d["next_logprob"]
                    all_ent[s] = d["next_entropy"]
                tmp_p.unlink(missing_ok=True)
                loaded += 1

        assert loaded == n_real, f"Merged {loaded} != {n_real}"
        out_local = local_shard_dir / "attn_gates_v1.npz"
        np.savez_compressed(
            out_local,
            trace_indices=np.asarray(ordered_indices, dtype=np.int32),
            attn_metrics=all_attn,
            gate_logit_mean=all_gl_mean,
            gate_logit_std=all_gl_std,
            next_logprob=all_lp,
            next_entropy=all_ent,
        )
        _write_s3_bytes(f"{out_prefix}/attn_gates_v1.npz", out_local.read_bytes())
        print(f"[gatesft:{args.ckpt_label}] Uploaded {out_prefix}/attn_gates_v1.npz ({out_local.stat().st_size / 1e6:.1f} MB)", flush=True)
        out_local.unlink(missing_ok=True)

        meta = {
            "ckpt_label": args.ckpt_label,
            "n_traces": n_real,
            "model_source_uri": args.model_source_uri,
            "traces_s3": args.traces_s3,
            "out_prefix": out_prefix,
            "window_names": list(WINDOW_NAMES),
            "attn_metric_names": list(ATTN_METRIC_NAMES),
            "num_layers": n_l,
            "num_heads": n_h,
            "sliding_window": int(hf_config.sliding_window),
            "global_every": int(getattr(hf_config, "global_every", 4)),
            "elapsed_sec": round(time.monotonic() - t0, 1),
            "traces": [meta_by_idx[tidx] for tidx in ordered_indices],
        }
        meta_bytes = json.dumps(meta, indent=2, ensure_ascii=False).encode("utf-8")
        _write_s3_bytes(f"{out_prefix}/meta.json", meta_bytes)
        out_dir = os.environ.get("IRIS_OUTPUT_DIR")
        if out_dir:
            Path(out_dir).mkdir(parents=True, exist_ok=True)
            (Path(out_dir) / f"{args.ckpt_label}_meta.json").write_bytes(meta_bytes)
        print(f"[gatesft:{args.ckpt_label}] COMPLETE in {time.monotonic() - t0:.1f}s -> {out_prefix}", flush=True)

    dist.barrier()
    mpu.destroy_model_parallel()
    dist.destroy_process_group()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
