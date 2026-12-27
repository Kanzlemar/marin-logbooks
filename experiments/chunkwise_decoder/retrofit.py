# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Distill a chunkwise decoder from a frozen Marin 8B checkpoint."""

import argparse
import json
import os
from copy import copy
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from typing import Literal

import numpy as np
import torch
import torch.distributed as dist
from rigging.filesystem.storage_path import StoragePath
from torch import Tensor, nn
from torch.nn import functional as F
from torch.nn.parallel import DistributedDataParallel
from transformers import AutoTokenizer, DynamicCache, LlamaForCausalLM, Qwen3ForCausalLM

from experiments.chunkwise_decoder.retrofit_data import (
    CELLS,
    CONTEXT,
    MAX_DOCUMENTS,
    STORE,
    TRAIN_START,
    VALID_START,
    load_windows,
)

TEACHER = "marin-community/marin-8b-base"
TEACHER_REVISION = "24fdaa0897e5e9c821a7d1aad4ab87daaa37773c"
DECODER = "marin-community/delphi-3e20-998Mparams-49.8Btokens"
DECODER_REVISION = "9b913fac63d36a80424949775c63c728ac8fa9fc"
MEMORY_ROWS = 128
PREFIX = 128
CROSS_KV_HEADS = 4
MemoryKV = tuple[Tensor, Tensor]
MemoryRotation = tuple[Tensor, Tensor]


def rotate_memory_heads(heads: Tensor, rotation: MemoryRotation) -> Tensor:
    """Rotate half of each head, leaving the other channels content-only."""
    cos, sin = rotation
    width = 2 * cos.shape[-1]
    even, odd = heads[..., :width].unflatten(-1, (-1, 2)).unbind(-1)
    cos, sin = cos.to(heads.dtype), sin.to(heads.dtype)
    rotated = torch.stack((even * cos - odd * sin, even * sin + odd * cos), dim=-1).flatten(-2)
    return torch.cat((rotated, heads[..., width:]), dim=-1)


class CrossAttention(nn.Module):
    """Read fixed per-layer key/value projections of the completed-prefix memory."""

    def __init__(self, decoder_width: int, memory_width: int, num_heads: int, head_dim: int, eps: float):
        super().__init__()
        self.head_dim = head_dim
        self.norm = nn.RMSNorm(decoder_width, eps=eps)
        self.query = nn.Linear(decoder_width, num_heads * head_dim, bias=False)
        self.memory_kv = nn.Linear(memory_width, 2 * CROSS_KV_HEADS * head_dim, bias=False)
        self.output = nn.Linear(num_heads * head_dim, decoder_width, bias=False)
        nn.init.zeros_(self.output.weight)

    def _heads(self, x: Tensor) -> Tensor:
        return x.unflatten(-1, (-1, self.head_dim)).transpose(1, 2)

    def project(self, memory: Tensor, rotation: MemoryRotation | None = None) -> MemoryKV:
        key, value = (self._heads(x) for x in self.memory_kv(memory).chunk(2, dim=-1))
        if rotation is not None:
            key = rotate_memory_heads(key, rotation)
        return key, value

    def forward(self, hidden: Tensor, memory_kv: MemoryKV, rotation: MemoryRotation | None = None) -> Tensor:
        key, value = memory_kv
        query = self._heads(self.query(self.norm(hidden)))
        if rotation is not None:
            query = rotate_memory_heads(query, rotation)
        result = F.scaled_dot_product_attention(query, key, value, enable_gqa=True)
        return hidden + self.output(result.transpose(1, 2).flatten(-2))


class LocalDecoder(nn.Module):
    """Keep Delphi's layers and insert cross-attention after each layer."""

    def __init__(self, base: Qwen3ForCausalLM, memory_width: int, *, cross_rope: bool = False):
        super().__init__()
        self.base = base
        config = base.config
        self.register_buffer(
            "memory_frequency_index",
            torch.arange(config.head_dim // 4, device=base.device) if cross_rope else None,
            persistent=False,
        )
        self.cross = nn.ModuleList(
            CrossAttention(
                config.hidden_size,
                memory_width,
                config.num_attention_heads,
                config.head_dim,
                config.rms_norm_eps,
            )
            for _ in range(config.num_hidden_layers)
        )
        self.cross.to(device=base.device, dtype=base.dtype)

    def _memory_rotation(self, offset: int, length: int) -> MemoryRotation | None:
        index = self.memory_frequency_index
        if index is None:
            return None
        positions = torch.arange(offset, offset + length, device=index.device, dtype=torch.float32)
        frequency = 10_000 ** (-index.float() / index.numel())
        angles = positions[:, None] * frequency
        return angles.cos(), angles.sin()

    def project(self, memory: Tensor) -> tuple[MemoryKV, ...]:
        rows = memory.shape[-2]
        # Use the same boundary-relative coordinates for all chunks.
        rotation = self._memory_rotation(-rows, rows)
        return tuple(layer.project(memory, rotation) for layer in self.cross)

    def forward(
        self,
        inputs: Tensor,
        memory_kv: tuple[MemoryKV, ...] | None = None,
        cache: DynamicCache | None = None,
        *,
        memory: Tensor | None = None,
        attention_mask: Tensor | None = None,
        memory_chunk_size: int | None = None,
        memory_offset: int = 0,
    ) -> Tensor:
        if memory is not None:
            memory_kv = self.project(memory)
        hidden = self._decode_hidden(
            inputs,
            memory_kv,
            cache,
            attention_mask=attention_mask,
            memory_chunk_size=memory_chunk_size,
            memory_offset=memory_offset,
        )
        return self.base.lm_head(self.base.model.norm(hidden))

    def prime_cache(self, inputs: Tensor, memory_kv: tuple[MemoryKV, ...], cache: DynamicCache) -> None:
        """Advance the local cache when another model supplies the output token."""
        self._decode_hidden(inputs, memory_kv, cache)

    def _decode_hidden(
        self,
        inputs: Tensor,
        memory_kv: tuple[MemoryKV, ...] | None,
        cache: DynamicCache | None,
        *,
        attention_mask: Tensor | None = None,
        memory_chunk_size: int | None = None,
        memory_offset: int = 0,
    ) -> Tensor:
        model = self.base.model
        start = 0 if cache is None else cache.get_seq_length()
        positions = (start + torch.arange(inputs.shape[1], device=inputs.device)).unsqueeze(0)
        hidden = model.embed_tokens(inputs)
        rotary = model.rotary_emb(hidden, positions)
        memory_rotation = (
            None if memory_kv is None else self._memory_rotation(memory_offset, memory_chunk_size or inputs.shape[1])
        )
        for index, layer in enumerate(model.layers):
            hidden = layer(
                hidden,
                position_ids=positions,
                position_embeddings=rotary,
                past_key_values=cache,
                attention_mask=attention_mask,
            )
            if memory_kv is not None:
                queries = hidden if memory_chunk_size is None else hidden.reshape(-1, memory_chunk_size, hidden.size(-1))
                hidden = self.cross[index](queries, memory_kv[index], memory_rotation).reshape_as(hidden)
        return hidden


def chunk_inputs(tokens: Tensor, teacher_hidden: Tensor, interval: int, prefix: int = PREFIX) -> tuple[Tensor, Tensor]:
    """For each chunk, expose only teacher states for tokens known at its boundary."""
    starts = torch.arange(prefix, tokens.shape[1], interval, device=tokens.device)
    prior = starts[:, None] - MEMORY_ROWS + torch.arange(MEMORY_ROWS, device=tokens.device)
    memory = teacher_hidden[:, prior, :].flatten(0, 1)
    local_inputs = tokens[:, prefix - 1 : -1].reshape(-1, interval)
    return local_inputs, memory


def decoder_inputs(
    tokens: Tensor, teacher_hidden: Tensor, interval: int, prefix: int, decoder_window: int | None
) -> tuple[Tensor, Tensor, Tensor | None]:
    """Build local inputs with either chunk resets or a rolling causal mask."""
    inputs, memory = chunk_inputs(tokens, teacher_hidden, interval, prefix)
    if decoder_window is None:
        return inputs, memory, None
    inputs = inputs.reshape(tokens.shape[0], -1)
    positions = torch.arange(inputs.shape[1], device=inputs.device)
    distance = positions[:, None] - positions[None, :]
    mask = ((distance >= 0) & (distance < decoder_window))[None, None]
    return inputs, memory, mask


def decoder_cache(local: LocalDecoder, decoder_window: int | None) -> DynamicCache:
    """Retain absolute positions while bounding cached self-attention keys."""
    config = local.base.config
    if decoder_window is not None:
        config = copy(config)
        config.sliding_window = decoder_window
        config.layer_types = ["sliding_attention"] * config.num_hidden_layers
    return DynamicCache(config=config)


def log(event: str, **metrics: object) -> None:
    print(json.dumps({"event": event, **metrics}), flush=True)


@torch.no_grad()
def teacher_states(teacher: LlamaForCausalLM, tokens: Tensor, prefix: int = PREFIX) -> tuple[Tensor, Tensor]:
    hidden = teacher.model(tokens[:, :-1], use_cache=False).last_hidden_state
    return hidden, teacher.lm_head(hidden[:, prefix - 1 :])


def nll(logits: Tensor, targets: Tensor) -> Tensor:
    return F.cross_entropy(logits.reshape(-1, logits.shape[-1]).float(), targets.reshape(-1), reduction="none")


@torch.no_grad()
def evaluate(
    teacher: LlamaForCausalLM,
    local: LocalDecoder,
    valid: Tensor,
    interval: int,
    batch_size: int,
    *,
    prefix: int = PREFIX,
    decoder_window: int | None = None,
) -> dict:
    chunks = (valid.shape[1] - prefix) // interval
    losses = torch.zeros((3, chunks, interval), device=teacher.device, dtype=torch.float64)
    for batch in valid.split(batch_size):
        tokens = batch.to(teacher.device, torch.long)
        with torch.autocast("cuda", torch.bfloat16):
            hidden, dense = teacher_states(teacher, tokens, prefix)
            inputs, memory, mask = decoder_inputs(tokens, hidden, interval, prefix, decoder_window)
            targets = tokens[:, prefix:]
            student = local(
                inputs, memory=memory, attention_mask=mask, memory_chunk_size=interval if mask is not None else None
            )
            ablated = local(inputs, attention_mask=mask)
            for index, logits in enumerate((dense, student, ablated)):
                losses[index] += nll(logits, targets).reshape(len(tokens), chunks, interval).sum(0, dtype=torch.float64)
    by_chunk = losses.cpu().numpy() / len(valid)
    names = ("teacher_nll", "student_nll", "memory_removed_nll")
    scores: dict[str, list[float] | float] = dict(zip(names, by_chunk.mean(axis=1).tolist(), strict=True))
    if chunks > 1:
        teacher, student, _ = by_chunk[:, 1:].mean(axis=1)
        scores.update(
            opening_chunk_student_nll=float(by_chunk[1, 0].mean()),
            later_chunk_student_nll=float(student.mean()),
            later_chunk_first_token_nll=float(student[0]),
            later_chunk_first_eight_nll=float(student[:8].mean()),
            later_chunk_next_seven_nll=float(student[1:8].mean()),
            later_chunk_handoff_nll=float((teacher[0] + student[1:].sum()) / interval),
            later_chunk_handoff_first_eight_nll=float((teacher[0] + student[1:8].sum()) / 8),
        )
    return scores


@torch.no_grad()
def generate(
    teacher: LlamaForCausalLM,
    local: LocalDecoder | None,
    prompt: Tensor,
    output_tokens: int,
    interval: int,
    *,
    boundary_source: Literal["decoder", "trunk"] = "decoder",
    decoder_window: int | None = None,
) -> tuple[Tensor, dict]:
    """Generate greedily and advance the trunk from the actual generated tokens."""
    trunk = teacher.model(prompt, use_cache=True)
    trunk_cache = trunk.past_key_values
    memory = trunk.last_hidden_state[:, -MEMORY_ROWS:]
    token = prompt[:, -1:]
    emitted = []
    times = []
    refresh_times = []
    with torch.autocast("cuda", torch.bfloat16):
        if local is not None:
            memory_kv = local.project(memory)
            local_cache = decoder_cache(local, decoder_window)
        torch.cuda.synchronize()
        for offset in range(output_tokens):
            started = perf_counter()
            if local is None:
                if offset:
                    trunk = teacher.model(token, past_key_values=trunk_cache, use_cache=True)
                logits = teacher.lm_head(trunk.last_hidden_state[:, -1:])
            else:
                if offset and offset % interval == 0:
                    new = torch.cat(emitted[-interval:], dim=1)
                    trunk = teacher.model(new, past_key_values=trunk_cache, use_cache=True)
                    memory = torch.cat((memory, trunk.last_hidden_state), dim=1)[:, -MEMORY_ROWS:]
                    memory_kv = local.project(memory)
                    if decoder_window is None:
                        local_cache = decoder_cache(local, None)
                if boundary_source == "trunk" and offset % interval == 0:
                    local.prime_cache(token, memory_kv, local_cache)
                    logits = teacher.lm_head(trunk.last_hidden_state[:, -1:])
                else:
                    logits = local(token, memory_kv, local_cache, memory_offset=offset % interval)
            token = logits.argmax(dim=-1)
            emitted.append(token)
            torch.cuda.synchronize()
            duration = perf_counter() - started
            times.append(duration)
            if local is not None and offset and offset % interval == 0:
                refresh_times.append(duration)
    return torch.cat(emitted, dim=1), {
        "batch": len(prompt),
        "tokens_per_second": len(prompt) * output_tokens / sum(times),
        "p99_ms": float(np.percentile(times, 99) * 1000),
        "refresh_p95_ms": float(np.percentile(refresh_times, 95) * 1000) if refresh_times else None,
    }


@torch.no_grad()
def rollout_metrics(
    teacher: LlamaForCausalLM,
    local: LocalDecoder | None,
    prompt: Tensor,
    interval: int,
    *,
    boundary_source: Literal["decoder", "trunk"] = "decoder",
    decoder_window: int | None = None,
    output_tokens: int = 256,
) -> dict:
    generated, metrics = generate(
        teacher, local, prompt, output_tokens, interval, boundary_source=boundary_source, decoder_window=decoder_window
    )
    combined = torch.cat((prompt, generated), dim=1)
    hidden = teacher.model(combined[:, :-1], use_cache=False).last_hidden_state
    logits = teacher.lm_head(hidden[:, prompt.shape[1] - 1 :])
    metrics["teacher_nll_on_rollout"] = float(nll(logits, generated).mean())
    rows = generated.cpu().tolist()
    metrics["distinct_4gram_fraction"] = float(
        np.mean([len(set(zip(row, row[1:], row[2:], row[3:], strict=False))) / (len(row) - 3) for row in rows])
    )
    return metrics


def retrieval_prompts(tokenizer, valid: Tensor, device: torch.device) -> tuple[Tensor, list[str]]:
    """Place a copy cue several hundred tokens before the corresponding query."""
    rng = np.random.default_rng(17)
    answers = [str(key) for key in rng.choice(np.arange(10000, 99999), 16, replace=False)]
    question = "\n\nQuestion: What is the archive access code?\nAnswer: The archive access code is"
    suffix = tokenizer.encode(question, add_special_tokens=False)
    prompts = []
    for filler, answer in zip(valid[:16].tolist(), answers, strict=True):
        cue = f"Archive record: The archive access code is {answer}.\n\n"
        prefix = tokenizer.encode(cue, add_special_tokens=False)
        prompts.append(prefix + filler[: 512 - len(prefix) - len(suffix)] + suffix)
    return torch.tensor(prompts, device=device), answers


def ordered_memory_prompts(tokenizer, valid: Tensor) -> tuple[Tensor, Tensor]:
    """Swap two code records inside the same 128-row bank for each prompt pair."""
    length, pairs = 512, 32
    rng = np.random.default_rng(29)
    codes = rng.choice(np.arange(100, 1000), 2 * pairs, replace=False).reshape(pairs, 2)
    question = "\n\nQuestion: What is the most recent archive access code?\nAnswer: The most recent code is "

    def encode(text: str) -> list[int]:
        return tokenizer.encode(text, add_special_tokens=False)

    suffix = encode(question)
    end = length - len(suffix)
    prompts, choices = [], []
    for filler, (a, b) in zip(valid[:pairs].tolist(), codes, strict=True):
        early, late = int(rng.integers(389, 405)), int(rng.integers(443, 460))
        for older, newer in ((a, b), (b, a)):
            first = encode(f"\n\nArchive record: The archive access code is {older}.\n\n")
            second = encode(f"\n\nArchive record: The archive access code is {newer}.\n\n")
            older_id, newer_id = encode(str(older)), encode(str(newer))
            if not (
                length - MEMORY_ROWS <= early < early + len(first) <= late
                and late + len(second) <= end
                and len(older_id) == len(newer_id) == 1
                and encode(question + str(newer)) == suffix + newer_id
            ):
                raise ValueError("The cue, tokenizer, or prompt does not fit the paired recency probe")
            prompts.append(
                filler[:early]
                + first
                + filler[early + len(first) : late]
                + second
                + filler[late + len(second) : end]
                + suffix
            )
            choices.append(newer_id + older_id)
    return torch.tensor(prompts), torch.tensor(choices)


@torch.no_grad()
def ordered_memory_score(
    teacher: LlamaForCausalLM,
    local: LocalDecoder,
    probes: tuple[Tensor, Tensor],
    batch_size: int,
) -> dict:
    """Score the decoder directly at the boundary, before any writer-head handoff."""
    prompts, choices = probes
    margins: dict[str, list[Tensor]] = {"reader": [], "dense": [], "memory_removed": []}
    exact: dict[str, list[Tensor]] = {name: [] for name in margins}
    for tokens, answers in zip(prompts.split(batch_size), choices.split(batch_size), strict=True):
        tokens, answers = tokens.to(teacher.device), answers.to(teacher.device)
        with torch.autocast("cuda", torch.bfloat16):
            hidden = teacher.model(tokens, use_cache=False).last_hidden_state
            scores = {
                "reader": local(tokens[:, -1:], memory=hidden[:, -MEMORY_ROWS:]),
                "dense": teacher.lm_head(hidden[:, -1:]),
                "memory_removed": local(tokens[:, -1:]),
            }
        for name, logits in scores.items():
            logits = logits[:, 0].float()
            pair = logits.gather(-1, answers)
            margins[name].append((pair[:, 0] - pair[:, 1]).cpu())
            exact[name].append((logits.argmax(-1) == answers[:, 0]).cpu())
    results = {}
    for name in margins:
        margin = torch.cat(margins[name])
        wins = margin > 0
        results[name] = {
            "forced_choice_correct": int(wins.sum()),
            "forced_choice_ties": int((margin == 0).sum()),
            "both_swaps_correct": int(wins.reshape(-1, 2).all(dim=1).sum()),
            "mean_margin": float(margin.mean()),
            "top_token_correct": int(torch.cat(exact[name]).sum()),
            "margins": margin.tolist(),
        }
    return {"total": len(prompts), "pairs": len(prompts) // 2, **results}


def retrieval_score(
    teacher: LlamaForCausalLM,
    local: LocalDecoder | None,
    interval: int,
    tokenizer,
    prompts: Tensor,
    answers: list[str],
    *,
    boundary_source: Literal["decoder", "trunk"] = "decoder",
    decoder_window: int | None = None,
) -> dict:
    generated, _ = generate(
        teacher, local, prompts, 8, interval, boundary_source=boundary_source, decoder_window=decoder_window
    )
    return exact_retrieval(tokenizer, generated, answers)


def exact_retrieval(tokenizer, generated: Tensor, answers: list[str]) -> dict:
    """Check whether each continuation begins with its requested code."""
    text = tokenizer.batch_decode(generated.cpu().tolist(), skip_special_tokens=True)
    correct = []
    for continuation, answer in zip(text, answers, strict=True):
        start = continuation.lstrip()
        correct.append(start.startswith(answer) and not start[len(answer) : len(answer) + 1].isdigit())
    return {"correct": sum(correct), "total": len(correct), "correct_by_prompt": correct}


@torch.no_grad()
def check_cached_decode(
    teacher: LlamaForCausalLM,
    local: LocalDecoder,
    batch: Tensor,
    interval: int,
    *,
    prefix: int = PREFIX,
    decoder_window: int | None = None,
) -> None:
    """Compare parallel scoring and cached decode across a teacher refresh."""
    tokens = batch[:, : prefix + 2 * interval].to(teacher.device, torch.long)
    with torch.autocast("cuda", torch.bfloat16):
        hidden = teacher.model(tokens[:, :-1], use_cache=False).last_hidden_state
        inputs, memory, mask = decoder_inputs(tokens, hidden, interval, prefix, decoder_window)
        parallel = (
            local(inputs, memory=memory, attention_mask=mask, memory_chunk_size=interval if mask is not None else None)
            .reshape(len(batch), -1, local.base.config.vocab_size)
            .float()
        )
        inputs = inputs.reshape(len(batch), -1)
        trunk = teacher.model(tokens[:, :prefix], use_cache=True)
        rolling = trunk.last_hidden_state[:, -MEMORY_ROWS:]
        cache = decoder_cache(local, decoder_window)
        cached_logits = []
        for offset in range(0, inputs.shape[1], interval):
            if offset:
                completed = tokens[:, prefix + offset - interval : prefix + offset]
                trunk = teacher.model(completed, past_key_values=trunk.past_key_values, use_cache=True)
                rolling = torch.cat((rolling, trunk.last_hidden_state), dim=1)[:, -MEMORY_ROWS:]
                if decoder_window is None:
                    cache = decoder_cache(local, None)
            kv = local.project(rolling)
            cached_logits.extend(
                local(token, kv, cache, memory_offset=index)
                for index, token in enumerate(inputs[:, offset : offset + interval].split(1, dim=1))
            )
        difference = (torch.cat(cached_logits, dim=1).float() - parallel).abs()
        rms_error = float(difference.square().mean().sqrt())
        assert rms_error < 0.1, f"Cached logits RMS error {rms_error}"
        log(
            "cached_parity",
            interval=interval,
            decoder_window=decoder_window,
            rms_error=rms_error,
            max_error=float(difference.max()),
        )


def update_indices(pool_size: int, steps: int, batch_size: int, world_size: int, seed: int, sampling: str) -> Tensor:
    """Generate one shared sampling order and partition each step into rank-local batches."""
    generator = torch.Generator().manual_seed(seed)
    draws = steps * batch_size * world_size
    if sampling == "without-replacement":
        indices = torch.randperm(pool_size, generator=generator)[:draws]
    else:
        indices = torch.randint(pool_size, (draws,), generator=generator)
    return indices.reshape(steps, world_size, batch_size)


def distillation_loss(
    teacher: LlamaForCausalLM,
    decoder: nn.Module,
    tokens: Tensor,
    interval: int,
    *,
    prefix: int = PREFIX,
    decoder_window: int | None = None,
) -> tuple[Tensor, Tensor]:
    """Mix true-token cross-entropy with the frozen teacher's cross-entropy."""
    with torch.autocast("cuda", torch.bfloat16):
        hidden, teacher_logits = teacher_states(teacher, tokens, prefix)
        inputs, memory, mask = decoder_inputs(tokens, hidden, interval, prefix, decoder_window)
        student = decoder(
            inputs, memory=memory, attention_mask=mask, memory_chunk_size=interval if mask is not None else None
        )
    return mixed_distillation_loss(student, teacher_logits, tokens[:, prefix:])


def mixed_distillation_loss(student: Tensor, teacher_logits: Tensor, targets: Tensor) -> tuple[Tensor, Tensor]:
    """Return equal parts teacher and target cross-entropy, plus target NLL."""
    student = student.reshape(-1, student.shape[-1])
    targets = targets.reshape(-1)
    teacher_probs = teacher_logits.reshape_as(student).float().softmax(-1)
    log_probs = student.float().log_softmax(-1)
    target_loss = -log_probs.gather(1, targets[:, None]).mean()
    soft_loss = -(teacher_probs * log_probs).sum(-1).mean()
    return 0.5 * (target_loss + soft_loss), target_loss


def train_interval(
    teacher: LlamaForCausalLM,
    train: Tensor,
    valid: Tensor,
    interval: int,
    args: argparse.Namespace,
    tokenizer,
    retrieval: tuple[Tensor, list[str]],
    rank: int,
    world_size: int,
) -> None:
    torch.manual_seed(args.seed)
    prefix = max(PREFIX, interval)
    decoder_window = args.decoder_window
    base = Qwen3ForCausalLM.from_pretrained(
        DECODER, revision=DECODER_REVISION, dtype=torch.float32, attn_implementation="sdpa"
    ).to(teacher.device)
    local = LocalDecoder(base, teacher.config.hidden_size, cross_rope=args.cross_rope)
    if args.initialize_local:
        state = torch.load(args.initialize_local, map_location="cpu", weights_only=True, mmap=True)
        local.load_state_dict(state)
        del state
    probes = ordered_memory_prompts(tokenizer, valid) if rank == 0 and args.ordered_memory_probe else None
    if rank == 0:
        log("model_loaded", interval=interval, parameters=sum(p.numel() for p in local.parameters()))
        local.eval()
        check_cached_decode(teacher, local, valid[:1], interval, prefix=prefix, decoder_window=decoder_window)
        scores = evaluate(teacher, local, valid, interval, args.batch_size, prefix=prefix, decoder_window=decoder_window)
        log("eval", interval=interval, decoder_window=decoder_window, step=0, tokens=0, **scores)
        if probes is not None:
            log("ordered_memory", step=0, tokens=0, **ordered_memory_score(teacher, local, probes, args.batch_size))
    local.train()
    local.base.requires_grad_(args.cross_only_steps == 0)
    train_model: nn.Module = local
    if world_size > 1:
        train_model = DistributedDataParallel(
            local, device_ids=[teacher.device], forward_sync_buffers=False, gradient_as_bucket_view=True
        )
    optimizer = torch.optim.AdamW(
        [
            {"params": local.cross.parameters(), "peak_lr": args.learning_rate, "warm_start": 0},
            {"params": local.base.parameters(), "peak_lr": args.base_learning_rate, "warm_start": args.cross_only_steps},
        ],
        lr=args.learning_rate,
        weight_decay=0.01,
        fused=True,
    )
    batches = update_indices(len(train), args.steps, args.batch_size, world_size, args.seed, args.sampling)
    elapsed = 0.0
    targets_seen = 0
    for step, indices in enumerate(batches[:, rank], start=1):
        if args.cross_only_steps and step == args.cross_only_steps + 1:
            local.base.requires_grad_(True)
        tokens = train[indices].to(teacher.device, torch.long)
        started = perf_counter()
        optimizer.zero_grad(set_to_none=True)
        loss, target_loss = distillation_loss(
            teacher, train_model, tokens, interval, prefix=prefix, decoder_window=decoder_window
        )
        loss.backward()
        torch.nn.utils.clip_grad_norm_(local.parameters(), 1.0)
        for group in optimizer.param_groups:
            group["lr"] = group["peak_lr"] * min(1.0, max(0, step - group["warm_start"]) / 32)
        optimizer.step()
        torch.cuda.synchronize()
        elapsed += perf_counter() - started
        targets_seen += tokens.shape[0] * (tokens.shape[1] - prefix) * world_size
        if step == 1 or step % args.log_every == 0 or step in {args.cross_only_steps, args.steps}:
            losses = torch.stack((loss, target_loss)).detach()
            if world_size > 1:
                dist.reduce(losses, dst=0, op=dist.ReduceOp.AVG)
            if rank == 0:
                log(
                    "train",
                    interval=interval,
                    decoder_window=decoder_window,
                    step=step,
                    tokens=targets_seen,
                    seconds=elapsed,
                    base_learning_rate=optimizer.param_groups[1]["lr"],
                    loss=float(losses[0]),
                    nll=float(losses[1]),
                )
        del loss, target_loss
        if step in {*args.eval_steps, args.steps}:
            if rank == 0:
                local.eval()
                scores = evaluate(
                    teacher, local, valid, interval, args.batch_size, prefix=prefix, decoder_window=decoder_window
                )
                log("eval", interval=interval, decoder_window=decoder_window, step=step, tokens=targets_seen, **scores)
                if probes is not None:
                    log(
                        "ordered_memory",
                        step=step,
                        tokens=targets_seen,
                        **ordered_memory_score(teacher, local, probes, args.batch_size),
                    )
                if step != args.steps:
                    score = retrieval_score(
                        teacher,
                        local,
                        interval,
                        tokenizer,
                        *retrieval,
                        boundary_source=args.boundary_source,
                        decoder_window=decoder_window,
                    )
                    log("retrieval_probe", arm="chunked", interval=interval, step=step, **score)
                local.train()
            if world_size > 1:
                dist.barrier()
    if rank != 0:
        return
    del train_model
    local.eval()
    check_cached_decode(teacher, local, valid[:1], interval, prefix=prefix, decoder_window=decoder_window)
    del optimizer
    local.to(torch.bfloat16)
    torch.cuda.empty_cache()
    for batch_size in (1, 16):
        prompt = valid[:batch_size, :512].to(teacher.device, torch.long)
        metrics = rollout_metrics(
            teacher,
            local,
            prompt,
            interval,
            boundary_source=args.boundary_source,
            decoder_window=decoder_window,
            output_tokens=args.rollout_tokens,
        )
        log("rollout", arm="chunked", interval=interval, decoder_window=decoder_window, **metrics)
    retrieval_metrics = retrieval_score(
        teacher,
        local,
        interval,
        tokenizer,
        *retrieval,
        boundary_source=args.boundary_source,
        decoder_window=decoder_window,
    )
    log("retrieval", arm="chunked", interval=interval, **retrieval_metrics)
    if args.checkpoint_dir:
        with TemporaryDirectory() as directory:
            path = Path(directory) / f"decoder-{interval}.pt"
            torch.save(local.state_dict(), path)
            destination = StoragePath(f"{args.checkpoint_dir.rstrip('/')}/{path.name}")
            destination.upload_from(str(path))
            log("checkpoint", interval=interval, path=str(destination), bytes=path.stat().st_size)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=512)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--train-windows", type=int, default=4096)
    parser.add_argument("--valid-windows", type=int, default=32)
    parser.add_argument("--learning-rate", type=float, default=3e-5)
    parser.add_argument("--base-learning-rate", type=float)
    parser.add_argument("--cross-only-steps", type=int, default=0)
    parser.add_argument("--train-doc-limit", type=int, default=MAX_DOCUMENTS)
    parser.add_argument("--sampling", choices=("with-replacement", "without-replacement"), default="with-replacement")
    parser.add_argument("--eval-steps", type=int, nargs="+", default=(64, 256))
    parser.add_argument("--log-every", type=int, default=32)
    parser.add_argument("--checkpoint-dir")
    parser.add_argument("--staged-data-dir", type=Path)
    parser.add_argument("--initialize-local", type=Path)
    parser.add_argument("--seed", type=int, default=31)
    parser.add_argument("--intervals", nargs="+", type=int, choices=(32, 64, 256), default=(32, 64))
    parser.add_argument("--decoder-window", type=int, help="Retain this many local KV positions across refreshes")
    parser.add_argument("--boundary-source", choices=("decoder", "trunk"), default="decoder")
    parser.add_argument("--rollout-tokens", type=int, default=256)
    parser.add_argument("--cross-rope", action="store_true", help="Use partial RoPE in decoder memory cross-attention")
    parser.add_argument("--ordered-memory-probe", action="store_true", help="Evaluate the paired in-bank recency probe")
    args = parser.parse_args()
    world_size = int(os.environ.get("WORLD_SIZE", 1))
    rank = int(os.environ.get("RANK", 0))
    device = torch.device("cuda", int(os.environ.get("LOCAL_RANK", 0)))
    if world_size > 1 and (args.cross_only_steps or args.staged_data_dir is None):
        parser.error("Distributed continuation requires staged data and all decoder weights trainable from step one")
    if args.steps < 1 or args.batch_size < 1 or args.valid_windows < 16:
        parser.error("Use positive steps and batch size and at least 16 validation windows")
    if not 0 <= args.cross_only_steps < args.steps or args.log_every < 1:
        parser.error("Cross-only steps must be smaller than the run and logging interval must be positive")
    if args.sampling == "without-replacement" and args.train_windows < args.steps * args.batch_size * world_size:
        parser.error("Training pool must hold a distinct window for each draw")
    if args.decoder_window is not None and args.decoder_window < 2:
        parser.error("A rolling decoder window needs at least two positions")
    if args.ordered_memory_probe and args.valid_windows < 32:
        parser.error("The ordered-memory probe needs at least 32 validation windows")
    if args.rollout_tokens < 4:
        parser.error("Generate at least four tokens for the rollout diagnostic")
    if args.base_learning_rate is None:
        args.base_learning_rate = args.learning_rate
    torch.set_float32_matmul_precision("high")
    torch.cuda.set_device(device)
    if world_size > 1:
        dist.init_process_group("nccl", device_id=device)
    tokenizer = AutoTokenizer.from_pretrained(TEACHER, revision=TEACHER_REVISION)
    if args.staged_data_dir is None:
        arrays = load_windows(args.train_windows, args.valid_windows, args.train_doc_limit)
    else:
        arrays = tuple(
            np.load(args.staged_data_dir / f"{split}.npy", mmap_mode="c") for split in ("train", "validation")
        )
    train, valid = map(torch.from_numpy, arrays)
    if train.shape != (args.train_windows, CONTEXT) or valid.shape != (args.valid_windows, CONTEXT):
        raise ValueError(f"Unexpected data pool shapes {train.shape} and {valid.shape}")
    if rank == 0:
        log(
            "setup",
            teacher=TEACHER_REVISION,
            decoder=DECODER_REVISION,
            dataset=STORE,
            cells=CELLS,
            train_first_doc=TRAIN_START if args.staged_data_dir is None else None,
            valid_first_doc=VALID_START,
            device=torch.cuda.get_device_name(device),
            world_size=world_size,
            args=vars(args)
            | {"staged_data_dir": str(args.staged_data_dir), "initialize_local": str(args.initialize_local)},
        )
    teacher = (
        LlamaForCausalLM.from_pretrained(
            TEACHER, revision=TEACHER_REVISION, dtype=torch.bfloat16, attn_implementation="sdpa"
        )
        .to(device)
        .eval()
    )
    teacher.requires_grad_(False)
    retrieval = retrieval_prompts(tokenizer, valid, device)
    if rank == 0:
        log("teacher_loaded", parameters=sum(p.numel() for p in teacher.parameters()))
        for batch_size in (1, 16):
            prompt = valid[:batch_size, :512].to(device, torch.long)
            log("rollout", arm="flat", **rollout_metrics(teacher, None, prompt, 64))
        log("retrieval", arm="flat", **retrieval_score(teacher, None, 64, tokenizer, *retrieval))
    for interval in args.intervals:
        train_interval(teacher, train, valid, interval, args, tokenizer, retrieval, rank, world_size)
        torch.cuda.empty_cache()
        if world_size > 1:
            dist.barrier()
    if rank == 0:
        log("complete")
    if world_size > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
