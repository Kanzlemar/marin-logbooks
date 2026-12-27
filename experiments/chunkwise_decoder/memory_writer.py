# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Adapt Marin's memory for the next chunk with causal or block-causal attention."""

import argparse
import os
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import torch
import torch.distributed as dist
from rigging.filesystem.storage_path import StoragePath
from torch import Tensor, nn
from torch.nn.parallel import DistributedDataParallel
from transformers import AutoTokenizer, DynamicCache, LlamaForCausalLM, LlamaModel, Qwen3ForCausalLM

from experiments.chunkwise_decoder.retrofit import (
    DECODER,
    DECODER_REVISION,
    MEMORY_ROWS,
    PREFIX,
    TEACHER,
    TEACHER_REVISION,
    LocalDecoder,
    chunk_inputs,
    exact_retrieval,
    log,
    mixed_distillation_loss,
    nll,
    retrieval_prompts,
    teacher_states,
    update_indices,
)
from experiments.chunkwise_decoder.retrofit_data import CONTEXT

INTERVAL = 64
TRAINABLE_LAYERS = 2
BATCH = 2
SEED = 812
WRITER_LR = 3e-6
READER_LR = 1e-5
VALID_WINDOWS = 128


class MemoryWriter(nn.Module):
    """Reuse Marin's embeddings and frozen lower layers, with a trainable tail."""

    def __init__(self, backbone: LlamaModel, attention: str, interval: int = INTERVAL, layers: int = TRAINABLE_LAYERS):
        super().__init__()
        self.attention = attention
        self.interval = interval
        self.first_trainable = len(backbone.layers) - layers
        self.tail = deepcopy(backbone.layers[self.first_trainable :])
        self.tail.requires_grad_(False)
        for module in self.tail.modules():
            if isinstance(module, nn.Linear):
                module.float().requires_grad_(True)

    def forward(self, backbone: LlamaModel, tokens: Tensor, cache: DynamicCache | None = None) -> Tensor:
        """Process completed chunks, with optional KV reuse across calls."""
        start = 0 if cache is None else cache.get_seq_length()
        end = start + tokens.shape[1]
        if tokens.shape[1] == 0 or start % self.interval or end % self.interval:
            raise ValueError("Memory writer inputs must contain only complete chunks")
        positions = torch.arange(start, end, device=tokens.device)
        keys = torch.arange(end, device=tokens.device)
        if self.attention == "block":
            visible = keys // self.interval <= positions[:, None] // self.interval
        else:
            visible = keys <= positions[:, None]
        mask = visible[None, None]
        with torch.no_grad():
            hidden = backbone.embed_tokens(tokens)
            rotary = backbone.rotary_emb(hidden, position_ids=positions[None])
            for index in range(self.first_trainable):
                hidden = backbone.layers[index](
                    hidden, attention_mask=mask, position_embeddings=rotary, past_key_values=cache
                )
        for layer in self.tail:
            hidden = layer(hidden, attention_mask=mask, position_embeddings=rotary, past_key_values=cache)
        return backbone.norm(hidden)


class WriterRetrofit(nn.Module):
    """Predict tokens from one completed-prefix memory bank per local chunk."""

    def __init__(self, writer: MemoryWriter, local: LocalDecoder):
        super().__init__()
        self.writer = writer
        self.local = local

    def forward(self, backbone: LlamaModel, tokens: Tensor) -> Tensor:
        hidden = self.writer(backbone, tokens[:, :-INTERVAL])
        inputs, memory = chunk_inputs(tokens, hidden, INTERVAL)
        return self.local(inputs, memory=memory)


@torch.no_grad()
def decode(
    backbone: LlamaModel, model: WriterRetrofit, prompt: Tensor, count: int, forced: Tensor | None = None
) -> tuple[Tensor, Tensor]:
    """Decode with real token feedback and refresh only after completing a chunk."""
    aligned = prompt.shape[1] // INTERVAL * INTERVAL
    if aligned < PREFIX:
        raise ValueError(f"Decode requires a prefix of at least {PREFIX} tokens")
    writer_cache = DynamicCache(config=backbone.config)
    memory = model.writer(backbone, prompt[:, :aligned], writer_cache)[:, -MEMORY_ROWS:]
    memory_kv = model.local.project(memory)
    local_cache = DynamicCache(config=model.local.base.config)
    partial = prompt[:, aligned:]
    if partial.shape[1]:
        model.local(prompt[:, aligned - 1 : -1], memory_kv, local_cache)
    token = prompt[:, -1:]
    pending = list(partial.split(1, dim=1)) if partial.shape[1] else []
    emitted, all_logits = [], []
    for index in range(count):
        if len(pending) == INTERVAL:
            updated = model.writer(backbone, torch.cat(pending, dim=1), writer_cache)
            memory = torch.cat((memory, updated), dim=1)[:, -MEMORY_ROWS:]
            memory_kv = model.local.project(memory)
            local_cache = DynamicCache(config=model.local.base.config)
            pending.clear()
        logits = model.local(token, memory_kv, local_cache)
        token = logits.argmax(dim=-1) if forced is None else forced[:, index : index + 1]
        all_logits.append(logits)
        pending.append(token)
        emitted.append(token)
    return torch.cat(emitted, dim=1), torch.cat(all_logits, dim=1)


@torch.no_grad()
def inspect_decode(
    teacher: LlamaForCausalLM, trial: WriterRetrofit, valid: Tensor, tokenizer, retrieval, step: int
) -> None:
    tokens = valid[:1, : PREFIX + 2 * INTERVAL].to(teacher.device, torch.long)
    partial = PREFIX + 7
    with torch.autocast("cuda", torch.bfloat16):
        parallel = trial(teacher.model, tokens).flatten(0, 1)[7:].float()
        _, cached = decode(teacher.model, trial, tokens[:, :partial], tokens.shape[1] - partial, tokens[:, partial:])
        prompts, answers = retrieval
        generated, _ = decode(teacher.model, trial, prompts, 8)
    difference = (cached[0].float() - parallel).abs()
    error = float(difference.square().mean().sqrt())
    if error >= 0.10:
        raise ValueError(f"Cached logits RMS error {error:.4f}")
    log("cached_parity", arm=trial.writer.attention, step=step, rms_error=error, max_error=float(difference.max()))
    log("retrieval", arm=trial.writer.attention, step=step, **exact_retrieval(tokenizer, generated, answers))


@torch.no_grad()
def evaluate(teacher: LlamaForCausalLM, trial: WriterRetrofit, valid: Tensor) -> dict:
    sums = torch.zeros((3, INTERVAL), dtype=torch.float64, device=teacher.device)
    for batch in valid.split(BATCH):
        tokens = batch.to(teacher.device, torch.long)
        targets = tokens[:, PREFIX:]
        with torch.autocast("cuda", torch.bfloat16):
            dense = teacher_states(teacher, tokens)[1]
            student = trial(teacher.model, tokens)
            inputs = tokens[:, PREFIX - 1 : -1].reshape(-1, INTERVAL)
            unconditioned = trial.local(inputs)
            for index, logits in enumerate((dense, student, unconditioned)):
                sums[index] += nll(logits, targets).reshape(-1, INTERVAL).sum(0, dtype=torch.float64)
    means = sums / (len(valid) * (valid.shape[1] - PREFIX) // INTERVAL)
    return dict(zip(("teacher_nll", "student_nll", "memory_removed_nll"), means.cpu().tolist(), strict=True))


def train_arm(
    arm: str,
    teacher: LlamaForCausalLM,
    train: Tensor,
    valid: Tensor,
    tokenizer,
    retrieval,
    args: argparse.Namespace,
    rank: int,
    world_size: int,
) -> None:
    local_base = Qwen3ForCausalLM.from_pretrained(
        DECODER, revision=DECODER_REVISION, dtype=torch.float32, attn_implementation="sdpa"
    ).to(teacher.device)
    local = LocalDecoder(local_base, teacher.config.hidden_size)
    local.load_state_dict(torch.load(args.initialize_local, map_location="cpu", weights_only=True, mmap=True))
    local.base.requires_grad_(False)
    writer = MemoryWriter(teacher.model, arm)
    trial = WriterRetrofit(writer, local)
    if rank == 0:
        log(
            "arm_setup",
            arm=arm,
            trainable_trunk=sum(p.numel() for p in writer.parameters() if p.requires_grad),
            trainable_cross=sum(p.numel() for p in local.cross.parameters()),
        )
        trial.eval()
        baseline = evaluate(teacher, trial, valid)
        log("eval", arm=arm, step=0, tokens=0, **baseline)
        if arm == "causal" and abs(float(np.mean(baseline["student_nll"])) - 2.931875959746573) > 0.003:
            raise ValueError("The causal control must reproduce the 1B checkpoint on the original holdout")
        inspect_decode(teacher, trial, valid, tokenizer, retrieval, step=0)
    trial.train()
    wrapped: nn.Module = trial
    if world_size > 1:
        wrapped = DistributedDataParallel(
            trial, device_ids=[teacher.device], forward_sync_buffers=False, gradient_as_bucket_view=True
        )
    optimizer = torch.optim.AdamW(
        [
            {"params": [p for p in writer.parameters() if p.requires_grad], "peak_lr": WRITER_LR},
            {"params": local.cross.parameters(), "peak_lr": READER_LR},
        ],
        lr=WRITER_LR,
        weight_decay=0.01,
        fused=True,
    )
    batches = update_indices(len(train), args.steps, BATCH, world_size, SEED, "without-replacement")
    targets_per_step = BATCH * world_size * (CONTEXT - PREFIX)
    elapsed = 0.0
    for step, indices in enumerate(batches[:, rank], start=1):
        tokens = train[indices].to(teacher.device, torch.long)
        started = perf_counter()
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast("cuda", torch.bfloat16):
            dense = teacher_states(teacher, tokens)[1]
            student = wrapped(teacher.model, tokens)
        loss, target_loss = mixed_distillation_loss(student, dense, tokens[:, PREFIX:])
        loss.backward()
        torch.nn.utils.clip_grad_norm_(trial.parameters(), 1.0)
        for group in optimizer.param_groups:
            group["lr"] = group["peak_lr"] * min(1.0, step / 32)
        optimizer.step()
        torch.cuda.synchronize()
        elapsed += perf_counter() - started
        if rank == 0 and (step == 1 or step % 256 == 0 or step == args.steps):
            log(
                "train",
                arm=arm,
                step=step,
                tokens=step * targets_per_step,
                seconds=elapsed,
                loss=float(loss.detach()),
                nll=float(target_loss.detach()),
            )
        del student, dense, loss, target_loss
        if step in {*args.eval_steps, args.steps}:
            if rank == 0:
                trial.eval()
                log("eval", arm=arm, step=step, tokens=step * targets_per_step, **evaluate(teacher, trial, valid))
                trial.train()
            if world_size > 1:
                dist.barrier()
    del wrapped, optimizer
    if rank == 0:
        trial.eval()
        inspect_decode(teacher, trial, valid, tokenizer, retrieval, step=args.steps)
        with TemporaryDirectory() as directory:
            path = Path(directory) / f"{arm}.pt"
            torch.save({"writer": writer.state_dict(), "cross_attention": local.cross.state_dict()}, path)
            destination = StoragePath(f"{args.checkpoint_dir.rstrip('/')}/{path.name}")
            destination.upload_from(str(path))
            log("checkpoint", arm=arm, path=str(destination), bytes=path.stat().st_size)
    if world_size > 1:
        dist.barrier()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, required=True)
    parser.add_argument("--eval-steps", type=int, nargs="+", required=True)
    parser.add_argument("--data-dir", type=Path, required=True, help="Directory containing the staged NumPy pools")
    parser.add_argument("--initialize-local", type=Path, required=True)
    parser.add_argument("--checkpoint-dir", required=True)
    args = parser.parse_args()
    world_size = int(os.environ.get("WORLD_SIZE", 1))
    rank = int(os.environ.get("RANK", 0))
    train_count = args.steps * BATCH * world_size
    paths = (args.data_dir / "train.npy", args.data_dir / "validation.npy")
    arrays = tuple(np.load(path, allow_pickle=False, mmap_mode="c") for path in paths)
    for path, array, expected in zip(paths, arrays, (train_count, VALID_WINDOWS), strict=True):
        if array.shape != (expected, CONTEXT) or array.dtype != np.int32:
            raise ValueError(
                f"{path} has shape {array.shape} and dtype {array.dtype}, expected int32[{expected}, {CONTEXT}]"
            )
    train, valid = map(torch.from_numpy, arrays)

    device = torch.device("cuda", int(os.environ.get("LOCAL_RANK", 0)))
    torch.cuda.set_device(device)
    torch.manual_seed(SEED)
    torch.set_float32_matmul_precision("high")
    if world_size > 1:
        dist.init_process_group("nccl", device_id=device)
    teacher = (
        LlamaForCausalLM.from_pretrained(
            TEACHER, revision=TEACHER_REVISION, dtype=torch.bfloat16, attn_implementation="sdpa"
        )
        .to(device)
        .eval()
    )
    teacher.requires_grad_(False)
    tokenizer = AutoTokenizer.from_pretrained(TEACHER, revision=TEACHER_REVISION)
    retrieval = retrieval_prompts(tokenizer, valid, device) if rank == 0 else None
    if rank == 0:
        log(
            "setup",
            world_size=world_size,
            steps=args.steps,
            interval=INTERVAL,
            batch=BATCH,
            seed=SEED,
            train_windows=len(train),
            validation_windows=len(valid),
            teacher=TEACHER_REVISION,
            decoder=DECODER_REVISION,
            writer_lr=WRITER_LR,
            reader_lr=READER_LR,
        )
    for arm in ("block", "causal"):
        train_arm(arm, teacher, train, valid, tokenizer, retrieval, args, rank, world_size)
        torch.cuda.empty_cache()
    if rank == 0:
        log("complete")
    if world_size > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
