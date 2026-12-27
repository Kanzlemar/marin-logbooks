# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Probe matched scratch models, then train at fixed time or fixed FLOPs."""

import argparse
import hashlib
import json
import math
import os
from contextlib import nullcontext
from dataclasses import asdict
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np
import torch
import torch.distributed as dist
from rigging.filesystem.s3_compat import configure_coreweave_s3
from rigging.filesystem.storage_path import StoragePath
from torch import Tensor
from torch.nn import functional as F
from torch.nn.parallel import DistributedDataParallel

from experiments.chunkwise_decoder.belay_checkpoint import Checkpoint
from experiments.chunkwise_decoder.belay_model import RUNGS, VARIANTS, BelayLM, shape_for, training_flops

VOCAB_SIZE = 16384
REPORT_INTERVAL_SECONDS = 60
CHECKPOINT_INTERVAL_SECONDS = 300


def load_data(path: Path, verify: bool) -> tuple[dict[str, np.ndarray], dict]:
    manifest = json.loads((path / "manifest.json").read_text())
    arrays = {}
    for name, config in manifest["files"].items():
        file = path / f"{name}.npy"
        if verify:
            with file.open("rb") as stream:
                if hashlib.file_digest(stream, "sha256").hexdigest() != config["sha256"]:
                    raise ValueError(f"SHA-256 mismatch for {file}")
        array = np.load(file, mmap_mode="r", allow_pickle=False)
        if array.shape != (config["rows"], manifest["sequence_length"]) or array.dtype != np.uint16:
            raise ValueError(f"Unexpected packed token array {file}: {array.shape}, {array.dtype}")
        arrays[name] = array
    if len(arrays) < 2 or "train" not in arrays:
        raise ValueError("The manifest must include train and at least one held-out domain")
    return arrays, manifest


def loss_by_token(logits: Tensor, tokens: Tensor) -> Tensor:
    logits = logits.flatten(0, 1).float()
    return F.cross_entropy(logits, tokens.flatten(), reduction="none").view_as(tokens)[:, 1:]


def batch_to_device(rows: np.ndarray, context: int, device: torch.device) -> Tensor:
    return torch.from_numpy(rows[:, :context].astype(np.int64)).to(device)


def sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


@torch.no_grad()
def check_causality(model: BelayLM, tokens: Tensor, vocab: int) -> float:
    cutoff = min(model.shape.span + 2, tokens.shape[1] - 2)
    changed = tokens.clone()
    changed[:, cutoff:] = (changed[:, cutoff:] + 1) % vocab
    with torch.autocast("cuda", torch.bfloat16, enabled=tokens.is_cuda):
        left = model(tokens)[:, : cutoff + 1]
        right = model(changed)[:, : cutoff + 1]
    error = float((left.float() - right.float()).abs().max())
    if error > 1e-4:
        raise ValueError(f"Future tokens changed logits through position {cutoff}: max error {error:g}")
    return error


@torch.no_grad()
def evaluate(
    model: BelayLM, domains: dict, args: argparse.Namespace, device: torch.device, rank: int, world: int
) -> dict:
    results = torch.zeros((len(domains), 5), dtype=torch.float64, device=device)
    early = torch.arange(1, args.context, device=device) % model.shape.span < 8
    model.eval()
    for index, values in enumerate(domains.values()):
        count = min(len(values), args.eval_rows)
        for start in range(rank * args.microbatch, count, world * args.microbatch):
            end = min(count, start + args.microbatch)
            tokens = batch_to_device(values[start:end], args.context, device)
            with torch.autocast("cuda", torch.bfloat16, enabled=tokens.is_cuda):
                logits, _, touched, _ = model(tokens, return_training_details=True)
                loss = loss_by_token(logits, tokens)
            results[index, 0] += loss.sum(dtype=torch.float64)
            results[index, 1] += loss.numel()
            results[index, 2] += (loss * early).sum(dtype=torch.float64)
            results[index, 3] += (end - start) * early.sum()
            results[index, 4] += (end - start) * touched
    if world > 1:
        dist.all_reduce(results)
    model.train()
    sums = results.cpu().numpy()
    by_domain = {name: float(result[0] / result[1]) for name, result in zip(domains, sums, strict=True)}
    metrics = {
        "paloma_macro_nll": float(np.mean(list(by_domain.values()))),
        "first_eight_macro_nll": float(np.mean(sums[:, 2] / sums[:, 3])),
        "paloma_domain_nll": by_domain,
        "paloma_targets": int(sums[:, 1].sum()),
    }
    if model.shape.routing != "none":
        metrics["mean_experts_touched_per_layer_and_block"] = float(
            sums[:, 4].sum() * (args.context - 1) / sums[:, 1].sum()
        )
    return metrics


def train_variant(
    variant: str, arrays: dict, args: argparse.Namespace, device: torch.device, rank: int, world: int
) -> None:
    shape = shape_for(variant, args.width)
    if args.context % shape.span or args.context < 2 * shape.span:
        raise ValueError(f"Context {args.context} must contain at least two whole blocks of {shape.span}")
    torch.manual_seed(args.seed)
    model = BelayLM(shape, args.vocab, args.eos, args.context).to(device)
    forward = DistributedDataParallel(model, device_ids=[device.index]) if world > 1 else model
    train = arrays["train"]
    domains = {name: array for name, array in arrays.items() if name != "train"}
    position_weights = None
    if shape.boundary_loss_weight != 1.0:
        early = torch.arange(1, args.context, device=device) % shape.span < 8
        weights = 1 + (shape.boundary_loss_weight - 1) * early.float()
        position_weights = weights / weights.mean()
    batch = world * args.microbatch * args.accumulation
    available_steps = len(train) // batch
    flops_per_step = batch * training_flops(shape, args.context, args.vocab)
    run_name = f"{variant}-d{args.width}-s{args.seed}"
    if rank == 0:
        args.output.mkdir(parents=True, exist_ok=True)
    checkpoint = restored = None
    evidence = []
    if args.checkpoint_uri:
        filename = f"{run_name}.checkpoint.pt"
        checkpoint = Checkpoint(
            StoragePath(f"{args.checkpoint_uri.rstrip('/')}/{filename}"), args.data.parent / filename
        )
        recipe = {
            **{
                name: getattr(args, name)
                for name in ("width", "seed", "context", "vocab", "eos", "lr", "flops", "steps")
            },
            "shape": asdict(shape),
            "variant": variant,
            "batch": batch,
            "world_size": world,
            "eval_fraction": list(args.eval_fraction),
            "train_fingerprint": args.train_fingerprint,
            "evaluation_fingerprint": args.evaluation_fingerprint,
        }
        if rank == 0:
            checkpoint.fetch()
        if world > 1:
            dist.barrier()
        restored = checkpoint.read(recipe)
        if world > 1:
            dist.barrier()
        if rank == 0 and restored is not None:
            checkpoint.local.unlink()

    def publish(row: dict) -> None:
        line = json.dumps(row, allow_nan=False)
        print(line, flush=True)
        with (args.output / f"{run_name}.jsonl").open("a") as stream:
            stream.write(line + "\n")

    def emit(event: str, **data) -> None:
        if rank == 0:
            row = {"event": event, "variant": variant, "width": args.width, "seed": args.seed, **data}
            if event in {"budget", "evaluation"}:
                evidence.append(row)
            publish(row)

    def optimizer() -> torch.optim.AdamW:
        return torch.optim.AdamW(
            model.parameters(), lr=args.lr, betas=(0.9, 0.95), weight_decay=0.1, fused=device.type == "cuda"
        )

    def update(opt: torch.optim.Optimizer, step: int, lr: float) -> Tensor:
        for group in opt.param_groups:
            group["lr"] = lr
        opt.zero_grad(set_to_none=True)
        total = torch.zeros((), device=device)
        for micro in range(args.accumulation):
            start = (step * batch) + (micro * world + rank) * args.microbatch
            tokens = batch_to_device(train[start : start + args.microbatch], args.context, device)
            accumulation_only = world > 1 and micro + 1 != args.accumulation
            with forward.no_sync() if accumulation_only else nullcontext():
                with torch.autocast("cuda", torch.bfloat16, enabled=tokens.is_cuda):
                    logits, balance, _, auxiliary = forward(tokens, return_training_details=True)
                    token_loss = loss_by_token(logits, tokens)
                    loss = token_loss.mean()
                    objective = loss if position_weights is None else (token_loss * position_weights).mean()
                    if shape.routing != "none":
                        objective = objective + 0.01 * balance
                    if shape.auxiliary_boundary_weight:
                        objective = objective + shape.auxiliary_boundary_weight * auxiliary
                (objective / args.accumulation).backward()
            total += loss.detach() / args.accumulation
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        return total

    def sync_for_timing() -> None:
        if world > 1:
            dist.barrier()
        sync(device)

    if args.audit and restored is None:
        sample = batch_to_device(train[:1], args.context, device)
        emit("causality", max_logit_difference=check_causality(model, sample, args.vocab))
    opt = optimizer()
    probe_seconds = []
    previous = 0
    elapsed = 0.0
    if restored is not None:
        model.load_state_dict(restored["model"])
        opt.load_state_dict(restored["optimizer"])
        previous = restored["step"]
        elapsed = restored["train_seconds"]
        probe_seconds = restored["probe_seconds"]
        evidence = restored["evidence"]
        del restored
        if rank == 0:
            for row in evidence:
                publish(row)
        emit("resumed", step=previous, train_seconds=elapsed)
    elif args.probe_steps:
        initial = {name: value.detach().cpu().clone() for name, value in model.state_dict().items()}
        expected = (args.probe_repetitions + 1) * args.probe_steps
        if available_steps < expected:
            raise ValueError(f"The throughput probe needs {expected} batches but the data has {available_steps}")
        for repetition in range(args.probe_repetitions + 1):
            sync_for_timing()
            start = perf_counter()
            for step in range(repetition * args.probe_steps, (repetition + 1) * args.probe_steps):
                update(opt, step, args.lr)
            sync_for_timing()
            if repetition:
                iteration_time = torch.tensor((perf_counter() - start) / args.probe_steps, device=device)
                if world > 1:
                    dist.all_reduce(iteration_time, op=dist.ReduceOp.MAX)
                probe_seconds.append(float(iteration_time))
                emit("probe", repetition=repetition, seconds_per_step=probe_seconds[-1])
        model.load_state_dict(initial)
        del initial, opt
        opt = optimizer()
    if args.steps is not None:
        proposed_steps = args.steps
    elif args.flops is not None:
        proposed_steps = max(1, round(args.flops / flops_per_step))
    else:
        proposed_steps = max(1, round(args.seconds / median(probe_seconds)))
    if proposed_steps > available_steps:
        raise ValueError(
            f"The recipe needs {proposed_steps} batches of fresh data but only {available_steps} are staged"
        )
    if previous > proposed_steps:
        raise ValueError(f"Checkpoint step {previous} exceeds the recipe's {proposed_steps} steps")
    if previous == 0:
        emit(
            "budget",
            shape=asdict(shape),
            context=args.context,
            batch=batch,
            world_size=world,
            parameters=sum(value.numel() for value in model.parameters()),
            probe_seconds_per_step=probe_seconds,
            flops_per_step=flops_per_step,
            steps=proposed_steps,
            idea=VARIANTS[variant][0],
            lr=args.lr,
        )

    def save_progress(completed: int) -> None:
        if checkpoint is not None:
            if rank == 0:
                checkpoint.write(
                    {
                        "recipe": recipe,
                        "step": completed,
                        "train_seconds": elapsed,
                        "model": model.state_dict(),
                        "optimizer": opt.state_dict(),
                        "probe_seconds": probe_seconds,
                        "evidence": evidence,
                    }
                )
                emit("checkpoint", step=completed, path=str(checkpoint.remote))
            if world > 1:
                dist.barrier()

    eval_steps = {max(1, round(proposed_steps * fraction)) for fraction in args.eval_fraction}
    eval_steps.add(proposed_steps)
    warmup = max(1, round(proposed_steps * 0.05))
    cooldown = max(1, round(proposed_steps * 0.2))
    report_every = max(1, round(REPORT_INTERVAL_SECONDS / median(probe_seconds))) if probe_seconds else proposed_steps
    checkpoint_every = (
        max(1, round(args.checkpoint_interval / median(probe_seconds))) if probe_seconds else proposed_steps
    )
    for milestone in sorted(step for step in eval_steps if step > previous):
        sync_for_timing()
        start = perf_counter()
        for step in range(previous, milestone):
            progress = max(0, step - (proposed_steps - cooldown)) / cooldown
            scale = min(1, (step + 1) / warmup) * (0.1 + 0.9 * (1 + math.cos(math.pi * progress)) / 2)
            latest = update(opt, step, args.lr * scale)
            completed = step + 1
            if rank == 0 and completed % report_every == 0 and completed < milestone:
                train_loss = float(latest)
                emit(
                    "progress",
                    step=completed,
                    planned_steps=proposed_steps,
                    estimated_flops=completed * flops_per_step,
                    seen_tokens=completed * batch * args.context,
                    train_seconds=elapsed + perf_counter() - start,
                    last_local_train_loss=train_loss,
                )
            if checkpoint is not None and completed % checkpoint_every == 0 and completed < milestone:
                sync_for_timing()
                elapsed += perf_counter() - start
                save_progress(completed)
                start = perf_counter()
        sync_for_timing()
        elapsed += perf_counter() - start
        emit(
            "evaluation",
            **evaluate(model, domains, args, device, rank, world),
            step=milestone,
            train_seconds=elapsed,
            estimated_flops=milestone * flops_per_step,
            seen_tokens=milestone * batch * args.context,
            scored_targets=milestone * batch * (args.context - 1),
            last_local_train_loss=float(latest),
            terminal=milestone == proposed_steps,
            evaluation_fingerprint=args.evaluation_fingerprint,
            budget_mode="steps" if args.steps is not None else "flops" if args.flops is not None else "time",
        )
        previous = milestone
        save_progress(milestone)
    if args.save and rank == 0:
        torch.save(
            {
                "shape": asdict(shape),
                "state_dict": model.state_dict(),
                "context": args.context,
                "eos": args.eos,
                "vocab": args.vocab,
            },
            args.output / f"{run_name}.pt",
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--variants", nargs="+", choices=VARIANTS, required=True)
    parser.add_argument("--width", type=int, choices=RUNGS, default=512)
    parser.add_argument("--context", type=int, default=4096)
    parser.add_argument("--eos", type=int, required=True)
    parser.add_argument("--vocab", type=int, default=VOCAB_SIZE)
    parser.add_argument("--eval-rows", type=int, default=64)
    parser.add_argument("--eval-fraction", type=float, nargs="*", default=(0.5,))
    parser.add_argument("--probe-steps", type=int, default=30)
    parser.add_argument("--probe-repetitions", type=int, default=3)
    parser.add_argument("--microbatch", type=int, default=2)
    parser.add_argument("--accumulation", type=int, default=1)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--audit", action="store_true")
    parser.add_argument("--save", action="store_true")
    parser.add_argument("--checkpoint-uri", default=None)
    parser.add_argument("--checkpoint-interval", type=float, default=CHECKPOINT_INTERVAL_SECONDS)
    budget = parser.add_mutually_exclusive_group()
    budget.add_argument("--seconds", type=float, default=480)
    budget.add_argument("--steps", type=int)
    budget.add_argument("--flops", type=float)
    args = parser.parse_args()
    if (
        min(args.eval_rows, args.microbatch, args.accumulation) <= 0
        or args.lr <= 0
        or (args.steps is None and args.flops is None and min(args.probe_steps, args.probe_repetitions) <= 0)
        or any(not 0 < f <= 1 for f in args.eval_fraction)
    ):
        parser.error("Expected positive budgets, batch factors, probe lengths, and evaluation fractions in (0, 1]")
    if args.checkpoint_uri and (args.checkpoint_interval <= 0 or (args.flops is None and args.steps is None)):
        parser.error("Checkpointing requires a fixed FLOP or step budget and a positive checkpoint interval")
    if args.checkpoint_uri and args.checkpoint_uri.startswith("s3://"):
        configure_coreweave_s3()
    rank, world = int(os.environ.get("RANK", 0)), int(os.environ.get("WORLD_SIZE", 1))
    use_cuda = torch.cuda.is_available()
    device = torch.device("cuda", int(os.environ.get("LOCAL_RANK", 0))) if use_cuda else torch.device("cpu")
    if use_cuda:
        torch.cuda.set_device(device)
    if world > 1:
        dist.init_process_group("nccl" if use_cuda else "gloo", device_id=device if use_cuda else None)
    arrays, manifest = load_data(args.data, verify=rank == 0)
    if args.context > manifest["sequence_length"]:
        parser.error("Model context exceeds staged sequence length")
    validation = {
        name: (record["sha256"], min(record["rows"], args.eval_rows))
        for name, record in manifest["files"].items()
        if name != "train"
    }
    fingerprint = json.dumps((args.context, args.eos, args.vocab, validation), sort_keys=True)
    args.evaluation_fingerprint = hashlib.sha256(fingerprint.encode()).hexdigest()
    args.train_fingerprint = manifest["files"]["train"]["sha256"]
    if rank == 0:
        print(
            json.dumps(
                {
                    "event": "setup",
                    "arguments": {key: str(value) for key, value in vars(args).items()},
                    "data_manifest": manifest,
                    "torch": torch.__version__,
                    "world_size": world,
                    "device": str(device),
                }
            ),
            flush=True,
        )
    for variant in args.variants:
        train_variant(variant, arrays, args, device, rank, world)
    if world > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
