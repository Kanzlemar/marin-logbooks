# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Compare AdamH and AdamW from the same cross-attention warm-up."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import torch
from torch import Tensor, nn
from transformers import AutoTokenizer, LlamaForCausalLM, Qwen3ForCausalLM

from experiments.chunkwise_decoder.retrofit import (
    DECODER,
    DECODER_REVISION,
    PREFIX,
    TEACHER,
    TEACHER_REVISION,
    LocalDecoder,
    check_cached_decode,
    distillation_loss,
    evaluate,
    log,
    retrieval_prompts,
    retrieval_score,
    update_indices,
)
from experiments.chunkwise_decoder.retrofit_data import CONTEXT, STORE, load_windows
from experiments.chunkwise_decoder.torch_adamh import AdamH, matched_angular_rate

BATCH = 2
INTERVAL = 64
SEED = 31
CROSS_LR = 1e-4
BASE_LR = 3e-6
EPS = 1e-8
LR_WARMUP = 32


def fit(
    teacher: LlamaForCausalLM,
    local: LocalDecoder,
    train: Tensor,
    valid: Tensor,
    batches: Tensor,
    optimizers: tuple[torch.optim.Optimizer, ...],
    arm: str,
    initial_step: int,
    eval_steps: set[int],
) -> None:
    """Train one phase with the same batch order and validation across arms."""
    elapsed = 0.0
    peak_rates = [opt.param_groups[0]["lr"] for opt in optimizers]
    end_step = initial_step + len(batches)
    for step, indices in enumerate(batches, start=initial_step + 1):
        tokens = train[indices].to(teacher.device, torch.long)
        started = perf_counter()
        for optimizer in optimizers:
            optimizer.zero_grad(set_to_none=True)
        loss, nll = distillation_loss(teacher, local, tokens, INTERVAL)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(local.parameters(), 1.0)
        phase_step = step - initial_step
        if phase_step == 1 and isinstance(optimizers[-1], AdamH):
            peak_rates[-1] = matched_angular_rate(optimizers[-1].param_groups[0]["params"], BASE_LR, EPS)
            log("angular_rate", arm=arm, peak_rate=peak_rates[-1], reference_adamw_rate=BASE_LR)
        warmup = min(1.0, phase_step / LR_WARMUP)
        for index, (optimizer, rate) in enumerate(zip(optimizers, peak_rates, strict=True)):
            optimizer.param_groups[0]["lr"] = rate if index == 0 and initial_step else rate * warmup
            optimizer.step()
        torch.cuda.synchronize()
        elapsed += perf_counter() - started
        if phase_step == 1 or step % 256 == 0 or step == end_step:
            log(
                "train",
                arm=arm,
                step=step,
                tokens=step * BATCH * (CONTEXT - PREFIX),
                stage_seconds=elapsed,
                loss=float(loss.detach()),
                nll=float(nll.detach()),
            )
        del loss, nll
        if step in eval_steps or step == end_step:
            local.eval()
            log("eval", arm=arm, step=step, **evaluate(teacher, local, valid, INTERVAL, BATCH))
            local.train()


@torch.no_grad()
def matrix_norms(params: tuple[Tensor, ...]) -> Tensor:
    return torch.stack([torch.linalg.vector_norm(param) for param in params])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--warm-steps", type=int, default=2048)
    parser.add_argument("--steps", type=int, default=16384)
    parser.add_argument("--valid-windows", type=int, default=128)
    args = parser.parse_args()
    if not 0 < args.warm_steps < args.steps or args.valid_windows < 16:
        parser.error("Use a nonempty warm-up and fork, with at least 16 validation windows")
    device = torch.device("cuda:0")
    torch.cuda.set_device(device)
    torch.manual_seed(SEED)
    torch.set_float32_matmul_precision("high")
    train, valid = map(torch.from_numpy, load_windows(args.steps * BATCH, args.valid_windows, 50_000))
    batches = update_indices(len(train), args.steps, BATCH, 1, SEED, "without-replacement")[:, 0]
    teacher = (
        LlamaForCausalLM.from_pretrained(
            TEACHER, revision=TEACHER_REVISION, dtype=torch.bfloat16, attn_implementation="sdpa"
        )
        .to(device)
        .eval()
    )
    teacher.requires_grad_(False)
    base = Qwen3ForCausalLM.from_pretrained(
        DECODER, revision=DECODER_REVISION, dtype=torch.float32, attn_implementation="sdpa"
    ).to(device)
    local = LocalDecoder(base, teacher.config.hidden_size)
    tokenizer = AutoTokenizer.from_pretrained(TEACHER, revision=TEACHER_REVISION)
    retrieval = retrieval_prompts(tokenizer, valid, device)
    matrices = tuple(module.weight for module in base.modules() if isinstance(module, nn.Linear))
    matrix_ids = {id(param) for param in matrices}
    other = tuple(param for param in base.parameters() if id(param) not in matrix_ids)
    log(
        "setup",
        dataset=STORE,
        teacher=TEACHER_REVISION,
        decoder=DECODER_REVISION,
        gpu=torch.cuda.get_device_name(),
        matrices=len(matrices),
        matrix_parameters=sum(p.numel() for p in matrices),
        args=vars(args),
        interval=INTERVAL,
        batch=BATCH,
        seed=SEED,
    )
    local.eval()
    log("eval", arm="shared", step=0, **evaluate(teacher, local, valid, INTERVAL, BATCH))
    log("retrieval", arm="dense", **retrieval_score(teacher, None, INTERVAL, tokenizer, *retrieval))
    local.train()
    base.requires_grad_(False)
    cross = torch.optim.AdamW(local.cross.parameters(), lr=CROSS_LR, weight_decay=0.01, fused=True)
    fit(teacher, local, train, valid, batches[: args.warm_steps], (cross,), "shared", 0, {512})
    cross.zero_grad(set_to_none=True)
    with TemporaryDirectory() as directory:
        path = Path(directory) / "shared-warmup.pt"
        torch.save({"decoder": local.state_dict(), "cross_optimizer": cross.state_dict()}, path)
        log("shared_fork", step=args.warm_steps, bytes=path.stat().st_size)
        del cross
        base.requires_grad_(True)
        fork_norms = matrix_norms(matrices)
        for arm in ("adamh", "adamw"):
            snapshot = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
            local.load_state_dict(snapshot["decoder"])
            cross = torch.optim.AdamW(local.cross.parameters(), lr=CROSS_LR, weight_decay=0.01, fused=True)
            cross.load_state_dict(snapshot["cross_optimizer"])
            del snapshot
            local.eval()
            log("fork_eval", arm=arm, step=args.warm_steps, **evaluate(teacher, local, valid[:4], INTERVAL, BATCH))
            local.train()
            others = torch.optim.AdamW(other, lr=BASE_LR, weight_decay=0.01, fused=True)
            if arm == "adamw":
                projections: torch.optim.Optimizer = torch.optim.AdamW(
                    matrices, lr=BASE_LR, weight_decay=0.01, fused=True
                )
            else:
                projections = AdamH(matrices, lr=BASE_LR, eps=EPS)
            fit(
                teacher,
                local,
                train,
                valid,
                batches[args.warm_steps :],
                (cross, others, projections),
                arm,
                args.warm_steps,
                {4096, 8192, 12288},
            )
            drift = (matrix_norms(matrices) / fork_norms - 1).abs()
            log("norm_drift", arm=arm, median=float(drift.median()), maximum=float(drift.max()))
            for optimizer in (cross, others, projections):
                optimizer.zero_grad(set_to_none=True)
            del optimizer, cross, others, projections
            local.eval()
            check_cached_decode(teacher, local, valid[:1], INTERVAL)
            log("retrieval", arm=arm, **retrieval_score(teacher, local, INTERVAL, tokenizer, *retrieval))
            local.train()
            torch.cuda.empty_cache()
    log("complete")


if __name__ == "__main__":
    main()
