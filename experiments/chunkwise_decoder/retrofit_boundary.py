# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Evaluate a frozen Marin 8B head at the start of every retrofit chunk."""

import argparse
import hashlib
from pathlib import Path

import numpy as np
import torch
from transformers import AutoTokenizer, LlamaForCausalLM, Qwen3Config, Qwen3ForCausalLM

from experiments.chunkwise_decoder.retrofit import (
    CONTEXT,
    DECODER,
    DECODER_REVISION,
    TEACHER,
    TEACHER_REVISION,
    LocalDecoder,
    check_cached_decode,
    evaluate,
    exact_retrieval,
    generate,
    log,
    retrieval_prompts,
    rollout_metrics,
)

INTERVAL = 64
VALID_WINDOWS = 128


def summarize_loss(losses: list[float]) -> dict:
    return {
        "nll": float(np.mean(losses)),
        "first_token_nll": losses[0],
        "next_seven_nll": float(np.mean(losses[1:8])),
        "first_eight_nll": float(np.mean(losses[:8])),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--validation", type=Path, required=True)
    parser.add_argument("--validation-sha256", required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    args = parser.parse_args()

    with args.validation.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    if digest != args.validation_sha256:
        raise ValueError("Validation SHA-256 differs from the continuation holdout")
    array = np.load(args.validation, allow_pickle=False)
    if array.shape != (VALID_WINDOWS, CONTEXT):
        raise ValueError(f"Unexpected validation shape {array.shape}")
    valid = torch.from_numpy(array)
    device = torch.device("cuda", 0)
    torch.cuda.set_device(device)
    torch.set_float32_matmul_precision("high")
    log("validation_ready", windows=len(valid), interval=INTERVAL, sha256=digest)

    teacher = LlamaForCausalLM.from_pretrained(
        TEACHER, revision=TEACHER_REVISION, dtype=torch.bfloat16, attn_implementation="sdpa"
    ).to(device)
    teacher.eval().requires_grad_(False)
    tokenizer = AutoTokenizer.from_pretrained(TEACHER, revision=TEACHER_REVISION)
    config = Qwen3Config.from_pretrained(DECODER, revision=DECODER_REVISION, attn_implementation="sdpa")
    local = LocalDecoder(Qwen3ForCausalLM(config).to(dtype=torch.bfloat16), teacher.config.hidden_size)
    state = torch.load(args.checkpoint, map_location="cpu", weights_only=True, mmap=True)
    local.load_state_dict(state, strict=True)
    del state
    local.to(device).eval().requires_grad_(False)
    log("models_loaded", teacher=TEACHER_REVISION, decoder=DECODER_REVISION)

    check_cached_decode(teacher, local, valid[:1], INTERVAL)
    losses = evaluate(teacher, local, valid, INTERVAL, batch_size=4)
    student = losses["student_nll"]
    trunk = losses["teacher_nll"]
    handoff = [trunk[0], *student[1:]]
    for arm, curve in (("decoder", student), ("trunk", handoff), ("dense", trunk)):
        log("boundary_loss", arm=arm, **summarize_loss(curve), nll_by_position=curve)

    for batch_size in (1, 16):
        prompt = valid[:batch_size, :512].to(device, torch.long)
        for boundary_source in ("decoder", "trunk"):
            log(
                "boundary_rollout",
                arm=boundary_source,
                **rollout_metrics(teacher, local, prompt, INTERVAL, boundary_source=boundary_source),
            )
    prompts, answers = retrieval_prompts(tokenizer, valid, device)
    for boundary_source in ("decoder", "trunk"):
        generated, _ = generate(teacher, local, prompts, 8, INTERVAL, boundary_source=boundary_source)
        log("boundary_retrieval", arm=boundary_source, **exact_retrieval(tokenizer, generated, answers))
    log("complete")


if __name__ == "__main__":
    main()
