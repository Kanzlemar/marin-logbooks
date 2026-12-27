# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Compare both trained cache policies on the same H100."""

import argparse
import hashlib
from pathlib import Path
from statistics import median

import numpy as np
import torch
from transformers import LlamaForCausalLM, Qwen3Config, Qwen3ForCausalLM

from experiments.chunkwise_decoder.retrofit import (
    DECODER,
    DECODER_REVISION,
    TEACHER,
    TEACHER_REVISION,
    LocalDecoder,
    generate,
    log,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--validation", type=Path, required=True)
    parser.add_argument("--validation-sha256", required=True)
    parser.add_argument("--reset", type=Path, required=True)
    parser.add_argument("--sliding", type=Path, required=True)
    args = parser.parse_args()
    with args.validation.open("rb") as stream:
        assert hashlib.file_digest(stream, "sha256").hexdigest() == args.validation_sha256

    device = torch.device("cuda", 0)
    torch.cuda.set_device(device)
    tokens = torch.from_numpy(np.load(args.validation, allow_pickle=False)).to(device=device, dtype=torch.long)
    teacher = (
        LlamaForCausalLM.from_pretrained(
            TEACHER, revision=TEACHER_REVISION, dtype=torch.bfloat16, attn_implementation="sdpa"
        )
        .to(device)
        .eval()
    )
    arms = {
        "reset": (args.reset, None),
        "sliding": (args.sliding, 256),
    }
    models = {}
    for arm, (path, _) in arms.items():
        config = Qwen3Config.from_pretrained(DECODER, revision=DECODER_REVISION, attn_implementation="sdpa")
        model = LocalDecoder(Qwen3ForCausalLM(config).to(dtype=torch.bfloat16), teacher.config.hidden_size)
        model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True, mmap=True), strict=True)
        models[arm] = model.to(device).eval()
    log("benchmark_ready", device=torch.cuda.get_device_name(), interval=256, generated_tokens=768)

    def run(arm, prompt):
        _, metrics = generate(
            teacher, models[arm], prompt, 768, 256, boundary_source="trunk", decoder_window=arms[arm][1]
        )
        return metrics

    for batch in (1, 16):
        prompt = tokens[:batch, :512]
        for arm in arms:
            run(arm, prompt)
        measurements = {arm: [] for arm in arms}
        order = ("reset", "sliding", "sliding", "reset", "sliding", "reset", "reset", "sliding")
        for arm in order:
            result = run(arm, prompt)
            measurements[arm].append(result)
            log("benchmark_sweep", arm=arm, **result)
        for arm, results in measurements.items():
            medians = {
                key: median([result[key] for result in results])
                for key in ("tokens_per_second", "p99_ms", "refresh_p95_ms")
            }
            log("benchmark_result", arm=arm, batch=batch, repetitions=len(results), **medians)
    log("complete")


if __name__ == "__main__":
    main()
