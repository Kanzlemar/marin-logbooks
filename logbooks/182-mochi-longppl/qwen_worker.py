# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Offline vLLM worker. Read token IDs only, retaining teacher-forced answer scores."""

import argparse
import json
import math
import time
from itertools import batched
from pathlib import Path

import numpy as np

MAX_LEN = 262144


def decode(output, prompt: list[int], target: list[int]) -> tuple[list[float], list[int]]:
    """Check request identity and extract the actual target and highest probability token per position."""
    if output.prompt_token_ids != prompt + target[:-1] or len(output.prompt_logprobs) != len(prompt) + len(target) - 1:
        raise ValueError("vLLM returned different tokens or a truncated score vector")
    logps = []
    greedy = []
    # The final target uses the decode distribution, avoiding a 262145th position.
    completion = output.outputs[0]
    rows = [*output.prompt_logprobs[len(prompt) :], completion.logprobs[0]]
    for row, gold in zip(rows, target, strict=True):
        score = row[gold].logprob
        if not math.isfinite(score) or score > 1e-4:
            raise ValueError("Invalid target log probability")
        logps.append(score)
        greedy.append(max(row, key=lambda token: row[token].logprob))
    greedy[-1] = completion.token_ids[0]
    return logps, greedy


def main():
    from vllm import LLM, SamplingParams  # noqa: PLC0415 - isolated GPU worker only

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model")
    parser.add_argument("plan", type=Path)
    parser.add_argument("result", type=Path)
    args = parser.parse_args()
    engine = LLM(
        model=args.model,
        tensor_parallel_size=8,
        max_model_len=MAX_LEN,
        language_model_only=True,
        skip_tokenizer_init=True,
        enable_prefix_caching=False,
        enable_chunked_prefill=True,
        max_num_batched_tokens=8192,
        max_num_seqs=4,
        gpu_memory_utilization=0.92,
        seed=182,
    )

    def run(batch):
        inputs = [{"prompt_token_ids": p + t[:-1]} for p, t in batch]
        params = [
            SamplingParams(
                temperature=0,
                max_tokens=1,
                detokenize=False,
                prompt_logprobs=1,
                prompt_logprob_start=len(p) - 1,
                logprobs=1,
                logprob_token_ids=[t[-1]],
            )
            for p, t in batch
        ]
        outputs = engine.generate(inputs, params, use_tqdm=False)
        return [decode(o, p, t) for (p, t), o in zip(batch, outputs, strict=True)]

    start = time.monotonic()
    with args.plan.open() as source, args.result.open("x") as result:
        for j, lines in enumerate(batched(source, 4)):
            batch = [json.loads(line) for line in lines]
            if j == 0:
                prompt, target = batch[0]
                probe = [(prompt[-128:], target[:16])]
                p, t = probe[0]
                direct = engine.generate(
                    [{"prompt_token_ids": p + t}],
                    SamplingParams(temperature=0, max_tokens=1, detokenize=False, prompt_logprobs=1),
                    use_tqdm=False,
                )[0]
                regular = [r[k].logprob for r, k in zip(direct.prompt_logprobs[len(p) :], t, strict=True)]
                suffix = run(probe)[0][0]
                np.testing.assert_allclose(suffix, regular, atol=0.02, rtol=0.005)
                print(
                    "verified prompt offset", max(abs(a - b) for a, b in zip(regular, suffix, strict=True)), flush=True
                )
            for item in run(batch):
                result.write(json.dumps(item, allow_nan=False) + "\n")
            result.flush()
            if j % 8 == 0:
                print(
                    "scored",
                    j * 4 + len(lines),
                    "last prompt",
                    len(batch[-1][0]),
                    "elapsed",
                    round(time.monotonic() - start),
                    flush=True,
                )


if __name__ == "__main__":
    main()
