# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Initialize the Triton cache inside the processes that compile FP8 weight conversions."""

import os
import sys
from pathlib import Path

import torch
import triton
from vllm.model_executor.layers.quantization.utils.fp8_utils import requant_weight_ue8m0_inplace
from vllm.v1.sample.ops.topk_topp_sampler import flashinfer_sample
from vllm.v1.worker.gpu_worker import Worker


def configure_cache() -> None:
    """Keep compiled kernels under the job's temporary isolated environment."""
    directory = Path(sys.prefix) / "triton-cache"
    directory.mkdir(exist_ok=True)
    # The spawned worker can see an empty cache knob even with a launcher path.
    # Pin both the in-process setting and the environment inherited by compiler helpers.
    os.environ["TRITON_CACHE_DIR"] = str(directory)
    triton.knobs.cache.dir = str(directory)
    print("FP8 worker", os.getpid(), "Triton cache", triton.knobs.cache.dir, flush=True)


def check_kernels() -> None:
    """Compile and verify FP8 weight conversion and the FlashInfer sampler used during warmup."""
    configure_cache()
    weights = torch.ones((256, 256), device="cuda", dtype=torch.float8_e4m3fn)
    scales = torch.full((2, 2), 1.5, device="cuda")
    requant_weight_ue8m0_inplace(weights, scales)
    # The new power-of-two scale should exactly preserve this representable value.
    torch.testing.assert_close(
        weights.float() * scales.repeat_interleave(128, 0).repeat_interleave(128, 1),
        torch.full_like(weights, 1.5, dtype=torch.float32),
        atol=0,
        rtol=0,
    )
    if (scales == 1.5).any().item():
        raise RuntimeError("FP8 conversion did not update every scale")
    print("verified compiled FP8 conversion", flush=True)

    logits = torch.zeros((2, 256), device="cuda")
    logits[:, 17] = 100
    top_k = torch.full((2,), 4, dtype=torch.int32, device="cuda")
    top_p = torch.full((2,), 0.9, device="cuda")
    sampled = flashinfer_sample(logits, top_k, top_p)
    if sampled.tolist() != [17, 17]:
        raise RuntimeError(f"Unexpected FlashInfer sampling result: {sampled}")
    print("verified FlashInfer sampling", flush=True)


class QwenWorker(Worker):
    """Set the cache on the actual tensor-parallel rank before FP8 postprocessing."""

    def load_model(self, *, load_dummy_weights: bool = False) -> None:
        configure_cache()
        super().load_model(load_dummy_weights=load_dummy_weights)
