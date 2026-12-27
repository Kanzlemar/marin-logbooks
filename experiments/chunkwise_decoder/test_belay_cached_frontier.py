# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

from dataclasses import replace

import pytest
import torch

from experiments.chunkwise_decoder.belay_cached_frontier import Stream
from experiments.chunkwise_decoder.belay_model import HEAD_DIM, BelayLM, Layer, packed_mask, shape_for


@pytest.mark.parametrize(
    "variant",
    [
        "dense",
        "memor-recent",
        "memor-full",
        "memor-no-feedback",
        "memor-no-blend",
        "memor-no-archive",
        "dense-narrow-global-last",
        "decoder-global-last",
        "one-head-writer-middle",
        "one-head-writer-last",
        "one-head-reader-middle",
        "one-head-reader-last",
        "frontier-16-half",
        "frontier-64-standard",
        "frontier-256-standard",
    ],
)
@torch.inference_mode()
def test_cached_logits_match_packed_training_across_refreshes(variant):
    torch.manual_seed(43)
    cfg = shape_for(variant, 512)
    cfg = replace(
        cfg,
        writer_depth=min(2, cfg.writer_depth),
        decoder_depth=4 if cfg.global_head_layer is not None else 2,
        writer_width=64,
        decoder_width=128 if cfg.global_head_layer is not None else 64,
        span=8,
        decoder_window=12,
        recent_rows_per_block=4 if cfg.recent_rows_per_block else None,
    )
    model = BelayLM(cfg, 32, 1, 40)
    tokens = torch.randint(2, 32, (1, 40))
    expected = model(tokens)
    stream = Stream(model, 40)
    previous = torch.ones(1, 1, dtype=torch.long)
    for pos in range(40):
        torch.testing.assert_close(stream.step(previous, pos), expected[:, pos : pos + 1], atol=2e-5, rtol=2e-5)
        previous = tokens[:, pos : pos + 1]


@pytest.mark.parametrize("interval", [16, 64, 256])
@torch.inference_mode()
def test_frontier_bank_contains_latest_128_exact_positions(interval):
    cfg = replace(shape_for(f"frontier-{interval}-half", 256), writer_depth=1, writer_width=64)
    model = BelayLM(cfg, 64, 1, 512)
    tokens = torch.randint(2, 64, (1, 512))
    docs = torch.zeros_like(tokens)
    _, mask, angles, *_ = model._memory(tokens, docs, docs, False)
    boundary = 256
    group = boundary // interval
    assert mask[group].all()
    # Frequency zero in RoPE has angle equal to the absolute token index.
    torch.testing.assert_close(angles[group, :, 0].sort().values, torch.arange(128, 256, dtype=angles.dtype))


@torch.inference_mode()
def test_only_first_head_reads_distant_tokens_and_respects_document_boundaries():

    torch.manual_seed(19)
    width = 3 * HEAD_DIM
    layer = Layer(width)
    layer.out.weight.copy_(torch.eye(width))
    x = torch.randn(1, 10, width)
    angles = torch.zeros(10, HEAD_DIM // 2)
    docs = torch.tensor([[0, 0, 0, 1, 1, 1, 1, 1, 1, 1]])
    local = packed_mask(docs, "window", 3)
    full = packed_mask(docs, "full", 10)
    actual = layer.self_attention(x, angles, local, full)
    torch.testing.assert_close(actual[..., :HEAD_DIM], layer.self_attention(x, angles, full)[..., :HEAD_DIM])
    torch.testing.assert_close(actual[..., HEAD_DIM:], layer.self_attention(x, angles, local)[..., HEAD_DIM:])
    edit = x.clone()
    edit[:, :3] += 3
    torch.testing.assert_close(actual[:, 3:], layer.self_attention(edit, angles, local, full)[:, 3:])
    edit[:, 3] += 3
    changed = layer.self_attention(edit, angles, local, full)[:, -1] - actual[:, -1]
    assert changed[:, :HEAD_DIM].abs().max() > 1e-4
    torch.testing.assert_close(changed[:, HEAD_DIM:], torch.zeros_like(changed[:, HEAD_DIM:]))
