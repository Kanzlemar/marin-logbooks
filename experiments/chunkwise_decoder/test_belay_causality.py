# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Exercise packed documents and completed-block causality in scratch arms."""

from dataclasses import replace
from math import log

import pytest
import torch

from experiments.chunkwise_decoder.belay_model import BelayLM, shape_for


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
        "block",
        "perceiver",
        "archive-topk",
        "block-moe",
        "pool-moe",
        "early-read",
        "cross-before",
        "shared-embedding",
        "decoder-global-last",
        "sliding-block-moe",
        "window-block-moe",
        "sliding-writer-window",
    ],
)
@torch.no_grad()
def test_packed_segments_and_unfinished_blocks_cannot_leak(variant):
    torch.manual_seed(3)
    base = shape_for(variant, 512)
    shape = replace(
        base,
        writer_width=128 if variant == "shared-embedding" else 64,
        decoder_width=64,
        writer_depth=min(2, base.writer_depth),
        decoder_depth=2,
        span=16,
    )
    model = BelayLM(shape, vocab=64, eos=1, context=128)
    tokens = torch.randint(2, 64, (1, 128))
    tokens[0, 28] = 1
    reference = model(tokens)

    edit = tokens.clone()
    edit[:, :28] = (edit[:, :28] - 2 + 1) % 62 + 2
    torch.testing.assert_close(reference[:, 30:], model(edit)[:, 30:], atol=1e-6, rtol=1e-6)

    edit = tokens.clone()
    edit[:, 79:] = (edit[:, 79:] - 2 + 1) % 62 + 2
    torch.testing.assert_close(reference[:, :80], model(edit)[:, :80], atol=1e-6, rtol=1e-6)


def test_writer_boundary_loss_has_gradient_only_with_valid_targets():
    base = shape_for("writer-boundary-loss", 512)
    shape = replace(base, writer_width=64, decoder_width=64, writer_depth=1, decoder_depth=1, span=16)
    model = BelayLM(shape, vocab=64, eos=1, context=64)
    with torch.no_grad():
        model.writer_auxiliary.weight.zero_()

    tokens = torch.randint(2, 64, (1, 64))
    _, _, _, loss = model(tokens, return_training_details=True)
    torch.testing.assert_close(loss, torch.tensor(log(64)))
    loss.backward()
    assert model.writer_auxiliary.weight.grad.abs().sum() > 0

    model.zero_grad(set_to_none=True)
    tokens[:, 15::16] = 1
    _, _, _, loss = model(tokens, return_training_details=True)
    torch.testing.assert_close(loss, torch.zeros_like(loss))
    loss.backward()
    torch.testing.assert_close(model.writer_auxiliary.weight.grad, torch.zeros_like(model.writer_auxiliary.weight))


@torch.no_grad()
def test_decoder_window_is_independent_of_refresh_span():
    base = shape_for("span256-sliding64", 512)
    shape = replace(base, writer_depth=0, decoder_depth=1, decoder_width=64, span=16, decoder_window=4)
    model = BelayLM(shape, vocab=64, eos=1, context=32)
    tokens = torch.randint(2, 64, (1, 32))
    reference = model(tokens)[:, 9]

    edit = tokens.clone()
    edit[:, 4] = (edit[:, 4] - 2 + 1) % 62 + 2
    torch.testing.assert_close(reference, model(edit)[:, 9], atol=1e-6, rtol=1e-6)

    edit = tokens.clone()
    edit[:, 6] = (edit[:, 6] - 2 + 1) % 62 + 2
    assert not torch.equal(reference, model(edit)[:, 9])


@torch.no_grad()
def test_span256_block_router_exposes_memory_only_after_refresh():
    torch.manual_seed(43)
    base = shape_for("span256-block-moe", 512)
    shape = replace(base, writer_width=64, decoder_width=64, writer_depth=2, decoder_depth=2)
    model = BelayLM(shape, vocab=64, eos=1, context=3 * shape.span)
    tokens = torch.randint(2, 64, (1, 3 * shape.span))
    eos_position = 2 * shape.span - 12
    tokens[:, eos_position] = 1

    edited = tokens.clone()
    edited_start = shape.span - 36
    edit = slice(edited_start, shape.span - 12)
    edited[:, edit] = (edited[:, edit] - 1) % 62 + 2
    original, updated = model(tokens), model(edited)

    torch.testing.assert_close(original[:, : edited_start + 1], updated[:, : edited_start + 1])
    assert (original[:, shape.span] - updated[:, shape.span]).abs().max() > 1e-4
    torch.testing.assert_close(original[:, eos_position + 2 :], updated[:, eos_position + 2 :])
