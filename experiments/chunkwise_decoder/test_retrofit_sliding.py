# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Check that a rolling local cache keeps the chunked writer memory causal."""

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")

from transformers import Qwen3Config, Qwen3ForCausalLM  # noqa: E402

from experiments.chunkwise_decoder.retrofit import (  # noqa: E402
    MEMORY_ROWS,
    LocalDecoder,
    decoder_cache,
    decoder_inputs,
)


@pytest.mark.parametrize("cross_rope", [False, True])
@torch.no_grad()
def test_rolling_chunk_mask_matches_cached_decode_across_refreshes(cross_rope: bool):
    torch.manual_seed(19)
    base = Qwen3ForCausalLM(
        Qwen3Config(
            vocab_size=97,
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=4,
            head_dim=8,
            max_position_embeddings=512,
            attn_implementation="sdpa",
        )
    ).eval()
    local = LocalDecoder(base, memory_width=32, cross_rope=cross_rope).eval()
    for layer in local.cross:
        layer.output.weight.normal_(std=0.02)

    prefix, interval = MEMORY_ROWS, 4
    tokens = torch.randint(0, 97, (2, prefix + 3 * interval))
    trunk = torch.randn(2, tokens.shape[1] - 1, 32)
    inputs, memory, mask = decoder_inputs(tokens, trunk, interval, prefix, decoder_window=interval)
    rolling = local(inputs, memory=memory, attention_mask=mask, memory_chunk_size=interval)
    permuted = local(inputs, memory=memory.flip(dims=(1,)), attention_mask=mask, memory_chunk_size=interval)
    if cross_rope:
        assert (rolling - permuted).abs().max().item() > 1e-4
    else:
        torch.testing.assert_close(rolling, permuted, atol=2e-5, rtol=2e-5)
    reset_inputs, reset_memory, _ = decoder_inputs(tokens, trunk, interval, prefix, decoder_window=None)
    torch.testing.assert_close(memory, reset_memory, atol=0, rtol=0)
    reset = local(reset_inputs, memory=reset_memory).reshape_as(rolling)
    torch.testing.assert_close(rolling[:, :interval], reset[:, :interval], atol=2e-5, rtol=2e-5)
    assert (rolling[:, interval] - reset[:, interval]).abs().max().item() > 1e-4

    cache = decoder_cache(local, interval)
    cached = []
    for start in range(prefix, tokens.shape[1], interval):
        kv = local.project(trunk[:, start - MEMORY_ROWS : start])
        for offset, previous in enumerate(tokens[:, start - 1 : start + interval - 1].split(1, dim=1)):
            cached.append(local(previous, kv, cache, memory_offset=offset))
    torch.testing.assert_close(rolling, torch.cat(cached, dim=1), atol=2e-5, rtol=2e-5)
    assert cache.get_seq_length() == 3 * interval
