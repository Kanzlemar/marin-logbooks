#!/usr/bin/env python3
# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Local unit tests for offline MXFP8 Mochi quantizer."""

from __future__ import annotations

import json
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

from quantize_mxfp8 import (
    build_quantization_config,
    classify_tensor,
    dequantize_mxfp8,
    quantize_checkpoint,
    quantize_tensor_mxfp8,
)


def test_tensor_classification() -> None:
    quantized_examples = [
        "model.layers.0.mlp.experts.0.gate_proj.weight",
        "model.layers.47.mlp.experts.383.down_proj.weight",
    ]
    for name in quantized_examples:
        q, _ = classify_tensor(name)
        assert q, f"Expected {name} to be quantized"

    kept_examples = [
        "model.embed_tokens.weight",
        "lm_head.weight",
        "model.layers.0.mlp.router.weight",
        "model.layers.0.mlp.router.bias",
        "model.layers.0.self_attn.attn_gate.weight",
        "model.layers.0.self_attn.q_proj.weight",
        "model.layers.0.self_attn.k_proj.weight",
        "model.layers.0.self_attn.v_proj.weight",
        "model.layers.0.self_attn.o_proj.weight",
        "model.layers.3.mlp.latent_down_proj.weight",
        "model.layers.3.mlp.latent_up_proj.weight",
        "model.layers.12.shared_experts.1.up_proj.weight",
        "model.embed_gated_norm.down_proj.weight",
        "model.final_gated_norm.up_proj.weight",
        "model.layers.0.attn_gated_norm.down_proj.weight",
        "model.layers.0.mlp_gated_norm.up_proj.weight",
        "model.layers.0.sconv_attn.weight",
        "model.layers.0.sconv_mlp.weight",
        "model.layers.0.self_attn.sconv_k.weight",
        "model.embed_norm.weight",
        "model.norm.weight",
        "model.layers.0.input_layernorm.weight",
        "model.layers.0.post_attention_layernorm.weight",
        "model.layers.0.mlp.latent_norm.weight",
    ]
    for name in kept_examples:
        q, _ = classify_tensor(name)
        assert not q, f"Expected {name} to stay BF16/FP32"


def test_mse_vs_ceil_and_dequant() -> None:
    torch.manual_seed(0)
    w = (torch.randn(128, 256, dtype=torch.bfloat16) * 0.02)
    # Inject a few mild outliers
    w[0, 0] = 0.25
    w[5, 33] = -0.30

    q_ceil, s_ceil, st_ceil = quantize_tensor_mxfp8(w, scale_mode="ceil")
    q_mse, s_mse, st_mse = quantize_tensor_mxfp8(w, scale_mode="mse")

    assert q_mse.dtype == torch.float8_e4m3fn
    assert s_mse.dtype == torch.uint8
    assert s_mse.shape == (128, 256 // 32)
    assert st_mse["sq_err"] <= st_ceil["sq_err"]

    dq = dequantize_mxfp8(q_mse, s_mse)
    rel_err = (w.float() - dq.float()).norm() / w.float().norm()
    print(
        f"ceil sq_err={st_ceil['sq_err']:.6f}, mse sq_err={st_mse['sq_err']:.6f} "
        f"(lower_scale_blocks={st_mse['num_lower_scale_blocks']}/{st_mse['num_blocks']}), "
        f"dequant rel_l2={rel_err:.5f}"
    )
    assert rel_err < 0.03


def test_end_to_end_local_checkpoint(tmp_path: Path) -> None:
    src = tmp_path / "src_ckpt"
    dst = tmp_path / "dst_ckpt"
    src.mkdir()

    shard1 = {
        "model.embed_tokens.weight": torch.randn(64, 64, dtype=torch.bfloat16),
        "lm_head.weight": torch.randn(64, 64, dtype=torch.bfloat16),
        "model.layers.0.mlp.router.weight": torch.randn(8, 64, dtype=torch.float32),
        "model.layers.0.mlp.router.bias": torch.zeros(8, dtype=torch.float32),
        "model.layers.0.self_attn.q_proj.weight": torch.randn(64, 64, dtype=torch.bfloat16) * 0.02,
        "model.layers.0.self_attn.attn_gate.weight": torch.randn(4, 64, dtype=torch.bfloat16),
        "model.layers.0.input_layernorm.weight": torch.ones(64, dtype=torch.bfloat16),
    }
    shard2 = {
        "model.layers.0.mlp.experts.0.gate_proj.weight": torch.randn(64, 64, dtype=torch.bfloat16) * 0.02,
        "model.layers.0.mlp.experts.0.up_proj.weight": torch.randn(64, 64, dtype=torch.bfloat16) * 0.02,
        "model.layers.0.mlp.experts.0.down_proj.weight": torch.randn(64, 64, dtype=torch.bfloat16) * 0.02,
        "model.layers.0.shared_experts.0.gate_proj.weight": torch.randn(64, 64, dtype=torch.bfloat16) * 0.02,
    }
    save_file(shard1, str(src / "model-00001-of-00002.safetensors"))
    save_file(shard2, str(src / "model-00002-of-00002.safetensors"))

    weight_map = {k: "model-00001-of-00002.safetensors" for k in shard1}
    weight_map.update({k: "model-00002-of-00002.safetensors" for k in shard2})
    (src / "model.safetensors.index.json").write_text(json.dumps({"metadata": {"total_size": 0}, "weight_map": weight_map}))
    (src / "config.json").write_text(json.dumps({"model_type": "grug_moe", "architectures": ["GrugMoeForCausalLM"]}))
    (src / "generation_config.json").write_text(json.dumps({"do_sample": True}))

    manifest = quantize_checkpoint(str(src), str(dst), scale_mode="mse", num_workers=1)
    assert manifest["num_shards"] == 2
    assert (dst / "generation_config.json").exists()

    out_cfg = json.loads((dst / "config.json").read_text())
    assert out_cfg["quantization_config"] == build_quantization_config()

    out_idx = json.loads((dst / "model.safetensors.index.json").read_text())
    assert "model.layers.0.mlp.experts.0.gate_proj.weight_scale" in out_idx["weight_map"]
    assert "model.layers.0.self_attn.q_proj.weight_scale" not in out_idx["weight_map"]
    assert "model.layers.0.shared_experts.0.gate_proj.weight_scale" not in out_idx["weight_map"]
    assert "lm_head.weight_scale" not in out_idx["weight_map"]
    assert "model.layers.0.mlp.router.weight_scale" not in out_idx["weight_map"]

    out_s2 = load_file(str(dst / "model-00002-of-00002.safetensors"))
    assert out_s2["model.layers.0.mlp.experts.0.gate_proj.weight"].dtype == torch.float8_e4m3fn
    assert out_s2["model.layers.0.mlp.experts.0.gate_proj.weight_scale"].dtype == torch.uint8


if __name__ == "__main__":
    import tempfile

    test_tensor_classification()
    test_mse_vs_ceil_and_dequant()
    with tempfile.TemporaryDirectory() as td:
        test_end_to_end_local_checkpoint(Path(td))
    print("ALL LOCAL UNIT TESTS PASSED!")
