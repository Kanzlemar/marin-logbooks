#!/usr/bin/env python3
# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Patch installed vllm/model_executor/models/grugmoe.py to load offline compressed-tensors MXFP8.

Applies two minimal, surgical changes to Marin's pinned vLLM wheel (47a8e415bff1):
1. Allow CompressedTensorsConfig in _raise_for_unsupported_modes() on GPU.
2. Map experts.{gate,down,up}_proj.weight_scale -> experts.routed_experts.{w13,w2}_weight_scale
   in _EXPERT_WEIGHT_MAPPING and _try_load_grug_expert_weight().
"""

from __future__ import annotations

import importlib.util
from pathlib import Path


def patch_grugmoe() -> Path:
    spec = importlib.util.find_spec("vllm.model_executor.models.grugmoe")
    if spec is None or spec.origin is None:
        raise RuntimeError("Could not locate vllm.model_executor.models.grugmoe")
    path = Path(spec.origin)
    src = path.read_text(encoding="utf-8")

    if "CompressedTensorsConfig" in src and "w13_weight_scale" in src:
        print(f"grugmoe.py already patched at {path}")
        return path

    # 1. Import CompressedTensorsConfig next to Fp8Config
    imp_old = "from vllm.model_executor.layers.quantization.fp8 import Fp8Config\n"
    imp_new = (
        "from vllm.model_executor.layers.quantization.fp8 import Fp8Config\n"
        "from vllm.model_executor.layers.quantization.compressed_tensors.compressed_tensors import (\n"
        "    CompressedTensorsConfig,\n"
        ")\n"
    )
    if imp_old not in src:
        raise RuntimeError("Expected Fp8Config import not found in grugmoe.py")
    src = src.replace(imp_old, imp_new, 1)

    # 2. Allow CompressedTensorsConfig in _raise_for_unsupported_modes
    guard_old = (
        "            and (\n"
        "                not isinstance(quant_config, Fp8Config)\n"
        "                or quant_config.is_checkpoint_fp8_serialized\n"
        "            )\n"
    )
    guard_new = (
        "            and not isinstance(quant_config, CompressedTensorsConfig)\n"
        "            and (\n"
        "                not isinstance(quant_config, Fp8Config)\n"
        "                or quant_config.is_checkpoint_fp8_serialized\n"
        "            )\n"
    )
    if guard_old not in src:
        raise RuntimeError("Expected _raise_for_unsupported_modes guard not found in grugmoe.py")
    src = src.replace(guard_old, guard_new, 1)

    # 3. Extend _EXPERT_WEIGHT_MAPPING with weight_scale entries
    map_old = (
        '    (\n'
        '        "experts.up_proj.weight",\n'
        '        "experts.routed_experts.w13_weight",\n'
        '        "w3",\n'
        '    ),\n'
        ')\n'
    )
    map_new = (
        '    (\n'
        '        "experts.up_proj.weight",\n'
        '        "experts.routed_experts.w13_weight",\n'
        '        "w3",\n'
        '    ),\n'
        '    (\n'
        '        "experts.gate_proj.weight_scale",\n'
        '        "experts.routed_experts.w13_weight_scale",\n'
        '        "w1",\n'
        '    ),\n'
        '    (\n'
        '        "experts.down_proj.weight_scale",\n'
        '        "experts.routed_experts.w2_weight_scale",\n'
        '        "w2",\n'
        '    ),\n'
        '    (\n'
        '        "experts.up_proj.weight_scale",\n'
        '        "experts.routed_experts.w13_weight_scale",\n'
        '        "w3",\n'
        '    ),\n'
        ')\n'
    )
    if map_old not in src:
        raise RuntimeError("Expected _EXPERT_WEIGHT_MAPPING not found in grugmoe.py")
    src = src.replace(map_old, map_new, 1)

    # 4. Allow suffix == "weight_scale" in _try_load_grug_expert_weight
    suf_old = (
        '            and suffix == "weight"\n'
        '        ):\n'
        '            if loaded_weight.ndim != 2:\n'
        '                raise ValueError(\n'
        '                    f"Split Grug expert weight must be 2D, got "\n'
        '                    f"{loaded_weight.ndim}D for {name!r}"\n'
        '                )\n'
        '            split_expert_id = int(expert_id)\n'
        '            name = f"{prefix}.{projection}.weight"\n'
    )
    suf_new = (
        '            and suffix in {"weight", "weight_scale"}\n'
        '        ):\n'
        '            if loaded_weight.ndim != 2:\n'
        '                raise ValueError(\n'
        '                    f"Split Grug expert weight must be 2D, got "\n'
        '                    f"{loaded_weight.ndim}D for {name!r}"\n'
        '                )\n'
        '            split_expert_id = int(expert_id)\n'
        '            name = f"{prefix}.{projection}.{suffix}"\n'
    )
    if suf_old not in src:
        raise RuntimeError("Expected split expert suffix check not found in grugmoe.py")
    src = src.replace(suf_old, suf_new, 1)

    path.write_text(src, encoding="utf-8")
    print(f"Successfully patched {path} for offline compressed-tensors MXFP8 support")
    return path


if __name__ == "__main__":
    patch_grugmoe()
