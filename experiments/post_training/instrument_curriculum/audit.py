# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Compare cached behavior with ordinary causal forwards on a stratified sample."""

import sys
from pathlib import Path

import torch
from transformers import AutoTokenizer, LlamaModel

from .encode import REVISION
from .panels import KEYS, panels


@torch.no_grad()
def audit(weights: Path, cache: Path):
    data = torch.load(cache, map_location="cpu", weights_only=True)
    model = (
        LlamaModel.from_pretrained(weights / REVISION, dtype=torch.bfloat16, attn_implementation="sdpa").eval().cuda()
    )
    tokenizer = AutoTokenizer.from_pretrained(weights / REVISION)
    ids = torch.tensor([tokenizer.encode(k, add_special_tokens=False)[0] for k in KEYS], device="cuda")
    head = model.embed_tokens.weight[ids].float()
    direct = []
    cached = []
    offset = 0
    for group in panels().values():
        for i in range(4):
            row = tokenizer.apply_chat_template(
                group[i].messages(), tokenize=True, add_generation_prompt=True, date_string="28 Dec 2026"
            )
            seq = torch.tensor([[*row, k] for k in ids.tolist()], device="cuda")
            states = model(seq, use_cache=False).last_hidden_state
            direct.append(torch.cat([states[:1, -2], states[:, -1]]).float() @ head.T)
            cached.append(data["features"][offset + i].cuda().float() @ head.T)
        offset += len(group)
    ref, actual = torch.stack(direct), torch.stack(cached)
    diff = (ref.softmax(-1) - actual.softmax(-1)).abs()
    first = ref[:, 0].argmax(-1)
    rows = torch.arange(len(ref), device="cuda")
    flips = ref.argmax(-1) != actual.argmax(-1)
    print("max and mean probability error", diff.max().item(), diff.mean().item())
    print("branch disagreements", flips.sum().item(), flips.numel())
    print("sequence disagreements", (flips[:, 0] | flips[rows, 1 + first]).sum().item(), len(ref))


if __name__ == "__main__":
    audit(Path(sys.argv[1]), Path(sys.argv[2]))
