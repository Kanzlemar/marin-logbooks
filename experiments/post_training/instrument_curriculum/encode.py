# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Cache the frozen prefix and all legal one-key continuations in one tree attention pass."""

import hashlib
import json
import sys
import time
from pathlib import Path

import torch
from transformers import AutoTokenizer, LlamaModel

from .panels import EVAL, KEYS, panels
from .probe import probes
from .studio import studio

REVISION = "9213176726f574b556790deb65791e0c5aa438b6"
BATCH = 32


@torch.no_grad()
def branches(model, rows, keys):
    width = max(map(len, rows))
    size = len(rows)
    tokens = torch.zeros((size, width + len(keys)), device="cuda", dtype=torch.long)
    for i, row in enumerate(rows):
        tokens[i, width - len(row) : width] = torch.tensor(row, device="cuda")
    tokens[:, width:] = keys
    pos = torch.arange(tokens.size(1), device="cuda")
    pad = width - torch.tensor(list(map(len, rows)), device="cuda")
    positions = (pos.clamp(max=width)[None, :] - pad[:, None]).clamp_min(0)
    # Each suffix sees the prompt and itself, with the same rotary position.
    allowed = ((pos[:, None] >= pos) & (pos < width)) | (pos[:, None] == pos)
    allowed = allowed & (pos >= pad[:, None, None])
    mask = torch.zeros_like(allowed, dtype=model.dtype).masked_fill_(~allowed, torch.finfo(model.dtype).min)
    return (
        model(tokens, position_ids=positions, attention_mask=mask[:, None], use_cache=False)
        .last_hidden_state[:, width - 1 :]
        .contiguous()
    )


@torch.no_grad()
def encode(weights: Path, out: Path, suite: str = "instrument"):
    model = (
        LlamaModel.from_pretrained(weights / REVISION, dtype=torch.bfloat16, attn_implementation="sdpa").eval().cuda()
    )
    tokenizer = AutoTokenizer.from_pretrained(weights / REVISION)
    ids = [tokenizer.encode(k, add_special_tokens=False) for k in KEYS]
    assert all(len(row) == 1 for row in ids)
    keys = torch.tensor([row[0] for row in ids], device="cuda")
    head = model.embed_tokens.weight[keys].float()
    if suite == "probe":
        groups = probes()
    elif suite == "studio":
        groups = panels(studio, "studio-v1", (*EVAL, "practice"))
    elif suite == "instrument":
        groups = panels()
    else:
        raise ValueError(suite)
    tasks = [t for panel in groups.values() for t in panel]
    messages = [t.messages() for t in tasks]
    rows: list[list[int]] = tokenizer.apply_chat_template(
        messages, tokenize=True, add_generation_prompt=True, date_string="28 Dec 2026"
    )
    labels = torch.tensor([[KEYS.index(k) for k in task.answer] for task in tasks])
    fingerprint = hashlib.sha256(json.dumps([rows, labels.tolist()]).encode()).hexdigest()
    print(fingerprint, len(rows), min(map(len, rows)), max(map(len, rows)), flush=True)
    sample = [rows[0], max(rows, key=len)]
    cached = branches(model, sample, keys)
    for i, row in enumerate(sample):
        seq = torch.tensor([[*row, k] for k in keys.tolist()], device="cuda")
        ref = model(seq, use_cache=False).last_hidden_state
        direct = torch.cat([ref[:1, -2], ref[:, -1]])
        actual, expected = cached[i].float() @ head.T, direct.float() @ head.T
        print(
            "parity",
            (actual - expected).abs().max().item(),
            (actual.argmax(-1) == expected.argmax(-1)).sum().item(),
            flush=True,
        )
        torch.testing.assert_close(actual.softmax(-1), expected.softmax(-1), atol=0.06, rtol=0)
    order = sorted(range(len(rows)), key=lambda i: len(rows[i]))
    features = torch.empty(len(rows), len(keys) + 1, head.size(1), dtype=model.dtype)
    start = time.monotonic()
    for i in range(0, len(rows), BATCH):
        batch = order[i : i + BATCH]
        features[batch] = branches(model, [rows[j] for j in batch], keys).cpu()
        if i % 512 == 0:
            print(i, time.monotonic() - start, flush=True)
    torch.save(
        dict(
            features=features,
            labels=labels,
            head=head,
            fingerprint=fingerprint,
            sizes={k: len(v) for k, v in groups.items()},
        ),
        out,
    )


if __name__ == "__main__":
    encode(Path(sys.argv[1]), Path(sys.argv[2]), *sys.argv[3:])
