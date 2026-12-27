# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Time trained Belay checkpoints at batch one, including all writer refreshes."""

import argparse
import json
from pathlib import Path
from statistics import median
from time import perf_counter

import torch
from torch.nn import functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

from experiments.chunkwise_decoder.belay_model import HEAD_DIM, BelayLM, Shape, rotary


def heads(x):
    return x.unflatten(-1, (-1, HEAD_DIM))


def kv_cache(module, length, template):
    width = module.qkv.in_features
    return template.new_empty(2, 1, width // HEAD_DIM, length, HEAD_DIM)


def cached_attention(layer, x, angles, cache, start, first, global_head_first=None):
    end = start + x.size(1)
    q, k, v = (heads(y) for y in layer.qkv(layer.norm_attn(x)).chunk(3, dim=-1))
    q = rotary(q, angles).transpose(1, 2)
    cache[0, :, :, start:end] = rotary(k, angles).transpose(1, 2)
    cache[1, :, :, start:end] = v.transpose(1, 2)
    k, v = cache[:, :, :, first:end].unbind()
    mask = None
    if x.size(1) > 1:
        pos = torch.arange(start, end, device=x.device)
        mask = pos[:, None] >= torch.arange(first, end, device=x.device)
    if global_head_first is None:
        attended = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
    else:
        assert x.size(1) == 1
        full_k, full_v = cache[:, :, :1, global_head_first:end].unbind()
        global_head = F.scaled_dot_product_attention(q[:, :1], full_k, full_v)
        local_heads = F.scaled_dot_product_attention(q[:, 1:], k[:, 1:], v[:, 1:])
        attended = torch.cat((global_head, local_heads), dim=1)
    return x + layer.out(attended.transpose(1, 2).flatten(-2))


class Stream:
    """Single uninterrupted document, with preallocated writer and decoder KV."""

    def __init__(self, model, length):
        self.model = model
        self.local = [kv_cache(layer, length, model.embed.weight) for layer in model.decoder]
        if model.shape.writer_attention == "completed":
            self.history = [None] * model.shape.writer_depth
            self.writer_kv = None
        else:
            self.writer = [kv_cache(layer, length, model.embed.weight) for layer in getattr(model, "writer", ())]
        self.bank = []
        self.projected = {}
        self.tokens = torch.empty((1, length), dtype=torch.long, device=model.embed.weight.device)

    def refresh(self, pos):
        m = self.model
        span = m.shape.span
        start = pos - span
        if m.shape.writer_attention == "completed":
            mask = torch.ones((1, span, pos), device=self.tokens.device, dtype=torch.bool)
            memory, self.history = m.write_block(self.tokens[:, start:pos], m.angles[start:pos], self.history, mask)
            read = m.reads[str(m.shape.decoder_depth - 1)]
            current = read.project(memory, m.angles[start + 1 : pos + 1])
            if self.writer_kv is not None and read.full_history:
                current = tuple(torch.cat((old, new), dim=1) for old, new in zip(self.writer_kv, current, strict=True))
            self.writer_kv = current
            return
        x = m.writer_embed(self.tokens[:, start:pos])
        for layer, cache in zip(m.writer, self.writer, strict=True):
            x = layer.mlp(cached_attention(layer, x, m.angles[start:pos], cache, start, 0))
        rows = m.shape.recent_rows_per_block or span
        self.bank.insert(0, m.memory_norm(x[:, -rows:]))
        del self.bank[m.shape.history :]
        memory = torch.cat(self.bank, dim=1)
        for key, read in m.reads.items():
            self.projected[key] = tuple(heads(t).transpose(1, 2) for t in read.key_value(memory).chunk(2, dim=-1))

    def step(self, previous, pos):
        m = self.model
        cfg = m.shape
        if pos:
            self.tokens[:, pos - 1 : pos] = previous
        if cfg.writer_depth and pos and pos % cfg.span == 0:
            self.refresh(pos)
        x = m.embed(previous)
        for i, (layer, cache) in enumerate(zip(m.decoder, self.local, strict=True)):
            first = 1 if pos else 0  # BOS is in its own packed-document segment.
            global_head_first = first if i == cfg.global_head_layer else None
            global_layer = cfg.decoder_global_last and i == cfg.decoder_depth - 1
            if cfg.decoder_attention == "local" and not global_layer:
                first = max(first, pos // cfg.span * cfg.span)
            if cfg.decoder_attention == "window" and not global_layer:
                first = max(first, pos + 1 - (cfg.decoder_window or cfg.span))
            x = cached_attention(layer, x, m.angles[pos : pos + 1], cache, pos, first, global_head_first)
            key = str(i)
            if cfg.writer_attention == "completed" and key in m.reads and pos >= cfg.span:
                read = m.reads[key]
                if pos % cfg.span == 0:
                    recent = tuple(t.transpose(1, 2) for t in cache[:, :, :, pos + 1 - cfg.span : pos + 1].unbind())
                    self.projected[key] = tuple(t.transpose(1, 2) for t in read.bank(self.writer_kv, recent))
            if key in self.projected:
                read = m.reads[key]
                q = heads(read.query(read.norm(x)))
                if read.use_rope:
                    q = rotary(q, m.angles[pos : pos + 1])
                q = q.transpose(1, 2)
                y = F.scaled_dot_product_attention(q, *self.projected[key])
                x = x + read.out(y.transpose(1, 2).flatten(-2))
            x = layer.mlp(x)
        return m.head(m.final(x))


@torch.inference_mode()
def measurement(model, prompt, steps):
    length = prompt.size(1)
    stream = Stream(model, length + steps)
    previous = prompt.new_full((1, 1), model.eos)
    for pos in range(length):
        stream.step(previous, pos)
        previous = prompt[:, pos : pos + 1]
    torch.cuda.synchronize()
    start = perf_counter()
    for pos in range(length, length + steps):
        logits = stream.step(previous, pos)
        logits[..., model.eos] = -torch.inf  # Fixed-length single-document generation.
        previous = logits.argmax(-1)
    torch.cuda.synchronize()
    return steps / (perf_counter() - start)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoints", type=Path, nargs="+")
    parser.add_argument("--context", type=int, default=4096)
    parser.add_argument("--steps", type=int, default=512)
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    samples = {}
    for trial in range(args.repeats + 1):
        paths = args.checkpoints[trial % len(args.checkpoints) :] + args.checkpoints[: trial % len(args.checkpoints)]
        for path in paths:
            ck = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
            recipe = ck["recipe"]
            cfg = Shape(**recipe["shape"])
            model = BelayLM(cfg, recipe["vocab"], recipe["eos"], args.context + args.steps)
            state = dict(ck["model"])
            del state["angles"]
            assert model.load_state_dict(state, strict=False).missing_keys == ["angles"]
            model = model.cuda().to(dtype=torch.bfloat16).eval()
            # Match the training autocast path's FP32 rotary angle table.
            model.angles = torch.arange(args.context + args.steps, device="cuda")[:, None] * (
                10000 ** (-torch.arange(0, HEAD_DIM, 2, device="cuda") / HEAD_DIM)
            )
            gen = torch.Generator().manual_seed(43)
            prompt = torch.randint(2, recipe["vocab"], (1, args.context), generator=gen).cuda()
            with sdpa_kernel([SDPBackend.FLASH_ATTENTION, SDPBackend.EFFICIENT_ATTENTION, SDPBackend.MATH]):
                rate = measurement(model, prompt, args.steps)
            print(json.dumps(dict(event="trial", checkpoint=path.name, trial=trial, tokens_per_second=rate)), flush=True)
            if trial:
                samples.setdefault(path.name, []).append(rate)
            del model, ck, state
    print(
        json.dumps(
            dict(
                event="frontier",
                context=args.context,
                steps=args.steps,
                device=torch.cuda.get_device_name(),
                torch=torch.__version__,
                median_tokens_per_second={k: median(v) for k, v in samples.items()},
            )
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
