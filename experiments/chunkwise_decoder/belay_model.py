# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Scratch-trained dense and chunkwise LMs for the Belay comparison."""

from dataclasses import dataclass, replace
from math import sqrt

import torch
from torch import Tensor, nn
from torch.nn import functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel
from torch.nn.attention.flex_attention import create_block_mask, flex_attention

from experiments.chunkwise_decoder.belay_experts import EXPERTS, WriterExperts

HEAD_DIM = 64
RMS_EPS = 1e-5
RUNGS = {256: (2, 2, 4), 384: (3, 3, 5), 512: (4, 4, 6), 768: (6, 6, 8), 1024: (8, 8, 12), 1280: (10, 10, 14)}


@dataclass(frozen=True)
class Shape:
    writer_width: int = 512
    decoder_width: int = 384
    writer_depth: int = 4
    decoder_depth: int = 4
    span: int = 64
    history: int = 2
    recent_rows_per_block: int | None = None
    row_stride: int = 1
    pooling: str = "last"
    writer_attention: str = "causal"
    decoder_attention: str = "local"
    decoder_window: int | None = None
    cross_every: int = 1
    readout: str = "cross"
    cross_rope: bool = False
    tied_writer: bool = False
    shared_kv: bool = False
    read_ratio: int = 1
    writer_mix: bool = False
    archive: str = "none"
    decoder_width_divisor: int = 0
    routing: str = "none"
    read_prefix: int | None = None
    read_before_self_attention: bool = False
    shared_embedding: bool = False
    embedding_residual: bool = False
    boundary_loss_weight: float = 1.0
    decoder_global_last: bool = False
    global_head_layer: int | None = None  # Zero-based decoder layer.
    auxiliary_boundary_weight: float = 0.0
    feedback: bool = False
    full_history: bool = False
    blend_previous: bool = False


# Each entry isolates a hypothesis from the causal writer reference.
VARIANTS = {
    "dense": ("Dense causal control", {}),
    "dense-narrow": ("Full-context causal control at the chunkwise decoder's width and depth", {}),
    "dense-narrow-window": (
        "Use the chunkwise decoder's sliding window without a writer",
        {"writer_depth": 0, "decoder_attention": "window"},
    ),
    "dense-narrow-window256": (
        "Retain 256 tokens in the narrow dense decoder without a writer",
        {"writer_depth": 0, "decoder_attention": "window", "span": 256},
    ),
    "dense-narrow-global-last": (
        "Give the narrow decoder one full-context layer without a writer",
        {"writer_depth": 0, "decoder_attention": "window", "decoder_global_last": True},
    ),
    "local-only": ("Decoder with resets and no memory", {}),
    "causal": ("Two completed blocks from a causal writer", {}),
    "block": ("Full within-block mixing in the writer", {"writer_attention": "block"}),
    "writer-local": ("Completed blocks encode independently", {"writer_attention": "independent"}),
    "span16": ("Spend writer bandwidth on much fresher memory", {"span": 16}),
    "span32": ("Reduce the delay before new context reaches the writer", {"span": 32}),
    "span128": ("Amortize a single writer refresh over 128 predictions", {"span": 128}),
    "span256": ("Test how far refresh delay can stretch", {"span": 256}),
    "recent-one": ("Use a smaller K/V bank with only the latest block", {"history": 1}),
    "recent-four": ("Preserve more exact token rows from completed blocks", {"history": 4}),
    "sample4": ("Subsample memory to favor a longer bank at fixed read bandwidth", {"row_stride": 4}),
    "mean4": ("Keep all writer rows via pooled memory", {"row_stride": 4, "pooling": "mean"}),
    "cross-alternate": ("Place writer reads in alternate decoder layers", {"cross_every": 2}),
    "cross-last": ("Inject long context only after local decoding layers", {"cross_every": -1}),
    "add-memory": ("Provide a pooled memory residual instead of attention", {"readout": "add"}),
    "gated-cross": ("Let local hidden states gate the memory update", {"readout": "gated"}),
    "cross-rope": ("Expose exact write/read distances to cross-attention", {"cross_rope": True}),
    "sliding-decoder": ("Carry the decoder KV across refreshes in a local window", {"decoder_attention": "window"}),
    "loop-writer": ("Reuse one writer layer across recurrent depth", {"tied_writer": True}),
    "writer-window": (
        "Limit writer attention to four blocks, saving global-attention work",
        {"writer_attention": "window"},
    ),
    "writer-hybrid": ("Alternate independent-block and global writer layers", {"writer_attention": "hybrid"}),
    "layer-mixture": ("Blend shallow token-detail and deep writer representations", {"writer_mix": True}),
    "shared-kv": ("Project each memory row once for all decoder layers", {"shared_kv": True}),
    "low-rank-read": ("Read fewer cross-attention channels while retaining decoder width", {"read_ratio": 2}),
    "perceiver": (
        "Use learned resampling queries for one quarter as many memory rows",
        {"pooling": "resample", "row_stride": 4},
    ),
    "archive-all": ("Keep one pooled row per older block alongside exact recent rows", {"archive": "all"}),
    "archive-dilated": ("Cover four older timescales with a bounded sparse archive", {"archive": "dilated"}),
    "archive-topk": ("Select four older blocks using the latest completed block as the query", {"archive": "topk"}),
    "half-decoder": (
        "Shift inference bandwidth toward the block writer with a half-width decoder",
        {"decoder_width_divisor": 2},
    ),
    "wide-decoder": ("Spend more decode bandwidth on local language modeling", {"decoder_width_divisor": 1}),
    "token-moe": ("Route each writer token independently as the sparse control", {"routing": "token"}),
    "block-moe": ("Pin two experts per completed block and document segment", {"routing": "block"}),
    "pool-moe": ("Choose a fixed pool per block and route tokens within that pool", {"routing": "pool"}),
    "early-read": ("Read writer memory at the first eight positions and propagate it locally", {"read_prefix": 8}),
    "cross-before": (
        "Condition each decoder layer before its local attention mixes positions",
        {"read_before_self_attention": True},
    ),
    "shared-embedding": ("Give the writer and decoder a shared learned token embedding", {"shared_embedding": True}),
    "embedding-residual": (
        "Preserve the writer input embedding as a direct residual in its memory rows",
        {"embedding_residual": True},
    ),
    "boundary-weighted": ("Double the training loss weight on the first eight positions", {"boundary_loss_weight": 2.0}),
    "decoder-depth": ("Trade writer layers for deeper local decoding at the same widths", {}),
    "decoder-global-last": (
        "Give the final decoder layer full-context attention while earlier layers stay local",
        {"decoder_global_last": True},
    ),
    "writer-boundary-loss": (
        "Train the writer's last row to predict the first target of the next block",
        {"auxiliary_boundary_weight": 0.2},
    ),
    "sliding-block-moe": (
        "Combine a sliding decoder with one expert selection per completed writer block",
        {"decoder_attention": "window", "routing": "block"},
    ),
    "window-block-moe": (
        "Limit each sparsely routed writer layer to four blocks of attention",
        {"writer_attention": "window", "routing": "block"},
    ),
    "sliding-writer-window": (
        "Keep the decoder's sliding KV while limiting the writer to four blocks of attention",
        {"decoder_attention": "window", "writer_attention": "window"},
    ),
    "span256-sliding64": (
        "Refresh the writer every 256 tokens with a 64-token sliding decoder window",
        {"span": 256, "decoder_attention": "window", "decoder_window": 64},
    ),
    "span64-sliding256": (
        "Use a 256-token sliding decoder window with a 64-token writer refresh",
        {"decoder_attention": "window", "decoder_window": 256},
    ),
    "span256-sliding256": (
        "Keep a 256-token sliding decoder window across 256-token writer refreshes",
        {"span": 256, "decoder_attention": "window"},
    ),
    "span256-pool4": (
        "Pool the 256-token writer blocks to match the causal writer's 128-row read bank",
        {"span": 256, "pooling": "mean", "row_stride": 4},
    ),
    "span256-block-moe": (
        "Keep one expert selection per document segment in a 256-token writer block",
        {"span": 256, "routing": "block"},
    ),
}


# Hold the rolling decoder and final-layer read fixed for leave-one-out comparisons.
for name, feedback, full_history, blend in (
    ("recent", False, False, False),
    ("full", True, True, True),
    ("no-feedback", False, True, True),
    ("no-archive", True, False, True),
    ("no-blend", True, True, False),
):
    VARIANTS[f"memor-{name}"] = (
        f"Completed-block memory with {name} configuration",
        dict(
            span=256,
            history=1,
            writer_attention="completed",
            decoder_attention="window",
            decoder_window=256,
            cross_every=-1,
            cross_rope=True,
            feedback=feedback,
            full_history=full_history,
            blend_previous=blend,
        ),
    )


# Every frontier arm exposes the latest 128 exact rows and keeps 256 local tokens.
for interval in (16, 64, 256):
    for reader in ("half", "standard"):
        VARIANTS[f"frontier-{interval}-{reader}"] = (
            f"Refresh every {interval} tokens with a {reader}-width rolling decoder",
            dict(
                span=interval,
                history=max(1, 128 // interval),
                recent_rows_per_block=min(interval, 128),
                decoder_attention="window",
                decoder_window=256,
                decoder_width_divisor=2 if reader == "half" else 0,
            ),
        )


for placement in ("middle", "last"):
    for family in ("writer", "reader"):
        VARIANTS[f"one-head-{family}-{placement}"] = (
            f"Give one self-attention head full history in the {placement} decoder layer",
            {
                "decoder_attention": "window",
                "decoder_window": 256,
                **({"writer_depth": 0} if family == "reader" else {}),
            },
        )


def shape_for(variant: str, width: int) -> Shape:
    writer_depth, decoder_depth, dense_depth = RUNGS[width]
    shape = Shape(width, max(HEAD_DIM, (width * 3 // 4) // HEAD_DIM * HEAD_DIM), writer_depth, decoder_depth)
    if variant == "dense":
        return replace(shape, writer_depth=0, decoder_width=width, decoder_depth=dense_depth, decoder_attention="full")
    if variant == "dense-narrow":
        return replace(shape, writer_depth=0, decoder_attention="full")
    if variant == "local-only":
        return replace(shape, writer_depth=0)
    if variant == "decoder-depth":
        return replace(shape, writer_depth=writer_depth // 2, decoder_depth=decoder_depth + decoder_depth // 2)
    shape = replace(shape, **VARIANTS[variant][1])
    if variant.startswith("one-head-"):
        layer = (decoder_depth - 1) // 2 if variant.endswith("-middle") else decoder_depth - 1
        shape = replace(shape, global_head_layer=layer)
    if shape.decoder_width_divisor:
        shape = replace(shape, decoder_width=width // shape.decoder_width_divisor)
    return shape


def read_width(shape: Shape) -> int:
    return max(HEAD_DIM, (shape.decoder_width // shape.read_ratio) // HEAD_DIM * HEAD_DIM)


def rotary(x: Tensor, angles: Tensor) -> Tensor:
    left, right = x.chunk(2, dim=-1)
    cos, sin = angles.cos().unsqueeze(-2), angles.sin().unsqueeze(-2)
    cos, sin = cos.to(dtype=x.dtype), sin.to(dtype=x.dtype)
    return torch.cat((left * cos - right * sin, right * cos + left * sin), dim=-1)


def attention(q: Tensor, k: Tensor, v: Tensor, mask: Tensor | object) -> Tensor:
    q, k, v = (value.transpose(-3, -2) for value in (q, k, v))
    if isinstance(mask, Tensor):
        # The cuDNN planner rejects the packed, broadcast mask on Hopper.
        with sdpa_kernel([SDPBackend.EFFICIENT_ATTENTION, SDPBackend.MATH]):
            y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask.unsqueeze(-3))
    else:
        y = compiled_flex(q.contiguous(), k.contiguous(), v.contiguous(), block_mask=mask)
    return y.transpose(-3, -2).flatten(-2)


compiled_flex = torch.compile(flex_attention, dynamic=False)


def packed_mask(documents: Tensor, mode: str, span: int):
    """Use the same document boundaries for dense, writer, and decoder attention."""
    batch, length = documents.shape

    def allowed(b, _h, q, k):
        in_document = documents[b, q] == documents[b, k]
        if mode == "block":
            return in_document & (q // span >= k // span)
        if mode == "independent":
            return in_document & (q // span == k // span)
        if mode == "window":
            return in_document & (q >= k) & (q - k < span)
        return in_document & (q >= k)

    if documents.is_cuda:
        return create_block_mask(allowed, batch, None, length, length, device=documents.device, _compile=True)
    pos = torch.arange(length, device=documents.device)
    return allowed(torch.arange(batch)[:, None, None], None, pos[None, :, None], pos[None, None, :])


class Layer(nn.Module):
    def __init__(self, width: int, routing: str = "none"):
        super().__init__()
        hidden = 3 * width
        self.norm_attn = nn.RMSNorm(width, eps=RMS_EPS)
        self.qkv = nn.Linear(width, 3 * width, bias=False)
        self.out = nn.Linear(width, width, bias=False)
        self.norm_mlp = nn.RMSNorm(width, eps=RMS_EPS)
        self.experts = None if routing == "none" else WriterExperts(width, routing)
        if self.experts is None:
            self.up = nn.Linear(width, 2 * hidden, bias=False)
            self.down = nn.Linear(hidden, width, bias=False)

    def project(self, x: Tensor, angles: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        q, k, v = (y.unflatten(-1, (-1, HEAD_DIM)) for y in self.qkv(self.norm_attn(x)).chunk(3, dim=-1))
        return rotary(q, angles), rotary(k, angles), v

    def self_attention(self, x: Tensor, angles: Tensor, mask, global_head_mask=None) -> Tensor:
        q, k, v = self.project(x, angles)
        if global_head_mask is None:
            y = attention(q, k, v, mask)
        else:
            global_head = attention(q[..., :1, :], k[..., :1, :], v[..., :1, :], global_head_mask)
            local_heads = attention(q[..., 1:, :], k[..., 1:, :], v[..., 1:, :], mask)
            y = torch.cat((global_head, local_heads), dim=-1)
        return x + self.out(y)

    def mlp(self, x: Tensor) -> Tensor:
        gate, value = self.up(self.norm_mlp(x)).chunk(2, dim=-1)
        return x + self.down(F.silu(gate) * value)


class MemoryRead(nn.Module):
    def __init__(self, shape: Shape):
        super().__init__()
        self.mode = shape.readout
        self.use_rope = shape.cross_rope
        self.read_prefix = shape.read_prefix
        width = shape.decoder_width
        read = read_width(shape)
        if self.mode == "add":
            self.out = nn.Linear(shape.writer_width, width, bias=False)
        else:
            self.norm = nn.RMSNorm(width, eps=RMS_EPS)
            self.query = nn.Linear(width, read, bias=False)
            self.key_value = None if shape.shared_kv else nn.Linear(shape.writer_width, 2 * read, bias=False)
            self.out = nn.Linear(read, width, bias=False)
        if self.mode == "gated":
            self.gate = nn.Linear(width, 1, bias=False)

    def forward(self, x: Tensor, memory: Tensor, mask: Tensor, q_angles: Tensor, kv_angles: Tensor) -> Tensor:
        query = x[:, : self.read_prefix]
        mask = mask[:, : self.read_prefix]
        if self.mode == "add":
            selected = mask.to(dtype=x.dtype)
            pooled = (selected @ memory) / selected.sum(dim=-1, keepdim=True).clamp_min(1)
            y = self.out(pooled)
        else:
            x_normed = self.norm(query)
            q = self.query(x_normed).unflatten(-1, (-1, HEAD_DIM))
            kv = memory if self.key_value is None else self.key_value(memory)
            k, v = (y.unflatten(-1, (-1, HEAD_DIM)) for y in kv.chunk(2, dim=-1))
            if self.use_rope:
                q, k = rotary(q, q_angles[:, : self.read_prefix]), rotary(k, kv_angles)
            y = self.out(attention(q, k, v, mask))
            if self.mode == "gated":
                y = y * (2 * self.gate(x_normed).sigmoid())
        if self.read_prefix is not None:
            y = F.pad(y, (0, 0, 0, x.size(1) - y.size(1)))
        return x + y


class CompletedBlockRead(MemoryRead):
    """Read finalized positions once per token, blending only the newest chunk."""

    def __init__(self, shape: Shape):
        super().__init__(shape)
        self.span = shape.span
        self.full_history = shape.full_history
        if shape.blend_previous:
            self.blend = nn.Parameter(torch.zeros(shape.decoder_width // HEAD_DIM, 1))
        else:
            self.blend = None

    def project(self, memory: Tensor, angles: Tensor) -> tuple[Tensor, Tensor]:
        k, v = self.key_value(memory).unflatten(-1, (2, -1, HEAD_DIM)).unbind(-3)
        return rotary(k, angles), v

    def bank(self, writer_kv, local_kv):
        if self.blend is None:
            return writer_kv
        gate = self.blend.sigmoid().to(writer_kv[0].dtype)
        return tuple(
            torch.cat((w[:, : -self.span], torch.lerp(w[:, -self.span :], local, gate)), dim=1)
            for w, local in zip(writer_kv, local_kv, strict=True)
        )

    def read_blocks(self, x, memory, documents, query_docs, angles, local_kv):
        span = self.span
        # Reader position i+1 contains token i. Both sources use that same rotary coordinate.
        writer_kv = self.project(memory, angles[1 : memory.size(1) + 1])
        q = rotary(self.query(self.norm(x)).unflatten(-1, (-1, HEAD_DIM)), angles)
        blocks = [x[:, :span]]
        for end in range(span, x.size(1), span):
            start = 0 if self.full_history else end - span
            recent = tuple(t[:, end - span + 1 : end + 1] for t in local_kv)
            k, v = self.bank(tuple(t[:, start:end] for t in writer_kv), recent)
            mask = query_docs[:, end : end + span, None] == documents[:, None, start:end]
            output = attention(q[:, end : end + span], k, v, mask)
            blocks.append(x[:, end : end + span] + self.out(output))
        return torch.cat(blocks, dim=1)


class BelayLM(nn.Module):
    def __init__(self, shape: Shape, vocab: int, eos: int, context: int):
        super().__init__()
        self.shape, self.eos = shape, eos
        self.embed = nn.Embedding(vocab, shape.decoder_width)
        self.decoder = nn.ModuleList(Layer(shape.decoder_width) for _ in range(shape.decoder_depth))
        self.final = nn.RMSNorm(shape.decoder_width, eps=RMS_EPS)
        self.head = nn.Linear(shape.decoder_width, vocab, bias=False)
        self.register_buffer(
            "angles", torch.arange(context)[:, None] * 10000 ** (-torch.arange(0, HEAD_DIM, 2) / HEAD_DIM)
        )
        if shape.writer_depth:
            if shape.shared_embedding:
                self.writer_input = (
                    nn.Identity()
                    if shape.writer_width == shape.decoder_width
                    else nn.Linear(shape.decoder_width, shape.writer_width, bias=False)
                )
            else:
                self.writer_embed = nn.Embedding(vocab, shape.writer_width)
            depth = 1 if shape.tied_writer else shape.writer_depth
            self.writer = nn.ModuleList(Layer(shape.writer_width, shape.routing) for _ in range(depth))
            self.memory_norm = nn.RMSNorm(shape.writer_width, eps=RMS_EPS)
            indices = (
                (shape.decoder_depth - 1,)
                if shape.cross_every == -1
                else range(0, shape.decoder_depth, shape.cross_every)
            )
            read_type = CompletedBlockRead if shape.writer_attention == "completed" else MemoryRead
            self.reads = nn.ModuleDict({str(index): read_type(shape) for index in indices})
            if shape.shared_kv:
                self.shared_kv = nn.Linear(shape.writer_width, 2 * read_width(shape), bias=False)
            if shape.writer_mix:
                self.writer_mix = nn.Parameter(torch.zeros(shape.writer_depth))
            if shape.pooling == "resample":
                self.resample_query = nn.Parameter(torch.empty(shape.span // shape.row_stride, shape.writer_width))
                nn.init.normal_(self.resample_query, std=0.5)
            if shape.auxiliary_boundary_weight:
                self.writer_auxiliary = nn.Linear(shape.writer_width, shape.decoder_width, bias=False)
        for module in self.modules():
            if isinstance(module, nn.Linear | nn.Embedding):
                nn.init.normal_(module.weight, std=0.5 / sqrt(module.weight.shape[-1]))
            if isinstance(module, Layer):
                down = module.down.weight if module.experts is None else module.experts.down
                with torch.no_grad():
                    module.out.weight.div_(sqrt(max(shape.writer_depth, shape.decoder_depth)))
                    down.div_(sqrt(max(shape.writer_depth, shape.decoder_depth)))

    def _archive(self, hidden: Tensor, docs: Tensor, row_angles: Tensor, chunks: int):
        cfg = self.shape
        end_docs = docs[..., -1]
        row_mask = docs.eq(end_docs.unsqueeze(-1)).unsqueeze(-1).to(dtype=hidden.dtype)
        summary = (hidden * row_mask).sum(dim=-2) / row_mask.sum(dim=-2)
        positions = torch.arange(chunks, device=hidden.device)
        if cfg.archive == "all":
            index = positions[None, :].expand(chunks, -1)
        elif cfg.archive == "dilated":
            distances = torch.tensor([4, 8, 16, 32], device=hidden.device)
            index = positions[:, None] - distances
        else:
            retrieval = F.normalize(summary.float(), dim=-1)
            previous = (positions - 1).clamp_min(0)
            eligible = (positions[:, None] - cfg.history > positions) & (
                end_docs[:, previous, None] == end_docs[:, None]
            )
            score = retrieval[:, previous] @ retrieval.transpose(1, 2)
            index = score.masked_fill(~eligible, -torch.inf).topk(min(4, chunks), dim=-1).indices
        valid = (index >= 0) & (index < positions[:, None] - cfg.history)
        if cfg.archive == "topk":
            valid = valid & eligible.gather(-1, index)
        index = index.clamp_min(0).expand(hidden.size(0), -1, -1)
        lookup = torch.arange(hidden.size(0), device=hidden.device)[:, None, None]
        return summary[lookup, index], end_docs[lookup, index].masked_fill(~valid, -1), row_angles[index, -1]

    def write_block(self, tokens, angles, history, mask):
        """Append one completed block. All layers see the same final states under feedback."""
        x = self.writer_embed(tokens)
        projected = []
        for layer, past in zip(self.writer, history, strict=True):
            q, k, v = layer.project(x, angles)
            if past is not None:
                k = torch.cat((past[0], k), dim=1)
                v = torch.cat((past[1], v), dim=1)
            x = layer.mlp(x + layer.out(attention(q, k, v, mask)))
            projected.append((k, v))
        memory = self.memory_norm(x)
        if self.shape.feedback:
            for index, layer in enumerate(self.writer):
                weights = layer.qkv.weight[self.shape.writer_width :]
                kv = F.linear(layer.norm_attn(memory), weights).unflatten(-1, (2, -1, HEAD_DIM))
                k, v = kv.unbind(-3)
                past = history[index]
                k = rotary(k, angles)
                if past is not None:
                    k = torch.cat((past[0], k), dim=1)
                    v = torch.cat((past[1], v), dim=1)
                projected[index] = (k, v)
        return memory, projected

    def completed_memory(self, tokens, documents):
        span = self.shape.span
        history = [None] * self.shape.writer_depth
        blocks = []
        # The final block has no downstream targets in this sequence.
        for start in range(0, tokens.size(1) - span, span):
            end = start + span
            mask = documents[:, start:end, None] == documents[:, None, :end]
            memory, history = self.write_block(tokens[:, start:end], self.angles[start:end], history, mask)
            blocks.append(memory)
        return torch.cat(blocks, dim=1)

    def _memory(self, tokens: Tensor, documents: Tensor, query_docs: Tensor, compute_auxiliary: bool):
        cfg = self.shape
        batch, length = tokens.shape
        chunks = length // cfg.span
        angles = self.angles[:length]
        hidden = self.writer_input(self.embed(tokens)) if cfg.shared_embedding else self.writer_embed(tokens)
        if cfg.writer_attention == "independent":
            mask_docs = documents.reshape(-1, cfg.span)
            mask = mask_docs.unsqueeze(-1) == mask_docs.unsqueeze(-2)
            hidden = hidden.view(-1, cfg.span, cfg.writer_width)
            writer_angles = (
                angles.view(1, chunks, cfg.span, -1).expand(batch, -1, -1, -1).reshape(-1, cfg.span, angles.size(-1))
            )
        else:
            mode = "causal" if cfg.writer_attention == "hybrid" else cfg.writer_attention
            mask = packed_mask(documents, mode, cfg.span * 4 if mode == "window" else cfg.span)
            writer_angles = angles
        embedded = hidden
        if cfg.writer_attention == "hybrid":
            alternate = packed_mask(documents, "independent", cfg.span)
        if cfg.writer_mix:
            writer_outputs = []
        balance = hidden.new_zeros((), dtype=torch.float32)
        touched = hidden.new_zeros((), dtype=torch.float32)
        for index in range(cfg.writer_depth):
            layer = self.writer[0 if cfg.tied_writer else index]
            active_mask = alternate if cfg.writer_attention == "hybrid" and index % 2 == 0 else mask
            hidden = layer.self_attention(hidden, writer_angles, active_mask)
            if layer.experts is None:
                hidden = layer.mlp(hidden)
            else:
                update, layer_balance, layer_touched = layer.experts(layer.norm_mlp(hidden), documents, cfg.span)
                hidden = hidden + update
                balance = balance + layer_balance / cfg.writer_depth
                touched = touched + layer_touched / cfg.writer_depth
            if cfg.writer_mix:
                writer_outputs.append(hidden)
        if cfg.writer_mix:
            weights = self.writer_mix.softmax(dim=0).to(hidden.dtype)
            hidden = torch.einsum("l,l...->...", weights, torch.stack(writer_outputs))
        if cfg.embedding_residual:
            hidden = hidden + embedded
        hidden = self.memory_norm(hidden).reshape(batch, chunks, cfg.span, cfg.writer_width)
        auxiliary = balance.new_zeros(())
        if compute_auxiliary and cfg.auxiliary_boundary_weight:
            first = tokens[:, cfg.span :: cfg.span].reshape(-1)
            same = documents[:, cfg.span - 1 : -1 : cfg.span] == documents[:, cfg.span :: cfg.span]
            logits = self.head(self.writer_auxiliary(hidden[:, :-1, -1])).flatten(0, 1).float()
            boundary_losses = F.cross_entropy(logits, first, reduction="none")
            auxiliary = (boundary_losses * same.flatten()).sum() / same.sum().clamp_min(1)
        grouped = hidden.reshape(batch, chunks, -1, cfg.row_stride, cfg.writer_width)
        docs = documents.reshape(batch, chunks, -1, cfg.row_stride)
        row_docs = docs[..., -1]
        if cfg.pooling == "mean":
            valid = (docs == row_docs.unsqueeze(-1)).unsqueeze(-1).to(dtype=grouped.dtype)
            rows = (grouped * valid).sum(dim=-2) / valid.sum(dim=-2)
        elif cfg.pooling == "resample":
            scale = cfg.writer_width**-0.5
            same_document = row_docs.unsqueeze(-1) == documents.view(batch, chunks, 1, cfg.span)
            similarity = torch.einsum("rw,bcqw->bcrq", self.resample_query, hidden) * scale
            weights = similarity.float().masked_fill(~same_document, -torch.inf).softmax(dim=-1).to(hidden.dtype)
            rows = weights @ hidden
        else:
            rows = grouped[..., -1, :]
        history = torch.arange(1, cfg.history + 1, device=tokens.device)
        index = torch.arange(chunks, device=tokens.device)[:, None] - history
        previous = index.clamp_min(0)
        row_angles = angles.view(chunks, -1, cfg.row_stride, angles.size(-1))[..., -1, :]
        if cfg.recent_rows_per_block is not None:
            rows = rows[:, :, -cfg.recent_rows_per_block :]
            row_docs = row_docs[:, :, -cfg.recent_rows_per_block :]
            row_angles = row_angles[:, -cfg.recent_rows_per_block :]
        bank = rows[:, previous].flatten(2, 3)
        source_docs = row_docs[:, previous].masked_fill((index < 0)[None, :, :, None], -1).flatten(2, 3)
        kv_angles = row_angles[previous].flatten(1, 2).unsqueeze(0).expand(batch, -1, -1, -1)
        if cfg.archive != "none":
            older, older_docs, older_angles = self._archive(
                hidden, documents.view(batch, chunks, cfg.span), row_angles, chunks
            )
            bank = torch.cat((bank, older), dim=2)
            source_docs = torch.cat((source_docs, older_docs), dim=2)
            kv_angles = torch.cat((kv_angles, older_angles), dim=2)
        cross_mask = (query_docs.view(batch, chunks, cfg.span, 1) == source_docs.unsqueeze(-2)) & (
            source_docs.unsqueeze(-2) >= 0
        )
        if cfg.shared_kv:
            bank = self.shared_kv(bank)
        return bank.flatten(0, 1), cross_mask.flatten(0, 1), kv_angles.flatten(0, 1), balance, touched, auxiliary

    def forward(
        self, tokens: Tensor, *, return_training_details: bool = False
    ) -> Tensor | tuple[Tensor, Tensor, Tensor, Tensor]:
        """Return logits at target positions. Position zero is excluded from the loss."""
        cfg = self.shape
        batch, length = tokens.shape
        angles = self.angles[:length]
        documents = F.pad(tokens[:, :-1].eq(self.eos).to(torch.int32), (1, 0)).cumsum(dim=-1)
        query_docs = F.pad(documents[:, :-1], (1, 0), value=-1)
        x = self.embed(F.pad(tokens[:, :-1], (1, 0), value=self.eos))
        local = cfg.decoder_attention == "local"
        if local:
            docs = query_docs.reshape(-1, cfg.span)
            pos = torch.arange(cfg.span, device=tokens.device)
            mask = (docs.unsqueeze(-1) == docs.unsqueeze(-2)) & (pos[:, None] >= pos)
            x = x.reshape(-1, cfg.span, cfg.decoder_width)
        else:
            mask = packed_mask(query_docs, cfg.decoder_attention, cfg.decoder_window or cfg.span)
        block_angles = angles.reshape(1, -1, cfg.span, angles.size(-1)).expand(batch, -1, -1, -1).flatten(0, 1)
        decoder_angles = block_angles if local else angles
        global_mask = (
            packed_mask(query_docs, "full", cfg.span)
            if cfg.decoder_global_last or cfg.global_head_layer is not None
            else mask
        )
        if cfg.writer_attention == "completed":
            memory = self.completed_memory(tokens, documents)
            balance = touched = auxiliary = x.new_zeros((), dtype=torch.float32)
        elif cfg.writer_depth:
            memory, cross_mask, kv_angles, balance, touched, auxiliary = self._memory(
                tokens, documents, query_docs, self.training and return_training_details
            )
        else:
            balance = touched = auxiliary = x.new_zeros((), dtype=torch.float32)
        for index, layer in enumerate(self.decoder):
            global_layer = cfg.decoder_global_last and index == cfg.decoder_depth - 1
            layout = (batch, length, cfg.decoder_width) if global_layer else x.shape
            layer_angles = angles if global_layer else decoder_angles
            layer_mask = global_mask if global_layer else mask
            head_mask = global_mask if index == cfg.global_head_layer else None
            if cfg.writer_attention == "completed" and index == cfg.decoder_depth - 1:
                q, k, v = layer.project(x, angles)
                x = x + layer.out(attention(q, k, v, mask))
                x = self.reads[str(index)].read_blocks(x, memory, documents, query_docs, angles, (k, v))
                x = layer.mlp(x)
                continue
            if not cfg.read_before_self_attention:
                x = layer.self_attention(x.reshape(layout), layer_angles, layer_mask, head_mask).reshape_as(x)
            if cfg.writer_depth and str(index) in self.reads:
                block = x.reshape(-1, cfg.span, cfg.decoder_width)
                block = self.reads[str(index)](block, memory, cross_mask, block_angles, kv_angles)
                x = block.reshape_as(x)
            if cfg.read_before_self_attention:
                x = layer.self_attention(x.reshape(layout), layer_angles, layer_mask, head_mask).reshape_as(x)
            x = layer.mlp(x)
        logits = self.head(self.final(x.reshape(batch, length, cfg.decoder_width)))
        return (logits, balance, touched, auxiliary) if return_training_details else logits


def training_flops(shape: Shape, length: int, vocab: int) -> int:
    """Count 3x forward matmul work, using unbroken documents and ideal causal triangles."""
    cfg = shape
    chunks = length // cfg.span
    target_rows = chunks * min(cfg.span, cfg.read_prefix or cfg.span)
    local_pairs = chunks * cfg.span * (cfg.span + 1) // 2
    full_pairs = length * (length + 1) // 2
    window = min(length, cfg.decoder_window or cfg.span)
    window_pairs = length * window - window * (window - 1) // 2
    dw, tw = cfg.decoder_width, cfg.writer_width
    # Projection and SwiGLU matrices plus QK/AV. Embeddings are gathers.
    decoder_pairs = {"local": local_pairs, "full": full_pairs, "window": window_pairs}[cfg.decoder_attention]
    forward = 2 * length * vocab * dw + cfg.decoder_depth * (26 * length * dw**2 + 4 * decoder_pairs * dw)
    if cfg.decoder_global_last:
        forward += 4 * (full_pairs - decoder_pairs) * dw
    if cfg.global_head_layer is not None:
        forward += 4 * (full_pairs - decoder_pairs) * HEAD_DIM
    if cfg.writer_attention == "completed":
        written = length - cfg.span
        writer_pairs = cfg.span**2 * (chunks - 1) * chunks // 2
        read_pairs = writer_pairs if cfg.full_history else written * cfg.span
        forward += cfg.writer_depth * (26 * written * tw**2 + 4 * writer_pairs * tw)
        if cfg.feedback:
            forward += cfg.writer_depth * 4 * written * tw**2
        forward += 2 * (length + written) * dw**2 + 4 * written * tw * dw + 4 * read_pairs * dw
        return 3 * forward
    if cfg.writer_depth:
        if cfg.shared_embedding and tw != dw:
            forward += 2 * length * dw * tw
        if cfg.auxiliary_boundary_weight:
            forward += 2 * (chunks - 1) * dw * (tw + vocab)
        writer_window = min(length, 4 * cfg.span)
        hybrid_pairs = (cfg.writer_depth // 2) * full_pairs + ((cfg.writer_depth + 1) // 2) * length * cfg.span
        writer_pairs = {
            "causal": cfg.writer_depth * full_pairs,
            "block": cfg.writer_depth * (full_pairs + local_pairs - length),
            "independent": cfg.writer_depth * length * cfg.span,
            "window": cfg.writer_depth * (length * writer_window - writer_window * (writer_window - 1) // 2),
            "hybrid": hybrid_pairs,
        }[cfg.writer_attention]
        forward += cfg.writer_depth * 26 * length * tw**2 + 4 * writer_pairs * tw
        if cfg.routing != "none":
            forward += cfg.writer_depth * 2 * length * tw * EXPERTS
            if cfg.routing != "token":
                forward += cfg.writer_depth * 2 * length * cfg.span * tw
            if cfg.routing == "pool":
                forward += cfg.writer_depth * 2 * length * tw * EXPERTS
        bank = cfg.history * (cfg.recent_rows_per_block or (cfg.span // cfg.row_stride))
        if cfg.pooling == "resample":
            forward += 4 * length * (cfg.span // cfg.row_stride) * tw
        if cfg.archive == "all":
            bank += chunks
        elif cfg.archive != "none":
            bank += min(chunks, 4) if cfg.archive == "topk" else 4
            if cfg.archive == "topk":
                forward += 2 * chunks**2 * tw
        reads = 1 if cfg.cross_every == -1 else (cfg.decoder_depth - 1) // cfg.cross_every + 1
        if cfg.readout == "add":
            forward += reads * (2 * target_rows * bank * tw + 2 * target_rows * tw * dw)
        else:
            rw = read_width(cfg)
            forward += reads * (4 * target_rows * dw * rw + 4 * target_rows * bank * rw)
            forward += (1 if cfg.shared_kv else reads) * 4 * chunks * bank * tw * rw
            if cfg.readout == "gated":
                forward += 2 * reads * target_rows * dw
    return 3 * forward
