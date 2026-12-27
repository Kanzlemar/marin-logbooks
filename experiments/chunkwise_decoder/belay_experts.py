# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Compare expert selection granularity in a completed-block writer."""

from itertools import pairwise

import torch
from torch import Tensor, nn
from torch.nn import functional as F

EXPERTS = 8
ACTIVE_EXPERTS = 2
POOL_EXPERTS = 4


def grouped_linear(x: Tensor, weights: Tensor, offsets: Tensor) -> Tensor:
    """Apply each matrix only to tokens dispatched to that expert."""
    if x.is_cuda:
        return torch._grouped_mm(x, weights.to(dtype=x.dtype), offs=offsets)
    boundaries = [0, *offsets.tolist()]
    return torch.cat([x[start:end] @ weights[index] for index, (start, end) in enumerate(pairwise(boundaries))])


class WriterExperts(nn.Module):
    def __init__(self, width: int, routing: str):
        super().__init__()
        self.routing = routing
        hidden = (3 * width) // ACTIVE_EXPERTS
        self.router = nn.Linear(width, EXPERTS, bias=False)
        if routing == "pool":
            self.pool = nn.Linear(width, EXPERTS, bias=False)
        self.up = nn.Parameter(torch.empty(EXPERTS, width, 2 * hidden))
        self.down = nn.Parameter(torch.empty(EXPERTS, hidden, width))
        nn.init.normal_(self.up, std=0.5 / width**0.5)
        nn.init.normal_(self.down, std=0.25 / hidden**0.5)

    def forward(self, x: Tensor, documents: Tensor, span: int) -> tuple[Tensor, Tensor, Tensor]:
        width = x.size(-1)
        rows = x.reshape(-1, span, width)
        if self.routing != "token":
            docs = documents.reshape(-1, span)
            same_doc = (docs.unsqueeze(-1) == docs.unsqueeze(-2)).to(dtype=x.dtype)
            summary = (same_doc @ rows) / same_doc.sum(dim=-1, keepdim=True)
        if self.routing == "block":
            logits = self.router(summary).float()
        else:
            logits = self.router(rows).float()
        if self.routing == "pool":
            pool_prob = self.pool(summary).float().softmax(dim=-1)
            pool_indices = pool_prob.topk(POOL_EXPERTS, dim=-1).indices
            pool_mask = torch.zeros_like(logits, dtype=torch.bool).scatter_(-1, pool_indices, True)
            weights = logits.masked_fill(~pool_mask, -torch.inf).softmax(dim=-1)
        else:
            weights = logits.softmax(dim=-1)
        combine, ids = weights.topk(ACTIVE_EXPERTS, dim=-1)
        if self.routing == "pool":
            combine = combine * (EXPERTS / POOL_EXPERTS) * pool_prob.gather(-1, ids).sqrt()
        routes = ids.flatten()
        order = routes.argsort()
        counts = torch.zeros(EXPERTS, dtype=torch.int32, device=x.device)
        counts.scatter_add_(0, routes, torch.ones_like(routes, dtype=torch.int32))
        offsets = counts.cumsum(0, dtype=torch.int32)
        inputs = x.flatten(0, 1).index_select(0, order // ACTIVE_EXPERTS).contiguous()
        if x.is_cuda:
            inputs = inputs.to(dtype=torch.bfloat16)
        gate, values = grouped_linear(inputs, self.up, offsets).chunk(2, dim=-1)
        output = grouped_linear(F.silu(gate) * values, self.down, offsets)
        output = output[order.argsort()].view(*x.shape[:2], ACTIVE_EXPERTS, width)
        output = (output * (ACTIVE_EXPERTS * combine).reshape(*x.shape[:2], ACTIVE_EXPERTS, 1).to(output.dtype)).sum(
            dim=-2
        )
        selected = F.one_hot(ids, EXPERTS)
        fraction = counts.float() / routes.numel()
        balance = EXPERTS * (fraction * weights.mean(dim=(0, 1))).sum()
        if self.routing == "pool":
            pool_fraction = F.one_hot(pool_indices, EXPERTS).float().mean(dim=(0, 1, 2))
            balance = 0.5 * (balance + EXPERTS * (pool_fraction * pool_prob.mean(dim=(0, 1))).sum())
        touched = selected.bool().any(dim=(1, 2)).float().sum(dim=-1).mean()
        return output, balance, touched
