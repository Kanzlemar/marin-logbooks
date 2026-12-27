# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Torch implementation of Levanter's AdamH update for linear matrices."""

import math
from collections.abc import Iterable

import torch
from torch import Tensor


class AdamH(torch.optim.Optimizer):
    """Apply the Adam direction at a relative matrix step and preserve its norm."""

    def __init__(
        self,
        params: Iterable[Tensor],
        lr: float,
        betas: tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
    ):
        matrices = tuple(params)
        if not matrices or any(param.ndim != 2 for param in matrices):
            raise ValueError("AdamH expects separate rank-two linear weights")
        super().__init__(matrices, {"lr": lr, "betas": betas, "eps": eps})

    @torch.no_grad()
    def step(self, closure=None):
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        else:
            loss = None
        for group in self.param_groups:
            beta1, beta2 = group["betas"]
            for param in group["params"]:
                grad = param.grad
                if grad is None:
                    continue
                state = self.state[param]
                if not state:
                    state["step"] = 0
                    state["exp_avg"] = torch.zeros_like(param)
                    state["exp_avg_sq"] = torch.zeros_like(param)
                state["step"] += 1
                step = state["step"]
                mean, variance = state["exp_avg"], state["exp_avg_sq"]
                mean.lerp_(grad, 1 - beta1)
                variance.mul_(beta2).addcmul_(grad, grad, value=1 - beta2)
                direction = variance.sqrt().div_(math.sqrt(1 - beta2**step)).add_(group["eps"])
                direction.reciprocal_().mul_(mean).div_(1 - beta1**step)

                norm = torch.linalg.vector_norm(param)
                direction_norm = torch.linalg.vector_norm(direction).clamp_min(1e-10)
                param.sub_(direction.mul_(group["lr"] * norm / direction_norm))
                param.mul_(norm / torch.linalg.vector_norm(param))
        return loss


@torch.no_grad()
def matched_angular_rate(matrices: Iterable[Tensor], adam_lr: float, eps: float) -> float:
    """Match the median matrix's relative Adam step before its first projection."""
    ratios = []
    for param in matrices:
        grad = param.grad
        if grad is None:
            raise ValueError("Use the shared fork's first gradient for every matrix")
        first_direction = grad / (grad.abs() + eps)
        ratios.append(torch.linalg.vector_norm(first_direction) / torch.linalg.vector_norm(param))
    return adam_lr * float(torch.stack(ratios).median())
