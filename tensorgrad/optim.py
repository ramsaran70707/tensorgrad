"""Optimizers and learning-rate schedules."""
from __future__ import annotations

import math

import numpy as np

from .tensor import Tensor


class Optimizer:
    def __init__(self, params: list[Tensor], lr: float):
        self.params = list(params)
        self.lr = lr

    def zero_grad(self) -> None:
        for p in self.params:
            p.zero_grad()

    def step(self) -> None:
        raise NotImplementedError


class SGD(Optimizer):
    """SGD with optional (Nesterov) momentum and L2 weight decay."""

    def __init__(self, params, lr=0.01, momentum=0.0, nesterov=False, weight_decay=0.0):
        super().__init__(params, lr)
        self.momentum, self.nesterov, self.wd = momentum, nesterov, weight_decay
        self.v = [np.zeros_like(p.data) for p in self.params]

    def step(self):
        for p, v in zip(self.params, self.v):
            if p.grad is None:
                continue
            g = p.grad + self.wd * p.data
            if self.momentum:
                v *= self.momentum
                v += g
                g = g + self.momentum * v if self.nesterov else v
            p.data -= self.lr * g


class Adam(Optimizer):
    """Adam with bias correction; `weight_decay` gives decoupled AdamW."""

    def __init__(self, params, lr=1e-3, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.0):
        super().__init__(params, lr)
        self.b1, self.b2 = betas
        self.eps, self.wd = eps, weight_decay
        self.m = [np.zeros_like(p.data) for p in self.params]
        self.v = [np.zeros_like(p.data) for p in self.params]
        self.t = 0

    def step(self):
        self.t += 1
        for p, m, v in zip(self.params, self.m, self.v):
            if p.grad is None:
                continue
            m[...] = self.b1 * m + (1 - self.b1) * p.grad
            v[...] = self.b2 * v + (1 - self.b2) * p.grad ** 2
            m_hat = m / (1 - self.b1 ** self.t)
            v_hat = v / (1 - self.b2 ** self.t)
            if self.wd:
                p.data -= self.lr * self.wd * p.data
            p.data -= self.lr * m_hat / (np.sqrt(v_hat) + self.eps)


class CosineSchedule:
    """Linear warm-up followed by cosine decay to `min_lr`."""

    def __init__(self, opt: Optimizer, total_steps: int, warmup: int = 0, min_lr: float = 0.0):
        self.opt, self.total, self.warmup, self.min_lr = opt, total_steps, warmup, min_lr
        self.base = opt.lr
        self.step_num = 0

    def step(self) -> float:
        self.step_num += 1
        s = self.step_num
        if s <= self.warmup:
            lr = self.base * s / max(1, self.warmup)
        else:
            progress = min(1.0, (s - self.warmup) / max(1, self.total - self.warmup))
            lr = self.min_lr + 0.5 * (self.base - self.min_lr) * (1 + math.cos(math.pi * progress))
        self.opt.lr = lr
        return lr
