"""Neural-network building blocks on top of Tensor."""
from __future__ import annotations

import numpy as np

from .tensor import Tensor, no_grad


class Module:
    training = True

    def parameters(self) -> list[Tensor]:
        params = []
        for v in vars(self).values():
            if isinstance(v, Tensor) and v.requires_grad:
                params.append(v)
            elif isinstance(v, Module):
                params += v.parameters()
            elif isinstance(v, (list, tuple)):
                for item in v:
                    if isinstance(item, Module):
                        params += item.parameters()
        return params

    def zero_grad(self) -> None:
        for p in self.parameters():
            p.zero_grad()

    def train(self, mode: bool = True) -> Module:
        for v in vars(self).values():
            if isinstance(v, Module):
                v.train(mode)
            elif isinstance(v, (list, tuple)):
                for item in v:
                    if isinstance(item, Module):
                        item.train(mode)
        self.training = mode
        return self

    def eval(self) -> Module:
        return self.train(False)

    def __call__(self, x: Tensor) -> Tensor:
        return self.forward(x)

    def forward(self, x: Tensor) -> Tensor:
        raise NotImplementedError

    def num_parameters(self) -> int:
        return sum(p.data.size for p in self.parameters())

    def state_dict(self) -> list[np.ndarray]:
        return [p.data.copy() for p in self.parameters()]

    def load_state_dict(self, state: list[np.ndarray]) -> None:
        for p, s in zip(self.parameters(), state, strict=True):
            p.data[...] = s


class Linear(Module):
    """y = x @ W + b, with He (ReLU) or Xavier (tanh) initialisation."""

    def __init__(self, n_in: int, n_out: int, rng: np.random.Generator | None = None, init: str = "he"):
        rng = rng or np.random.default_rng()
        scale = np.sqrt(2.0 / n_in) if init == "he" else np.sqrt(1.0 / n_in)
        self.W = Tensor(rng.normal(0, scale, (n_in, n_out)), requires_grad=True)
        self.b = Tensor(np.zeros((1, n_out)), requires_grad=True)

    def forward(self, x: Tensor) -> Tensor:
        return x @ self.W + self.b


class ReLU(Module):
    def forward(self, x):
        return x.relu()


class Tanh(Module):
    def forward(self, x):
        return x.tanh()


class Dropout(Module):
    """Inverted dropout: scales at train time so eval needs no change."""

    def __init__(self, p: float = 0.5, rng: np.random.Generator | None = None):
        self.p = p
        self.rng = rng or np.random.default_rng()

    def forward(self, x):
        if not self.training or self.p == 0:
            return x
        mask = (self.rng.random(x.shape) >= self.p) / (1 - self.p)
        return x * mask


class Sequential(Module):
    def __init__(self, *layers: Module):
        self.layers = list(layers)

    def forward(self, x):
        for layer in self.layers:
            x = layer(x)
        return x


def MLP(sizes: list[int], activation: str = "relu", dropout: float = 0.0, seed: int | None = None) -> Sequential:
    rng = np.random.default_rng(seed)
    layers: list[Module] = []
    for i, (a, b) in enumerate(zip(sizes[:-1], sizes[1:])):
        layers.append(Linear(a, b, rng, init="he" if activation == "relu" else "xavier"))
        if i < len(sizes) - 2:
            layers.append(ReLU() if activation == "relu" else Tanh())
            if dropout:
                layers.append(Dropout(dropout, rng))
    return Sequential(*layers)


# ---- losses ---------------------------------------------------------------------
def cross_entropy(logits: Tensor, targets: np.ndarray) -> Tensor:
    """Mean negative log-likelihood of integer class `targets`."""
    n = logits.shape[0]
    return -logits.log_softmax(axis=1)[np.arange(n), np.asarray(targets)].mean()


def mse(pred: Tensor, target) -> Tensor:
    return ((pred - target) ** 2).mean()


def accuracy(logits: Tensor, targets: np.ndarray) -> float:
    return float((logits.data.argmax(axis=1) == np.asarray(targets)).mean())


def predict(model: Module, x: np.ndarray) -> np.ndarray:
    model.eval()
    with no_grad():
        out = model(Tensor(x)).data
    model.train()
    return out
