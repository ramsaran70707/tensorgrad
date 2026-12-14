"""Synthetic datasets and a mini-batch iterator."""
from __future__ import annotations

import numpy as np


def spirals(n_per_class: int = 200, classes: int = 3, noise: float = 0.2, seed: int = 0):
    """Interleaved spiral arms: a classic non-linearly-separable benchmark."""
    rng = np.random.default_rng(seed)
    X = np.zeros((n_per_class * classes, 2))
    y = np.zeros(n_per_class * classes, dtype=int)
    for c in range(classes):
        idx = range(n_per_class * c, n_per_class * (c + 1))
        r = np.linspace(0.0, 1, n_per_class)
        t = np.linspace(c * 4, (c + 1) * 4, n_per_class) + rng.normal(0, noise, n_per_class)
        X[idx] = np.c_[r * np.sin(t), r * np.cos(t)]
        y[idx] = c
    return X, y


def moons(n: int = 400, noise: float = 0.1, seed: int = 0):
    rng = np.random.default_rng(seed)
    half = n // 2
    t1 = np.linspace(0, np.pi, half)
    t2 = np.linspace(0, np.pi, n - half)
    X = np.r_[np.c_[np.cos(t1), np.sin(t1)], np.c_[1 - np.cos(t2), 0.5 - np.sin(t2)]]
    X += rng.normal(0, noise, X.shape)
    y = np.r_[np.zeros(half, dtype=int), np.ones(n - half, dtype=int)]
    return X, y


def train_test_split(X, y, test_size: float = 0.2, seed: int = 0):
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(X))
    cut = int(len(X) * (1 - test_size))
    return X[idx[:cut]], X[idx[cut:]], y[idx[:cut]], y[idx[cut:]]


def batches(X, y, batch_size: int, rng: np.random.Generator | None = None):
    idx = (rng or np.random.default_rng()).permutation(len(X))
    for i in range(0, len(X), batch_size):
        j = idx[i:i + batch_size]
        yield X[j], y[j]
