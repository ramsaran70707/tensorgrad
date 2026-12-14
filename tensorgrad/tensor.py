"""A NumPy-backed tensor with reverse-mode automatic differentiation.

Each operation records its inputs and a closure that pushes the output
gradient back to them. `backward()` topologically sorts the graph and runs
those closures in reverse, the same way PyTorch's autograd does.
"""
from __future__ import annotations

from contextlib import contextmanager
from typing import Callable, Iterable

import numpy as np

_grad_enabled = True


@contextmanager
def no_grad():
    """Disable graph building (for inference and optimizer updates)."""
    global _grad_enabled
    prev, _grad_enabled = _grad_enabled, False
    try:
        yield
    finally:
        _grad_enabled = prev


def _unbroadcast(grad: np.ndarray, shape: tuple) -> np.ndarray:
    """Sum `grad` down to `shape`, undoing NumPy broadcasting."""
    while grad.ndim > len(shape):
        grad = grad.sum(axis=0)
    for i, dim in enumerate(shape):
        if dim == 1 and grad.shape[i] != 1:
            grad = grad.sum(axis=i, keepdims=True)
    return grad


class Tensor:
    __array_priority__ = 100  # make `ndarray * Tensor` use Tensor.__rmul__

    def __init__(self, data, requires_grad: bool = False, _parents: tuple = (), _op: str = ""):
        self.data = np.asarray(data, dtype=np.float64)
        self.requires_grad = requires_grad
        self.grad: np.ndarray | None = None
        self._parents = _parents
        self._backward: Callable[[], None] = lambda: None
        self._op = _op

    # ---- basics -----------------------------------------------------------
    @property
    def shape(self) -> tuple:
        return self.data.shape

    @property
    def ndim(self) -> int:
        return self.data.ndim

    def item(self) -> float:
        return float(self.data)

    def numpy(self) -> np.ndarray:
        return self.data.copy()

    def detach(self) -> Tensor:
        return Tensor(self.data)

    def zero_grad(self) -> None:
        self.grad = None

    def __repr__(self) -> str:
        g = ", requires_grad=True" if self.requires_grad else ""
        return f"Tensor({np.array2string(self.data, precision=4)}{g})"

    def __len__(self) -> int:
        return len(self.data)

    @staticmethod
    def _wrap(x) -> Tensor:
        return x if isinstance(x, Tensor) else Tensor(x)

    def _make(self, data, parents: tuple, op: str) -> Tensor:
        track = _grad_enabled and any(p.requires_grad for p in parents)
        return Tensor(data, requires_grad=track, _parents=parents if track else (), _op=op)

    def _accum(self, g: np.ndarray) -> None:
        if self.requires_grad:
            self.grad = g if self.grad is None else self.grad + g

    # ---- autodiff driver ----------------------------------------------------
    def backward(self, grad: np.ndarray | None = None) -> None:
        if not self.requires_grad:
            raise RuntimeError("backward() on a tensor that does not require grad")
        if grad is None:
            if self.data.size != 1:
                raise RuntimeError("grad must be given for non-scalar outputs")
            grad = np.ones_like(self.data)
        order: list[Tensor] = []
        seen: set[int] = set()
        stack: list[tuple[Tensor, bool]] = [(self, False)]
        while stack:  # iterative DFS so deep graphs don't hit the recursion limit
            node, done = stack.pop()
            if done:
                order.append(node)
                continue
            if id(node) in seen:
                continue
            seen.add(id(node))
            stack.append((node, True))
            for p in node._parents:
                if id(p) not in seen:
                    stack.append((p, False))
        self.grad = grad if self.grad is None else self.grad + grad
        for node in reversed(order):
            # Constants in the graph (e.g. the 1/n in mean) get no gradient: skip them.
            if node.requires_grad and node.grad is not None:
                node._backward()

    # ---- elementwise arithmetic ------------------------------------------------
    def __add__(self, other) -> Tensor:
        other = self._wrap(other)
        out = self._make(self.data + other.data, (self, other), "+")

        def backward():
            self._accum(_unbroadcast(out.grad, self.shape))
            other._accum(_unbroadcast(out.grad, other.shape))
        out._backward = backward
        return out

    def __mul__(self, other) -> Tensor:
        other = self._wrap(other)
        out = self._make(self.data * other.data, (self, other), "*")

        def backward():
            self._accum(_unbroadcast(out.grad * other.data, self.shape))
            other._accum(_unbroadcast(out.grad * self.data, other.shape))
        out._backward = backward
        return out

    def __pow__(self, k: float) -> Tensor:
        out = self._make(self.data ** k, (self,), f"**{k}")

        def backward():
            self._accum(out.grad * k * self.data ** (k - 1))
        out._backward = backward
        return out

    def __neg__(self) -> Tensor:
        return self * -1.0

    def __sub__(self, other) -> Tensor:
        return self + (-self._wrap(other))

    def __rsub__(self, other) -> Tensor:
        return self._wrap(other) - self

    def __truediv__(self, other) -> Tensor:
        return self * self._wrap(other) ** -1.0

    def __rtruediv__(self, other) -> Tensor:
        return self._wrap(other) * self ** -1.0

    __radd__ = __add__
    __rmul__ = __mul__

    # ---- matrix ops -----------------------------------------------------------
    def __matmul__(self, other) -> Tensor:
        other = self._wrap(other)
        out = self._make(self.data @ other.data, (self, other), "@")

        def backward():
            self._accum(out.grad @ other.data.T)
            other._accum(self.data.T @ out.grad)
        out._backward = backward
        return out

    @property
    def T(self) -> Tensor:
        out = self._make(self.data.T, (self,), "T")

        def backward():
            self._accum(out.grad.T)
        out._backward = backward
        return out

    def reshape(self, *shape) -> Tensor:
        out = self._make(self.data.reshape(*shape), (self,), "reshape")

        def backward():
            self._accum(out.grad.reshape(self.shape))
        out._backward = backward
        return out

    def __getitem__(self, idx) -> Tensor:
        out = self._make(self.data[idx], (self,), "index")

        def backward():
            g = np.zeros_like(self.data)
            np.add.at(g, idx, out.grad)
            self._accum(g)
        out._backward = backward
        return out

    # ---- reductions -------------------------------------------------------------
    def sum(self, axis=None, keepdims: bool = False) -> Tensor:
        out = self._make(self.data.sum(axis=axis, keepdims=keepdims), (self,), "sum")

        def backward():
            g = out.grad
            if axis is not None and not keepdims:
                g = np.expand_dims(g, axis)
            self._accum(np.broadcast_to(g, self.shape).copy())
        out._backward = backward
        return out

    def mean(self, axis=None, keepdims: bool = False) -> Tensor:
        n = self.data.size if axis is None else self.data.shape[axis]
        return self.sum(axis=axis, keepdims=keepdims) / n

    def max(self, axis=None, keepdims: bool = False) -> Tensor:
        m = self.data.max(axis=axis, keepdims=True)
        if keepdims:
            value = m
        elif axis is None:
            value = m.reshape(())
        else:
            value = m.squeeze(axis)
        out = self._make(value, (self,), "max")

        def backward():
            mask = (self.data == m).astype(np.float64)
            mask /= mask.sum(axis=axis, keepdims=True)  # split ties evenly
            g = out.grad if keepdims else (np.expand_dims(out.grad, axis) if axis is not None else out.grad)
            self._accum(mask * g)
        out._backward = backward
        return out

    # ---- nonlinearities -----------------------------------------------------------
    def relu(self) -> Tensor:
        out = self._make(np.maximum(self.data, 0), (self,), "relu")

        def backward():
            self._accum(out.grad * (self.data > 0))
        out._backward = backward
        return out

    def tanh(self) -> Tensor:
        t = np.tanh(self.data)
        out = self._make(t, (self,), "tanh")

        def backward():
            self._accum(out.grad * (1 - t ** 2))
        out._backward = backward
        return out

    def sigmoid(self) -> Tensor:
        s = 1 / (1 + np.exp(-np.clip(self.data, -500, 500)))
        out = self._make(s, (self,), "sigmoid")

        def backward():
            self._accum(out.grad * s * (1 - s))
        out._backward = backward
        return out

    def exp(self) -> Tensor:
        e = np.exp(self.data)
        out = self._make(e, (self,), "exp")

        def backward():
            self._accum(out.grad * e)
        out._backward = backward
        return out

    def log(self) -> Tensor:
        out = self._make(np.log(self.data), (self,), "log")

        def backward():
            self._accum(out.grad / self.data)
        out._backward = backward
        return out

    def log_softmax(self, axis: int = -1) -> Tensor:
        """Numerically stable log-softmax with a fused gradient."""
        shifted = self.data - self.data.max(axis=axis, keepdims=True)
        lse = np.log(np.exp(shifted).sum(axis=axis, keepdims=True))
        ls = shifted - lse
        out = self._make(ls, (self,), "log_softmax")

        def backward():
            soft = np.exp(ls)
            self._accum(out.grad - soft * out.grad.sum(axis=axis, keepdims=True))
        out._backward = backward
        return out

    def softmax(self, axis: int = -1) -> Tensor:
        return self.log_softmax(axis).exp()


# ---- constructors ---------------------------------------------------------------
def tensor(data, requires_grad: bool = False) -> Tensor:
    return Tensor(data, requires_grad=requires_grad)


def zeros(*shape, requires_grad: bool = False) -> Tensor:
    return Tensor(np.zeros(shape), requires_grad=requires_grad)


def stack_params(params: Iterable[Tensor]) -> list[Tensor]:
    return [p for p in params if p.requires_grad]
