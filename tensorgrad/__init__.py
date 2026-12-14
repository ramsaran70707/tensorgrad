"""tensorgrad: a small deep-learning library with reverse-mode autodiff on NumPy."""
from . import data, nn, optim
from .tensor import Tensor, no_grad, tensor, zeros

__all__ = ["Tensor", "tensor", "zeros", "no_grad", "nn", "optim", "data"]
__version__ = "0.1.0"
