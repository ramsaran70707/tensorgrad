# tensorgrad

A small deep-learning library built from first principles: a NumPy-backed `Tensor` with **reverse-mode automatic differentiation**, neural-network layers, optimizers and learning-rate schedules. It is about 600 lines with one dependency (NumPy), and every gradient is verified against finite differences.

```python
from tensorgrad import Tensor, nn, optim, data

X, y = data.spirals(n_per_class=200, classes=3)
model = nn.MLP([2, 64, 64, 3])
opt = optim.Adam(model.parameters(), lr=0.01)

for epoch in range(300):
    for xb, yb in data.batches(X, y, 64):
        loss = nn.cross_entropy(model(Tensor(xb)), yb)
        opt.zero_grad()
        loss.backward()      # autodiff through the whole network
        opt.step()
```

```
$ python examples/train_spirals.py
model: 4547 parameters
epoch    1  loss 0.9038  test acc 56.7%
epoch   50  loss 0.0568  test acc 99.2%
epoch  300  loss 0.0010  test acc 100.0%
::::::::::C:C:::::..........................................
:::::::C:::::::::................BB....B..B.................
::::::C::::::...................       .......B....B........   ← learned decision
::::::::::::........B.B....                 .........B......     regions for the
:::::::::::......B.BB.B...    AA AA A          .............     3 spiral arms
```

## What's inside

**Autograd engine** (`tensor.py`)
- Operations: `+ - * / **`, `@`, `.T`, `reshape`, indexing and slicing, `sum` / `mean` / `max` along axes, `relu`, `tanh`, `sigmoid`, `exp`, `log`, `log_softmax`, `softmax`
- **Broadcasting-aware gradients**: `_unbroadcast` sums gradients back to each input's original shape, which is the classic source of autograd bugs
- **Iterative topological sort**, so graphs thousands of nodes deep don't hit Python's recursion limit
- A numerically stable **fused log-softmax** gradient, which stays finite with logits of ±1000
- A `no_grad()` context manager for inference and optimizer updates; gradients accumulate across `backward()` calls, as in PyTorch

**Neural networks** (`nn.py`)
- `Module` with automatic parameter discovery, `train()`/`eval()` modes, and `state_dict` save/load
- `Linear` (He or Xavier initialisation), `ReLU`, `Tanh`, **inverted `Dropout`**, `Sequential`, and an `MLP` builder
- Losses: `cross_entropy` and `mse`; metrics: `accuracy`

**Optimization** (`optim.py`)
- `SGD` with momentum, Nesterov momentum and weight decay
- `Adam` with bias correction, plus decoupled weight decay (**AdamW**)
- `CosineSchedule` with linear warm-up

## Tests

```bash
pip install -e ".[dev]"
pytest -v
```

- **Gradient checking**: 18 operations and compositions are compared against central finite differences, including broadcasting, matmul, slicing, reductions, log-softmax and a node reused several times in one graph
- Numerical stability with extreme logits, gradient accumulation, `no_grad`, and a 5,000-node-deep graph
- Every optimizer converges on a quadratic; the cosine schedule has the right shape; dropout preserves the expected value; `state_dict` round-trips
- **End to end**: an MLP must reach over 95% accuracy on the 3-class spirals dataset

## Ideas for extension

Convolution layers (`im2col`), batch normalization, an MNIST example, and a GPU backend by swapping NumPy for CuPy.

## License

MIT
