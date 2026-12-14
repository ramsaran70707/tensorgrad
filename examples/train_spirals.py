"""Train an MLP on the 3-class spiral dataset and draw the decision regions in the terminal.

Run:  python examples/train_spirals.py
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from tensorgrad import Tensor, data, nn, optim  # noqa: E402


def main(epochs: int = 300, seed: int = 0) -> float:
    X, y = data.spirals(n_per_class=200, classes=3, seed=seed)
    Xtr, Xte, ytr, yte = data.train_test_split(X, y, test_size=0.2, seed=seed)

    model = nn.MLP([2, 64, 64, 3], seed=seed)
    opt = optim.Adam(model.parameters(), lr=0.01, weight_decay=1e-4)
    steps_per_epoch = int(np.ceil(len(Xtr) / 64))
    sched = optim.CosineSchedule(opt, total_steps=epochs * steps_per_epoch, warmup=50, min_lr=1e-4)
    rng = np.random.default_rng(seed)

    print(f"model: {model.num_parameters()} parameters")
    for epoch in range(1, epochs + 1):
        for xb, yb in data.batches(Xtr, ytr, 64, rng):
            loss = nn.cross_entropy(model(Tensor(xb)), yb)
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
        if epoch % 50 == 0 or epoch == 1:
            test_acc = nn.accuracy(Tensor(nn.predict(model, Xte)), yte)
            print(f"epoch {epoch:4d}  loss {loss.item():.4f}  test acc {test_acc:.1%}")

    draw(model, X, y)
    return nn.accuracy(Tensor(nn.predict(model, Xte)), yte)


def draw(model, X, y, w: int = 60, h: int = 26) -> None:
    """ASCII plot: background = predicted class, digits = training points."""
    xs = np.linspace(X[:, 0].min() - 0.1, X[:, 0].max() + 0.1, w)
    ys = np.linspace(X[:, 1].max() + 0.1, X[:, 1].min() - 0.1, h)
    grid = np.array([[x, yy] for yy in ys for x in xs])
    pred = nn.predict(model, grid).argmax(1).reshape(h, w)
    canvas = [[" .:"[c] for c in row] for row in pred]
    for (px, py), c in zip(X[::4], y[::4]):
        i = int(np.abs(ys - py).argmin())
        j = int(np.abs(xs - px).argmin())
        canvas[i][j] = "ABC"[c]
    print("\n".join("".join(r) for r in canvas))


if __name__ == "__main__":
    main()
