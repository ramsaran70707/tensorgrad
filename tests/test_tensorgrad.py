import numpy as np
import pytest

from tensorgrad import Tensor, data, nn, no_grad, optim

RNG = np.random.default_rng(0)


def numerical_grad(f, x: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    """Central finite differences of scalar f with respect to x."""
    g = np.zeros_like(x)
    it = np.nditer(x, flags=["multi_index"])
    for _ in it:
        i = it.multi_index
        old = x[i]
        x[i] = old + eps
        hi = f()
        x[i] = old - eps
        lo = f()
        x[i] = old
        g[i] = (hi - lo) / (2 * eps)
    return g


def check(fn, *shapes, positive=False):
    """Compare autodiff gradients with finite differences for every input."""
    arrays = [RNG.normal(size=s) for s in shapes]
    if positive:
        arrays = [np.abs(a) + 0.5 for a in arrays]
    ts = [Tensor(a, requires_grad=True) for a in arrays]
    fn(*ts).sum().backward()
    for t, a in zip(ts, arrays):
        num = numerical_grad(lambda: fn(*[Tensor(x) for x in arrays]).sum().item(), a)
        np.testing.assert_allclose(t.grad, num, rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize("name,fn,shapes", [
    ("add broadcast", lambda a, b: a + b, [(3, 4), (1, 4)]),
    ("mul broadcast", lambda a, b: a * b, [(3, 4), (4,)]),
    ("sub/div", lambda a, b: (a - b) / (b * b + 1), [(2, 3), (2, 3)]),
    ("matmul", lambda a, b: a @ b, [(3, 4), (4, 2)]),
    ("transpose", lambda a: a.T @ a, [(3, 2)]),
    ("tanh", lambda a: a.tanh(), [(5,)]),
    ("sigmoid", lambda a: a.sigmoid() * 3, [(2, 3)]),
    ("exp", lambda a: a.exp(), [(4,)]),
    ("pow", lambda a: a ** 3, [(4,)]),
    ("sum axis", lambda a: a.sum(axis=0) * a.sum(axis=1, keepdims=True), [(3, 3)]),
    ("mean", lambda a: a.mean(axis=1), [(3, 4)]),
    ("max", lambda a: a.max(axis=1) * 2, [(3, 4)]),
    ("reshape", lambda a: a.reshape(2, 6) @ Tensor(np.ones((6, 1))), [(3, 4)]),
    ("index", lambda a: a[1:, ::2] * a[0:2, 1:3], [(3, 4)]),
    ("log_softmax", lambda a: a.log_softmax(axis=1) * Tensor(np.arange(12.).reshape(3, 4)), [(3, 4)]),
    ("reused node", lambda a: a * a + a.tanh() * a, [(4,)]),
])
def test_gradients_match_finite_differences(name, fn, shapes):
    check(fn, *shapes)


def test_log_gradient():
    check(lambda a: a.log(), (5,), positive=True)


def test_relu_gradient_away_from_kink():
    a = Tensor([-2.0, -0.5, 0.5, 3.0], requires_grad=True)
    a.relu().sum().backward()
    np.testing.assert_array_equal(a.grad, [0, 0, 1, 1])


def test_cross_entropy_gradient():
    targets = np.array([0, 2, 1])
    check(lambda logits: nn.cross_entropy(logits, targets), (3, 3))


def test_cross_entropy_is_numerically_stable():
    logits = Tensor([[1000.0, 0.0], [0.0, -1000.0]], requires_grad=True)
    loss = nn.cross_entropy(logits, np.array([0, 0]))
    loss.backward()
    assert np.isfinite(loss.item()) and loss.item() < 1e-6
    assert np.all(np.isfinite(logits.grad))


def test_gradients_accumulate_and_zero():
    a = Tensor([1.0, 2.0], requires_grad=True)
    (a * 2).sum().backward()
    (a * 3).sum().backward()
    np.testing.assert_array_equal(a.grad, [5, 5])
    a.zero_grad()
    assert a.grad is None


def test_no_grad_builds_no_graph():
    a = Tensor([1.0], requires_grad=True)
    with no_grad():
        b = a * 2
    assert not b.requires_grad and b._parents == ()


def test_deep_graph_does_not_overflow_stack():
    x = Tensor(1.0, requires_grad=True)
    y = x
    for _ in range(5000):
        y = y * 1.0001
    y.backward()
    assert x.grad == pytest.approx(1.0001 ** 5000)


def test_mlp_learns_spirals():
    X, y = data.spirals(n_per_class=100, classes=3, seed=1)
    model = nn.MLP([2, 32, 32, 3], seed=1)
    opt = optim.Adam(model.parameters(), lr=0.02)
    rng = np.random.default_rng(1)
    for _ in range(150):
        for xb, yb in data.batches(X, y, 64, rng):
            loss = nn.cross_entropy(model(Tensor(xb)), yb)
            opt.zero_grad()
            loss.backward()
            opt.step()
    assert nn.accuracy(Tensor(nn.predict(model, X)), y) > 0.95


@pytest.mark.parametrize("make_opt", [
    lambda p: optim.SGD(p, lr=0.1),
    lambda p: optim.SGD(p, lr=0.05, momentum=0.9, nesterov=True),
    lambda p: optim.Adam(p, lr=0.1),
])
def test_optimizers_minimise_quadratic(make_opt):
    w = Tensor([5.0, -3.0], requires_grad=True)
    opt = make_opt([w])
    for _ in range(300):
        loss = ((w - Tensor([1.0, 2.0])) ** 2).sum()
        opt.zero_grad()
        loss.backward()
        opt.step()
    np.testing.assert_allclose(w.data, [1.0, 2.0], atol=1e-3)


def test_cosine_schedule():
    w = Tensor([0.0], requires_grad=True)
    opt = optim.SGD([w], lr=1.0)
    sched = optim.CosineSchedule(opt, total_steps=100, warmup=10, min_lr=0.1)
    lrs = [sched.step() for _ in range(100)]
    assert lrs[0] == pytest.approx(0.1) and lrs[9] == pytest.approx(1.0)
    assert lrs[-1] == pytest.approx(0.1)
    assert all(a >= b for a, b in zip(lrs[10:], lrs[11:]))  # monotone decay


def test_dropout_train_vs_eval():
    d = nn.Dropout(0.5, np.random.default_rng(0))
    x = Tensor(np.ones((1000,)))
    out = d(x).data
    assert set(np.unique(out)) <= {0.0, 2.0}
    assert abs(out.mean() - 1.0) < 0.1          # inverted dropout keeps the expectation
    d.eval()
    np.testing.assert_array_equal(d(x).data, x.data)


def test_state_dict_roundtrip():
    a = nn.MLP([2, 4, 2], seed=0)
    b = nn.MLP([2, 4, 2], seed=1)
    b.load_state_dict(a.state_dict())
    x = np.random.default_rng(0).normal(size=(5, 2))
    np.testing.assert_array_equal(nn.predict(a, x), nn.predict(b, x))
