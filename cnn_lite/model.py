"""The CNN model and its optimizers.

Architecture (input 1x16x16 grayscale)::

    Conv2D(1->8, 3x3, pad 1)  -> ReLU -> MaxPool2D   # 8x8x8
    Conv2D(8->16, 3x3, pad 1) -> ReLU -> MaxPool2D   # 16x4x4
    Flatten -> Dense(256->64)  -> ReLU
    Dense(64->num_classes)                           # logits

Two stacked 3x3 convolutions with pooling give the classifier a receptive
field covering most of the 16x16 image while keeping the parameter count
small (under 20k), which is plenty for four synthetic shape classes.
"""

from __future__ import annotations

import numpy as np

from .layers import Conv2D, Dense, Flatten, MaxPool2D, ReLU, softmax, softmax_cross_entropy


class CNN:
    def __init__(self, num_classes: int = 4, seed: int = 42):
        rng = np.random.default_rng(seed + 100)
        self.num_classes = num_classes
        self.layers = [
            Conv2D(1, 8, kernel_size=3, pad=1, rng=rng),
            ReLU(),
            MaxPool2D(2),
            Conv2D(8, 16, kernel_size=3, pad=1, rng=rng),
            ReLU(),
            MaxPool2D(2),
            Flatten(),
            Dense(16 * 4 * 4, 64, rng=rng),
            ReLU(),
            Dense(64, num_classes, rng=rng),
        ]

    def forward(self, x: np.ndarray) -> np.ndarray:
        for layer in self.layers:
            x = layer.forward(x)
        return x

    def backward(self, dlogits: np.ndarray) -> None:
        grad = dlogits
        for layer in reversed(self.layers):
            grad = layer.backward(grad)

    def loss_and_grads(self, x: np.ndarray, y: np.ndarray):
        """Forward + backward for one batch. Returns (loss, probs)."""
        logits = self.forward(x)
        loss, dlogits, probs = softmax_cross_entropy(logits, y)
        self.backward(dlogits)
        return loss, probs

    def predict_proba(self, x: np.ndarray) -> np.ndarray:
        return softmax(self.forward(x))

    def predict(self, x: np.ndarray) -> np.ndarray:
        return self.forward(x).argmax(axis=1)

    def params_and_grads(self):
        pairs = []
        for layer in self.layers:
            pairs.extend(layer.params_and_grads())
        return pairs

    def num_parameters(self) -> int:
        return int(sum(p.size for p, _ in self.params_and_grads()))

    def save_weights(self, path: str) -> None:
        arrays = {f"param_{i}": p for i, (p, _) in enumerate(self.params_and_grads())}
        np.savez(path, **arrays)

    def load_weights(self, path: str) -> None:
        with np.load(path) as data:
            for i, (p, _) in enumerate(self.params_and_grads()):
                p[...] = data[f"param_{i}"]


class SGD:
    """Stochastic gradient descent with (heavy-ball) momentum."""

    def __init__(self, lr: float = 0.05, momentum: float = 0.9):
        self.lr = lr
        self.momentum = momentum
        self._velocity = None

    def step(self, params_and_grads) -> None:
        if self._velocity is None:
            self._velocity = [np.zeros_like(p) for p, _ in params_and_grads]
        for velocity, (param, grad) in zip(self._velocity, params_and_grads):
            velocity *= self.momentum
            velocity -= self.lr * grad
            param += velocity


class Adam:
    """Adam optimizer (Kingma & Ba, 2015) with bias correction."""

    def __init__(self, lr: float = 0.003, beta1: float = 0.9,
                 beta2: float = 0.999, eps: float = 1e-8):
        self.lr = lr
        self.beta1 = beta1
        self.beta2 = beta2
        self.eps = eps
        self._m = None
        self._v = None
        self._t = 0

    def step(self, params_and_grads) -> None:
        if self._m is None:
            self._m = [np.zeros_like(p) for p, _ in params_and_grads]
            self._v = [np.zeros_like(p) for p, _ in params_and_grads]
        self._t += 1
        bias1 = 1.0 - self.beta1 ** self._t
        bias2 = 1.0 - self.beta2 ** self._t
        for m, v, (param, grad) in zip(self._m, self._v, params_and_grads):
            m *= self.beta1
            m += (1.0 - self.beta1) * grad
            v *= self.beta2
            v += (1.0 - self.beta2) * grad * grad
            m_hat = m / bias1
            v_hat = v / bias2
            param -= self.lr * m_hat / (np.sqrt(v_hat) + self.eps)


def make_optimizer(name: str, lr: float | None = None):
    if name == "adam":
        return Adam(lr=0.003 if lr is None else lr)
    if name == "sgd":
        return SGD(lr=0.05 if lr is None else lr)
    raise ValueError(f"unknown optimizer: {name!r} (expected 'adam' or 'sgd')")
