"""Neural-network layers implemented from scratch with NumPy.

Every layer exposes ``forward(x)`` and ``backward(dout)`` and, when it owns
parameters, ``params_and_grads()`` returning ``(parameter, gradient)`` pairs
that reference the live arrays so an optimizer can update them in place.

Tensor convention for image-like data is NCHW: (batch, channels, height, width).
"""

from __future__ import annotations

import numpy as np


def im2col(x: np.ndarray, kh: int, kw: int, pad: int = 0) -> np.ndarray:
    """Expand image patches into columns.

    Args:
        x: Input of shape (N, C, H, W).
        kh, kw: Kernel height and width.
        pad: Zero padding applied to height and width.

    Returns:
        Array of shape (N * H_out * W_out, C * kh * kw), where each row is one
        flattened receptive-field patch. This turns convolution into a single
        matrix multiplication.
    """
    n, c, h, w = x.shape
    h_out = h + 2 * pad - kh + 1
    w_out = w + 2 * pad - kw + 1
    if h_out <= 0 or w_out <= 0:
        raise ValueError(f"kernel {(kh, kw)} does not fit input {(h, w)} with pad={pad}")
    x_padded = np.pad(x, ((0, 0), (0, 0), (pad, pad), (pad, pad))) if pad else x
    # Strided view of every patch: (N, C, H_out, W_out, kh, kw).
    shape = (n, c, h_out, w_out, kh, kw)
    strides = (
        x_padded.strides[0],
        x_padded.strides[1],
        x_padded.strides[2],
        x_padded.strides[3],
        x_padded.strides[2],
        x_padded.strides[3],
    )
    patches = np.lib.stride_tricks.as_strided(x_padded, shape=shape, strides=strides)
    # (N, H_out, W_out, C, kh, kw) -> (N * H_out * W_out, C * kh * kw)
    return patches.transpose(0, 2, 3, 1, 4, 5).reshape(n * h_out * w_out, c * kh * kw)


def col2im(cols: np.ndarray, x_shape: tuple, kh: int, kw: int, pad: int = 0) -> np.ndarray:
    """Inverse of :func:`im2col`: scatter-add columns back into image layout.

    Overlapping patches contribute to the same pixel, so contributions are
    accumulated with ``+=`` rather than assigned.
    """
    n, c, h, w = x_shape
    h_out = h + 2 * pad - kh + 1
    w_out = w + 2 * pad - kw + 1
    cols_reshaped = cols.reshape(n, h_out, w_out, c, kh, kw).transpose(0, 3, 1, 2, 4, 5)
    x_padded = np.zeros((n, c, h + 2 * pad, w + 2 * pad), dtype=cols.dtype)
    for i in range(kh):
        for j in range(kw):
            x_padded[:, :, i : i + h_out, j : j + w_out] += cols_reshaped[:, :, :, :, i, j]
    if pad:
        return x_padded[:, :, pad:-pad, pad:-pad]
    return x_padded


class Conv2D:
    """2-D cross-correlation layer (the operation CNNs call "convolution").

    Weights use He initialization (He et al., 2015), which keeps activation
    variance roughly constant through ReLU layers.
    """

    def __init__(self, in_channels: int, out_channels: int, kernel_size: int = 3,
                 pad: int = 1, rng: np.random.Generator | None = None):
        rng = rng or np.random.default_rng(0)
        scale = np.sqrt(2.0 / (in_channels * kernel_size * kernel_size))
        self.W = rng.normal(0.0, scale,
                            size=(out_channels, in_channels, kernel_size, kernel_size))
        self.b = np.zeros(out_channels)
        self.pad = pad
        self.kernel_size = kernel_size
        self.dW = np.zeros_like(self.W)
        self.db = np.zeros_like(self.b)
        self._col = None
        self._x_shape = None

    def forward(self, x: np.ndarray) -> np.ndarray:
        n, _, h, w = x.shape
        k = self.kernel_size
        h_out, w_out = h + 2 * self.pad - k + 1, w + 2 * self.pad - k + 1
        self._x_shape = x.shape
        self._col = im2col(x, k, k, self.pad)
        out = self._col @ self.W.reshape(self.W.shape[0], -1).T + self.b
        return out.reshape(n, h_out, w_out, -1).transpose(0, 3, 1, 2)

    def backward(self, dout: np.ndarray) -> np.ndarray:
        n, f, h_out, w_out = dout.shape
        dout_2d = dout.transpose(0, 2, 3, 1).reshape(n * h_out * w_out, f)
        self.db = dout_2d.sum(axis=0)
        self.dW = (dout_2d.T @ self._col).reshape(self.W.shape)
        dcol = dout_2d @ self.W.reshape(f, -1)
        return col2im(dcol, self._x_shape, self.kernel_size, self.kernel_size, self.pad)

    def params_and_grads(self):
        return [(self.W, self.dW), (self.b, self.db)]


class ReLU:
    """Rectified linear unit: f(x) = max(0, x)."""

    def __init__(self):
        self._mask = None

    def forward(self, x: np.ndarray) -> np.ndarray:
        self._mask = x > 0
        return x * self._mask

    def backward(self, dout: np.ndarray) -> np.ndarray:
        return dout * self._mask

    def params_and_grads(self):
        return []


class MaxPool2D:
    """2x2 max pooling with stride 2 (halves height and width)."""

    def __init__(self, size: int = 2):
        self.size = size
        self._x_shape = None
        self._argmax = None

    def forward(self, x: np.ndarray) -> np.ndarray:
        n, c, h, w = x.shape
        s = self.size
        if h % s or w % s:
            raise ValueError(f"input {(h, w)} not divisible by pool size {s}")
        self._x_shape = x.shape
        # (N, C, H/s, s, W/s, s) -> (N, C, H/s, W/s, s*s)
        windows = x.reshape(n, c, h // s, s, w // s, s).transpose(0, 1, 2, 4, 3, 5)
        windows = windows.reshape(n, c, h // s, w // s, s * s)
        self._argmax = windows.argmax(axis=-1)
        return windows.max(axis=-1)

    def backward(self, dout: np.ndarray) -> np.ndarray:
        n, c, h, w = self._x_shape
        s = self.size
        d_windows = np.zeros((n, c, h // s, w // s, s * s), dtype=dout.dtype)
        np.put_along_axis(d_windows, self._argmax[..., None], dout[..., None], axis=-1)
        # (N, C, H/s, W/s, s, s) -> (N, C, H/s, s, W/s, s) -> (N, C, H, W)
        d = d_windows.reshape(n, c, h // s, w // s, s, s).transpose(0, 1, 2, 4, 3, 5)
        return d.reshape(n, c, h, w)

    def params_and_grads(self):
        return []


class Flatten:
    """Flatten (N, C, H, W) to (N, C*H*W)."""

    def __init__(self):
        self._x_shape = None

    def forward(self, x: np.ndarray) -> np.ndarray:
        self._x_shape = x.shape
        return x.reshape(x.shape[0], -1)

    def backward(self, dout: np.ndarray) -> np.ndarray:
        return dout.reshape(self._x_shape)

    def params_and_grads(self):
        return []


class Dense:
    """Fully connected layer: y = x @ W + b, He-initialized."""

    def __init__(self, in_features: int, out_features: int,
                 rng: np.random.Generator | None = None):
        rng = rng or np.random.default_rng(0)
        self.W = rng.normal(0.0, np.sqrt(2.0 / in_features),
                            size=(in_features, out_features))
        self.b = np.zeros(out_features)
        self.dW = np.zeros_like(self.W)
        self.db = np.zeros_like(self.b)
        self._x = None

    def forward(self, x: np.ndarray) -> np.ndarray:
        self._x = x
        return x @ self.W + self.b

    def backward(self, dout: np.ndarray) -> np.ndarray:
        self.dW = self._x.T @ dout
        self.db = dout.sum(axis=0)
        return dout @ self.W.T

    def params_and_grads(self):
        return [(self.W, self.dW), (self.b, self.db)]


def softmax(logits: np.ndarray) -> np.ndarray:
    """Row-wise softmax with the max-subtraction trick for stability."""
    shifted = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(shifted)
    return exp / exp.sum(axis=1, keepdims=True)


def softmax_cross_entropy(logits: np.ndarray, y: np.ndarray):
    """Mean softmax cross-entropy loss and its gradient w.r.t. the logits.

    Returns ``(loss, dlogits, probs)``. The gradient has the well-known
    closed form ``(probs - one_hot(y)) / N``.
    """
    n = logits.shape[0]
    probs = softmax(logits)
    # Clip only inside the log to avoid log(0); the gradient uses raw probs.
    loss = -np.log(np.clip(probs[np.arange(n), y], 1e-12, 1.0)).mean()
    dlogits = probs.copy()
    dlogits[np.arange(n), y] -= 1.0
    dlogits /= n
    return float(loss), dlogits, probs
