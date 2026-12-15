"""Synthetic geometric-shape dataset.

Images are 16x16 grayscale arrays containing one filled shape (circle,
square, triangle, or cross) at a random position and scale, with Gaussian
noise. The dataset is generated deterministically from a seed, so every run
with the same seed sees exactly the same train/validation/test splits.

This is deliberately a *synthetic* teaching dataset: it exercises the full
CNN pipeline (convolution, pooling, backpropagation, evaluation) without any
download, but accuracy on it says nothing about performance on real photos.
"""

from __future__ import annotations

import numpy as np

CLASS_NAMES = ["circle", "square", "triangle", "cross"]
IMAGE_SIZE = 16


def _shape_mask(label: int, cx: float, cy: float, r: float,
                yy: np.ndarray, xx: np.ndarray) -> np.ndarray:
    dx, dy = xx - cx, yy - cy
    if label == 0:  # circle
        return dx * dx + dy * dy <= r * r
    if label == 1:  # square
        return (np.abs(dx) <= r) & (np.abs(dy) <= r)
    if label == 2:  # triangle: apex at top, base at the bottom
        top_left = (cy + r) - 2.0 * (xx - (cx - r))
        top_right = (cy - r) + 2.0 * (xx - cx)
        return (yy >= top_left) & (yy >= top_right) & (yy <= cy + r)
    # cross (plus sign)
    t = max(1.0, r / 3.0)
    return ((np.abs(dx) <= t) & (np.abs(dy) <= r)) | ((np.abs(dy) <= t) & (np.abs(dx) <= r))


def make_split(n_per_class: int, rng: np.random.Generator):
    """Generate one balanced split: ``n_per_class`` images of every class."""
    yy, xx = np.mgrid[0:IMAGE_SIZE, 0:IMAGE_SIZE].astype(np.float64)
    n = n_per_class * len(CLASS_NAMES)
    x = np.zeros((n, 1, IMAGE_SIZE, IMAGE_SIZE), dtype=np.float64)
    y = np.zeros(n, dtype=np.int64)
    idx = 0
    for label in range(len(CLASS_NAMES)):
        for _ in range(n_per_class):
            cx = rng.uniform(6.0, 9.5)
            cy = rng.uniform(6.0, 9.5)
            r = rng.uniform(2.8, 4.8)
            mask = _shape_mask(label, cx, cy, r, yy, xx)
            image = rng.normal(0.0, 0.08, size=(IMAGE_SIZE, IMAGE_SIZE))
            image[mask] += rng.uniform(0.75, 1.0)
            image += rng.normal(0.0, 0.03, size=(IMAGE_SIZE, IMAGE_SIZE))
            x[idx, 0] = np.clip(image, 0.0, 1.0)
            y[idx] = label
            idx += 1
    order = rng.permutation(n)
    return x[order], y[order]


def make_dataset(seed: int = 42, n_train_per_class: int = 400,
                 n_val_per_class: int = 100, n_test_per_class: int = 125):
    """Build train/validation/test splits from independent RNG streams.

    Separate streams (derived from ``seed``) guarantee the splits never share
    images and that changing one split's size does not change the others.
    """
    return {
        "train": make_split(n_train_per_class, np.random.default_rng(seed)),
        "val": make_split(n_val_per_class, np.random.default_rng(seed + 1)),
        "test": make_split(n_test_per_class, np.random.default_rng(seed + 2)),
    }
