"""Layer tests, including finite-difference gradient checks.

Run from the repository root:  python3 -m unittest discover -s tests -v
"""

import unittest

import numpy as np

from cnn_lite.layers import (Conv2D, Dense, MaxPool2D, ReLU, im2col, col2im,
                             softmax_cross_entropy)


def numeric_grad(scalar_fn, array, eps=1e-5):
    """Central-difference gradient of scalar_fn() w.r.t. every entry of array."""
    grad = np.zeros_like(array)
    it = np.nditer(array, flags=["multi_index"])
    while not it.finished:
        idx = it.multi_index
        original = array[idx]
        array[idx] = original + eps
        plus = scalar_fn()
        array[idx] = original - eps
        minus = scalar_fn()
        array[idx] = original
        grad[idx] = (plus - minus) / (2 * eps)
        it.iternext()
    return grad


class TestIm2Col(unittest.TestCase):
    def test_roundtrip_sums_overlaps(self):
        rng = np.random.default_rng(0)
        x = rng.normal(size=(2, 3, 6, 6))
        cols = im2col(x, 3, 3, pad=1)
        self.assertEqual(cols.shape, (2 * 6 * 6, 3 * 3 * 3))
        back = col2im(cols, x.shape, 3, 3, pad=1)
        # Interior pixels are covered by 9 patches, edges by fewer.
        self.assertTrue(np.allclose(back[:, :, 2:-2, 2:-2], 9 * x[:, :, 2:-2, 2:-2]))


class TestConv2D(unittest.TestCase):
    def test_forward_shape(self):
        conv = Conv2D(3, 5, kernel_size=3, pad=1, rng=np.random.default_rng(1))
        out = conv.forward(np.zeros((4, 3, 16, 16)))
        self.assertEqual(out.shape, (4, 5, 16, 16))

    def test_gradient_check(self):
        rng = np.random.default_rng(2)
        conv = Conv2D(2, 3, kernel_size=3, pad=1, rng=rng)
        x = rng.normal(size=(2, 2, 5, 5))
        upstream = rng.normal(size=(2, 3, 5, 5))

        def scalar():
            return float((conv.forward(x) * upstream).sum())

        conv.forward(x)
        dx = conv.backward(upstream)
        for analytic, array in [(conv.dW, conv.W), (conv.db, conv.b), (dx, x)]:
            numeric = numeric_grad(scalar, array)
            rel = np.abs(analytic - numeric).max() / max(1.0, np.abs(numeric).max())
            self.assertLess(rel, 1e-6)


class TestDense(unittest.TestCase):
    def test_gradient_check(self):
        rng = np.random.default_rng(3)
        dense = Dense(6, 4, rng=rng)
        x = rng.normal(size=(5, 6))
        upstream = rng.normal(size=(5, 4))

        def scalar():
            return float((dense.forward(x) * upstream).sum())

        dense.forward(x)
        dx = dense.backward(upstream)
        for analytic, array in [(dense.dW, dense.W), (dense.db, dense.b), (dx, x)]:
            numeric = numeric_grad(scalar, array)
            rel = np.abs(analytic - numeric).max() / max(1.0, np.abs(numeric).max())
            self.assertLess(rel, 1e-6)


class TestActivationsAndPooling(unittest.TestCase):
    def test_relu_forward_backward(self):
        relu = ReLU()
        x = np.array([[-1.0, 0.0, 2.0]])
        self.assertTrue(np.allclose(relu.forward(x), [[0.0, 0.0, 2.0]]))
        self.assertTrue(np.allclose(relu.backward(np.ones_like(x)), [[0.0, 0.0, 1.0]]))

    def test_maxpool_forward_backward(self):
        pool = MaxPool2D(2)
        x = np.arange(16, dtype=float).reshape(1, 1, 4, 4)
        out = pool.forward(x)
        self.assertTrue(np.allclose(out, [[[[5.0, 7.0], [13.0, 15.0]]]]))
        dx = pool.backward(np.ones_like(out))
        expected = np.zeros((1, 1, 4, 4))
        expected[0, 0, 1, 1] = expected[0, 0, 1, 3] = 1.0
        expected[0, 0, 3, 1] = expected[0, 0, 3, 3] = 1.0
        self.assertTrue(np.allclose(dx, expected))


class TestSoftmaxCrossEntropy(unittest.TestCase):
    def test_gradient_check(self):
        rng = np.random.default_rng(4)
        logits = rng.normal(size=(6, 4))
        y = np.array([0, 1, 2, 3, 1, 0])
        loss, dlogits, probs = softmax_cross_entropy(logits, y)
        self.assertGreater(loss, 0.0)
        self.assertTrue(np.allclose(probs.sum(axis=1), 1.0))
        numeric = numeric_grad(lambda: softmax_cross_entropy(logits, y)[0], logits)
        self.assertLess(np.abs(dlogits - numeric).max(), 1e-6)


if __name__ == "__main__":
    unittest.main()
