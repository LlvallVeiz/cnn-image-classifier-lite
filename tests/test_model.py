"""Model-level tests: shapes, parameter count, overfitting, end-to-end accuracy."""

import unittest

import numpy as np

from cnn_lite.data import make_dataset
from cnn_lite.model import CNN, Adam
from cnn_lite.train import train_model


class TestCNN(unittest.TestCase):
    def test_forward_shape_and_probabilities(self):
        model = CNN(num_classes=4, seed=42)
        x = np.random.default_rng(0).normal(size=(3, 1, 16, 16))
        logits = model.forward(x)
        self.assertEqual(logits.shape, (3, 4))
        probs = model.predict_proba(x)
        self.assertTrue(np.allclose(probs.sum(axis=1), 1.0))
        self.assertTrue(((probs >= 0) & (probs <= 1)).all())

    def test_parameter_count(self):
        # conv1 8*(1*3*3)+8=80, conv2 16*(8*3*3)+16=1168,
        # fc1 256*64+64=16448, fc2 64*4+4=260  ->  17956
        self.assertEqual(CNN(num_classes=4, seed=42).num_parameters(), 17956)

    def test_overfits_small_batch(self):
        """A correct backprop implementation can memorize a tiny batch."""
        data = make_dataset(seed=7, n_train_per_class=8,
                            n_val_per_class=2, n_test_per_class=2)
        x, y = data["train"]
        model = CNN(num_classes=4, seed=7)
        opt = Adam(lr=0.005)
        first_loss, _ = model.loss_and_grads(x, y)
        for _ in range(80):
            loss, _ = model.loss_and_grads(x, y)
            opt.step(model.params_and_grads())
        accuracy = (model.predict(x) == y).mean()
        self.assertLess(loss, first_loss * 0.2)
        self.assertGreaterEqual(accuracy, 0.95)

    def test_training_reaches_accuracy_threshold(self):
        """Short seeded training run must clear a conservative accuracy bar.

        Uses a reduced dataset/epoch count so the suite stays fast; the full
        15-epoch run in the README reaches higher accuracy.
        """
        _, history, _, test_metrics = train_model(
            epochs=8, seed=42, n_train_per_class=150,
            n_val_per_class=50, n_test_per_class=50)
        self.assertLess(history[-1]["train_loss"], history[0]["train_loss"])
        self.assertGreaterEqual(test_metrics["accuracy"], 0.90)


if __name__ == "__main__":
    unittest.main()
