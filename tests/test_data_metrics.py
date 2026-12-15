"""Dataset and metrics tests."""

import unittest

import numpy as np

from cnn_lite.data import CLASS_NAMES, make_dataset
from cnn_lite.metrics import accuracy, confusion_matrix, per_class_scores


class TestDataset(unittest.TestCase):
    def test_shapes_balance_and_range(self):
        data = make_dataset(seed=42, n_train_per_class=10,
                            n_val_per_class=5, n_test_per_class=5)
        x_train, y_train = data["train"]
        self.assertEqual(x_train.shape, (40, 1, 16, 16))
        self.assertEqual(data["val"][0].shape, (20, 1, 16, 16))
        self.assertEqual(data["test"][0].shape, (20, 1, 16, 16))
        for label in range(len(CLASS_NAMES)):
            self.assertEqual(int((y_train == label).sum()), 10)
        self.assertGreaterEqual(x_train.min(), 0.0)
        self.assertLessEqual(x_train.max(), 1.0)

    def test_deterministic_per_seed(self):
        a = make_dataset(seed=123, n_train_per_class=4,
                         n_val_per_class=2, n_test_per_class=2)
        b = make_dataset(seed=123, n_train_per_class=4,
                         n_val_per_class=2, n_test_per_class=2)
        self.assertTrue(np.array_equal(a["train"][0], b["train"][0]))
        c = make_dataset(seed=124, n_train_per_class=4,
                         n_val_per_class=2, n_test_per_class=2)
        self.assertFalse(np.array_equal(a["train"][0], c["train"][0]))


class TestMetrics(unittest.TestCase):
    def test_confusion_matrix_and_scores(self):
        y_true = np.array([0, 0, 1, 1, 2, 2])
        y_pred = np.array([0, 1, 1, 1, 2, 0])
        cm = confusion_matrix(y_true, y_pred, 3)
        self.assertTrue(np.array_equal(cm, [[1, 1, 0], [0, 2, 0], [1, 0, 1]]))
        self.assertAlmostEqual(accuracy(y_true, y_pred), 4 / 6)
        precision, recall, f1 = per_class_scores(cm)
        self.assertTrue(np.allclose(precision, [0.5, 2 / 3, 1.0]))
        self.assertTrue(np.allclose(recall, [0.5, 1.0, 0.5]))
        self.assertTrue(((f1 >= 0) & (f1 <= 1)).all())


if __name__ == "__main__":
    unittest.main()
