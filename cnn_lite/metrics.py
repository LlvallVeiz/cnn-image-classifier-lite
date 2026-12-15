"""Classification metrics computed with plain NumPy."""

from __future__ import annotations

import numpy as np


def accuracy(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float((y_true == y_pred).mean())


def confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray, n_classes: int) -> np.ndarray:
    """Rows are true classes, columns are predicted classes."""
    cm = np.zeros((n_classes, n_classes), dtype=np.int64)
    np.add.at(cm, (y_true, y_pred), 1)
    return cm


def per_class_scores(cm: np.ndarray):
    """Return (precision, recall, f1) arrays, one entry per class."""
    tp = np.diag(cm).astype(np.float64)
    precision = tp / np.maximum(cm.sum(axis=0), 1)
    recall = tp / np.maximum(cm.sum(axis=1), 1)
    f1 = 2 * precision * recall / np.maximum(precision + recall, 1e-12)
    return precision, recall, f1


def format_confusion_matrix(cm: np.ndarray, class_names) -> str:
    header = "true\\pred " + " ".join(f"{name:>9}" for name in class_names)
    lines = [header]
    for name, row in zip(class_names, cm):
        lines.append(f"{name:>9} " + " ".join(f"{v:>9d}" for v in row))
    return "\n".join(lines)
