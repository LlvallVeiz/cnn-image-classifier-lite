"""Mini-batch training loop and evaluation helpers."""

from __future__ import annotations

import time

import numpy as np

from .data import CLASS_NAMES, make_dataset
from .layers import softmax_cross_entropy
from .metrics import accuracy, confusion_matrix, per_class_scores
from .model import CNN, make_optimizer


def evaluate(model: CNN, x: np.ndarray, y: np.ndarray) -> dict:
    logits = model.forward(x)
    loss, _, _ = softmax_cross_entropy(logits, y)
    pred = logits.argmax(axis=1)
    cm = confusion_matrix(y, pred, model.num_classes)
    precision, recall, f1 = per_class_scores(cm)
    return {
        "loss": loss,
        "accuracy": accuracy(y, pred),
        "confusion_matrix": cm,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "predictions": pred,
    }


def train_model(epochs: int = 15, seed: int = 42, lr: float | None = None,
                batch_size: int = 32, optimizer: str = "adam",
                n_train_per_class: int = 400, n_val_per_class: int = 100,
                n_test_per_class: int = 125, verbose: bool = False):
    """Train a CNN on the synthetic shape dataset.

    Returns ``(model, history, data, test_metrics)`` where ``history`` is a
    list of per-epoch dicts (train/val loss and accuracy) and
    ``test_metrics`` is the held-out test evaluation done once at the end.
    Everything is seeded, so identical arguments reproduce identical numbers.
    """
    data = make_dataset(seed=seed, n_train_per_class=n_train_per_class,
                        n_val_per_class=n_val_per_class,
                        n_test_per_class=n_test_per_class)
    x_train, y_train = data["train"]
    x_val, y_val = data["val"]
    model = CNN(num_classes=len(CLASS_NAMES), seed=seed)
    opt = make_optimizer(optimizer, lr)
    shuffle_rng = np.random.default_rng(seed + 200)
    history = []
    start = time.perf_counter()
    for epoch in range(1, epochs + 1):
        order = shuffle_rng.permutation(len(x_train))
        for i in range(0, len(x_train), batch_size):
            idx = order[i : i + batch_size]
            model.loss_and_grads(x_train[idx], y_train[idx])
            opt.step(model.params_and_grads())
        train_metrics = evaluate(model, x_train, y_train)
        val_metrics = evaluate(model, x_val, y_val)
        row = {
            "epoch": epoch,
            "train_loss": train_metrics["loss"],
            "train_accuracy": train_metrics["accuracy"],
            "val_loss": val_metrics["loss"],
            "val_accuracy": val_metrics["accuracy"],
        }
        history.append(row)
        if verbose:
            print(f"epoch {epoch:2d}/{epochs}  train_loss={row['train_loss']:.4f}  "
                  f"train_acc={row['train_accuracy']:.4f}  "
                  f"val_loss={row['val_loss']:.4f}  val_acc={row['val_accuracy']:.4f}")
    elapsed = time.perf_counter() - start
    test_metrics = evaluate(model, *data["test"])
    test_metrics["train_seconds"] = elapsed
    return model, history, data, test_metrics
