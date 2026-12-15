"""Generate assets/preview.png from a real seeded training run.

Trains the exact configuration quoted in the README (seed=42, 15 epochs,
Adam lr=0.003, batch=32), then renders: 8 test images with true/predicted
labels and confidence, the loss and accuracy curves, and the test confusion
matrix. Run from the repository root:

    python3 scripts/make_preview.py
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from cnn_lite.data import CLASS_NAMES  # noqa: E402
from cnn_lite.train import train_model  # noqa: E402


def main() -> int:
    model, history, data, test = train_model(epochs=15, seed=42)
    x_test, y_test = data["test"]
    probs = model.predict_proba(x_test[:8])

    fig = plt.figure(figsize=(12, 6))
    grid = fig.add_gridspec(2, 8, height_ratios=[1, 1.7], hspace=0.55, wspace=0.4)
    for i in range(8):
        ax = fig.add_subplot(grid[0, i])
        ax.imshow(x_test[i, 0], cmap="gray", vmin=0, vmax=1)
        pred = int(probs[i].argmax())
        color = "green" if pred == y_test[i] else "red"
        ax.set_title(f"true: {CLASS_NAMES[y_test[i]]}\n"
                     f"pred: {CLASS_NAMES[pred]} ({probs[i][pred]:.2f})",
                     fontsize=9, color=color)
        ax.set_xticks([])
        ax.set_yticks([])

    epochs = [row["epoch"] for row in history]
    ax_loss = fig.add_subplot(grid[1, 0:3])
    ax_loss.plot(epochs, [r["train_loss"] for r in history], marker="o", label="train")
    ax_loss.plot(epochs, [r["val_loss"] for r in history], marker="s", label="validation")
    ax_loss.set_xlabel("epoch")
    ax_loss.set_ylabel("cross-entropy loss")
    ax_loss.set_title("Loss")
    ax_loss.legend()
    ax_loss.grid(alpha=0.3)

    ax_acc = fig.add_subplot(grid[1, 3:6])
    ax_acc.plot(epochs, [r["train_accuracy"] for r in history], marker="o", label="train")
    ax_acc.plot(epochs, [r["val_accuracy"] for r in history], marker="s", label="validation")
    ax_acc.set_xlabel("epoch")
    ax_acc.set_ylabel("accuracy")
    ax_acc.set_title("Accuracy")
    ax_acc.set_ylim(0.85, 1.005)
    ax_acc.legend()
    ax_acc.grid(alpha=0.3)

    ax_cm = fig.add_subplot(grid[1, 6:8])
    cm = test["confusion_matrix"]
    ax_cm.imshow(cm, cmap="Blues")
    ax_cm.set_xticks(range(len(CLASS_NAMES)), CLASS_NAMES, rotation=30, ha="left", fontsize=8)
    ax_cm.set_yticks(range(len(CLASS_NAMES)), CLASS_NAMES, fontsize=8)
    ax_cm.set_xlabel("predicted")
    ax_cm.set_ylabel("true")
    ax_cm.set_title("Test confusion matrix")
    for i in range(len(CLASS_NAMES)):
        for j in range(len(CLASS_NAMES)):
            ax_cm.text(j, i, str(cm[i, j]), ha="center", va="center",
                       color="white" if cm[i, j] > cm.max() / 2 else "black", fontsize=9)

    fig.suptitle("CNN from scratch (NumPy) on synthetic 16x16 shapes — "
                 f"test accuracy {test['accuracy']:.4f} "
                 f"({int(round(test['accuracy'] * 500))}/500), "
                 f"{model.num_parameters():,} parameters",
                 fontsize=13, fontweight="bold")
    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "assets", "preview.png")
    fig.savefig(out, dpi=150, bbox_inches="tight")
    print(f"wrote {os.path.normpath(out)}")
    print(f"test accuracy: {test['accuracy']:.4f}  test loss: {test['loss']:.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
