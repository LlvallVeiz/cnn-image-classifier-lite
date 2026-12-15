"""End-to-end demo: train the CNN and report held-out test performance.

Run from the repository root:

    python3 examples/demo.py

It also writes ``examples/training_history.json`` (per-epoch train/val loss
and accuracy) and ``examples/demo_output.txt`` (this exact report), so the
numbers quoted in the README can be checked against a stored artifact.
The run is fully seeded (seed=42, 15 epochs, Adam lr=0.003, batch=32).
"""

import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from cnn_lite.data import CLASS_NAMES  # noqa: E402
from cnn_lite.metrics import format_confusion_matrix  # noqa: E402
from cnn_lite.train import train_model  # noqa: E402


def main() -> int:
    lines = []

    def emit(text=""):
        print(text)
        lines.append(text)

    model, history, data, test = train_model(epochs=15, seed=42, verbose=False)
    for row in history:
        emit(f"epoch {row['epoch']:2d}/15  train_loss={row['train_loss']:.4f}  "
             f"train_acc={row['train_accuracy']:.4f}  "
             f"val_loss={row['val_loss']:.4f}  val_acc={row['val_accuracy']:.4f}")
    emit()
    emit(f"parameters: {model.num_parameters()}")
    emit(f"test loss: {test['loss']:.4f}")
    emit(f"test accuracy: {test['accuracy']:.4f} "
         f"({int(round(test['accuracy'] * 500))}/500 correct)")
    emit("confusion matrix (rows=true, cols=predicted):")
    emit(format_confusion_matrix(test["confusion_matrix"], CLASS_NAMES))
    emit("per-class precision / recall / F1:")
    for i, name in enumerate(CLASS_NAMES):
        emit(f"  {name:>9}: {test['precision'][i]:.4f} / "
             f"{test['recall'][i]:.4f} / {test['f1'][i]:.4f}")
    emit()
    x_test, y_test = data["test"]
    probs = model.predict_proba(x_test[:8])
    emit("sample predictions (first 8 test images):")
    for i in range(8):
        pred = int(probs[i].argmax())
        prob_str = " ".join(f"{name}={probs[i][j]:.3f}"
                             for j, name in enumerate(CLASS_NAMES))
        mark = "OK " if pred == y_test[i] else "MISS"
        emit(f"  [{mark}] true={CLASS_NAMES[y_test[i]]:>9}  "
             f"pred={CLASS_NAMES[pred]:>9}  {prob_str}")

    here = os.path.dirname(os.path.abspath(__file__))
    with open(os.path.join(here, "training_history.json"), "w", encoding="utf-8") as fh:
        json.dump(history, fh, indent=2)
    with open(os.path.join(here, "demo_output.txt"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
