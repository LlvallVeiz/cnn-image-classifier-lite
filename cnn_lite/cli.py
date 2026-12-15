"""Command-line interface: ``python -m cnn_lite {train,eval,demo}``."""

from __future__ import annotations

import argparse
import json

import numpy as np

from .data import CLASS_NAMES, make_dataset
from .metrics import format_confusion_matrix
from .model import CNN
from .train import evaluate, train_model


def _add_common(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--lr", type=float, default=None,
                        help="learning rate (default: 0.003 Adam / 0.05 SGD)")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--optimizer", choices=["adam", "sgd"], default="adam")


def _print_test_report(model, test_metrics) -> None:
    print(f"parameters: {model.num_parameters()}")
    print(f"test loss: {test_metrics['loss']:.4f}")
    print(f"test accuracy: {test_metrics['accuracy']:.4f}")
    print("confusion matrix (rows=true, cols=predicted):")
    print(format_confusion_matrix(test_metrics["confusion_matrix"], CLASS_NAMES))
    print("per-class precision / recall / F1:")
    for i, name in enumerate(CLASS_NAMES):
        print(f"  {name:>9}: {test_metrics['precision'][i]:.4f} / "
              f"{test_metrics['recall'][i]:.4f} / {test_metrics['f1'][i]:.4f}")


def _print_sample_predictions(model, data, n: int = 8) -> None:
    x_test, y_test = data["test"]
    probs = model.predict_proba(x_test[:n])
    print(f"sample predictions (first {n} test images):")
    for i in range(n):
        pred = int(probs[i].argmax())
        prob_str = " ".join(f"{name}={probs[i][j]:.3f}"
                             for j, name in enumerate(CLASS_NAMES))
        mark = "OK " if pred == y_test[i] else "MISS"
        print(f"  [{mark}] true={CLASS_NAMES[y_test[i]]:>9}  "
              f"pred={CLASS_NAMES[pred]:>9}  {prob_str}")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        prog="cnn_lite",
        description="Train/evaluate a from-scratch NumPy CNN on synthetic shapes.")
    sub = parser.add_subparsers(dest="command", required=True)

    p_train = sub.add_parser("train", help="train and report test metrics")
    _add_common(p_train)
    p_train.add_argument("--history", default=None,
                         help="optional path to write per-epoch history JSON")
    p_train.add_argument("--save", default=None,
                         help="optional path to save trained weights (.npz)")

    p_eval = sub.add_parser("eval", help="evaluate saved weights on the test split")
    p_eval.add_argument("--weights", required=True)
    p_eval.add_argument("--seed", type=int, default=42)

    p_demo = sub.add_parser("demo", help="train, then show sample predictions")
    _add_common(p_demo)

    args = parser.parse_args(argv)

    if args.command == "eval":
        data = make_dataset(seed=args.seed)
        model = CNN(num_classes=len(CLASS_NAMES), seed=args.seed)
        model.load_weights(args.weights)
        _print_test_report(model, evaluate(model, *data["test"]))
        return 0

    model, history, data, test_metrics = train_model(
        epochs=args.epochs, seed=args.seed, lr=args.lr,
        batch_size=args.batch_size, optimizer=args.optimizer, verbose=True)
    print(f"training time: {test_metrics['train_seconds']:.1f}s")
    _print_test_report(model, test_metrics)

    if args.command == "train":
        if args.history:
            with open(args.history, "w", encoding="utf-8") as fh:
                json.dump(history, fh, indent=2)
            print(f"history written to {args.history}")
        if args.save:
            model.save_weights(args.save)
            print(f"weights written to {args.save}")
    else:  # demo
        _print_sample_predictions(model, data)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
