"""cnn_lite: a small convolutional neural network built from scratch in NumPy."""

from .data import CLASS_NAMES, make_dataset
from .model import CNN, Adam, SGD
from .train import evaluate, train_model

__all__ = ["CNN", "Adam", "SGD", "CLASS_NAMES", "make_dataset", "evaluate", "train_model"]
__version__ = "1.0.0"
