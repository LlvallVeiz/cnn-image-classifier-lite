# CNN Image Classifier Lite — a convolutional neural network from scratch in NumPy

A complete deep-learning image classifier built **from first principles**:
convolution (via im2col), ReLU, max pooling, a fully connected head, softmax
cross-entropy, full backpropagation through every layer, and Adam/SGD
optimizers — implemented in pure **NumPy**, with no PyTorch, TensorFlow, or
scikit-learn. It trains on a synthetic computer-vision task (classifying
16×16 grayscale geometric shapes: circle, square, triangle, cross) and
reaches **99.40% held-out test accuracy (497/500)** with a 17,956-parameter
CNN. Every gradient is verified by finite-difference gradient checks in the
test suite, so the backpropagation math is proven, not assumed.

![Preview: sample predictions, training curves, and test confusion matrix from a real seeded run](assets/preview.png)

Built by [Muhammad Rivaldy Pratama](https://github.com/LlvallVeiz) (LlvallVeiz).

## Headline results (real seeded run)

Configuration: seed 42, 15 epochs, Adam (lr 0.003), batch size 32,
1,600 train / 400 validation / 500 test images. Reproduce with
`python3 examples/demo.py`; the stored output is in
[`examples/demo_output.txt`](examples/demo_output.txt) and the per-epoch
history in [`examples/training_history.json`](examples/training_history.json).

| Metric | Value |
| --- | --- |
| Parameters | 17,956 |
| Test accuracy | **0.9940 (497/500)** |
| Test loss | 0.0186 |
| Final train loss / accuracy | 0.0008 / 1.0000 |
| Final validation loss / accuracy | 0.0114 / 0.9950 |
| Epoch-1 train loss / accuracy | 0.3093 / 0.9044 |

Test confusion matrix (rows = true, columns = predicted); the only errors
are 2 circles read as squares and 1 triangle read as a cross:

```text
true\pred    circle    square  triangle     cross
   circle       123         2         0         0
   square         0       125         0         0
 triangle         0         0       124         1
    cross         0         0         0       125
```

## Background

Convolutional neural networks exploit two ideas from LeCun et al. (1998):
**local receptive fields** (a filter looks at a small patch, not the whole
image) and **weight sharing** (the same filter slides across the image), so
a feature detector works wherever the feature appears. Pooling then trades
spatial resolution for robustness to small shifts. Stacked convolution +
ReLU + pooling blocks — the pattern scaled to ImageNet by Krizhevsky et al.
(2012) — learn a hierarchy from edges to shapes. This project implements
that pattern at toy scale with every operation written out by hand:

```text
input 1×16×16
  Conv2D(1→8, 3×3, pad 1) → ReLU → MaxPool2D     # 8×8×8
  Conv2D(8→16, 3×3, pad 1) → ReLU → MaxPool2D    # 16×4×4
  Flatten → Dense(256→64) → ReLU
  Dense(64→4)                                     # class logits
```

Parameter count: conv1 80 + conv2 1,168 + fc1 16,448 + fc2 260 = **17,956**.

Key implementation points:

- **Convolution as matrix multiplication** — `im2col` expands each
  receptive-field patch into a row so convolution is one BLAS matmul;
  `col2im` scatter-adds gradients back (overlapping patches share pixels).
- **Backpropagation everywhere** — each layer implements `forward` /
  `backward`; the softmax cross-entropy gradient is the closed form
  `(probs − one_hot(y)) / N`. Tests check conv, dense, and loss gradients
  against central finite differences (relative error < 1e-6).
- **He initialization** (He et al., 2015) for all conv/dense weights, so
  ReLU activations keep stable variance from the first step.
- **Adam** (Kingma & Ba, 2015) with bias correction by default; SGD with
  momentum is available via `--optimizer sgd`.

## Dataset (synthetic — read this before quoting the accuracy)

The data is **synthetic**, generated in [`cnn_lite/data.py`](cnn_lite/data.py):
one filled shape per 16×16 grayscale image, random center (6.0–9.5 px),
random radius (2.8–4.8 px), foreground intensity 0.75–1.0, Gaussian noise,
clipped to [0, 1]. Splits are balanced and drawn from independent seeded RNG
streams (1,600 train / 400 validation / 500 test), so runs are exactly
reproducible and splits never share images. A correct CNN *should* score
highly here — that is the point: it makes the dataset a correctness check
for the implementation. **99.40% on synthetic shapes is not a claim about
real photographs**; real computer vision needs real data, augmentation, and
regularization, which are out of scope here.

## How to run

Requires Python 3.10+ and NumPy (matplotlib only for regenerating the
preview image).

```bash
pip install -r requirements.txt

# Full demo: train 15 epochs, print metrics + sample predictions,
# and refresh examples/demo_output.txt + examples/training_history.json
python3 examples/demo.py

# CLI equivalents
python3 -m cnn_lite demo                      # train + sample predictions
python3 -m cnn_lite train --history history.json --save weights.npz
python3 -m cnn_lite eval --weights weights.npz
python3 -m cnn_lite train --optimizer sgd --lr 0.05 --epochs 20 --seed 7

# Tests (stdlib unittest, no extra dependencies)
python3 -m unittest discover -s tests -v

# Regenerate assets/preview.png from a fresh seeded run
python3 scripts/make_preview.py
```

Training the full configuration takes well under two minutes on the machine this
was built on; the test suite runs in about 9 seconds.

## Example output (actual run)

From `python3 examples/demo.py` (seed 42; full output in
[`examples/demo_output.txt`](examples/demo_output.txt)):

```text
epoch  1/15  train_loss=0.3093  train_acc=0.9044  val_loss=0.3265  val_acc=0.9150
epoch  2/15  train_loss=0.0760  train_acc=0.9900  val_loss=0.0967  val_acc=0.9725
...
epoch 15/15  train_loss=0.0008  train_acc=1.0000  val_loss=0.0114  val_acc=0.9950

parameters: 17956
test loss: 0.0186
test accuracy: 0.9940 (497/500 correct)
confusion matrix (rows=true, cols=predicted):
true\pred    circle    square  triangle     cross
   circle       123         2         0         0
   square         0       125         0         0
 triangle         0         0       124         1
    cross         0         0         0       125
per-class precision / recall / F1:
     circle: 1.0000 / 0.9840 / 0.9919
     square: 0.9843 / 1.0000 / 0.9921
   triangle: 1.0000 / 0.9920 / 0.9960
      cross: 0.9921 / 1.0000 / 0.9960

sample predictions (first 8 test images):
  [OK ] true=   circle  pred=   circle  circle=1.000 square=0.000 triangle=0.000 cross=0.000
  [OK ] true= triangle  pred= triangle  circle=0.000 square=0.000 triangle=1.000 cross=0.000
  [OK ] true=   circle  pred=   circle  circle=1.000 square=0.000 triangle=0.000 cross=0.000
  [OK ] true=   square  pred=   square  circle=0.000 square=1.000 triangle=0.000 cross=0.000
  [OK ] true=   circle  pred=   circle  circle=0.999 square=0.000 triangle=0.000 cross=0.001
  [OK ] true= triangle  pred= triangle  circle=0.000 square=0.000 triangle=1.000 cross=0.000
  [OK ] true=   circle  pred=   circle  circle=0.999 square=0.000 triangle=0.001 cross=0.000
  [OK ] true= triangle  pred= triangle  circle=0.000 square=0.000 triangle=1.000 cross=0.000
```

## Project structure

```text
cnn-image-classifier-lite/
├── cnn_lite/
│   ├── __init__.py      # public API re-exports
│   ├── __main__.py      # python -m cnn_lite entry point
│   ├── layers.py        # im2col/col2im, Conv2D, ReLU, MaxPool2D, Flatten,
│   │                    # Dense, softmax cross-entropy (forward + backward)
│   ├── model.py         # CNN architecture, Adam, SGD-with-momentum
│   ├── data.py          # seeded synthetic shape dataset (train/val/test)
│   ├── train.py         # mini-batch training loop + evaluation
│   ├── metrics.py       # accuracy, confusion matrix, precision/recall/F1
│   └── cli.py           # train / eval / demo subcommands
├── tests/               # unittest: gradchecks, shapes, overfit, accuracy
├── examples/
│   ├── demo.py                  # end-to-end seeded demo
│   ├── demo_output.txt          # stored output of the demo run
│   └── training_history.json    # per-epoch loss/accuracy of that run
├── scripts/make_preview.py      # renders assets/preview.png from a real run
├── assets/preview.png
├── docs/RESEARCH.md             # literature notes + references
├── requirements.txt
├── LICENSE                      # MIT
└── .gitignore
```

## Design decisions

- **NumPy only.** The point is to show the math a framework hides; the only
  concession to speed is im2col, which turns convolution into a matmul.
- **Float64 everywhere.** Slower than float32 but makes finite-difference
  gradient checks meaningful at 1e-6 tolerance.
- **Two conv blocks, 8→16 channels.** Enough capacity to separate four
  shapes (train accuracy hits 1.0000 by epoch 6) while keeping the model
  small and fast on CPU.
- **Seeded everything.** Data splits, weight init, and batch shuffling use
  separate RNG streams derived from one seed, so quoted numbers reproduce
  exactly and changing one split's size cannot leak into another.
- **Validation vs. test.** Per-epoch curves track validation; the test set
  is evaluated once at the end, so the headline number is not tuned on.
- **No regularization.** No dropout/weight decay/augmentation — the
  synthetic task does not need it, and each would add code that distracts
  from the core backpropagation story. The cost is visible: predicted
  probabilities saturate near 1.000 (overconfident), even on the 3 errors.

## Limitations

- Synthetic 16×16 grayscale shapes only; no color, no real images, no
  pretrained weights, no transfer learning.
- Fixed input size (the dense head hard-codes 16×4×4); no stride/dilation/
  grouped convolution, batch normalization, or residual connections.
- CPU-only and float64: fine at this scale (15 epochs in well under two minutes), not a
  training framework.
- Probabilities are uncalibrated (no temperature scaling or label
  smoothing), so treat them as rankings, not true confidences.

## Skills demonstrated

Deep learning from scratch · convolutional neural networks (CNN) ·
backpropagation & gradient checking · NumPy vectorization (im2col) ·
computer vision fundamentals · Adam/SGD optimization · He initialization ·
softmax cross-entropy · model evaluation (confusion matrix,
precision/recall/F1) · reproducible ML experiments (seeding, held-out test
set) · Python package + CLI design · unit testing with `unittest` ·
data visualization with matplotlib.

## Tests

`python3 -m unittest discover -s tests -v` — 14 tests, all passing
(~9 s): finite-difference gradient checks for Conv2D, Dense, and softmax
cross-entropy; im2col/col2im round-trip; ReLU/max-pool forward-backward;
dataset shapes, class balance, and seed determinism; metrics on a known
example; exact parameter count (17,956); overfitting a 32-image batch
(loss < 20% of initial, accuracy ≥ 0.95) as a backprop sanity check; and a
short seeded training run that must reach ≥ 0.90 test accuracy.

## References

Full notes in [`docs/RESEARCH.md`](docs/RESEARCH.md). Key sources: LeCun et
al. (1998), Krizhevsky et al. (2012), Glorot & Bengio (2010), He et al.
(2015), Kingma & Ba (2015), Dumoulin & Visin (2016).

## License

MIT — see [`LICENSE`](LICENSE).
