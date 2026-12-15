# Research notes

Why this project is built the way it is, and the literature behind each
choice. The goal is a *readable, verifiable* CNN: every operation that a
framework would normally hide (convolution, pooling, backpropagation,
optimization) is written out in NumPy and checked with finite-difference
gradient tests.

## Convolutional networks

LeCun, Bottou, Bengio & Haffner (1998) showed that gradient-based learning
with convolutional layers — local receptive fields, shared weights, and
subsampling (pooling) — could recognize handwritten digits far better than
hand-engineered features, because the architecture builds in translation
invariance instead of hoping the model learns it. This project follows that
exact recipe at toy scale: two convolution+ReLU+max-pool blocks, then a
small fully connected head. Krizhevsky, Sutskever & Hinton (2012) later
scaled the same ideas (ReLU activations, pooling, dropout, GPU training) to
ImageNet and triggered the modern deep-learning era; the ReLU choice here
comes from that lineage — ReLU avoids the saturating gradients of
sigmoid/tanh in hidden layers.

## Convolution as matrix multiplication (im2col)

`layers.im2col` expands every receptive-field patch into a row so a whole
convolution becomes one matrix multiply, which NumPy executes in optimized
BLAS code. Dumoulin & Visin (2016) is the standard reference for convolution
arithmetic (output sizes, padding, stride) and also documents the im2col
view. The backward pass uses the transpose operation (`col2im`), scatter-
adding patch gradients back into image layout because overlapping patches
share pixels.

## Initialization

Glorot & Bengio (2010) analyzed why deep networks are hard to train when
activation/gradient variance shrinks or explodes layer by layer, and proposed
variance-scaled initialization. He et al. (2015) adapted that analysis to
ReLU networks, giving the `sqrt(2 / fan_in)` scale used for every Conv2D and
Dense layer here.

## Optimization

Training uses mini-batch gradient descent with Adam (Kingma & Ba, 2015) by
default: per-parameter adaptive learning rates with bias correction converge
quickly and need little tuning, which matters for a teaching codebase where
the reader should see learning happen in the first epoch. SGD with momentum
is included as an alternative (`--optimizer sgd`) because it is the classic
baseline Adam is compared against.

## Loss and evaluation

Softmax cross-entropy is the standard pairing for single-label
classification; its gradient simplifies to `probs - one_hot(y)`, which the
code derives explicitly and the tests verify numerically. Accuracy alone can
hide systematic errors, so evaluation also reports the confusion matrix and
per-class precision/recall/F1 — on this dataset the three residual test
errors are two circles read as squares and one triangle read as a cross
(see the README), which a single accuracy number would not reveal.

## Honest scope

The dataset is synthetic geometric shapes generated in `cnn_lite/data.py`,
not photographs. That is a deliberate trade-off: zero downloads, exact
reproducibility from a seed, and a task where a correct implementation
*should* reach high accuracy — making it a good correctness check for the
backpropagation code. It is not evidence about real-world computer-vision
performance; for that, the same architecture pattern would need real data
(e.g. MNIST/CIFAR-10), data augmentation, and regularization such as
dropout or weight decay, none of which are included here.

## References

- LeCun, Y., Bottou, L., Bengio, Y., & Haffner, P. (1998). Gradient-Based
  Learning Applied to Document Recognition. *Proceedings of the IEEE*,
  86(11), 2278–2324. https://doi.org/10.1109/5.726791
- Krizhevsky, A., Sutskever, I., & Hinton, G. E. (2012). ImageNet
  Classification with Deep Convolutional Neural Networks. *Advances in
  Neural Information Processing Systems 25 (NeurIPS 2012)*.
  https://papers.nips.cc/paper/2012/hash/c399862d3b9d6b76c8436e924a68c45b-Abstract.html
- Glorot, X., & Bengio, Y. (2010). Understanding the Difficulty of Training
  Deep Feedforward Neural Networks. *Proceedings of AISTATS 2010*, PMLR 9,
  249–256. http://proceedings.mlr.press/v9/glorot10a.html
- He, K., Zhang, X., Ren, S., & Sun, J. (2015). Delving Deep into Rectifiers:
  Surpassing Human-Level Performance on ImageNet Classification.
  https://arxiv.org/abs/1502.01852
- Kingma, D. P., & Ba, J. (2015). Adam: A Method for Stochastic
  Optimization. *ICLR 2015*. https://arxiv.org/abs/1412.6980
- Dumoulin, V., & Visin, F. (2016). A Guide to Convolution Arithmetic for
  Deep Learning. https://arxiv.org/abs/1603.07285
- Goodfellow, I., Bengio, Y., & Courville, A. (2016). *Deep Learning*. MIT
  Press. https://www.deeplearningbook.org/
