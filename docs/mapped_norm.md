# Mapped normalization and activation gradients

[aurora_norm](../python/aurora_norm.py) runs FP32 MIOpen operations on
[caller-owned mapped arrays](array.md). Build the shared `aurora_miopen`
target alongside `aurora_hipblas`. NumPy is required and PyTorch is optional.
All calls queue GPU work. Synchronize before reading results or modifying
an array from the CPU.

## RMSNorm and LayerNorm

The shape of `weight` selects the trailing dimensions to normalize. For
input shape `(2, 5, 3, 57)` and weight shape `(3, 57)`, the GPU processes
10 rows of 171 values. Allocate a flat `rstd` array of length 10. LayerNorm
also needs a flat `mean` array of the same length and a `bias` matching
`weight`. Each statistic is saved in row-major order.

- `normalize(x, weight, out, rstd, *, bias=None, mean=None, eps=1.e-5)`
  returns `out`. With no bias or mean it performs RMSNorm and stores the
  reciprocal square root of the mean square plus epsilon. Supply both
  bias and mean for LayerNorm, which centers each row before computing
  its mean square. Use a finite, positive FP32 epsilon.
- `normalize_backward(dy, x, weight, rstd, dx, dw, *, mean=None, db=None)`
  uses the matching forward statistics. It returns `(dx, dw)` for RMSNorm.
  Supply both `mean` and `db` for LayerNorm to get `(dx, dw, db)`. The
  gradients overwrite their destinations. `out`, `dy` and `dx` match the
  shape of `x`. Both parameter gradients match the shape of `weight`.

Keep all normalization outputs distinct from inputs and one another.
Preserve the input, weight and saved statistics until backward completes.

## Cross-channel local response normalization

Use `lrn(x, out, workspace=None, *, window=5, alpha=1.e-4, beta=.75, k=1.)`
for FP32 arrays in NCHW order. It returns `out`. For each batch and spatial
position, the operation sums squared values over a window centered on the
current channel. Channels outside the tensor contribute zero. The output
equals the input divided by `(k + alpha * sum_of_squares / window) ** beta`.

Choose a positive odd 32-bit unsigned window. Both alpha and beta must be
nonnegative, k must be positive and all three must be finite in FP32.
Here alpha and beta configure the normalization. The mapped calls overwrite
their output arrays.

For inference omit the workspace. For training supply a separate array
with the input shape. Keep it and the forward inputs and outputs unchanged
until `lrn_backward(dy, x, y, dx, workspace, **settings)` completes. Pass
the same settings to both calls. Backward returns `dx`, the gradient with
respect to the input given the upstream gradient `dy`. Use matching
four-dimensional shapes for every array and distinct output and workspace
storage. Both operations support graph capture.

```python
from contextlib import ExitStack
import aurora_array as ar
from aurora_norm import lrn, lrn_backward

with ExitStack() as stack:
    x, y, dy, dx, saved = (stack.enter_context(ar.Array((2, 7, 3, 13)))
                            for _ in range(5))
    x.numpy().fill(0.5)
    dy.numpy().fill(1)
    settings = dict(window=5, alpha=0.375, beta=0.625, k=1.25)
    lrn(x, y, saved, **settings)
    lrn_backward(dy, x, y, dx, saved, **settings)
    ar.synchronize()
    print(y.numpy()[0, :, 0, 0], dx.numpy()[0, :, 0, 0])
```

See [native MIOpen LRN](miopen.md#cross-channel-local-response-normalization)
for workspace layout and execution details.

## Pointwise activations

`activate(x, out, mode='silu')` returns `out`.
`activate_backward(dy, x, y, dx, mode='silu')` returns `dx`, the incoming
gradient multiplied by the derivative at `x`. Pass the original input
and its forward result `y`. Use the same mode and shape throughout.

| Mode | Function |
| --- | --- |
| `silu` | Input times its logistic sigmoid |
| `gelu` | Input times the standard normal cumulative distribution function |
| `gelu_tanh` | Hyperbolic tangent approximation to GELU |
| `relu` | Positive part, with derivative zero at zero |

## Capture a forward and backward pass

This example differentiates a sum of SiLU outputs after RMSNorm.
The captured commands use the same storage on each replay.

```python
from contextlib import ExitStack
import aurora_array as ar
from aurora_norm import activate, activate_backward, normalize, normalize_backward

with ExitStack() as stack:
    def alloc(shape):
        return stack.enter_context(ar.Array(shape))

    x, z, y, dy, dz, dx = (alloc((8, 64)) for _ in range(6))
    w, dw, rstd = alloc(64), alloc(64), alloc(8)
    w.numpy().fill(1)
    dy.numpy().fill(1)
    with ar.capture() as graph:
        normalize(x, w, z, rstd)
        activate(z, y)
        activate_backward(dy, z, y, dz)
        normalize_backward(dz, x, w, rstd, dx, dw)
    stack.callback(graph.close)
    for value in (0.25, 0.5):
        x.numpy().fill(value)
        graph.replay()
        ar.synchronize()
        print(y.numpy()[0, 0], dw.numpy()[0])
```

With `PYTHONPATH=python`, run `python3 -B tests/test_mapped_norm.py` for
reference comparisons, repeated graph execution and invalid-input checks.
