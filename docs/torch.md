# PyTorch graph and operator support

The optional [Python bridge](../python/aurora_torch.py) registers
`torch.ops.aurora_hip.mm` and `torch.ops.aurora_hip.bmm` with autograd
formulas and fake tensor rules. Both take dense CPU tensors of matching
dtype. The bridge packs strided views as needed, copies inputs into Vulkan
buffers and returns a new CPU tensor of the input dtype. Both gradient
products use the same bridge. The bridge needs PyTorch with
`torch.library.custom_op`.

- `mm` accepts `(M, K)` and `(K, N)` matrices and calls hipBLAS SGEMM
  for FP32, CGEMM for complex64, HGEMM for FP16 or GemmEx for BF16.
- `bmm` accepts `(B, M, K)` and `(B, K, N)` tensors and calls strided
  batched SGEMM, CGEMM, HGEMM or GemmEx in a single dispatch. Batch sizes must match. Use an
  expanded view to reuse one matrix across batches. The bridge uploads
  a zero-stride batch only once.
  PyTorch can materialize a lazy conjugate before dispatch, which may
  remove the zero stride. Resolved expanded inputs retain the shared batch.

```sh
cmake -S . -B build-shared -DBUILD_SHARED_LIBS=ON -DCMAKE_BUILD_TYPE=Release
cmake --build build-shared --target aurora_hipblas --parallel 3
PYTHONPATH=python python3 tests/test_torch.py
```

Set `AURORA_HIP_BUILD_DIR` to override the default shared library directory.
For example, with the project Python directory on PYTHONPATH, run

```python
import torch
from aurora_torch import bmm, has_half, mm

a = torch.randn(16, 32, requires_grad=True)
b = torch.randn(32, 8, requires_grad=True)
loss = mm(a, b).square().mean()
loss.backward()

# Four independent inputs share one matrix of weights.
inputs = torch.randn(4, 16, 32, requires_grad=True)
weights = torch.randn(32, 8, requires_grad=True)
outputs = bmm(inputs, weights.expand(4, -1, -1))
outputs.square().mean().backward()

if has_half():
    product = mm(a.half(), b.half())
    assert product.dtype == torch.float16 and product.device.type == "cpu"
```

`has_half()` checks the selected Vulkan device and runtime. HGEMM uses
FP16 storage with FP32 accumulation and rounds each output to FP16.
BF16 products pass two BF16 inputs to strided batched GemmEx with an
FP32 output buffer, then round to BF16 in PyTorch on the CPU. Both paths
require Vulkan 16-bit storage in this implementation.
An explicit nonempty FP16 or BF16 product raises `RuntimeError` if that path is
unavailable. Empty outputs and zero inner dimensions are handled on the
CPU without a GPU launch for all dtypes. Fake tensors exercise the
shape and dtype rules without probing hardware.

The tests check expanded and noncontiguous views, empty dimensions, forward and
backward agreement with CPU matrix multiplication, and full graph
capture with the eager backend. CPU staging and fresh allocations limit
performance. The bridge does not register a general PyTorch device.

## GPU-resident inference

For eager inference, upload inputs and parameters once with
`to_aurora`. The returned `AuroraDeviceTensor` is a PyTorch wrapper subclass
that owns HIP memory. PyTorch sees CPU layout metadata for dispatch, so use
`isinstance(x, AuroraDeviceTensor)` to check residency. Use `to_cpu(x)` or
`x.cpu()` for an explicit readback. Upload takes a detached snapshot.
Changes to the original CPU tensor do not update the snapshot.

Build the shared libraries as above, including the neural network and FFT
targets. Keep the project's `tools/hiprtc-compile` and its compiler dependencies
available for the first use of strided packing, dtype conversion, causal
masking, scalar arithmetic, division and pooling indices. The bridge caches
those kernels in process. Set `AURORA_HIPRTC_COMPILER` to override the helper.

```sh
cmake --build build-shared --target aurora_miopen aurora_hipfft --parallel 3
PYTHONPATH=python python3 -B tests/test_torch_resident.py
```

```python
import torch
import aurora_backend as ab
from torch.nn import functional as F

previous = ab.strict_resident(True)
try:
    with ab.to_aurora(torch.randn(8, 32)) as x, ab.to_aurora(torch.randn(16, 32)) as w:
        ab.reset_transfer_stats()
        y = F.gelu(F.linear(x, w)).softmax(-1)
        stats = ab.transfer_stats()
        assert stats["gpu_ops"] > 0
        assert stats["h2d_calls"] == stats["d2h_calls"] == stats["cpu_fallbacks"] == 0
        result = ab.to_cpu(y)
finally:
    ab.strict_resident(previous)
```

The helpers are exported by both `aurora_backend` and `aurora_torch`.
Strict mode and counters are local to the calling thread. Strict mode
raises before an unsupported operation or mixed CPU/resident input can
trigger a readback. With strict mode off (the default), unsupported
functional operations read back their inputs and return ordinary CPU
results. In-place and `out=` operations cannot fall back safely and raise.
Explicit transfers are allowed in either mode.

`transfer_stats()` returns a snapshot without synchronizing. `h2d_calls`,
`h2d_bytes`, `d2h_calls` and `d2h_bytes` count successful hipMemcpy calls
through the PyTorch bridge, including the original CPU-returning operators.
A strided upload copies the span from the first to the last referenced
element, including gaps. A readback packs on device first. `gpu_ops` counts
resident operations, including device packing and casts, at the bridge
level. One operation can launch multiple kernels. `cpu_fallbacks` counts
resident operations handed back to CPU PyTorch. These counters exclude
unrelated CPU work, mapped NumPy access and calls outside this bridge.

Views share ownership of an allocation and retain shape, stride and storage
offset. A noncontiguous reshape or `contiguous()` packs on the GPU. The
default HIP stream orders kernels, copies and `hipFreeAsync` after the last
alias is closed or garbage collected. Context exit closes that wrapper.
Any remaining views stay valid. Readback waits for the queued result.

Supported inference operations include

- FP32, FP16 and BF16 matrix and batched products, matrix-vector products,
  `addmm` and linear layers. Half storage requires `has_half()`. GemmEx
  accumulates BF16 and biased half products in FP32. Narrowing runs on device.
- Regular NCHW 2D convolution, 2D max and average pooling without ceil mode
  or dilation, layer normalization, softmax, log-softmax, ReLU, SiLU, GELU,
  sigmoid, tanh and broadcast arithmetic. The bridge promotes low-precision
  inputs to FP32 for MIOpen operations and rounds results on the GPU.
- Scaled dot-product attention with equal batch shapes, optional grouped
  query heads, and an optional upper-left causal mask. Dropout must be zero
  and no explicit attention mask may be supplied.
- Power-of-two trailing-axis real FFT pairs and complex64 FFT pairs.

To compare a four-layer causal Transformer against the CPU-returning
operators, run
`PYTHONPATH=python python3 -B tests/test_torch_resident.py --benchmark 6`.
The benchmark checks both paths against the same CPU reference, warms up
each path, alternates their order and reports median forward latency. It
reuses resident weights and includes one input upload and final readback
per resident pass. The control uses the bridge's usual per-operation
transfers and CPU residual additions.

## GPU-resident training

Upload FP32 inputs and targets once. For a trainable leaf, use
`to_aurora(t, requires_grad=True)` or wrap the uploaded tensor in
`nn.Parameter`. The new leaf owns its gradient independently of the CPU
source. Replace the module parameters before constructing the optimizer.
The following example uses PyTorch 2.11 and the same shared build as above.

```python
import torch
from torch import nn
import aurora_backend as ab

model = nn.Sequential(nn.Linear(32, 48), nn.GELU(), nn.Linear(48, 8))
for layer in model:
    if isinstance(layer, nn.Linear):
        layer.weight = nn.Parameter(ab.to_aurora(layer.weight))
        layer.bias = nn.Parameter(ab.to_aurora(layer.bias))
x = ab.to_aurora(torch.randn(16, 32), requires_grad=True)
target = ab.to_aurora(torch.randn(16, 8))
opt = torch.optim.AdamW(model.parameters(), lr=0.001)
ab.register_compile_backend()
run = torch.compile(model, backend="aurora", fullgraph=True)

previous = ab.strict_resident(True)
try:
    for _ in range(5):
        ab.reset_transfer_stats()
        opt.zero_grad(set_to_none=True)
        x.grad = None
        loss = nn.functional.mse_loss(run(x), target)
        loss.backward()
        opt.step()
        stats = ab.transfer_stats()
        assert stats["h2d_calls"] == stats["d2h_calls"] == stats["cpu_fallbacks"] == 0
    print(ab.to_cpu(loss).item())
finally:
    ab.strict_resident(previous)
```

For eager execution use `run = model`. With the named backend, Dynamo
traces layout metadata and passes the live resident tensors into the FX
forward graph. Simple graphs such as this MLP skip the extra Python
`__torch_function__` call for each node. Attention keeps that hook to
construct its causal mask on the GPU. ATen dispatch, first-order autograd
and the optimizer still run through PyTorch. The backend does not fuse the
whole training step or upload ordinary CPU parameters automatically.

The tested FP32 training path covers matrix and batched products, linear
layers, regular NCHW Conv2D, layer norm, softmax and log-softmax, ReLU,
GELU, SiLU, sigmoid, tanh, broadcast arithmetic, sum, mean and MSE loss.
Causal attention keeps its saved probabilities on device for backward.
SGD with momentum and AdamW update parameters and tensor state in place on
the GPU. PyTorch handles scheduling and scalar hyperparameters on the host,
including AdamW's default scalar step counter. Use the default single-tensor
optimizers. Fused and foreach variants, higher derivatives and mixed-precision
training are outside this coverage. Read back metrics explicitly after the
step. A CPU fallback can break residency, so keep strict mode enabled.

Run the [training checks](../tests/test_torch_train_resident.py) directly.
They compare outputs, losses, gradients, updated parameters and optimizer
state to CPU PyTorch and reject bridge copies inside the measured step.

```sh
PYTHONPATH=python python3 -B tests/test_torch_train_resident.py
OMP_NUM_THREADS=1 PYTHONPATH=python python3 -B tests/test_torch_train_resident.py --benchmark 8
```

The benchmark alternates a four-layer causal Transformer between the
CPU-returning bridge and eager resident execution after one warmup per
path. Both use batch 4, length 128, width 512, eight heads, FP32, MSE and
SGD with momentum. Each timed step includes gradient clearing, forward,
backward, parameter updates and GPU completion. Initial uploads and
validation readbacks are outside the timer.

On 2026-12-28 the Radeon 8060S (RADV, Mesa 26.3.2, PyTorch 2.11.0+cpu,
one OpenMP thread) took a median 22.85 ms per resident step versus 317.07 ms
through the CPU-returning bridge, a 13.88× speedup for this workload. The
bridge made 212 uploads and 120 readbacks per step. Resident steps had zero
bridge transfers and zero CPU fallbacks. The largest final parameter or
gradient difference between paths was 1.19e-7. Timings in milliseconds,
in run order for each path, were

| Path | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| CPU-returning | 328.10 | 317.93 | 319.38 | 316.21 | 314.78 | 318.64 | 310.83 | 310.68 |
| Resident | 23.93 | 25.10 | 21.03 | 22.78 | 21.07 | 22.92 | 22.05 | 25.11 |

## Using torch.compile with CPU tensors

Pass [the backend callable](../python/aurora_backend.py) to
`torch.compile` to run a CPU model without rewriting its layers.
With the same shared build and Python path as above, try

```python
import torch
from aurora_backend import backend

model = torch.nn.Sequential(
    torch.nn.Linear(32, 64),
    torch.nn.ReLU(),
    torch.nn.Linear(64, 8),
)
run = torch.compile(model, backend=backend, fullgraph=True)
inputs = torch.randn(4, 12, 32, requires_grad=True)
run(inputs).square().mean().backward()
```

The backend rewrites captured matrix operations. Eligible FP32, FP16, BF16 and complex64
products use Aurora's Vulkan bridge. The registered autograd rules send matrix
products in backward through the bridge too. Bias addition and scalar multiplication stay in PyTorch.
Each product moves its inputs and result between CPU tensors and Vulkan
buffers. This backend targets compatibility and numerical checking.

| Captured operation | Eligible dtypes | Vulkan work |
| --- | --- | --- |
| `mm`, `bmm` | FP32, FP16, BF16, complex64 | Forward product and requested input gradient products |
| `matmul`, `@` | FP32, FP16, BF16, complex64 | Matrix pairs and rank-three batches with equal batch sizes |
| `addmm` | FP32 | Matrix product, with scaling and addend handled in PyTorch |
| `nn.Linear`, `functional.linear` | FP32, plus bias-free FP16, BF16 and complex64 | Multiply the flattened input by the transposed weight |

The compile backend preserves native PyTorch execution for FP16 and BF16 if
`has_half()` is false. Reduced-precision `addmm` and linear layers with reduced-precision bias stay
in PyTorch to avoid rounding the product before applying the bias.
CPU autocast, other dtypes, `out=` calls, vector or broadcasting matmul
and unrecognized signatures keep their original implementations.
`addmm` also stays in PyTorch for zero α or an empty inner dimension.
For zero β, the ignored addend cannot contaminate the product with NaNs
and its gradient remains zero. Errors from eligible Vulkan operations
propagate to the caller.

Run `PYTHONPATH=python python3 tests/test_backend.py` to compare compiled
outputs and gradients against eager PyTorch. The tests count calls to the
bridge and wrap both native HGEMM entry points to verify the FP16 path.
GPU FP16 comparisons are skipped when the runtime lacks support. The
native fallback and explicit error tests still run.

## Training and checking a classifier

From the repository root, with the shared build available, run

```sh
PYTHONPATH=python python3 -B examples/train.py
```

[The training example](../examples/train.py) uses three linear layers
(24 → 48 → 32 → 5), GELU and tanh to classify noisy synthetic clusters.
It creates two copies of one seeded model. Eager CPU and the Aurora
backend each run 12 SGD steps with momentum on identical batches, followed
by a separate validation batch. No dataset download is needed.

Each step checks logits, cross-entropy loss, input and parameter gradients,
optimizer updates and resulting parameters against eager PyTorch with
absolute and relative tolerances of 0.00003. The example also verifies
that the first step changes every parameter tensor, validation loss falls
below the initial loss and validation accuracy reaches at least 90 percent.

The printed breakdown counts successful native hipBLAS SGEMM calls by
shape. Each layer must have 13 forward products, 12 input-gradient products
and 12 weight-gradient products, totaling 111 calls. The input explicitly
requires gradients so this includes backward through the first layer.
The counters check that the bridge reached Vulkan. They measure neither
elapsed GPU time nor work performed by CPU operations.

## Convolution and training

Build the shared `aurora_miopen` and `aurora_hipblas` targets. Use
[the convolution bridge](../python/aurora_conv.py) directly on nonempty
FP32 CPU tensors in NCHW and OIHW order, or compile a model with
`aurora_backend.backend`. The explicit operator packs strided inputs
and supports integer or paired stride, padding and dilation, groups,
depthwise filters and an optional bias. An example using groups follows.

```python
from aurora_conv import conv2d
x = torch.randn(2, 4, 11, 15, requires_grad=True)
w = torch.randn(6, 2, 3, 2, requires_grad=True)
y = conv2d(x, w, groups=2, stride=(1, 2), padding=(2, 1), dilation=(2, 1))
y.square().mean().backward()
```

The first backward pass computes only the requested input, filter and
bias gradients with MIOpen. Higher-order differentiation uses PyTorch's
differentiable CPU gradient functions when `create_graph=True`.
The backend recognizes `conv2d` and regular 2D calls expressed as
`aten.convolution.default`. Transposed and other dimensionalities stay
in PyTorch. To lower an exported model after ATen decomposition, use
`gm = torch.export.export(model, (x,)).run_decompositions().module()`
and `forward = backend(gm, [x])`. The backend rewrites the graph in place.
The compiled path leaves unbatched input, string padding, empty tensors,
autocast, unsupported dtypes and noncontiguous convolution input or
weights with native PyTorch. Intermediate tensors still return to CPU
between operators. No private PyTorch device type is registered.

```sh
PYTHONPATH=python python3 -B tests/test_conv.py
PYTHONPATH=python python3 -B examples/train_conv.py
```

[The convolution classifier](../examples/train_conv.py) trains on three
synthetic textures for eight SGD steps. The network uses a regular
convolution, a grouped convolution and a linear layer. Every step compares
output logits, loss, input and parameter gradients and updated weights to
eager CPU execution. The test counts calls to the shared libraries and
checks the final classifier on 30 new examples.

## Softmax

`from aurora_softmax import softmax` exposes `softmax(x, dim, log=False)`
for nonempty CPU FP32 tensors. The operator folds the dimensions before
and after the selected axis into batch and spatial dimensions for MIOpen
channel normalization. The compiler backend also recognizes eligible
softmax and log-softmax calls. First-order backward uses the saved output
with MIOpen. Higher derivatives use differentiable PyTorch expressions.

## Scaled dot product attention

The backend lowers `torch.nn.functional.scaled_dot_product_attention`
for nonempty FP32 CPU tensors with matching leading dimensions. Queries
and keys share their feature width. Values can have another width. A
finite scale and upper-left causal masking are supported. Dropout, user
masks, batch broadcasting and autocast use the original PyTorch operation.

With `enable_gqa=True`, the compiled path also accepts shapes
`(..., Hq, L, D)`, `(..., Hkv, S, D)` and `(..., Hkv, S, Dv)`.
Use the same batch dimensions before the head axis and a query head
count divisible by the key/value head count. This includes multi-query
attention with a single key/value head. Each key/value head serves
`Hq / Hkv` consecutive query heads. The GPU treats those query heads as
extra rows in its batched products, so it stores keys and values once
and sums their gradients over all sharing heads. A causal mask restarts
at row zero for each query head.

The [implementation](../python/aurora_attention.py) packs strided inputs
and submits two batched matrix products around an in-place MIOpen
softmax. The causal path builds a triangular additive bias on the CPU.
The score matrix takes four bytes per query-key pair per head. It stays
on the GPU. First-order backward recomputes probabilities, uses MIOpen
softmax backward and returns gradients for queries, keys and values.
Higher derivatives use PyTorch expressions. The [test](../tests/test_attention.py)
counts transfers and library calls as well as checking numerical results.

[The training example](../examples/train_attention.py) learns a running
mean using three causal attention heads between two linear projections.
It compares every training step with an eager CPU copy, including input
gradients and parameter updates. It also checks library call counts and
requires held-out mean squared error to fall by at least half.

```sh
PYTHONPATH=python python3 -B examples/train_attention.py
```

## Activations

The backend maps out-of-place ReLU, sigmoid and tanh on contiguous,
nonempty CPU FP32 tensors to MIOpen. First-order derivatives run on
Vulkan. Higher derivatives use PyTorch expressions. In-place operations
and unsupported layouts stay in PyTorch. The convolution training example
checks both tanh layers in forward and backward in addition to convolution
and bias calls.

## 2D pooling

The compiler backend lowers max and average pooling on contiguous,
batched CPU FP32 inputs. It supports rectangular windows and strides,
symmetric padding per spatial axis, and averages including or excluding
padded values. Max pooling stores one 32-bit image-plane index per result
and converts it to PyTorch int64 for `return_indices=True`. Backward
reuses these saved indices. The [tests](../tests/test_pooling.py) check
ties, overlapping windows, exported ATen graphs and second derivatives.

Ceil mode, dilated max pooling, average divisor overrides and unbatched
inputs stay in PyTorch. Higher-order gradients use native ATen backward
operators. Each lowered call transfers CPU input and output tensors.

## Sparse graph aggregation

`from aurora_csr import csr_product` exposes a differentiable operation
on the component tensors of a zero-based CSR matrix. Use PyTorch with
NumPy and build the shared runtime, hipBLAS and hipSPARSE libraries.

```python
out = csr_product(a.crow_indices(), a.col_indices(), a.values(), features)
```

Pass CPU int32 or int64 indices and FP32 values. The dense operand can
be a vector or a matrix. CPU checks precede narrowing indices to int32.
Inputs are copied into mapped storage. The result retains its mapping
through CPU DLPack. The dense gradient uses a second hipSPARSE product
with a transpose assembled on the CPU. Value gradients use hipSPARSE
SDDMM to compute one inner product per stored entry, including duplicate
columns. Call `aurora_csr.sampled_product(offsets, columns, left, right)`
directly to sample `left @ right.T` at those positions. Both inputs
are FP32 feature matrices with the same feature count. Its backward
pass uses two sparse products. Both explicit operators work inside
`torch.compile` and support higher derivatives.
General PyTorch sparse tensor operations have no automatic rewrite.

[The graph training example](../examples/train_graph.py) applies two
rounds of neighborhood aggregation on an asymmetric graph of 96 vertices.
It withholds 24 labels during training. Features and connectivity remain
visible for every vertex. A dense CPU model checks predictions, feature
and weight gradients and all parameter updates at each step.

```sh
PYTHONPATH=python python3 -B examples/train_graph.py
```

## Spectral models

The compiler backend lowers `torch.fft` calls to `fft`, `ifft`, `rfft`,
`irfft` and their 2D variants on power-of-two axes. The N-dimensional
entry points `fftn`, `ifftn`, `rfftn` and `irfftn` support one to three
selected axes, including noncontiguous axis orders. The Hermitian
variants `hfft`, `ihfft`, `hfft2`, `ihfft2`, `hfftn` and `ihfftn` reuse
the real plans with conjugation and reversed normalization.
Leading dimensions are batched. The bridge moves selected axes to the end before packing
and restores their order afterwards. Real input uses FP32 and complex
input uses complex64. Padding, truncation, autocast, other precisions and
non-power-of-two transforms stay in PyTorch. Build the shared hipFFT and
hipBLAS libraries and use a PyTorch environment with NumPy.

The [bridge](../python/aurora_torch_fft.py) uses CPU operations for
normalization and Hermitian projection of the boundary columns of an
inverse real 2D or 3D input. The real forward gradient zero-fills omitted
frequency bins before an inverse complex transform. The real inverse
gradient doubles interior columns after a real forward transform.
Both complex matrix gradients use conjugate transposes.

`torch.dot` and `torch.vdot` use hipBLAS for nonempty FP32 and complex64
vectors. The latter conjugates the first vector. The result is a CPU
scalar tensor, so the reduction waits for GPU completion. Both operations
support differentiation with respect to both inputs.

The [volume example](../examples/train_volume.py) estimates a diffusion
coefficient from three 8 × 16 × 32 fields. Its reference applies a
six-neighbor stencil with periodic boundaries in double precision.
Training uses the Fourier representation of the stencil and checks
the trajectory against eager PyTorch, including the rate derivative.

The [spectral filter](../examples/train_spectral.py) learns periodic
shifts and channel mixing from time-domain targets. It checks the
prediction, loss, input gradients, complex weight gradients and updates
against eager PyTorch, and counts hipFFT and batched CGEMM calls.

```sh
PYTHONPATH=python python3 -B examples/train_spectral.py
```


## Dense factorization and solves

Build both `aurora_hipsolver` and `aurora_hipblas` as shared libraries.
The [dense operator bridge](../python/aurora_linalg.py) accepts dense CPU
FP32 matrices and preserves column-major output strides. The compile
backend selects the following operations for nonempty rank-two inputs
with a square coefficient matrix of order 1 through 256.

| PyTorch call | Vulkan call | Options |
| --- | --- | --- |
| `torch.linalg.cholesky` | `hipsolverSpotrf` | Upper or lower factor |
| `torch.cholesky_solve` | `hipsolverDnSpotrs` | Upper or lower factor, multiple columns |
| `torch.linalg.solve_triangular` | `hipblasStrsv` for a single right-hand side, `hipblasStrsm` otherwise | Left or right, upper or lower, unit or explicit diagonal |

Batched systems, larger matrices and other dtypes stay in PyTorch.
Factorization checks the device status before returning and raises
`torch.linalg.LinAlgError` with the first failed minor. Triangular
solves assume a nonsingular coefficient matrix. Backward rules use
matrix products and triangular or Cholesky solves. The
[tests](../tests/test_linalg.py) compare first and second derivatives
with eager CPU PyTorch and count native calls in a compiled graph.

Run `PYTHONPATH=python python3 examples/train_gp.py` to fit a Gaussian
process length scale. Each step factors a 41 × 41 covariance matrix,
whitens the observations and differentiates the marginal likelihood.
Prediction reuses one factor for a Cholesky solve. The example checks
the training trajectory and predictions. It verifies 32 matrix and
32 vector triangular solves across the forward and backward passes.

## General linear systems

`torch.linalg.solve(A, B)` uses pivoted LU on nonempty dense CPU FP32
inputs when A is square with order at most 256. B can be a vector or a
matrix. For a matrix, `left=False` solves X A = B. The backend also
handles `torch.linalg.inv(A)` by solving against the identity.
Batched and larger systems keep their PyTorch implementations. A zero
pivot raises `torch.linalg.LinAlgError` before the solve.

The forward operator saves the packed factors and one-based pivot
indices on the CPU. A first derivative uses a transposed solve with
the saved factors. When building a graph for higher derivatives,
the adjoint solve refactors the transposed input so that derivatives
can flow through the coefficient matrix.

Run `PYTHONPATH=python python3 examples/train_pagerank.py` with a shared
build for a differentiable example. Eleven personalized rankings share a
factorization. A separate double-precision random walk generates the
target scores. The test fits a scalar continuation probability, compares
every step with eager PyTorch, and verifies one factorization and two
solves per step.

## Batch normalization and stable sorting

The backend maps `torch.nn.functional.batch_norm` and the corresponding
BatchNorm modules to MIOpen spatial normalization for contiguous CPU
FP32 inputs of rank two through five. Channel parameters must be
contiguous vectors. Training updates tracked running statistics in place,
uses population variance to normalize, and saves the batch mean and
inverse standard deviation for MIOpen backward. Evaluation uses the
stored statistics. Evaluation gradients and higher derivatives use
PyTorch expressions. Other layouts, CPU autocast and unsupported
parameters retain the native implementation.

Run `PYTHONPATH=python python3 examples/train_conv.py --batch-norm` to
exercise two normalization layers in a convolutional classifier. The test
compares gradients, parameters, running buffers and evaluation predictions
to eager PyTorch and checks MIOpen call counts.

Stable `sort` and `argsort` on nonempty one-dimensional CPU FP32 and
int32 tensors route through rocPRIM in either direction. Explicitly set
`stable=True`. The sort carries original positions as 32-bit payloads
and returns CPU int64 indices. Backward scatters the incoming gradient
through the saved permutation. Float vectors containing NaNs use PyTorch
to preserve its NaN placement. Unsupported shapes and unstable sorts
also use PyTorch. The [quantile example](../examples/train_quantiles.py)
fits an affine transform by sorting two unpaired collections of samples.

## Orthogonal bases

The compiler offloads `torch.linalg.qr` for nonempty, dense CPU FP32
matrices up to 256 × 256. Other shapes and dtypes use PyTorch. GEQRF
computes packed Householder reflectors on Vulkan. The bridge copies the
packed matrix to the host to extract R before ORGQR overwrites it.
Mode `r` skips ORGQR. Reduced and complete modes return column-major
Q and R, including the extra rows of zeros in a tall complete R.

For derivatives, the first min(m, n) columns must be independent.
The adjoint uses GPU matrix products and a triangular solve, with a
separate trailing block for wide matrices. Mode `r` and complete mode
on tall inputs reject backward. [Gradient tests](../tests/test_qr.py)
compare first and second derivatives with eager PyTorch.

[Subspace fitting](../examples/train_qr.py) learns a four-dimensional
subspace of a 19-dimensional vector space. It compares the projection,
weights, losses and gradients over 16 steps against eager execution.

`aurora_linalg.lstsq(a, b)` composes reduced QR, a matrix product and an
upper triangular solve. It returns the solution tensor for a vector or
matrix right-hand side. Use a full column rank FP32 matrix with at
least as many rows as columns. The function has no pivoting, numerical
rank estimate or minimum-norm solver for underdetermined systems.
Calling `torch.linalg.lstsq` itself retains PyTorch's driver selection.

[Frequency fitting](../examples/train_frequency.py) uses variable
projection. At every step, the current frequency determines the sine
and cosine basis. Least squares fits the amplitudes and offsets for
three signals. Autograd then differentiates through the fit to update
the frequency. The test compares each step to PyTorch's CPU GELS driver.

## Cumulative sums and consecutive segments

The compiler handles `torch.cumsum` and `Tensor.cumsum` on nonempty
strided CPU FP32 tensors. For int32 inputs, specify `dtype=torch.int32`
to request 32-bit addition. The default integer promotion to int64 stays
in PyTorch. The bridge moves the selected axis to the end, creates row
keys on the host, and dispatches one rocPRIM inclusive scan by key.
Backward uses a reversed scan over reversed keys. Parallel FP32 addition
can differ from serial accumulation.

For irregular runs, use `aurora_torch_scan.scan_by_key(keys, values)`
with int32 keys and an equally long FP32 or int32 vector. A repeated
key starts a new run whenever it differs from the preceding key.

`torch.segment_reduce(data, 'sum', lengths=lengths)` and the `'mean'`
variant reduce nonempty FP32 inputs along the first axis with int32
or int64 vector lengths. The bridge flattens feature columns into one
GPU reduction. The host expands lengths into keys, restores empty
segments as zeros for sums and NaNs for means, and performs mean
normalization. Backward gathers the derivative for each segment member.
Other axes, offsets, explicit initial values and other reductions use
PyTorch. Input and output must each have fewer than 2³⁰ elements.

[Variable-length classification](../examples/train_bags.py) encodes
each observation with a learned matrix and tanh, averages features
within each collection, then applies a second learned matrix. The test
compares losses, gradients, weights and validation logits against eager
PyTorch for 12 training steps and 36 held-out synthetic collections.

The [motion example](../examples/train_motion.py) calibrates three
accelerometer gains from 13 synthetic motion records. It integrates
each axis twice and compares with an independent double-precision
impulse response. Each of 18 updates performs two forward scans and
two reverse scans on Vulkan.

### Sampled matrix multiplication

For a canonical CPU FP32 CSR tensor, use
`aurora_csr.sampled_addmm(pattern, a, b, alpha=1., beta=1.)`.
It returns a CSR tensor with the same pattern as the input.
The GPU computes the dot products. PyTorch combines them with the
original values and constructs the result on the CPU. As with the
tested PyTorch CPU implementation, a stored NaN propagates at zero beta.
For repeated or unsorted entries use the component operator instead.

[The collaborative filtering example](../examples/train_recommend.py)
fits two factor matrices to 2,330 synthetic ratings. It starts from a
perturbed version of the generating factors and compares every prediction,
gradient and update against a dense reference. Its error measures training
fit on the observed entries only.

## Transformer normalization and activations

The backend recognizes LayerNorm and RMSNorm through modules,
functional calls and the corresponding default ATen operators. FP32 CPU
inputs are packed into rows spanning the normalized suffix. LayerNorm
subtracts the row mean. RMSNorm uses uncentered squares and defaults to
the FP32 machine epsilon. Both use MIOpen for forward and first backward
passes. Higher derivatives recompute statistics with PyTorch operations.
Empty, autocast and unsupported dtype inputs stay in PyTorch.

Contiguous FP32 inputs to functional SiLU and GELU use Aurora activation
extensions. Both standard GELU and the tanh approximation are supported.
In-place SiLU stays in PyTorch.

[The decoder example](../examples/train_transformer.py) learns to predict
the next member of a cycle that can run in either direction. It excludes
the ambiguous first prediction. Each update compares logits, loss,
parameter gradients and updated weights against an eager CPU copy. The
script checks GPU call counts for both kinds of normalization, SiLU,
matrix products and causal attention. Embedding lookup, residual additions,
the gating product, loss and SGD remain PyTorch operations on the CPU.
