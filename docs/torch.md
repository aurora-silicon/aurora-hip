# PyTorch matrix multiplication

The optional [Python bridge](../python/aurora_torch.py) registers
`torch.ops.aurora_hip.mm` and `torch.ops.aurora_hip.bmm` with autograd
formulas and fake tensor rules. Both take dense CPU tensors of matching
dtype. The bridge packs strided views as needed, copies inputs into Vulkan
buffers and returns a new CPU tensor of the input dtype. Both gradient
products use the same bridge. The bridge needs PyTorch with
`torch.library.custom_op`.

- `mm` accepts `(M, K)` and `(K, N)` matrices and calls hipBLAS SGEMM
  for FP32 or HGEMM for FP16.
- `bmm` accepts `(B, M, K)` and `(B, K, N)` tensors and calls strided
  batched SGEMM or HGEMM in a single dispatch. Batch sizes must match. Use an
  expanded view to reuse one matrix across batches. The bridge uploads
  a zero-stride batch only once.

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
An explicit nonempty FP16 product raises `RuntimeError` if that path is
unavailable. Empty outputs and zero inner dimensions are handled on the
CPU without a GPU launch for either dtype. Fake tensors exercise the
shape and dtype rules without probing hardware.

The tests check expanded and noncontiguous views, empty dimensions, forward and
backward agreement with CPU matrix multiplication, and full graph
capture with the eager backend. CPU staging and fresh allocations limit
performance. The bridge does not register a general PyTorch device.

## Using torch.compile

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

The backend rewrites captured matrix operations. Eligible FP32 and FP16
products use Aurora's Vulkan bridge. The registered autograd rules send matrix
products in backward through the bridge too. Other operations, including
activations, bias addition and scalar multiplication, stay in PyTorch.
Each product moves its inputs and result between CPU tensors and Vulkan
buffers. This backend targets compatibility and numerical checking.

| Captured operation | Eligible dtypes | Vulkan work |
| --- | --- | --- |
| `mm`, `bmm` | FP32, FP16 | Forward product and requested input gradient products |
| `matmul`, `@` | FP32, FP16 | Matrix pairs and rank-three batches with equal batch sizes |
| `addmm` | FP32 | Matrix product, with scaling and addend handled in PyTorch |
| `nn.Linear`, `functional.linear` | FP32, FP16 without bias | Multiply the flattened input by the transposed weight |

The compile backend preserves native PyTorch execution for FP16 if
`has_half()` is false. FP16 `addmm` and linear layers with FP16 bias stay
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
