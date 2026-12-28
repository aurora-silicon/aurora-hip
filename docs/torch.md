# PyTorch matrix multiplication

The optional [Python bridge](../python/aurora_torch.py) registers
`torch.ops.aurora_hip.mm` and `torch.ops.aurora_hip.bmm` with autograd
formulas and fake tensor rules. Both take dense CPU FP32 tensors. The
bridge packs strided views as needed, copies inputs into Vulkan buffers
and returns a new CPU tensor. Both gradient products use the same GPU
operation. The bridge needs PyTorch with `torch.library.custom_op`.

- `mm` accepts `(M, K)` and `(K, N)` matrices and calls hipBLAS SGEMM.
- `bmm` accepts `(B, M, K)` and `(B, K, N)` tensors and calls strided
  batched SGEMM in a single dispatch. Batch sizes must match. Use an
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
from aurora_torch import bmm, mm

a = torch.randn(16, 32, requires_grad=True)
b = torch.randn(32, 8, requires_grad=True)
loss = mm(a, b).square().mean()
loss.backward()

# Four independent inputs share one matrix of weights.
inputs = torch.randn(4, 16, 32, requires_grad=True)
weights = torch.randn(32, 8, requires_grad=True)
outputs = bmm(inputs, weights.expand(4, -1, -1))
outputs.square().mean().backward()
```

The tests check expanded and noncontiguous views, empty dimensions, forward and
backward agreement with CPU matrix multiplication, and full graph
capture with the eager backend. CPU staging and fresh allocations limit
performance. The bridge does not register a general PyTorch device.
