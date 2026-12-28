# Persistent NumPy arrays on Vulkan

[aurora_array](../python/aurora_array.py) exposes a coherent Aurora HIP
allocation as a writable NumPy array. Host code and hipBLAS use the same
memory. Allocate each input and output once and reuse them across launches.
This requires NumPy and the shared Aurora runtime and hipBLAS libraries.
PyTorch is optional.

```sh
cmake -S . -B build-shared -DBUILD_SHARED_LIBS=ON -DCMAKE_BUILD_TYPE=Release
cmake --build build-shared --target aurora_hipblas --parallel 3
export PYTHONPATH="$PWD/python"
python3 -B tests/test_array.py
```

Set `AURORA_HIP_BUILD_DIR` to select a different shared library directory
before the first allocation.

## Queue two products into one output

```python
import numpy as np
import aurora_array as ar

with ar.Array((3, 5)) as a, ar.Array((5, 2)) as b, ar.Array((3, 2)) as out:
    a.numpy()[:] = np.arange(15, dtype=np.float32).reshape(3, 5)
    b.numpy().fill(1.0)
    result = out.numpy()
    ar.gemm(a, b, out)
    ar.gemm(a, b, out, alpha=0.5, beta=1)
    ar.synchronize()
    np.testing.assert_array_equal(result, [[15, 15], [52.5, 52.5], [90, 90]])
```

The first assignment copies the host values into the mapping. Both GEMMs
use those addresses directly, with no upload, download or output allocation.
The second call reads the first result on the GPU. NumPy operations on
`result` run on the CPU.

## Lifetime and synchronization

- `Array(shape, dtype=np.float32)` allocates uninitialized row-major storage
  with `hipMallocManaged`. Use positive dimensions, at most 2,147,483,647
  elements and a total allocation within the device's storage buffer limit.
  Native-endian `np.float16` and `np.float32` are supported.
- `array.numpy()` returns a zero-copy CPU view and does not wait. **Call
  `ar.synchronize()` before reading or writing any array used by queued
  GPU work.** Synchronization waits for the whole device. Do not mutate
  arrays or close them concurrently with submission.
- Leaving a context or calling `array.close()` waits and closes the wrapper.
  Repeated closure is safe. Previously exported NumPy views and slices
  retain their allocation owner. The mapping is freed when the last
  reference disappears. A retained view therefore keeps device memory in
  use. Deleting a wrapper without closing it is not a synchronization point.
  Bare integer addresses do not keep the owner alive.
- Pass the `Array` wrapper to hipBLAS operations. NumPy views, including
  transposes and slices, are for CPU access. Each calling thread reuses
  its own hipBLAS handle on the default stream.

## Matrix and vector operations

`gemm(a, b, out, *, alpha=1, beta=0, transpose_a=False, transpose_b=False)`
queues `out = alpha * op(a) @ op(b) + beta * out` and returns `out`.
All three arrays must be rank two and share one dtype. The output must
be distinct from both inputs. The transpose flags change indexing without
materializing a transpose. Zero beta ignores the previous output.

FP32 calls use `hipblasSgemm`. FP16 calls use `hipblasHgemm` with binary16
coefficients, FP32 accumulation and binary16 output. Check `ar.has_half()`
before requesting HGEMM. An unsupported call raises an error.

Level 1 calls flatten FP32 arrays in row-major order with unit increments.
Paired arrays must have equal shapes. Updates queue on the GPU. Scalar
reductions wait for their result and return a Python float.

| Python call | hipBLAS operation | Result |
| --- | --- | --- |
| `copy(x, y)` | Scopy | Copy x into y and return y |
| `swap(x, y)` | Sswap | Exchange contents |
| `scal(alpha, x)` | Sscal | Scale x in place and return x |
| `axpy(alpha, x, y)` | Saxpy | Add alpha times x into y and return y |
| `dot(x, y)` | Sdot | Dot product |
| `asum(x)` | Sasum | Sum of absolute values |
| `nrm2(x)` | Snrm2 | Euclidean norm |

[The tests](../tests/test_array.py) check these results against NumPy,
verify the mapped addresses passed to both GEMM entry points, and retain
views across wrapper closure and deletion.
