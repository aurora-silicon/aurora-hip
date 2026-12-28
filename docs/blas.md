# hipBLAS subset

Include `<hipblas/hipblas.h>` and link the CMake target `aurora_hipblas`.
An ordinary C++17 host program can call the library directly. The library's
kernels are translated from [blas.hip](../src/blas.hip) at build time.

| Routine | Operation | Increments |
| --- | --- | --- |
| `hipblasScopy` | y = x | Signed, nonzero |
| `hipblasSswap` | Exchange x and y | Signed, nonzero |
| `hipblasSscal` | x = αx | Positive, otherwise a no-op |
| `hipblasSaxpy` | y = αx + y | Signed, nonzero |
| `hipblasSdot` | result = xᵀy | Signed, nonzero |
| `hipblasSasum` | Sum of absolute values | Positive, otherwise returns zero |
| `hipblasSnrm2` | Euclidean norm | Positive, otherwise returns zero |
| `hipblasSger` | A = αxyᵀ + A | Signed, nonzero |
| `hipblasSgemv` | y = α op(A)x + βy | Signed, nonzero |
| `hipblasSgemvStridedBatched` | One GEMV per batch | Signed increments, nonnegative batch strides |
| `hipblasSgemm` | C = α op(A)op(B) + βC | Column-major matrices |
| `hipblasSgemmStridedBatched` | One GEMM per batch | Strides count elements |
| `hipblasCgemm` | Complex FP32 matrix multiplication | Column-major matrices |
| `hipblasCgemmStridedBatched` | One complex GEMM per batch | Strides count complex elements |
| `hipblasHgemm` | FP16 matrices, FP32 accumulation | Column-major matrices |
| `hipblasHgemmStridedBatched` | One FP16 GEMM per batch | Strides count FP16 elements |

Create one handle per concurrent caller with `hipblasCreate`. Select a live
HIP stream with `hipblasSetStream` or use the default stream. Keep the stream
alive while selected. Use `hipblasGetStream` to query it. Destroy the handle
with `hipblasDestroy` to release any temporary reduction storage.

## Memory and scalar conventions

- Allocate vectors and matrices with Aurora's `hipMalloc`. Passing pointers
  into a larger allocation works at element alignment. Matrix leading dimensions
  count elements between consecutive column starts. For a negative vector
  increment pass the lowest address of the view. Its first logical element
  is at offset `(n - 1) * abs(inc)`.
- `HIPBLAS_OP_N` keeps the matrix order. `HIPBLAS_OP_T` and `HIPBLAS_OP_C`
  both transpose real matrices. A zero β skips the old output value. A zero α
  skips the input matrices, and a zero inner dimension in GEMM skips α too.
  Do not overlap output and input views, except for the in-place SCAL
  operation or identical SAXPY vectors.
- Strided batches use one dispatch with the batch index on the z axis.
  Strides must be nonnegative. Set a matrix input stride to zero to reuse it
  across the batch. Output spans, including internal padding, must be disjoint.
- `hipblasGetPointerMode` and `hipblasSetPointerMode` control α, β and the
  reduction result. The default is `HIPBLAS_POINTER_MODE_HOST`.
  `HIPBLAS_POINTER_MODE_DEVICE` uses Aurora allocations. Input scalars in
  device mode are copied to the host and the stream is synchronized to
  prepare push constants. A host reduction result also waits for its copy.
- Buffer ranges are checked against the underlying allocation. The full
  allocation must fit a Vulkan storage buffer descriptor. Shaders use
  32-bit element indices. The reduction tree can change rounding compared
  with a sequential CPU implementation.

DOT, ASUM and NRM2 use a tree reduction in shared memory. Long vectors
use a second GPU launch to combine partials. NRM2 keeps the largest
magnitude and a scaled sum of squares per partial so large and small
inputs avoid intermediate overflow or underflow.

The implementation covers these source APIs only. It does not load ROCm
binaries. [The tests](../tests/blas.cpp)
exercise non-square shapes, transposed storage, offsets, padding, signed
increments, zero coefficients, a multi-pass GPU reduction and both pointer
modes. Run `ctest --test-dir build -R '^blas$' --output-on-failure`.

## FP32 matrix–vector products and rank-one updates

For a column-major M × N matrix with `lda >= max(1, M)`, use
`hipblasSgemv` with `HIPBLAS_OP_N` to map N inputs to M outputs.
`HIPBLAS_OP_T` and `HIPBLAS_OP_C` map M inputs to N outputs.
`hipblasSger` adds the outer product of an M-element vector and an
N-element vector, scaled by α, to the original matrix.

`hipblasSgemvStridedBatched` adds independent distances between successive
matrices, input vectors and output vectors. Each distance counts floats.
For example, a contiguous batch of transposed products with unit vector
increments uses `strideA = lda * N`, `strideX = M` and `strideY = N`.
Set either input stride to zero to broadcast that operand. For a negative
increment, the first logical element is selected separately within each
vector. Output spans must be disjoint, including gaps between elements.

The three operations use the GPU matrix product kernel. GEMV represents
each vector as a single column and GER uses a reduction length of one.
[The tests](../tests/gemv.cpp) compare both HIP and CUDA entry points
with independent CPU references, including signed increments, padded
storage, subviews, broadcasts, scalar pointer modes and error cases.

## Complex FP32 matrix multiplication

`hipblasCgemm` and `hipblasCgemmStridedBatched` use `hipComplex` for the
matrices and both coefficients. Each element occupies eight bytes. Its
`float2` fields hold the real part in `x` and the imaginary part in `y`.
The aliases `hipFloatComplex` and `hipblasComplex` have the same layout.
Use `make_hipComplex(real, imag)` to construct a value on the host.

Each operand independently accepts `HIPBLAS_OP_N` for ordinary access,
`HIPBLAS_OP_T` for transpose, or `HIPBLAS_OP_C` for conjugate transpose.
For example, this computes the Gram matrix AᴴA of a column-major M × N
matrix on the selected stream.

```cpp
const hipComplex one = make_hipComplex(1, 0);
const hipComplex zero = make_hipComplex(0, 0);
auto status = hipblasCgemm(handle, HIPBLAS_OP_C, HIPBLAS_OP_N, n, n, m,
                           &one, a, lda, a, lda, &zero, gram, n);
```

The example uses host pointer mode. Device mode reads both FP32 components
of each coefficient. Leading dimensions and batch strides count complex
values. A zero input stride broadcasts that matrix across the batch.
The zero-product and zero-β rules above apply when both components of
the corresponding coefficient are zero.

[The CGEMM test](../tests/cgemm.cpp) compares all nine operation pairs
against logical matrix products computed using `std::complex<double>`.
It covers strided batches, guarded subviews, padding, both pointer modes
and the CUDA aliases. Run
`ctest --test-dir build -R '^cgemm$' --output-on-failure`.

## Half-precision matrix multiplication

Check `hipDeviceProp_t::hasHalf` before using HGEMM. The public
`hipblasHalf`, `__half` and `half` types all use IEEE binary16 storage.
Supply matrices and both coefficients in this type. Device scalar mode
copies two bytes per coefficient. The kernel converts inputs to FP32
before multiplication, accumulates and applies α and β in FP32, then
converts the result to FP16. A device without FP16 support returns
`HIPBLAS_STATUS_NOT_SUPPORTED` for an HGEMM launch.

[The HGEMM test](../tests/hgemm.cpp) checks all transpose combinations,
odd strides and subviews, a broadcast input batch, both pointer modes
and a cancellation case that distinguishes FP32 from FP16 accumulation.
Run `ctest --test-dir build -R '^hgemm$' --output-on-failure`.

## Selecting matrix storage with GemmEx

`hipblasGemmEx` and `hipblasGemmStridedBatchedEx` take `hipDataType`
arguments for A, B and C. Pass `HIPBLAS_COMPUTE_32F` and
`HIPBLAS_GEMM_DEFAULT`. Supply α and β as pointers to **float** in both
pointer modes, even when every matrix uses binary16 storage. Products,
accumulation and scaling all use FP32. Only an FP16 output is narrowed.

| A and B | C | Device requirement |
| --- | --- | --- |
| `HIP_R_32F` | `HIP_R_32F` | Standard SGEMM path |
| `HIP_R_16F` | `HIP_R_32F` | `hasHalf` |
| `HIP_R_16F` | `HIP_R_16F` | `hasHalf` |

Other combinations, including mismatched A and B types, unsupported
compute modes and other algorithms, return `HIPBLAS_STATUS_NOT_SUPPORTED`.
Batch strides count elements of the corresponding matrix type. For example,
a stride of eight is 16 bytes for an FP16 input and 32 bytes for an FP32
output. [The GemmEx test](../tests/gemm_ex.cpp) checks both coefficient
locations, subviews, leading dimensions, broadcasting and type errors.

## Training example

[The MLP example](../examples/mlp.hip) trains an eight-unit hidden layer
on 32 jittered XOR samples for 32 full-batch gradient steps. GEMMs compute
the linear layers and weight updates. The activation, sigmoid loss derivative
and hidden gradient are HIP kernels. The final check requires all 32 training
examples to classify correctly and a maximum probability difference below
0.0002 against an independent double-precision CPU trainer.

```sh
tools/hipcc examples/mlp.hip -lhipblas -o build/train_xor
build/train_xor
```

## CUDA source adapter

`<cublas_v2.h>` exposes the typed FP32, complex FP32 and FP16 routines with
`cublas` prefixes, including stream and pointer mode accessors. Use
`cuComplex` or `cuFloatComplex` with `cublasCgemm` and
`cublasCgemmStridedBatched`. The header translates
operation and status codes and provides `cublasGetStatusName`. Link
`aurora_hipblas` directly or use the driver's `-lcublas` alias. CUDA
binary compatibility and the broader cuBLAS API are outside this subset.

```sh
tools/hipcc tests/cublas.cu -lcublas -o build/check_cublas
build/check_cublas
```
