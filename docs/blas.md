# hipBLAS subset

Include `<hipblas/hipblas.h>` and link the CMake target `aurora_hipblas`.
An ordinary C++17 host program can call the library directly. The library's
kernels are translated from [blas.hip](../src/blas.hip) at build time.

| Routine | Operation | Increments |
| --- | --- | --- |
| `hipblasScopy` | y = x | Signed, nonzero |
| `hipblasSswap` | Exchange x and y | Signed, nonzero |
| `hipblasSrot` | Apply a real plane rotation to x and y | Signed, nonzero |
| `hipblasSscal` | x = αx | Positive, otherwise a no-op |
| `hipblasSaxpy` | y = αx + y | Signed, nonzero |
| `hipblasSdot` | result = xᵀy | Signed, nonzero |
| `hipblasSasum` | Sum of absolute values | Positive, otherwise returns zero |
| `hipblasSnrm2` | Euclidean norm | Positive, otherwise returns zero |
| `hipblasIsamax` | First index of maximum absolute value | Positive, otherwise returns zero |
| `hipblasIsamin` | First index of minimum absolute value | Positive, otherwise returns zero |
| `hipblasCscal` | x = αx for complex FP32 | Positive, otherwise a no-op |
| `hipblasCaxpy` | y = αx + y for complex FP32 | Signed, nonzero |
| `hipblasCdotu` | Complex dot product xᵀy | Signed, nonzero |
| `hipblasCdotc` | Complex dot product xᴴy | Signed, nonzero |
| `hipblasScnrm2` | Real Euclidean norm of a complex vector | Positive, otherwise returns zero |
| `hipblasSger` | A = αxyᵀ + A | Signed, nonzero |
| `hipblasSgbmv` | y = α op(A)x + βy for a band matrix | Signed, nonzero |
| `hipblasSgemv` | y = α op(A)x + βy | Signed, nonzero |
| `hipblasSdgmm` | Scale each row or column of A by a diagonal vector | Signed, zero broadcasts one value |
| `hipblasSsymm` | Multiply a general matrix by a symmetric matrix on either side | Column-major matrices |
| `hipblasSspmv` | y = αAx + βy for a packed symmetric matrix | Signed, nonzero |
| `hipblasSspr` | A += αxxᵀ in packed symmetric storage | Signed, nonzero |
| `hipblasSspr2` | A += α(xyᵀ + yxᵀ) in packed symmetric storage | Signed, nonzero |
| `hipblasSsbmv` | y = αAx + βy for a symmetric band matrix | Signed, nonzero |
| `hipblasSsymv` | y = αAx + βy for symmetric A | Signed, nonzero |
| `hipblasSsyr` | Update one triangle of A with αxxᵀ | Signed, nonzero |
| `hipblasSsyr2` | Update one triangle of A with α(xyᵀ + yxᵀ) | Signed, nonzero |
| `hipblasSgemvStridedBatched` | One GEMV per batch | Signed increments, nonnegative batch strides |
| `hipblasSgeam` | C = α op(A) + β op(B) | Independent transpose flags |
| `hipblasSsyrk` | Update one triangle of C with a scaled Gram matrix | Column-major matrices |
| `hipblasSsyr2k` | Update one triangle of C with two symmetric product terms | Column-major matrices |
| `hipblasSsyr2kStridedBatched` | One symmetric rank-2k update per batch | Strides count floats |
| `hipblasSsyrkStridedBatched` | One symmetric rank-k update per batch | Strides count floats |
| `hipblasStpmv` | Multiply x by a packed triangular matrix in place | Signed, nonzero |
| `hipblasStpsv` | Solve a packed triangular system in place | Signed, nonzero |
| `hipblasStbmv` | Multiply x by a triangular band matrix in place | Signed, nonzero |
| `hipblasStbsv` | Solve a triangular band system in place | Signed, nonzero |
| `hipblasStrmv` | Multiply x by a triangular matrix in place | Signed, nonzero |
| `hipblasStrsv` | Solve a triangular system in place | Signed, nonzero |
| `hipblasStrmm` | Multiply by a triangular matrix on either side | Column-major matrices |
| `hipblasStrsm` | Solve a triangular system and overwrite B with X | Column-major matrices |
| `hipblasSgemm` | C = α op(A)op(B) + βC | Column-major matrices |
| `hipblasSgemmStridedBatched` | One GEMM per batch | Strides count elements |
| `hipblasChemv`, `hipblasChemvStridedBatched` | Complex FP32 y = αAx + βy for a Hermitian matrix | Signed, nonzero |
| `hipblasCher` | Complex FP32 A += αxxᴴ for a Hermitian matrix and real α | Signed, nonzero |
| `hipblasCgeru` | Complex FP32 A += αxyᵀ | Signed, nonzero |
| `hipblasCgerc` | Complex FP32 A += αxyᴴ | Signed, nonzero |
| `hipblasCgemv` | Complex FP32 y = α op(A)x + βy | Signed, nonzero |
| `hipblasCgemvStridedBatched` | One complex GEMV per batch | Strides count complex elements |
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
  both transpose real matrices. GEMM skips the product for zero α and
  skips the old output value for zero β. A zero inner dimension in GEMM
  skips α too. Keep output and input views disjoint except for in-place
  SCAL, the vector in TRMV or TRSV, the right-hand side of TRSM,
  identical SAXPY vectors and the exact in-place DGMM, GEAM and TRMM
  cases below.
- Strided batches use one dispatch with the batch index on the z axis.
  Strides must be nonnegative. Set a matrix input stride to zero to reuse it
  across the batch. Output spans, including internal padding, must be disjoint.
- `hipblasGetPointerMode` and `hipblasSetPointerMode` control α, β and the
  reduction result. The default is `HIPBLAS_POINTER_MODE_HOST`.
  `HIPBLAS_POINTER_MODE_DEVICE` uses Aurora allocations. GBMV, GEAM,
  TRMM, TRSM, SYR, SYR2, SYRK, SYR2K, SYMM, SYMV, SBMV, SPMV, SPR, SPR2,
  CSCAL, CAXPY, CGEMV, CGERU, CGERC, CHEMV, CHER and SROT can read device coefficients
  directly in the kernel. Other routines
  copy device inputs for α and β to the host and synchronize the stream
  to prepare push constants. A host reduction result also waits for its copy.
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

## FP32 plane rotations

`hipblasSrot` replaces each pair with `(c*x + s*y, c*y - s*x)`, using
both original values. Supply the cosine and sine as pointers to FP32
scalars. For example, rotate pairs in a device buffer containing
`x0, y0, x1, y1, ...` with host pointer mode.

```cpp
const float c = 0.6f, s = 0.8f;
auto status = hipblasSrot(handle, n, pairs, 2, pairs + 1, 2, &c, &s);
```

The two vectors may share an allocation if their accessed elements are
disjoint. Overlapping elements and zero increments are rejected for
positive lengths. A nonpositive length is a no-op. For negative strides
pass the lowest address of each view.

Both pointer modes support graph capture. The graph records host
coefficients by value. Device coefficients are read by the kernel on
each replay and must be disjoint from the updated elements. The
[rotation test](../tests/rotation.cpp) exercises both in the same graph,
including reversed and interleaved views.

## FP32 magnitude extrema

`hipblasIsamax` and `hipblasIsamin` return a **one-based logical index**
in an `int`. For example, a vector containing `[-4, 1, 4, -1]` yields
maximum index 1 and minimum index 2, even if its storage has gaps.
For nonpositive length or increment the result is zero and the input
may be null. A valid result pointer is always required.

The GPU compares absolute magnitudes and breaks ties by the smaller
logical index at every reduction step. Positive and negative zero tie.
Aurora ranks NaNs behind numeric values for both operations and returns
1 for an all-NaN vector. This NaN policy is specific to Aurora.

Host results wait for completion and are unsupported during capture.
Set `HIPBLAS_POINTER_MODE_DEVICE` for asynchronous execution and graph
capture. Use a separate device `int` for each result. For vectors longer
than 512 elements, the graph also references the handle's reduction
workspace. Keep that handle alive until the last replay completes and
serialize use of the workspace or use a separate handle per concurrent
graph. [The extrema test](../tests/extrema.cpp) checks both modes and
replays graphs with different winning indices.

## FP32 general band matrix–vector products

`hipblasSgbmv` computes **y = α op(A)x + βy** for an M × N matrix
with `kl` subdiagonals and `ku` superdiagonals. Both bandwidths must be
nonnegative. Store the matrix in an array of `lda * N` floats, with
`lda >= kl + ku + 1`. For zero-based indices, place A(i, j) at
`band[ku + i - j + j * lda]` whenever `-ku <= i - j <= kl`.
The diagonal occupies row `ku`. Unused corners and padding are ignored.

For example, this multiplies a tridiagonal matrix by a contiguous
vector. The three stored rows contain the superdiagonal, diagonal
and subdiagonal in that order.

```cpp
const float alpha = 1, beta = 0;
auto status = hipblasSgbmv(handle, HIPBLAS_OP_N, m, n, 1, 1, &alpha,
                          band, 3, x, 1, &beta, y, 1);
```

With `HIPBLAS_OP_N`, x has N entries and y has M. With `HIPBLAS_OP_T`
or `HIPBLAS_OP_C`, x has M entries and y has N. Keep the same stored
matrix and bandwidth arguments when transposing. Both vectors accept
signed nonzero increments. For nonempty dimensions, a row with no
stored entries contributes zero to the product and still receives beta
scaling. If M or N is zero, the operation returns immediately.

Zero alpha skips A and x. Zero beta skips the initial contents of y.
Keep y separate from the matrix, x and any device coefficients.
Graph capture stores host coefficients by value and reads device
coefficients on replay. Supply both A and x when capturing in device
pointer mode. The [GBMV test](../tests/gbmv.cpp) checks rectangular
and diagonal cases against a dense CPU reference.

## FP32 diagonal matrix multiplication

`hipblasSdgmm` scales an M × N column-major matrix A using a device
vector x. The result C has the same shape and may have a different
leading dimension. Use `lda >= M` and `ldc >= M`.

| Side | Operation | Logical length of x |
| --- | --- | --- |
| `HIPBLAS_SIDE_LEFT` | C = diag(x) A, scaling each row | M |
| `HIPBLAS_SIDE_RIGHT` | C = A diag(x), scaling each column | N |

For example, scale the columns in place using a reversed vector.

```cpp
auto status = hipblasSdgmm(handle, HIPBLAS_SIDE_RIGHT, m, n, a, lda,
                          x, -1, a, lda);
```

For a negative increment, pass the lowest address of the vector view.
An increment of zero repeats x[0] for every row or column, following
[rocBLAS DGMM addressing](https://github.com/ROCm/rocBLAS/blob/develop/library/src/blas3/rocblas_dgmm_kernels.cpp).
The diagonal always resides on the device, including in host pointer
mode. Graph replays read current matrix and diagonal values.

A and C may have the same address when their leading dimensions match.
Otherwise keep their spans disjoint. The span of x must be separate
from C, including internal padding. [The DGMM test](../tests/dgmm.cpp)
checks reversed, repeated and strided inputs, offset matrix views,
in-place output and replay against a CPU reference.

## FP32 symmetric matrix multiplication

`hipblasSsymm` multiplies a symmetric matrix A and an M × N matrix B,
then combines the product with an M × N destination C. Choose the
side to specify the order of the multiplication.

| Side | Shape of A | Update |
| --- | --- | --- |
| `HIPBLAS_SIDE_LEFT` | M × M | C = αAB + βC |
| `HIPBLAS_SIDE_RIGHT` | N × N | C = αBA + βC |

Store A in column-major form with a leading dimension at least its
order. Only the requested triangle of A and its diagonal are read.
Use leading dimensions at least M for B and C. For example, compute
BA using the upper triangle of A and host coefficients.

```cpp
const float alpha = 1, beta = 0;
auto status = hipblasSsymm(handle, HIPBLAS_SIDE_RIGHT, HIPBLAS_FILL_MODE_UPPER,
                          m, n, &alpha, a, lda, b, ldb, &beta, c, ldc);
```

Keep C separate from A, B and any device coefficients. Zero alpha
skips both inputs and zero beta skips the old contents of C. Graph
capture fixes host coefficients by value. When using device scalars,
provide valid matrix buffers during capture, since each replay reads
the current coefficients.

[The SYMM test](../tests/symm.cpp) checks both sides and triangles
against dense CPU products. It fills the unused triangle with NaNs
and checks the padding, including for matrices of order one.

## FP32 packed symmetric operations

`hipblasSspmv` computes **y = αAx + βy**. `hipblasSspr` updates the
packed triangle in place with **A += αxxᵀ**. `hipblasSspr2` adds
**α(xyᵀ + yxᵀ)** to the same layout. Store the selected triangle
column by column, including its diagonal, in `n * (n + 1) / 2` contiguous
elements. Use 64-bit arithmetic for the allocation size. For a 3 × 3
matrix, the two orders in zero-based notation are

| Triangle | Packed entries |
| --- | --- |
| Upper | A00, A01, A11, A02, A12, A22 |
| Lower | A00, A10, A20, A11, A21, A22 |

There is no leading dimension. All three routines accept signed nonzero
increments and take the lowest address of each vector view. Keep the
output separate from the other operands, including device coefficients.
Host coefficients are captured by value. Device coefficients are read
on each replay. Zero α skips the product or update, and zero β suppresses
reads of y. The [packed tests](../tests/packed_symmetric.cpp) compare
both layouts to dense products and rank-one updates.

For `hipblasSspr2`, x and y may share storage. The kernel includes both
terms on the diagonal, so using x twice adds **2αxxᵀ**. The
[rank-two tests](../tests/packed_rank_two.cpp) accumulate updates across
replays with changing coefficients and verify the full packed matrix.

## FP32 symmetric band matrix–vector products

`hipblasSsbmv` computes **y = αAx + βy** for an N × N symmetric
matrix with K off-diagonals on either side of the main diagonal.
Store only one side of the band in an array of `lda * N` floats.
Use `K >= 0` and `lda >= K + 1`, following the
[rocBLAS argument checks](https://github.com/ROCm/rocBLAS/blob/develop/library/src/blas2/rocblas_sbmv.hpp).
Use zero-based row i and column j in the following formulas.

| Fill | Stored entries | Index in the band array |
| --- | --- | --- |
| `HIPBLAS_FILL_MODE_UPPER` | 0 ≤ j − i ≤ K | `K + i - j + j * lda` |
| `HIPBLAS_FILL_MODE_LOWER` | 0 ≤ i − j ≤ K | `i - j + j * lda` |

The GPU reflects entries across the diagonal and ignores unused
corners and padding. For example, a symmetric tridiagonal matrix in
lower storage has the diagonal in row zero and the first subdiagonal
in row one. The last element of row one is unused.

```cpp
const float alpha = 1, beta = 0;
auto status = hipblasSsbmv(handle, HIPBLAS_FILL_MODE_LOWER, n, 1, &alpha,
                          band, 2, x, 1, &beta, y, 1);
```

Both length-N vectors accept signed nonzero increments. Keep y
disjoint from x, the matrix and device coefficients. Zero alpha skips
the matrix and x. Zero beta skips the old y. Host coefficients retain
their captured values, while device coefficients are read on every
graph replay. Provide both input buffers during device-mode capture.

[The SBMV test](../tests/sbmv.cpp) compares both storage layouts
against a dense CPU reference using reversed vectors, poisoned band
corners and changed inputs and coefficients across replays.

## FP32 symmetric matrix–vector products

`hipblasSsymv` computes `y = alpha * A * x + beta * y` from one stored
triangle of a symmetric matrix. Use an N × N column-major allocation
with `lda >= max(1, N)`. The unused triangle and the padding between
columns are never read. Both `HIPBLAS_FILL_MODE_UPPER` and
`HIPBLAS_FILL_MODE_LOWER` include the diagonal.

```cpp
const float alpha = 1, beta = 0;
auto status = hipblasSsymv(handle, HIPBLAS_FILL_MODE_LOWER, n, &alpha,
                          a, lda, x, 1, &beta, y, 1);
```

The vector increments may be positive or negative. Keep the output
separate from the matrix, input vector and device coefficients. Zero
alpha skips the matrix and vector reads. Zero beta skips the previous
output read. For graph capture, provide valid device buffers for both
inputs when using device pointer mode, since alpha can change between
replays. Host coefficients retain their captured values.

[The symmetric product test](../tests/rank_one.cpp) compares both
triangles with a dense CPU reference, including NaNs in unused storage,
negative strides, interior pointers and repeated graph launches.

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

## Matrix addition and transpose

`hipblasSgeam` computes C = α op(A) + β op(B) for M × N outputs. Use
`HIPBLAS_OP_N` for an M × N input and `HIPBLAS_OP_T` or `HIPBLAS_OP_C`
for a stored N × M input. Each leading dimension must accommodate the
stored row count. A zero coefficient skips the corresponding matrix read.
For example, transpose a column-major M × N matrix into an N × M matrix
with host coefficients as follows.

```cpp
const float one = 1, zero = 0;
auto status = hipblasSgeam(handle, HIPBLAS_OP_T, HIPBLAS_OP_N,
                           n, m, &one, A, lda, &zero, nullptr, n, C, ldc);
```

C may equal A when `transA == HIPBLAS_OP_N` and `lda == ldc`. The same
rule applies independently to B. Both inputs may equal C when both
conditions hold. Other overlap with the output span, including internal
padding, is rejected. Device coefficient pointers must lie outside C.

With host coefficients, graph capture stores scalar values. With device
coefficients and both matrices present, the kernel reads the current
coefficients on each replay. A null operand requires a zero coefficient.
Checking that condition in device pointer mode synchronizes the stream and
is unsupported during capture. Use an allocated operand for that case.

The CUDA adapter exposes `cublasSgeam`. [The GEAM test](../tests/geam.cpp)
covers all transpose combinations, host and device coefficient replay,
padded matrices, valid in-place sums and rejected overlaps.

## FP32 symmetric rank-one updates

`hipblasSsyr` adds **αxxᵀ** to one triangle of a column-major N × N
matrix. Choose `HIPBLAS_FILL_MODE_UPPER` or `HIPBLAS_FILL_MODE_LOWER`.
The diagonal is included. The opposite triangle and leading-dimension
padding retain their old values. Use `lda >= max(1, N)` and keep the
input vector and device coefficient outside the matrix span.

For example, the following call accumulates a reversed vector's outer
product into the lower triangle. Pass the lowest address of the vector.

```cpp
const float alpha = 1.0f;
auto status = hipblasSsyr(handle, HIPBLAS_FILL_MODE_LOWER, n, &alpha,
                         x, -1, a, lda);
```

Either sign of nonzero increment is supported. Zero alpha leaves the
matrix unchanged and skips the vector reads. During graph capture, host
alpha is recorded by value. A device alpha is read at each replay, so
supply both vector and matrix buffers even if the current alpha is zero.
[The SYR test](../tests/syr.cpp) checks repeated accumulation, both
triangles, signed increments and changes to device alpha.

## FP32 symmetric rank-two updates

`hipblasSsyr2` adds **α(xyᵀ + yxᵀ)** to the selected triangle of A.
The two vectors can have independent signed nonzero increments. They
may share storage with one another. Keep both input spans and any device
coefficient outside the matrix span, including its internal padding.

For example, this updates the upper triangle with a contiguous x and
a reversed y whose elements are two floats apart. Pass the lowest
address of each vector view.

```cpp
const float alpha = 0.5f;
auto status = hipblasSsyr2(handle, HIPBLAS_FILL_MODE_UPPER, n, &alpha,
                          x, 1, y, -2, a, lda);
```

Each diagonal entry receives both terms, even when x and y are identical.
Storage, zero-alpha and graph replay rules follow [SYR](#fp32-symmetric-rank-one-updates).
The [SYR and SYR2 test](../tests/syr.cpp) checks upper and lower updates,
mixed stride signs, shared inputs and repeated accumulation against a CPU
reference.

## FP32 symmetric rank-k updates

`hipblasSsyrk` computes **C = α op(A) op(A)ᵀ + β C** for the selected
triangle of an N × N matrix C. Use `HIPBLAS_FILL_MODE_UPPER` for entries
on and above the diagonal or `HIPBLAS_FILL_MODE_LOWER` for those on and
below it. The opposite triangle and any padding retain their original
contents. Choose `ldc >= max(1, N)`.

| Operation | Stored A | Minimum lda |
| --- | --- | --- |
| `HIPBLAS_OP_N` | N × K | max(1, N) |
| `HIPBLAS_OP_T` or `HIPBLAS_OP_C` | K × N | max(1, K) |

For example, if a column-major K × N matrix holds N feature vectors,
this writes the lower triangle of their Gram matrix.

```cpp
const float alpha = 1.0f, beta = 0.0f;
auto result = hipblasSsyrk(handle, HIPBLAS_FILL_MODE_LOWER, HIPBLAS_OP_T,
                            n, k, &alpha, features, k, &beta, gram, n);
```

`hipblasSsyrkStridedBatched` accepts `strideA` after `lda`, `strideC`
after `ldc` and a final batch count. Set `strideA` to zero to reuse one
input. Keep output matrices disjoint from each other and from inputs,
including device coefficients. A zero β skips the previous contents of
the selected triangle. A zero α or K skips the product, and K = 0
requires no α pointer.

Both calls queue work on the handle's stream and support graph capture.
Host coefficients are fixed at capture. Device coefficients are read
on every replay. Keep their allocations and all matrix buffers live
through the last replay. For K > 0, passing a null A in device pointer
mode requires a synchronous check that α is zero, which is unavailable
during capture.

The CUDA adapter provides `cublasSsyrk`. [The SYRK tests](../tests/syrk.cpp)
compare the entire output allocation with a CPU reference, including
the unselected triangle and padding. They also check batched broadcasts,
transposed storage, both pointer modes and graph replay.

## FP32 symmetric rank-2k updates

`hipblasSsyr2k` takes two matrices with the same logical dimensions.
For X = op(A) and Y = op(B), each N × K, the selected triangle receives
**C = α(XYᵀ + YXᵀ) + βC**. This includes both terms on the diagonal.
The other triangle and the padding of C remain unchanged.

Use column-major storage and `ldc >= max(1, N)`. The same transpose
flag applies to A and B. Their leading dimensions may differ.

| Flag | Stored A and B | Minimum lda and ldb |
| --- | --- | --- |
| `HIPBLAS_OP_N` | N × K | max(1, N) |
| `HIPBLAS_OP_T` or `HIPBLAS_OP_C` | K × N | max(1, K) |

For example, this computes the symmetric part of ABᵀ in the upper
triangle, using host coefficients.

```cpp
const float alpha = 0.5f, beta = 0.0f;
auto status = hipblasSsyr2k(handle, HIPBLAS_FILL_MODE_UPPER, HIPBLAS_OP_N,
                           n, k, &alpha, a, lda, b, ldb, &beta, c, ldc);
```

Keep C disjoint from A, B and any device coefficients. A zero alpha or
K skips both input matrices. A zero beta skips the original values of C.
Graph replay retains host coefficients and reads current device
coefficients. With device coefficients and K > 0, provide both input
matrices during capture, even when alpha is currently zero.

`hipblasSsyr2kStridedBatched` adds a stride after each leading
dimension and a final batch count. Strides count FP32 elements.
Set either input stride to zero to share that matrix across batches.
For multiple batches, use nonnegative strides and keep output spans
disjoint, including the padding between columns. All batches use the
same alpha and beta. One GPU dispatch processes the entire batch.

[The SYR2K test](../tests/syr2k.cpp) compares both triangles and all
three transpose flags with a double-precision reference. It also checks
zero coefficients, K = 0 and graph replay with changed input values.

## FP32 triangular vector products and solves

`hipblasStrmv` replaces x with **op(A)x**. `hipblasStrsv` solves
**op(A)z = x** and overwrites x with z. Both accept an N × N
column-major matrix with `lda >= max(1, N)` and a length-N vector
with a signed nonzero increment. For a negative increment, pass
the lowest address of the vector view. Keep its storage separate
from the matrix span, including the padding between columns.

Specify the stored triangle with `HIPBLAS_FILL_MODE_UPPER` or
`HIPBLAS_FILL_MODE_LOWER`. The transpose flag applies after this
selection. Both `HIPBLAS_OP_T` and `HIPBLAS_OP_C` transpose a real
matrix. Use `HIPBLAS_DIAG_UNIT` to treat all diagonal entries as one
without reading them. A solve with `HIPBLAS_DIAG_NON_UNIT` requires
a nonsingular matrix. The routine does not test for singularity.

For example, solve a lower triangular system with a reversed right-hand
side stored at every other element.

```cpp
auto status = hipblasStrsv(handle, HIPBLAS_FILL_MODE_LOWER, HIPBLAS_OP_N,
                          HIPBLAS_DIAG_NON_UNIT, n, a, lda, x, -2);
```

One workgroup processes the vector without temporary allocations.
Both operations support graph capture and use the current matrix and
vector contents at each replay. The [triangular vector tests](../tests/triangular_vector.cpp)
compare products against a dense CPU reference and solve systems with
known solutions. They include vectors longer than the workgroup width.

### Packed triangular storage

`hipblasStpmv` and `hipblasStpsv` use the same
[column-packed order](#fp32-packed-symmetric-operations) as symmetric
products. Entries outside the selected triangle are zero. Reserve
`n * (n + 1) / 2` elements including every diagonal slot, even for
`HIPBLAS_DIAG_UNIT`. The kernel skips those slots in unit mode. There
is no leading dimension. Supply the original triangle for all transpose
modes, and keep the packed region separate from the vector.

Both routines run in place and support graph replay. The
[packed triangular tests](../tests/packed_triangular.cpp) check signed
increments, changed inputs on replay and unit diagonals filled with NaNs.

### Triangular band storage

`hipblasStbmv` and `hipblasStbsv` take an extra argument `k` immediately
after `n`. It counts the stored off-diagonals. Set `k >= 0` and
`lda >= k + 1`. For zero-based row i and column j, store A(i,j) at
`a[k + i - j + j*lda]` in the upper case or `a[i - j + j*lda]` in the
lower case. For example, an upper matrix with one superdiagonal uses
row 0 for that superdiagonal and row 1 for the main diagonal.

The kernel visits only the selected band. The signed increment, diagonal,
transpose, disjoint storage and graph replay rules above apply unchanged.
The [band tests](../tests/triangular_band.cpp) leave NaNs in padding,
unused corners and implicit unit diagonals and compare with dense products.

## FP32 triangular matrix multiplication

`hipblasStrmm` multiplies a general M × N matrix B by a triangular
matrix A and writes an M × N matrix C. Choose the side and size of A
according to the desired product.

| Side | Shape of A | Result |
| --- | --- | --- |
| `HIPBLAS_SIDE_LEFT` | M × M | C = α op(A) B |
| `HIPBLAS_SIDE_RIGHT` | N × N | C = α B op(A) |

The fill flag names the **stored** triangle of A, before applying
the transpose. For FP32, `HIPBLAS_OP_T` and `HIPBLAS_OP_C` have the
same effect. `HIPBLAS_DIAG_UNIT` treats the diagonal as ones without
reading it. Choose `HIPBLAS_DIAG_NON_UNIT` to use the stored diagonal.
Use column-major matrices with leading dimensions at least their row
counts. For example, multiply B by a transposed unit lower triangular
matrix on the right.

```cpp
const float alpha = 1;
auto status = hipblasStrmm(handle, HIPBLAS_SIDE_RIGHT, HIPBLAS_FILL_MODE_LOWER,
                          HIPBLAS_OP_T, HIPBLAS_DIAG_UNIT, m, n, &alpha,
                          a, lda, b, ldb, c, ldc);
```

For separate outputs, each GPU lane computes one entry at a time.
For in-place multiplication, pass B as C with `ldb == ldc`. A single
lane then updates each independent column or row in an order that
preserves unread values. This requires no workspace. Partial overlap
between B and C is unsupported. Keep A and the device coefficient
separate from C, including internal padding.

Zero alpha writes zeros without reading A or B. Graph replay uses the
captured host coefficient or the current device coefficient. Supply
valid input buffers when capturing in device pointer mode. The
[TRMM test](../tests/trmm.cpp) exercises both sides, both triangles,
all transpose flags, unit and stored diagonals, separate and in-place
outputs, and graph replay against dense CPU products.

## FP32 triangular solves

`hipblasStrsm` overwrites an M × N matrix B with the solution X. The
triangular matrix A and B use column-major storage. Choose the side
according to the equation you want to solve.

| Side | Equation | Size of A | Independent systems |
| --- | --- | --- | --- |
| `HIPBLAS_SIDE_LEFT` | op(A) X = α B | M × M | N columns |
| `HIPBLAS_SIDE_RIGHT` | X op(A) = α B | N × N | M rows |

For example, solve a lower triangular system with three right-hand sides
using a handle in host pointer mode.

```cpp
const float alpha = 1.0f;
auto result = hipblasStrsm(handle, HIPBLAS_SIDE_LEFT, HIPBLAS_FILL_MODE_LOWER,
                            HIPBLAS_OP_N, HIPBLAS_DIAG_NON_UNIT, m, 3,
                            &alpha, a, lda, b, ldb);
```

The fill mode describes A as stored, before applying the transpose.
`HIPBLAS_OP_T` and `HIPBLAS_OP_C` both transpose FP32 inputs. Select
`HIPBLAS_DIAG_UNIT` to treat every diagonal entry as one without reading
it. The opposite triangle is never read. For a non-unit diagonal, supply
a nonsingular matrix. The routine does not check for zero pivots.

Use `lda` at least the order of A and `ldb` at least M, with both at least
one. The allocation spans of A and B must be disjoint, including internal
padding. The GPU assigns each system to one invocation and performs
forward or backward substitution using previously solved entries of B.
No temporary allocation is required. A zero α writes zeros without
reading the previous B contents or the entries of A.

Select a stream with `hipblasSetStream` before capture. Host α is fixed at
capture time. A device α is read by the solve kernel on each replay and
must be disjoint from B. Keep all device operands live through the last
replay. A null A is accepted when host α is zero. If A is null and α is
a device pointer, the library waits for the scalar to verify that it is
zero. This special case is unavailable during capture.

The CUDA adapter exposes `cublasStrsm` and the corresponding side, fill
and diagonal enums. [The triangular solve tests](../tests/trsm.cpp)
construct B from known solutions using double-precision CPU products
and check all 24 side, triangle, transpose and diagonal combinations.
They also cover padding, unused entries filled with NaNs, device
coefficients and graph replay.

## Complex FP32 vectors

Store each value as a `hipComplex` with real part `x` and imaginary part
`y`. Increments count whole complex elements. For a negative increment,
supply the lowest address of the vector. The first logical element is at
the far end of the span. AXPY and both dot products accept signed nonzero
increments. Scaling and the norm require positive increments.

`hipblasCdotu` multiplies corresponding entries directly.
`hipblasCdotc` conjugates the first vector before multiplication.
For example, with x = [1 + 2i] and y = [3 + 4i], the results are
−5 + 10i and 11 − 2i, respectively. Both return complex values.
`hipblasScnrm2` returns a real `float` and scales the real and imaginary
components during reduction to avoid overflow from squaring large inputs.

```cpp
// Host pointer mode. x and y are device arrays of hipComplex.
const hipComplex alpha = make_hipComplex(0.5f, -0.25f);
hipComplex dot{};
float length{};
hipblasCscal(handle, n, &alpha, x, 1);
hipblasCaxpy(handle, n, &alpha, x, 1, y, 1);
hipblasCdotc(handle, n, x, 1, y, 1, &dot);
hipblasScnrm2(handle, n, y, 1, &length);
```

Host reduction results synchronize the handle's stream and are unavailable
during capture. In device pointer mode all five calls can be captured
together. The update kernels read the device coefficient on each replay.
Keep coefficients and results in separate storage from the vectors.
Complex dot products and norms use one workgroup with a shared-memory
tree and write device results directly without handle-owned scratch.

The CUDA adapter exposes `cublasCscal`, `cublasCaxpy`, `cublasCdotu`,
`cublasCdotc` and `cublasScnrm2`. [The vector tests](../tests/cvector.cpp)
use double-precision CPU references, signed increments, padded storage,
large and small norms, and graph replay with changing coefficients.

## Hermitian FP32 matrix–vector products

`hipblasChemv` computes **y = αAx + βy** with complex FP32 coefficients
and vectors. Supply the selected triangle of a column-major n × n
Hermitian matrix with `lda >= max(1, n)`. The kernel conjugates reflected
entries and ignores the imaginary diagonal. For example, an upper
entry A(0,1) = 2 + 3i implies A(1,0) = 2 − 3i.

```cpp
const hipComplex alpha = make_hipComplex(1, 0);
const hipComplex beta = make_hipComplex(0, 0);
auto status = hipblasChemv(handle, HIPBLAS_FILL_MODE_UPPER, n,
                           &alpha, a, lda, x, -1, &beta, y, 1);
```

Increments count complex elements and must be nonzero. Keep y separate
from x, the matrix span and device coefficients. A zero β skips reading
y. A zero α skips the matrix product. Supply valid A and x pointers
during device-mode capture because coefficients are read on each replay.
Host coefficients are captured by value.

The Aurora extension `auroraChemvRowMajor` takes the same arguments for
a row-major matrix. Specify the stored triangle directly and use the
row stride as `lda`. The [Hermitian product tests](../tests/hemv.cpp)
compare both layouts with dense complex products, leaving the unused
triangle, imaginary diagonal and padding filled with NaNs.

`hipblasChemvStridedBatched` takes element strides after the leading
dimension and each increment, followed by the batch count. Use zero
input strides to share a matrix or vector. Each output needs its own
non-overlapping span. The [batch test](../tests/hemv_batch.cpp) checks
seven independent matrices, a broadcast matrix, reversed inputs and
output padding. The equivalent row-major extension is
`auroraChemvRowMajorStridedBatched`.

The [power iteration example](../examples/power_iteration.cpp) constructs
a covariance matrix from three orthogonal Fourier modes using `hipblasCher`.
It repeatedly applies `hipblasChemv` and normalizes the result, then checks
the Rayleigh quotient, residual norm and phase-independent overlap with
the known dominant mode.

## Hermitian FP32 rank-one updates

`hipblasCher` adds **αxxᴴ** to the selected triangle of an n × n
column-major Hermitian matrix. Supply a real `float` coefficient and
`hipComplex` elements for x and A. Use `lda >= max(1, n)` and a signed
nonzero vector increment in complex elements. Keep x and the device
coefficient separate from the matrix span, including column padding.

```cpp
// Update the lower triangle with a reversed input vector.
const float alpha = 0.5f;
auto status = hipblasCher(handle, HIPBLAS_FILL_MODE_LOWER, n,
                          &alpha, x, -1, a, lda);
```

Each nonzero update ignores the previous imaginary diagonal and writes
zero there. The opposite triangle and padding remain untouched. A zero
coefficient leaves the whole matrix unchanged. Host α is recorded by
value during graph capture. Device α is read on every replay, so keep
valid x and A buffers even when capturing with zero α. The
[Hermitian tests](../tests/hermitian.cpp) exercise both triangles,
poisoned diagonal storage and successive graph updates.

## Complex FP32 rank-one updates

`hipblasCgeru` adds **αxyᵀ** to an m × n column-major matrix A.
`hipblasCgerc` adds **αxyᴴ**, conjugating only y. With x = [1 + 2i],
y = [3 + 4i] and α = 1, these calls add −5 + 10i and 11 + 2i,
respectively. Both update every logical entry and preserve column padding.

Use length m for x, length n for y and `lda >= max(1, m)`. Signed
nonzero increments count complex elements. The vectors may share storage.
Keep their spans and the device coefficient separate from the matrix span,
including the padding between columns.

```cpp
// Add an outer product with y reversed and conjugated.
const hipComplex alpha = make_hipComplex(0.5f, -0.25f);
auto status = hipblasCgerc(handle, m, n, &alpha, x, 1, y, -1, a, lda);
```

Zero α leaves A unchanged. During graph capture, host α is recorded by
value. A device α is read on every replay, so retain all three data
pointers even when the initial coefficient is zero. The
[complex rank-one tests](../tests/complex_ger.cpp) compare several
successive updates against double-precision complex arithmetic.

## Complex FP32 matrix–vector products

`hipblasCgemv` computes **y = α op(A)x + βy**. Supply the original
column-major m × n matrix in all modes with `lda >= max(1, m)`.
`HIPBLAS_OP_N` takes n input and m output elements. Both
`HIPBLAS_OP_T` and `HIPBLAS_OP_C` reverse these lengths. Only
`HIPBLAS_OP_C` conjugates the matrix entries. Both vector increments
are signed and count whole complex values.

Use separate output elements from x, the matrix span and the device
coefficients. Host coefficients are captured by value. Device coefficients
are read on every replay, so supply both A and x during device-mode
capture even if α is currently zero. A zero α skips the matrix product.
A zero β skips reading the old y. The [complex GEMV tests](../tests/complex_gemv.cpp)
cover purely imaginary coefficients, NaN padding, negative increments
and changed operands on replay.

`hipblasCgemvStridedBatched` applies the same α and β to every batch
in one dispatch. All batch strides count complex values. For multiple
batches, input strides must be nonnegative. Set `strideA` or `strideX`
to zero to share that operand. Each output vector requires a separate
span, so use `strideY >= 1 + (rows - 1) * abs(incy)` with rows equal to
the output length. Keep the entire batched output span, including gaps,
separate from both input spans and device coefficients. A negative
increment reverses the vector within each batch. Graph capture supports
both scalar pointer modes.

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

## Split-K workspace during capture

A split-K GEMM computes partial sums in handle-owned scratch space.
Warm up the product before capture. If the available space is too
small during capture, hipBLAS uses a single-pass product instead.
A subsequent eager product can grow the workspace without invalidating
a graph that still refers to its old address. Keep the handle alive
until all its graph replays finish. Captured allocations displaced by
growth remain live until handle destruction. Doubling from at least
4 MiB to at most 64 MiB bounds this to four old allocations per handle.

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
| `HIP_R_16BF` | `HIP_R_32F` | `hasHalf` |

For BF16 matrices, store A and B as `hipblasBfloat16` or
`__hip_bfloat16`. Each entry occupies two bytes. The kernel widens both
operands to FP32 before multiplication and writes FP32 output. This path
uses the runtime's 16-bit storage support and requires no native BF16
arithmetic. Use host coefficients for graph capture.

```cpp
const float alpha = 1.0f, beta = 0.0f;
auto result = hipblasGemmEx(handle, HIPBLAS_OP_N, HIPBLAS_OP_N, m, n, k,
                            &alpha, a, HIP_R_16BF, lda, b, HIP_R_16BF, ldb,
                            &beta, c, HIP_R_32F, ldc,
                            HIPBLAS_COMPUTE_32F, HIPBLAS_GEMM_DEFAULT);
```

Other combinations, including mismatched A and B types, unsupported
compute modes and other algorithms, return `HIPBLAS_STATUS_NOT_SUPPORTED`.
Batch strides count elements of the corresponding matrix type. For example,
a stride of eight is 16 bytes for an FP16 or BF16 input and 32 bytes for
an FP32 output. [The GemmEx test](../tests/gemm_ex.cpp) checks both coefficient
locations, subviews, leading dimensions, broadcasting and type errors.
It also replays a captured BF16 product whose factors exceed the FP16
exponent range and whose sum needs FP32 accumulation.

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
