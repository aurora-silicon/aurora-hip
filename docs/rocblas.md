# rocBLAS FP32 source adapter

C++17 callers can include `<rocblas/rocblas.h>` and use the Aurora
`hipcc` driver with `-lrocblas`. For CMake, link `aurora_hipblas` in the
source tree or `AuroraHIP::blas` from the installed package. Inline
wrappers translate the public rocBLAS types and calls to
[Aurora hipBLAS](blas.md). Recompile the application against Aurora's
headers. Existing binaries linked to AMD rocBLAS require the AMD runtime.

| Group | Supported routines |
| --- | --- |
| Handle | `rocblas_create_handle`, `rocblas_destroy_handle` |
| Stream | `rocblas_set_stream`, `rocblas_get_stream` |
| Scalars | `rocblas_set_pointer_mode`, `rocblas_get_pointer_mode` |
| Vectors | `rocblas_scopy`, `rocblas_sswap`, `rocblas_srot`, `rocblas_sscal`, `rocblas_saxpy`, `rocblas_sdot`, `rocblas_sasum`, `rocblas_snrm2`, `rocblas_isamax`, `rocblas_isamin` |
| Complex FP32 | `rocblas_cgemv`, `rocblas_cgemv_strided_batched`, `rocblas_cgeru`, `rocblas_cgerc`, `rocblas_cher`, `rocblas_chemv`, `rocblas_chemv_strided_batched` |
| Matrix and vector | `rocblas_sgbmv`, `rocblas_ssbmv`, `rocblas_sspmv`, `rocblas_sspr`, `rocblas_sspr2`, `rocblas_stbmv`, `rocblas_stbsv`, `rocblas_stpmv`, `rocblas_stpsv`, `rocblas_strmv`, `rocblas_strsv`, `rocblas_sgemv`, `rocblas_ssymv`, `rocblas_sger`, `rocblas_ssyr`, `rocblas_ssyr2` |
| Matrices | `rocblas_strmm`, `rocblas_sdgmm`, `rocblas_ssymm`, `rocblas_sgeam`, `rocblas_sgemm`, `rocblas_sgemm_strided_batched`, `rocblas_ssyr2k`, `rocblas_ssyr2k_strided_batched` |
| Diagnostics | `rocblas_status_to_string` |

New handles select the default stream and `rocblas_pointer_mode_host`.
Use `rocblas_pointer_mode_device` for device coefficients and reduction
results. Some operations read device coefficients back synchronously.
Host reduction results also wait for completion. Keep device buffers
alive until all queued work finishes.

`rocblas_srot` rotates pairs in two vectors with signed nonzero increments.
Both host and device coefficients support graph capture. A device cosine
or sine is read on each replay. See the [plane rotation example](blas.md#fp32-plane-rotations)
for an interleaved layout.

`rocblas_isamax` and `rocblas_isamin` write the first one-based index of
the largest or smallest absolute value to a `rocblas_int`. Nonpositive
length or increment yields zero. Use device pointer mode during graph
capture and keep the handle alive through replay. See the
[hipBLAS magnitude extrema notes](blas.md#fp32-magnitude-extrema)
for tie handling and workspace lifetime.

`rocblas_cgemv` and `rocblas_cgemv_strided_batched` accept interleaved
FP32 real and imaginary parts. Batch strides count complex values.
A zero input stride shares a matrix or vector across the batch.
Aurora aliases `rocblas_float_complex` to `hipFloatComplex`. For source
that shares HIP and rocBLAS pointers with the AMD SDK, define
`ROCM_MATHLIBS_API_USE_HIP_COMPLEX` before including its headers.
See [complex GEMV](blas.md#complex-fp32-matrixvector-products) for the
transpose, signed increment and graph capture rules.

`rocblas_chemv` computes a [Hermitian matrix–vector product](blas.md#hermitian-fp32-matrixvector-products)
with complex coefficients. Select the stored triangle with `rocblas_fill_upper`
or `rocblas_fill_lower`. The imaginary diagonal is ignored. Both pointer
modes and signed vector increments support graph replay.
`rocblas_chemv_strided_batched` uses complex-element strides, including
zero for shared inputs. Output batches must be disjoint.

`rocblas_cher` takes a real FP32 coefficient and adds **αxxᴴ** to the
selected triangle of a complex Hermitian matrix. Both pointer modes
support graph replay. See [Hermitian updates](blas.md#hermitian-fp32-rank-one-updates)
for diagonal and storage rules.

`rocblas_cgeru` and `rocblas_cgerc` perform
[complex rank-one updates](blas.md#complex-fp32-rank-one-updates)
with signed vector increments. Only `rocblas_cgerc` conjugates the second
vector. Both support graph capture with host or device coefficients.

`rocblas_sgbmv` multiplies a band matrix by a vector. Supply the lower
and upper bandwidths of the original matrix even when transposing.
Both scalar pointer modes and signed nonzero vector increments are
supported. See the [band storage example](blas.md#fp32-general-band-matrixvector-products)
for indexing and capture rules.

`rocblas_strmv` multiplies a vector by a triangular matrix in place.
`rocblas_strsv` overwrites the right-hand side with the solution.
Both support signed nonzero increments and either diagonal mode.
See the [triangular vector example](blas.md#fp32-triangular-vector-products-and-solves)
for storage and capture rules.

`rocblas_stpmv` and `rocblas_stpsv` use
[packed triangular storage](blas.md#packed-triangular-storage).
Pass the packed pointer followed by the vector pointer and its signed
increment. Both operations support graph replay and implicit unit diagonals.

`rocblas_stbmv` and `rocblas_stbsv` provide the same operations on
[triangular band storage](blas.md#triangular-band-storage). Pass the
number of superdiagonals or subdiagonals as `k` after `n`. Both support
capture and read the current vector and band contents on replay.

`rocblas_strmm` multiplies B by a triangular A on the left or right.
Use `rocblas_diagonal_unit` to skip the stored diagonal or
`rocblas_diagonal_non_unit` to read it. In-place multiplication requires
B and C to have identical pointers and leading dimensions. See the
[triangular product example](blas.md#fp32-triangular-matrix-multiplication)
for storage and graph capture rules.

`rocblas_sdgmm` scales rows with `rocblas_side_left` and columns with
`rocblas_side_right`. The diagonal is a device vector and accepts signed
increments, including zero for a shared factor. See the
[diagonal multiplication example](blas.md#fp32-diagonal-matrix-multiplication)
for in-place and capture rules.

`rocblas_ssymm` multiplies on the left with `rocblas_side_left` or on
the right with `rocblas_side_right`. Specify `rocblas_fill_upper` or
`rocblas_fill_lower` to select the stored triangle of A. See the
[symmetric matrix multiplication example](blas.md#fp32-symmetric-matrix-multiplication)
for shapes, leading dimensions and graph replay rules.

`rocblas_sspmv` multiplies by a symmetric matrix and `rocblas_sspr`
updates it in place with a symmetric rank-one product. `rocblas_sspr2`
adds both cross terms **α(xyᵀ + yxᵀ)** in place. All three use
[column-packed triangles](blas.md#fp32-packed-symmetric-operations)
and support signed vector increments and graph replay in either pointer mode.

`rocblas_ssbmv` uses only one stored half of a symmetric band matrix.
Select `rocblas_fill_upper` for the diagonal in band row K or
`rocblas_fill_lower` for the diagonal in row zero. Both pointer modes
support graph capture. See the [symmetric band example](blas.md#fp32-symmetric-band-matrixvector-products)
for indexing and signed vector increments.

`rocblas_ssymv` applies a symmetric matrix using only the specified
triangle, either `rocblas_fill_upper` or `rocblas_fill_lower`. Both vectors
accept signed nonzero increments. Host and device coefficients support
graph capture. See the [symmetric product example](blas.md#fp32-symmetric-matrixvector-products)
for storage and replay details.

`rocblas_ssyr` adds a scaled outer product of one vector to the selected
triangle of a symmetric matrix. It accepts either sign of nonzero
increment. Both pointer modes support graph capture. See the
[rank-one update example](blas.md#fp32-symmetric-rank-one-updates).

`rocblas_ssyr2` adds a scaled sum of two outer products to the
selected triangle. Their increments can differ in magnitude and sign.
The [rank-two update example](blas.md#fp32-symmetric-rank-two-updates)
shows the storage convention. Both scalar pointer modes support replay.

`rocblas_ssyr2k` applies one transpose flag to both inputs and updates
the selected triangle of C. It accepts `rocblas_fill_upper` and
`rocblas_fill_lower` with either host or device coefficients. The
[rank-2k example](blas.md#fp32-symmetric-rank-2k-updates) shows the
matrix dimensions and graph capture rules.
`rocblas_ssyr2k_strided_batched` takes a stride in elements after
each leading dimension and a final batch count. Either input may
use stride zero. Output matrices must occupy separate spans.

For column-major A of shape M × K, B of shape K × N and C of shape
M × N, the following call computes C = A B. It assumes positive
dimensions, an initialized handle and device matrix pointers.

```cpp
const float one = 1.0f, zero = 0.0f;
auto status = rocblas_sgemm(handle, rocblas_operation_none, rocblas_operation_none,
                            m, n, k, &one, a, m, b, k, &zero, c, m);
```

Both transpose flags transpose real matrices. Matrix dimensions and
leading dimensions use 32-bit `rocblas_int`. The 64-bit `rocblas_stride`
counts elements. Multi-batch strides must be nonnegative and fit the
GPU's 32-bit indexing. Input stride zero broadcasts a matrix. Output
spans must be disjoint.

Invalid handles, operation flags, pointer modes and matrix dimensions
are checked separately. Once dimensions and flags pass validation, a
hipBLAS invalid-value result maps to `rocblas_status_invalid_pointer`.
The adapter exposes only the listed routines. [The adapter tests](../tests/rocblas.cpp)
exercise status translation and handle state.
