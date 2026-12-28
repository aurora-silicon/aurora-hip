# rocSOLVER FP32 source adapter

Include `<rocsolver/rocsolver.h>` in C++17 source and pass `-lrocsolver` to
Aurora's `hipcc`. When linking directly, use both `AuroraHIP::solver` and
`AuroraHIP::blas` from the installed CMake package. The inline wrappers use
a [rocBLAS handle](rocblas.md) to submit [hipSOLVER operations](solver.md)
on its current HIP stream.

## Supported routines

All matrices are column-major device arrays. A leading dimension counts
floats between successive column starts and must accommodate the stored
row count. Matrix dimensions are limited to 256. Solves accept multiple
right-hand sides. Use separate allocations or disjoint subviews for
matrices, right-hand sides, coefficient or pivot arrays and status outputs.

| Routine | Computation | Extra device storage |
| --- | --- | --- |
| `rocsolver_spotrf` | Cholesky factorization of a symmetric positive definite matrix | One integer for info |
| `rocsolver_spotrs` | Solve AX = B using a Cholesky factor | B is overwritten by X |
| `rocsolver_sgetrf` | Rectangular LU factorization with partial pivoting | min(M, N) integer pivots and one integer for info |
| `rocsolver_sgetrs` | Solve AX = B or AᵀX = B with a square LU factor | The original pivot array, with B overwritten by X |
| `rocsolver_sgeqrf` | Rectangular Householder QR | min(M, N) FP32 reflector coefficients |
| `rocsolver_sorgqr` | Form explicit reduced or complete Q in the matrix buffer | FP32 coefficients produced by QR |

Use `rocblas_fill_lower` or `rocblas_fill_upper` consistently for both
Cholesky calls. For LU solves, `rocblas_operation_none` selects A and
`rocblas_operation_transpose` or `rocblas_operation_conjugate_transpose`
selects Aᵀ. LU pivot indices are one-based. The QR parameter named
`ipiv` in the SDK holds floating-point Householder coefficients. Preserve
a copy of the upper triangle of the factorization if R is needed after
forming Q. For `rocsolver_sorgqr`, use 0 ≤ K ≤ N ≤ M.

## Status and stream lifetime

Create a handle with `rocblas_create_handle`. Select the stream with
`rocblas_set_stream` before submitting work. Solver calls leave the
handle's pointer mode and stream selection unchanged. Factorization
status pointers and pivot or coefficient arrays always reside on the
device.

Check the returned `rocblas_status` for argument and submission errors.
For Cholesky and LU, synchronize and inspect the device info value
before solving an unknown system. Zero indicates a successful
factorization. A positive value identifies the first nonpositive
Cholesky pivot or the first zero pivot of U. A solve assumes valid
factors and, for LU, a valid pivot array.

For example, with a configured handle, its stream and device allocations,
the following sequence checks the factorization before submitting a solve.

```cpp
auto status = rocsolver_spotrf(handle, rocblas_fill_lower, n, A, lda, deviceInfo);
int info = -1;
if (status == rocblas_status_success &&
    hipStreamSynchronize(stream) == hipSuccess &&
    hipMemcpy(&info, deviceInfo, sizeof(info), hipMemcpyDeviceToHost) == hipSuccess &&
    info == 0) {
    status = rocsolver_spotrs(handle, rocblas_fill_lower, n, nrhs, A, lda, B, ldb);
}
```

No caller workspace is needed. The first nonempty solve or QR call
allocates one private device integer on the rocBLAS handle for the
underlying hipSOLVER status. The handle reuses that integer and frees
it at `rocblas_destroy_handle`. Standalone rocBLAS calls and the two
factorizations with explicit info pointers do not allocate it.

Graph capture supports all six operations, including first use of the
private status integer. Captured calls run unconditionally. Use separate
handles for concurrent streams and keep the handle and device buffers
alive through the final replay. Synchronize before consuming outputs on
the host and before destroying the handle.

[The adapter test](../tests/rocsolver.cpp) captures all six routines and
a rocBLAS copy, replays with changing right-hand sides, checks the stream
and pointer mode, and verifies error codes and failed factorization info.
