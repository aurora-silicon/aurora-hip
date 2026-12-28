# hipSOLVER dense Cholesky and LU

Include `<hipsolver/hipsolver.h>` and link the installed CMake target
`AuroraHIP::solver` or pass `-lhipsolver` to Aurora's `hipcc`.

The FP32 routines handle dense matrices with at most 256 rows and 256
columns. Use Cholesky for symmetric positive definite systems or pivoted LU
for general systems. A factorization uses a single workgroup. A solve assigns each right-hand side to a workgroup
and performs two triangular substitutions in shared memory. Each call
enqueues a single kernel on the selected stream. The workspace queries
return zero, so the routines accept `nullptr, 0` for workspace and length.

## Cholesky storage

Store the N × N coefficient matrix A and N × NRHS right-hand side matrix B
in column-major device buffers with leading dimensions at least max(1, N).
Leading dimensions count floats. The active spans of A, B and the device
status integer must be disjoint and fit 32-bit element indexing. Aligned
subviews and padding between columns are supported.

| Fill mode | Triangle read and overwritten by `hipsolverSpotrf` | Factorization |
| --- | --- | --- |
| `HIPSOLVER_FILL_MODE_LOWER` | Lower, including the diagonal | A = LLᵀ |
| `HIPSOLVER_FILL_MODE_UPPER` | Upper, including the diagonal | A = UᵀU |

The unused triangle stays untouched. `hipsolverSpotrs` reads the factor
with the same fill mode and replaces B with the solution X of AX = B.
It assumes a valid factor. Reuse the same factor for further solves with
new right-hand sides.

## Checking Cholesky results

Create a handle with `hipsolverCreate` and optionally select a stream with
`hipsolverSetStream`. Provide a device `int*` for `devInfo`. The return
status reports argument and launch errors. For valid submissions, inspect
the device integer after the stream completes. A successful factorization
writes zero. A nonpositive pivot writes its one-based index and stops the
factorization. Check this result before solving an untrusted system.

For example, given a configured handle, its stream and allocated device
buffers, this sequence checks the factor before using it.

```cpp
const auto triangle = HIPSOLVER_FILL_MODE_LOWER;
int info = -1;
auto status = hipsolverSpotrf(handle, triangle, n, A, lda, nullptr, 0, devInfo);
if (status == HIPSOLVER_STATUS_SUCCESS &&
    hipStreamSynchronize(stream) == hipSuccess &&
    hipMemcpy(&info, devInfo, sizeof(info), hipMemcpyDeviceToHost) == hipSuccess &&
    info == 0) {
    status = hipsolverSpotrs(handle, triangle, n, nrhs, A, lda, B, ldb, nullptr, 0, devInfo);
}
```

The solve writes zero to its own status integer. Synchronize before reading
the solution or releasing buffers. Destroy the handle with
`hipsolverDestroy`. Empty systems and solves with zero right-hand sides
still require a device status integer and set it to zero.

The corresponding `hipsolverDn` handle and stream functions,
`hipsolverDnSpotrf_bufferSize`, `hipsolverDnSpotrf` and
`hipsolverDnSpotrs` are also available. The dense solve accepts a const
factor pointer and omits workspace arguments.

## LU with partial pivoting

`hipsolverSgetrf` accepts a column-major M × N matrix A, including tall
and wide matrices. Use `lda >= max(1, M)`. Allocate a disjoint device
array of min(M, N) integers for `devIpiv` and a device integer for
`devInfo`. Pivots are required for nonempty matrices.

The factorization stores P A = L U in-place. The strict lower triangle
of A contains L below its implicit unit diagonal. The diagonal and upper
triangle contain U. To reproduce P, start with the identity permutation
and, in increasing order of j, swap row j and row `devIpiv[j] - 1`.
Each pivot selects the first largest absolute entry in the remaining
column. The pivot array uses one-based row numbers. A positive `devInfo`
identifies the first zero diagonal of U using one-based numbering.
Factorization continues after a zero pivot. Only solve if the result
reports zero.

For a square factor, `hipsolverSgetrs` overwrites the N × NRHS matrix B
with X. Use `ldb >= max(1, N)` and disjoint device storage for A, B, pivots
and status. The factor and pivots remain available for subsequent solves.

| Operation | System | Pivot order |
| --- | --- | --- |
| `HIPSOLVER_OP_N` | AX = B | Apply P to B before solving with L and U |
| `HIPSOLVER_OP_T` or `HIPSOLVER_OP_C` | AᵀX = B | Undo P after solving with Uᵀ and Lᵀ |

For example, with host return checks and the device status check described
above, use these calls for a transposed system.

```cpp
auto status = hipsolverSgetrf(handle, n, n, A, lda, nullptr, 0, pivots, factorInfo);
int info = -1;
if (status == HIPSOLVER_STATUS_SUCCESS &&
    hipStreamSynchronize(stream) == hipSuccess &&
    hipMemcpy(&info, factorInfo, sizeof(info), hipMemcpyDeviceToHost) == hipSuccess &&
    info == 0) {
    status = hipsolverSgetrs(handle, HIPSOLVER_OP_T, n, nrhs, A, lda, pivots,
                             B, ldb, nullptr, 0, solveInfo);
}
```

Aurora validates pivot indices on device. An invalid pivot in a solve
writes −7 to the device status and leaves B unchanged. Otherwise a solve
writes zero and assumes a nonsingular factor.

`hipsolverSgetrf_bufferSize`, `hipsolverSgetrs_bufferSize` and
`hipsolverDnSgetrf_bufferSize` return zero for supported dimensions.
`hipsolverDnSgetrf` takes a workspace pointer and omits the length.
`hipsolverDnSgetrs` takes const factor and pivot pointers and omits both
workspace arguments.

[The LU test](../tests/lu.cpp) reconstructs P A from the packed factors
and checks solutions and residuals against double-precision references.
It covers both solve directions, rectangular matrices, replay with changed
pivots and singular systems. Run
`ctest --test-dir build -R '^lu$' --output-on-failure`.

## Graph capture

Capture the factorization alone when a host check is needed before solving.
For inputs known to admit the requested solve, capture both calls with separate
status integers. Graph replay runs both kernels unconditionally, so discard
the solution if the factorization status is nonzero. Restore A and B at
their captured addresses before replay because both operations are in-place.
For LU, keep the pivot buffer alive through every replay.

[The solver test](../tests/solver.cpp) builds matrices and right-hand sides
in double precision and checks the stored factor, solution and residual.
It covers both triangles, graph replay with new inputs, padded matrices,
failed pivots and the order limit. Run
`ctest --test-dir build -R '^solver$' --output-on-failure`.

## CUDA source adapter

Include `<cusolverDn.h>` and link `AuroraHIP::solver` or use Aurora's
`hipcc -lcusolver`. The header translates CUDA fill modes, transpose
operations and status codes to the corresponding hipSOLVER calls.

| Purpose | CUDA entry points |
| --- | --- |
| Handle and stream | `cusolverDnCreate`, `cusolverDnDestroy`, `cusolverDnSetStream`, `cusolverDnGetStream` |
| Cholesky | `cusolverDnSpotrf_bufferSize`, `cusolverDnSpotrf`, `cusolverDnSpotrs` |
| Pivoted LU | `cusolverDnSgetrf_bufferSize`, `cusolverDnSgetrf`, `cusolverDnSgetrs` |

The same FP32, dimension, workspace and device status conventions apply.
Use `CUBLAS_FILL_MODE_LOWER` or `CUBLAS_FILL_MODE_UPPER` with Cholesky.
For LU solves, use `CUBLAS_OP_N` for AX = B or `CUBLAS_OP_T` or
`CUBLAS_OP_C` for AᵀX = B. LU requires an allocated pivot array.

[The CUDA example test](../tests/cusolver.cu) covers both Cholesky
triangles and captures LU factorization, a CUDA kernel and a solve in one
graph. It replays that graph with different right-hand sides.

```sh
tools/hipcc tests/cusolver.cu -lcusolver -o build/check_cusolver
build/check_cusolver
```
