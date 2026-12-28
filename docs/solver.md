# hipSOLVER dense Cholesky

Include `<hipsolver/hipsolver.h>` and link the installed CMake target
`AuroraHIP::solver` or pass `-lhipsolver` to Aurora's `hipcc`.

The FP32 routines handle symmetric positive definite matrices up to order
256 and multiple right-hand sides. A factorization uses a single workgroup
with a shared pivot row. A solve assigns each right-hand side to a workgroup
and performs two triangular substitutions in shared memory. Each call
enqueues a single kernel on the selected stream. Both workspace queries
return zero, so the routines accept `nullptr, 0` for workspace and length.

## Matrix storage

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

## Checking results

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

## Graph capture

Capture the factorization alone when a host check is needed before solving.
For known positive definite inputs, capture both calls with separate
status integers. Graph replay runs both kernels unconditionally, so discard
the solution if the factorization status is nonzero. Restore A and B at
their captured addresses before replay because both operations are in-place.

[The solver test](../tests/solver.cpp) builds matrices and right-hand sides
in double precision and checks the stored factor, solution and residual.
It covers both triangles, graph replay with new inputs, padded matrices,
failed pivots and the order limit. Run
`ctest --test-dir build -R '^solver$' --output-on-failure`.
