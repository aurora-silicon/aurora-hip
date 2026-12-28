# CSR sparse matrix multiplication

Include `<hipsparse/hipsparse.h>` and link `aurora_hipsparse` for the
generic hipSPARSE subset. `hipsparseSpMV` computes
**y = α A x + β y**. Each GPU invocation walks a row in storage order.
Empty rows contribute zero, repeated columns contribute each stored
entry, and a zero β ignores the previous contents of y.

## Matrix–vector inputs

- Use `HIPSPARSE_OPERATION_NON_TRANSPOSE`, `HIPSPARSE_SPMV_ALG_DEFAULT`
  and `HIP_R_32F` for values, dense vectors and computation. Transposed
  operations, other algorithms and unsupported types return
  `HIPSPARSE_STATUS_NOT_SUPPORTED`.
- Both CSR index arrays use `HIPSPARSE_INDEX_32I`. Choose
  `HIPSPARSE_INDEX_BASE_ZERO` or `HIPSPARSE_INDEX_BASE_ONE`. Dimensions
  and the final row offset must fit signed 32-bit integers.
- For an M × N matrix with K stored elements, allocate M + 1 row offsets,
  K column indices, K values, N input elements and M output elements.
  Offsets start at the index base, never decrease and end at K plus
  the index base. Column indices run from the base through N − 1 plus
  the base. Repeated offsets describe an empty row.
- Pass Aurora device allocations or four-byte-aligned subviews. Output
  must be disjoint from the inputs. For K = 0, column indices and values
  may be null. Zero-length vectors may also have null storage.

## Matrix–vector calling sequence

Create a handle with `hipsparseCreate` and optionally select a stream
with `hipsparseSetStream`. Create a CSR matrix with `hipsparseCreateCsr`
and dense vectors with `hipsparseCreateDnVec`. A typical sequence using
these descriptors is shown below. Check every status in application code.

```cpp
const float alpha = 1, beta = 0;
constexpr auto op = HIPSPARSE_OPERATION_NON_TRANSPOSE;
constexpr auto alg = HIPSPARSE_SPMV_ALG_DEFAULT;
size_t bytes = 0;
hipsparseSpMV_bufferSize(handle, op, &alpha, mat, x, &beta, y, HIP_R_32F, alg, &bytes);
void* workspace = nullptr;
hipMalloc(&workspace, bytes);
hipsparseSpMV_preprocess(handle, op, &alpha, mat, x, &beta, y, HIP_R_32F, alg, workspace);
hipsparseSpMV(handle, op, &alpha, mat, x, &beta, y, HIP_R_32F, alg, workspace);
hipStreamSynchronize(stream);
hipFree(workspace);
```

The optional preprocessing step checks row offsets and column bounds on
the GPU. It uses one four-byte device word for a nonempty row dimension
and synchronously reads the error count. A malformed matrix returns
`HIPSPARSE_STATUS_INVALID_VALUE`. Recheck after changing the index data.
The multiply itself checks allocation ranges and guards indirect loads.
It assumes valid CSR contents and does not report malformed index data
asynchronously. With a known valid matrix, skip preprocessing and pass a
null workspace to the multiply.

Host coefficients are the default. Set `HIPSPARSE_POINTER_MODE_DEVICE`
with `hipsparseSetPointerMode` for device scalar pointers. This mode reads
coefficients back before launch. Host-mode multiplication can participate
in stream capture. Preprocessing and device-mode multiplication need host
synchronization and reject capture.

Descriptors borrow storage. `hipsparseCsrSetPointers`,
`hipsparseSpMatSetValues` and `hipsparseDnVecSetValues` rebind it for
later calls. Keep allocations live until all submitted work finishes.
Release descriptors with `hipsparseDestroySpMat` and
`hipsparseDestroyDnVec`, then release the handle with `hipsparseDestroy`.

See [the sparse tests](../tests/sparse.cpp) for a complete checked example
with padded buffers, both index bases and an independent dense reference.
Run `ctest --test-dir build -R '^sparse$' --output-on-failure`.

## Matrix–matrix products

`hipsparseSpMM` computes **C = α A op(B) + β C**. The sparse matrix A
uses the same FP32 CSR format and index bases as SpMV. A is M × K,
op(B) is K × N and C is M × N. Choose
`HIPSPARSE_OPERATION_NON_TRANSPOSE` for A. For B, choose that operation
or `HIPSPARSE_OPERATION_TRANSPOSE` with an N × K storage descriptor.
The implementation changes the indexing of B without copying its data.

B and C can independently use `HIPSPARSE_ORDER_ROW` or
`HIPSPARSE_ORDER_COL`. The leading dimension counts elements between
successive rows or columns. For nonempty row-major storage it must be
at least the number of stored columns. For column-major storage it must
be at least the number of stored rows. The dimensions, leading dimension
and span through the last element, including intermediate padding, must
each fit a signed 32-bit integer. The device storage-buffer range may
impose a smaller limit. C must be disjoint from A and B. Padding is left
untouched.

For example, with a validated CSR descriptor `a`, a dense row-major input
at `rhs` and a column-major result at `dst`, use the following calls.
Check each return value in application code.

```cpp
hipsparseConstDnMatDescr_t b{};
hipsparseDnMatDescr_t c{};
hipsparseCreateConstDnMat(&b, k, n, n, rhs, HIP_R_32F, HIPSPARSE_ORDER_ROW);
hipsparseCreateDnMat(&c, m, n, m, dst, HIP_R_32F, HIPSPARSE_ORDER_COL);
constexpr auto op = HIPSPARSE_OPERATION_NON_TRANSPOSE;
constexpr auto alg = HIPSPARSE_SPMM_ALG_DEFAULT;
const float alpha = 1, beta = 0;
hipsparseSpMM(handle, op, op, &alpha, a, b, &beta, c, HIP_R_32F, alg, nullptr);
hipStreamSynchronize(stream);
hipsparseDestroyDnMat(c);
hipsparseDestroyDnMat(b);
```

Use `hipsparseSpMM_bufferSize` and `hipsparseSpMM_preprocess` with the
same arguments and a final size pointer or workspace to check CSR data.
Preprocessing requires four bytes for nonempty output and waits for
the validation result. The multiply uses only the default algorithm,
accepts a null workspace and skips reading C when β is zero. A zero α
or empty CSR scales C by β. A zero-sized result submits no work.

For graph capture, validate before capture and use host coefficients.
The graph retains the coefficient values and device addresses from
capture. Changing values in those buffers affects later replays.
Rebinding a descriptor with `hipsparseDnMatSetValues` affects future
calls only. Keep all referenced storage live through the last replay.
Device coefficients are supported outside capture, with the same wait
as SpMV. [The SpMM test](../tests/spmm.cpp) checks padded mixed layouts,
a transposed right operand and graph replay against dense CPU products.

## Sampled dense products

`hipsparseSDDMM` updates only the entries already stored in a CSR matrix C.
For each stored slot p at (i, j), it computes
**C.values[p] = α (op(A) × op(B))[i, j] + β C.values[p]**.
A and B are dense FP32 matrices. Either can use row-major or column-major
storage with padding, and either can be independently transposed. The
effective dimensions must be M × K and K × N for an M × N CSR matrix.

The GPU finds each slot’s row by searching the CSR row offsets. Empty rows
need no work, and repeated column indices keep their individual β terms.
The kernel leaves both index arrays unchanged and never materializes the
full dense product. A zero β skips the old value. A zero α or K scales
only the stored values by β. Keep the values disjoint from the dense
matrices, index arrays and device coefficients.

For example, to sample A × Bᵀ with a known valid CSR structure, use
the following call with host coefficients.

```cpp
const float alpha = 1, beta = 0;
auto status = hipsparseSDDMM(handle, HIPSPARSE_OPERATION_NON_TRANSPOSE,
                            HIPSPARSE_OPERATION_TRANSPOSE, &alpha, A, B,
                            &beta, C, HIP_R_32F, HIPSPARSE_SDDMM_ALG_DEFAULT, nullptr);
```

For optional index validation, pass the same operands to
`hipsparseSDDMM_bufferSize` with a final `size_t*` argument. Allocate
the returned byte count separately and pass that device pointer last to
`hipsparseSDDMM_preprocess`. Validation requires four bytes for a nonzero
row count and synchronizes the selected stream. Execution needs no
workspace. Host-mode execution supports graph capture with fixed
coefficients and pointers. Replay reads the current contents of those
buffers, including the previous result when β is nonzero. Use device
coefficients and preprocessing outside capture.

## CUDA source adapter

Include `<cusparse.h>` and link with the driver's `-lcusparse` alias.
The adapter exposes the same CSR, dense vector and dense matrix descriptors, pointer
modes, stream selection, buffer query, preprocessing and multiplication
under their `cusparse` names. Use `CUDA_R_32F`, `CUSPARSE_INDEX_32I`,
`CUSPARSE_OPERATION_NON_TRANSPOSE` and `CUSPARSE_SPMV_ALG_DEFAULT`.
`cusparseGetErrorName` and `cusparseGetErrorString` describe returned
statuses. For matrix products, use `cusparseCreateDnMat`,
`CUSPARSE_ORDER_ROW` or `CUSPARSE_ORDER_COL`, `cusparseSpMM` and
`CUSPARSE_SPMM_ALG_DEFAULT`. The same operation and storage limits apply.

[The CUDA example](../tests/cusparse.cu) creates a one-based matrix with
an empty row. A CUDA kernel fills the input vector on the same stream
as the multiply. The test checks the resulting vector and the error
returned for an unsupported FP64 request.

```sh
tools/hipcc tests/cusparse.cu -lcusparse -o build/check_cusparse
build/check_cusparse
```

## Numerical examples

[Poisson](../examples/poisson.cpp) solves a two-dimensional Dirichlet
problem with conjugate gradients. Each iteration combines one hipSPARSE
matrix–vector product with hipBLAS vector operations. Only the dot
products return to the CPU during the iteration. The final residual
uses a separate double-precision stencil on the CPU.

[Diffusion](../examples/diffusion.cpp) updates 17 independent signals
over a directed ring of 257 vertices. It alternates two dense matrices
for 15 SpMM steps, then compares every output with a double-precision
CPU recurrence. The optional AMD test runs both examples unchanged.
