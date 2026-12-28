# CSR sparse matrix–vector multiplication

Include `<hipsparse/hipsparse.h>` and link `aurora_hipsparse` for the
generic hipSPARSE subset. `hipsparseSpMV` computes
**y = α A x + β y**. Each GPU invocation walks a row in storage order.
Empty rows contribute zero, repeated columns contribute each stored
entry, and a zero β ignores the previous contents of y.

## Supported inputs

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

## Calling sequence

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

## CUDA source adapter

Include `<cusparse.h>` and link with the driver's `-lcusparse` alias.
The adapter exposes the same CSR and dense vector descriptors, pointer
modes, stream selection, buffer query, preprocessing and multiplication
under their `cusparse` names. Use `CUDA_R_32F`, `CUSPARSE_INDEX_32I`,
`CUSPARSE_OPERATION_NON_TRANSPOSE` and `CUSPARSE_SPMV_ALG_DEFAULT`.
`cusparseGetErrorName` and `cusparseGetErrorString` describe returned
statuses. The same operation and storage limits apply.

[The CUDA example](../tests/cusparse.cu) creates a one-based matrix with
an empty row. A CUDA kernel fills the input vector on the same stream
as the multiply. The test checks the resulting vector and the error
returned for an unsupported FP64 request.

```sh
tools/hipcc tests/cusparse.cu -lcusparse -o build/check_cusparse
build/check_cusparse
```
