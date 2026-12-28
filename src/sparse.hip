#include <hipsparse/hipsparse.h>

#include <algorithm>
#include <new>

struct hipsparseSpMatDescr_st {
    unsigned rows, cols, nnz;
    int base;
    int* offsets;
    int* columns;
    float* values;
};

namespace {
struct Context {
    hipStream_t stream = nullptr;
    hipsparsePointerMode_t mode = HIPSPARSE_POINTER_MODE_HOST;
};

struct Vector {
    unsigned size;
    float* values;
};

hipsparseStatus_t status(hipError_t err) {
    switch (err) {
    case hipSuccess: return HIPSPARSE_STATUS_SUCCESS;
    case hipErrorInvalidDevicePointer:
    case hipErrorInvalidResourceHandle:
    case hipErrorInvalidMemcpyDirection:
    case hipErrorInvalidValue: return HIPSPARSE_STATUS_INVALID_VALUE;
    case hipErrorOutOfMemory: return HIPSPARSE_STATUS_ALLOC_FAILED;
    case hipErrorStreamCaptureUnsupported:
    case hipErrorNotSupported: return HIPSPARSE_STATUS_NOT_SUPPORTED;
    default: return HIPSPARSE_STATUS_EXECUTION_FAILED;
    }
}

unsigned groups(unsigned n) { return std::min(65535u, (n + 127u) / 128u); }

// All supported storage consists of 4-byte elements. Validate interior
// pointers against the allocation at execution time so rebinding is safe.
struct Span {
    void* ptr;
    size_t count;

    bool valid() const {
        if (!count) return true;
        void* base;
        size_t size;
        const uintptr_t addr = reinterpret_cast<uintptr_t>(ptr);
        if (addr % 4 || hipMemGetAddressRange(&base, &size, ptr) != hipSuccess) return false;
        const size_t offset = addr - reinterpret_cast<uintptr_t>(base);
        return count <= (size - offset) / 4;
    }

    bool overlaps(Span other) const {
        if (!count || !other.count) return false;
        auto a = reinterpret_cast<uintptr_t>(ptr);
        auto b = reinterpret_cast<uintptr_t>(other.ptr);
        return a <= b ? b - a < count * 4 : a - b < other.count * 4;
    }
};

hipsparseStatus_t check(hipsparseHandle_t h, hipsparseOperation_t op, const void* alpha,
                         hipsparseConstSpMatDescr_t a, const Vector* x, const void* beta,
                         Vector* y, hipDataType compute, hipsparseSpMVAlg_t alg, Span scratch = {}) {
    if (!h) return HIPSPARSE_STATUS_NOT_INITIALIZED;
    if (op != HIPSPARSE_OPERATION_NON_TRANSPOSE || compute != HIP_R_32F ||
        alg != HIPSPARSE_SPMV_ALG_DEFAULT) return HIPSPARSE_STATUS_NOT_SUPPORTED;
    if (!a || !x || !y || !alpha || !beta || x->size != a->cols || y->size != a->rows)
        return HIPSPARSE_STATUS_INVALID_VALUE;
    if (!a->rows) return HIPSPARSE_STATUS_SUCCESS;
    Span out{y->values, y->size};
    if (!out.valid() || !scratch.valid() || out.overlaps(scratch))
        return HIPSPARSE_STATUS_INVALID_VALUE;
    if (static_cast<Context*>(h)->mode == HIPSPARSE_POINTER_MODE_DEVICE) {
        for (const void* coeff : {alpha, beta}) {
            Span scalar{const_cast<void*>(coeff), 1};
            if (!scalar.valid() || scratch.overlaps(scalar)) return HIPSPARSE_STATUS_INVALID_VALUE;
        }
    }
    for (auto input : {Span{a->offsets, size_t(a->rows) + 1}, Span{a->columns, a->nnz},
                       Span{a->values, a->nnz}, Span{x->values, x->size}}) {
        if (!input.valid() || out.overlaps(input) || scratch.overlaps(input))
            return HIPSPARSE_STATUS_INVALID_VALUE;
    }
    return HIPSPARSE_STATUS_SUCCESS;
}

// Preprocessing is optional. Validate the structure in parallel and return
// only a single word to the host, without copying the CSR arrays.
__global__ void validate_csr(const int* offsets, const int* columns, unsigned* errors,
                             unsigned rows, unsigned cols, unsigned nnz, int base) {
    unsigned lane = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned step = gridDim.x * blockDim.x;
    unsigned bad = 0u;
    if (lane == 0u && (offsets[0] != base || offsets[rows] != base + int(nnz))) bad = 1u;
    for (unsigned row = lane; row < rows; row += step)
        if (offsets[row] > offsets[row + 1u]) bad = 1u;
    for (unsigned p = lane; p < nnz; p += step) {
        int col = columns[p];
        if (col < base || unsigned(col) >= cols + unsigned(base)) bad = 1u;
    }
    if (bad != 0u) atomicAdd(&errors[0], 1u);
}

__global__ void scale_output(float* y, unsigned rows, float beta) {
    for (unsigned i = blockIdx.x * blockDim.x + threadIdx.x; i < rows; i += gridDim.x * blockDim.x)
        y[i] = beta == 0.0f ? 0.0f : beta * y[i];
}

// One invocation owns a complete row. Guard indirect accesses even if the
// caller omitted preprocessing or subsequently changed the index arrays.
__global__ void csr_spmv(const int* offsets, const int* columns, const float* values,
                         const float* x, float* y, unsigned rows, unsigned cols, unsigned nnz,
                         int base, float alpha, float beta) {
    for (unsigned row = blockIdx.x * blockDim.x + threadIdx.x; row < rows; row += gridDim.x * blockDim.x) {
        int first = offsets[row];
        int last = offsets[row + 1u];
        if (first >= base && first <= last && last <= int(nnz) + base) {
            float sum = 0.0f;
            for (int p = first - base; p < last - base; ++p) {
                int col = columns[p];
                if (col >= base && unsigned(col) < cols + unsigned(base))
                    sum += values[p] * x[col - base];
            }
            float result = alpha * sum;
            if (beta != 0.0f) result += beta * y[row];
            y[row] = result;
        }
    }
}

// Returning a validation result or reading a device coefficient requires a
// host wait. Reject those paths before enqueuing work into a captured graph.
hipsparseStatus_t require_uncaptured(hipStream_t stream) {
    hipStreamCaptureStatus state;
    auto err = hipStreamIsCapturing(stream, &state);
    if (err != hipSuccess) return status(err);
    return state == hipStreamCaptureStatusNone ? HIPSPARSE_STATUS_SUCCESS
                                               : HIPSPARSE_STATUS_NOT_SUPPORTED;
}

hipsparseStatus_t read_scalar(const Context& ctx, const void* ptr, float& out) {
    if (ctx.mode == HIPSPARSE_POINTER_MODE_HOST) {
        out = *static_cast<const float*>(ptr);
        return HIPSPARSE_STATUS_SUCCESS;
    }
    auto err = hipMemcpyAsync(&out, ptr, sizeof(out), hipMemcpyDeviceToHost, ctx.stream);
    return status(err == hipSuccess ? hipStreamSynchronize(ctx.stream) : err);
}
} // namespace

hipsparseStatus_t hipsparseCreate(hipsparseHandle_t* h) {
    if (!h) return HIPSPARSE_STATUS_INVALID_VALUE;
    *h = new (std::nothrow) Context;
    return *h ? HIPSPARSE_STATUS_SUCCESS : HIPSPARSE_STATUS_ALLOC_FAILED;
}
hipsparseStatus_t hipsparseDestroy(hipsparseHandle_t h) {
    if (!h) return HIPSPARSE_STATUS_NOT_INITIALIZED;
    delete static_cast<Context*>(h);
    return HIPSPARSE_STATUS_SUCCESS;
}
hipsparseStatus_t hipsparseSetStream(hipsparseHandle_t h, hipStream_t stream) {
    if (!h) return HIPSPARSE_STATUS_NOT_INITIALIZED;
    static_cast<Context*>(h)->stream = stream;
    return HIPSPARSE_STATUS_SUCCESS;
}
hipsparseStatus_t hipsparseGetStream(hipsparseHandle_t h, hipStream_t* stream) {
    if (!h) return HIPSPARSE_STATUS_NOT_INITIALIZED;
    if (!stream) return HIPSPARSE_STATUS_INVALID_VALUE;
    *stream = static_cast<Context*>(h)->stream;
    return HIPSPARSE_STATUS_SUCCESS;
}
hipsparseStatus_t hipsparseSetPointerMode(hipsparseHandle_t h, hipsparsePointerMode_t mode) {
    if (!h) return HIPSPARSE_STATUS_NOT_INITIALIZED;
    if (mode != HIPSPARSE_POINTER_MODE_HOST && mode != HIPSPARSE_POINTER_MODE_DEVICE)
        return HIPSPARSE_STATUS_INVALID_VALUE;
    static_cast<Context*>(h)->mode = mode;
    return HIPSPARSE_STATUS_SUCCESS;
}
hipsparseStatus_t hipsparseGetPointerMode(hipsparseHandle_t h, hipsparsePointerMode_t* mode) {
    if (!h) return HIPSPARSE_STATUS_NOT_INITIALIZED;
    if (!mode) return HIPSPARSE_STATUS_INVALID_VALUE;
    *mode = static_cast<Context*>(h)->mode;
    return HIPSPARSE_STATUS_SUCCESS;
}

hipsparseStatus_t hipsparseCreateCsr(hipsparseSpMatDescr_t* mat, int64_t rows, int64_t cols,
                                     int64_t nnz, void* offsets, void* columns, void* values,
                                     hipsparseIndexType_t offsetType, hipsparseIndexType_t columnType,
                                     hipsparseIndexBase_t base, hipDataType type) {
    if (!mat || rows < 0 || cols < 0 || nnz < 0 || (nnz && (!rows || !cols)) ||
        (base != HIPSPARSE_INDEX_BASE_ZERO && base != HIPSPARSE_INDEX_BASE_ONE) ||
        (rows && !offsets) || (nnz && (!columns || !values)))
        return HIPSPARSE_STATUS_INVALID_VALUE;
    if (type != HIP_R_32F || offsetType != HIPSPARSE_INDEX_32I || columnType != HIPSPARSE_INDEX_32I ||
        rows > INT32_MAX || cols > INT32_MAX || nnz > INT32_MAX - int(base))
        return HIPSPARSE_STATUS_NOT_SUPPORTED;
    *mat = new (std::nothrow) hipsparseSpMatDescr_st{
        unsigned(rows), unsigned(cols), unsigned(nnz), int(base), static_cast<int*>(offsets),
        static_cast<int*>(columns), static_cast<float*>(values)};
    return *mat ? HIPSPARSE_STATUS_SUCCESS : HIPSPARSE_STATUS_ALLOC_FAILED;
}
hipsparseStatus_t hipsparseDestroySpMat(hipsparseConstSpMatDescr_t mat) {
    if (!mat) return HIPSPARSE_STATUS_INVALID_VALUE;
    delete mat;
    return HIPSPARSE_STATUS_SUCCESS;
}
hipsparseStatus_t hipsparseSpMatGetSize(hipsparseConstSpMatDescr_t mat, int64_t* rows,
                                        int64_t* cols, int64_t* nnz) {
    if (!mat || !rows || !cols || !nnz) return HIPSPARSE_STATUS_INVALID_VALUE;
    *rows = mat->rows;
    *cols = mat->cols;
    *nnz = mat->nnz;
    return HIPSPARSE_STATUS_SUCCESS;
}
hipsparseStatus_t hipsparseCsrSetPointers(hipsparseSpMatDescr_t mat, void* offsets,
                                          void* columns, void* values) {
    if (!mat || (mat->rows && !offsets) || (mat->nnz && (!columns || !values)))
        return HIPSPARSE_STATUS_INVALID_VALUE;
    mat->offsets = static_cast<int*>(offsets);
    mat->columns = static_cast<int*>(columns);
    mat->values = static_cast<float*>(values);
    return HIPSPARSE_STATUS_SUCCESS;
}
hipsparseStatus_t hipsparseSpMatSetValues(hipsparseSpMatDescr_t mat, void* values) {
    if (!mat) return HIPSPARSE_STATUS_INVALID_VALUE;
    return hipsparseCsrSetPointers(mat, mat->offsets, mat->columns, values);
}
hipsparseStatus_t hipsparseSpMatGetValues(hipsparseSpMatDescr_t mat, void** values) {
    if (!mat || !values) return HIPSPARSE_STATUS_INVALID_VALUE;
    *values = mat->values;
    return HIPSPARSE_STATUS_SUCCESS;
}

hipsparseStatus_t hipsparseCreateDnVec(hipsparseDnVecDescr_t* vec, int64_t size,
                                       void* values, hipDataType type) {
    if (!vec || size < 0 || (size && !values)) return HIPSPARSE_STATUS_INVALID_VALUE;
    if (type != HIP_R_32F || size > INT32_MAX) return HIPSPARSE_STATUS_NOT_SUPPORTED;
    *vec = new (std::nothrow) Vector{unsigned(size), static_cast<float*>(values)};
    return *vec ? HIPSPARSE_STATUS_SUCCESS : HIPSPARSE_STATUS_ALLOC_FAILED;
}
hipsparseStatus_t hipsparseDestroyDnVec(hipsparseConstDnVecDescr_t vec) {
    if (!vec) return HIPSPARSE_STATUS_INVALID_VALUE;
    delete static_cast<const Vector*>(vec);
    return HIPSPARSE_STATUS_SUCCESS;
}
hipsparseStatus_t hipsparseDnVecSetValues(hipsparseDnVecDescr_t vec, void* values) {
    auto v = static_cast<Vector*>(vec);
    if (!v || (v->size && !values)) return HIPSPARSE_STATUS_INVALID_VALUE;
    v->values = static_cast<float*>(values);
    return HIPSPARSE_STATUS_SUCCESS;
}
hipsparseStatus_t hipsparseDnVecGetValues(hipsparseDnVecDescr_t vec, void** values) {
    if (!vec || !values) return HIPSPARSE_STATUS_INVALID_VALUE;
    *values = static_cast<Vector*>(vec)->values;
    return HIPSPARSE_STATUS_SUCCESS;
}

hipsparseStatus_t hipsparseSpMV_bufferSize(
    hipsparseHandle_t handle, hipsparseOperation_t op, const void* alpha,
    hipsparseConstSpMatDescr_t mat, hipsparseConstDnVecDescr_t x, const void* beta,
    hipsparseDnVecDescr_t y, hipDataType compute, hipsparseSpMVAlg_t alg, size_t* bytes) {
    if (!bytes) return HIPSPARSE_STATUS_INVALID_VALUE;
    auto result = check(handle, op, alpha, mat, static_cast<const Vector*>(x), beta,
                        static_cast<Vector*>(y), compute, alg);
    if (result == HIPSPARSE_STATUS_SUCCESS) *bytes = mat->rows ? sizeof(unsigned) : 0;
    return result;
}

hipsparseStatus_t hipsparseSpMV_preprocess(
    hipsparseHandle_t handle, hipsparseOperation_t op, const void* alpha,
    hipsparseConstSpMatDescr_t mat, hipsparseConstDnVecDescr_t x, const void* beta,
    hipsparseDnVecDescr_t y, hipDataType compute, hipsparseSpMVAlg_t alg, void* workspace) {
    auto result = check(handle, op, alpha, mat, static_cast<const Vector*>(x), beta,
                        static_cast<Vector*>(y), compute, alg, {workspace, 1});
    if (result != HIPSPARSE_STATUS_SUCCESS || !mat->rows) return result;
    auto stream = static_cast<Context*>(handle)->stream;
    result = require_uncaptured(stream);
    if (result != HIPSPARSE_STATUS_SUCCESS) return result;
    auto errors = static_cast<unsigned*>(workspace);
    auto err = hipMemsetAsync(errors, 0, sizeof(unsigned), stream);
    if (err != hipSuccess) return status(err);
    unsigned grid = groups(std::max(mat->rows, mat->nnz));
    err = hipLaunchKernelGGL(validate_csr, grid, 128, 0, stream, mat->offsets,
                             mat->nnz ? mat->columns : mat->offsets, errors,
                             mat->rows, mat->cols, mat->nnz, mat->base);
    if (err != hipSuccess) return status(err);
    unsigned count = 0;
    err = hipMemcpyAsync(&count, errors, sizeof(count), hipMemcpyDeviceToHost, stream);
    if (err == hipSuccess) err = hipStreamSynchronize(stream);
    if (err != hipSuccess) return status(err);
    return count ? HIPSPARSE_STATUS_INVALID_VALUE : HIPSPARSE_STATUS_SUCCESS;
}

hipsparseStatus_t hipsparseSpMV(
    hipsparseHandle_t handle, hipsparseOperation_t op, const void* alpha,
    hipsparseConstSpMatDescr_t mat, hipsparseConstDnVecDescr_t x, const void* beta,
    hipsparseDnVecDescr_t y, hipDataType compute, hipsparseSpMVAlg_t alg, void*) {
    auto input = static_cast<const Vector*>(x);
    auto output = static_cast<Vector*>(y);
    auto result = check(handle, op, alpha, mat, input, beta, output, compute, alg);
    if (result != HIPSPARSE_STATUS_SUCCESS || !mat->rows) return result;
    auto& ctx = *static_cast<Context*>(handle);
    if (ctx.mode == HIPSPARSE_POINTER_MODE_DEVICE) {
        result = require_uncaptured(ctx.stream);
        if (result != HIPSPARSE_STATUS_SUCCESS) return result;
    }
    float a, b;
    result = read_scalar(ctx, alpha, a);
    if (result != HIPSPARSE_STATUS_SUCCESS) return result;
    result = read_scalar(ctx, beta, b);
    if (result != HIPSPARSE_STATUS_SUCCESS) return result;
    unsigned grid = groups(mat->rows);
    if (!mat->nnz || a == 0.0f)
        return status(hipLaunchKernelGGL(scale_output, grid, 128, 0, ctx.stream, output->values,
                                         mat->rows, b));
    return status(hipLaunchKernelGGL(csr_spmv, grid, 128, 0, ctx.stream,
                                     mat->offsets, mat->columns, mat->values, input->values,
                                     output->values, mat->rows, mat->cols, mat->nnz, mat->base, a, b));
}
