#include <hipsparse/hipsparse.h>

#include <algorithm>
#include <atomic>
#include <new>

// A v2 SpMV analysis describes the index structure, independent of values.
// Never reuse a completed analysis if a later descriptor reuses its address.
static std::atomic<uint64_t> nextStructure{1};

struct hipsparseSpMatDescr_st {
    unsigned rows, cols, nnz;
    int base;
    int* offsets;
    int* columns;
    float* values;
    uint64_t structure = nextStructure.fetch_add(1, std::memory_order_relaxed);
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

// The dense storage spans include leading-dimension padding between lines.
hipsparseStatus_t checkStorage(const Context& ctx, hipsparseConstSpMatDescr_t a, Span dense,
                               Span out, const void* alpha, const void* beta, Span scratch) {
    if (!out.valid() || !scratch.valid() || out.overlaps(scratch))
        return HIPSPARSE_STATUS_INVALID_VALUE;
    if (ctx.mode == HIPSPARSE_POINTER_MODE_DEVICE) {
        for (const void* coeff : {alpha, beta}) {
            Span scalar{const_cast<void*>(coeff), 1};
            if (!scalar.valid() || scratch.overlaps(scalar)) return HIPSPARSE_STATUS_INVALID_VALUE;
        }
    }
    for (auto input : {Span{a->offsets, size_t(a->rows) + 1}, Span{a->columns, a->nnz},
                       Span{a->values, a->nnz}, dense}) {
        if (!input.valid() || out.overlaps(input) || scratch.overlaps(input))
            return HIPSPARSE_STATUS_INVALID_VALUE;
    }
    return HIPSPARSE_STATUS_SUCCESS;
}

hipsparseStatus_t check(hipsparseHandle_t h, hipsparseOperation_t op, const void* alpha,
                         hipsparseConstSpMatDescr_t a, const Vector* x, const void* beta,
                         Vector* y, hipDataType compute, hipsparseSpMVAlg_t alg, Span scratch = {}) {
    if (!h) return HIPSPARSE_STATUS_NOT_INITIALIZED;
    if (op != HIPSPARSE_OPERATION_NON_TRANSPOSE || compute != HIP_R_32F ||
        alg != HIPSPARSE_SPMV_ALG_DEFAULT) return HIPSPARSE_STATUS_NOT_SUPPORTED;
    if (!a || !x || !y || !alpha || !beta || x->size != a->cols || y->size != a->rows)
        return HIPSPARSE_STATUS_INVALID_VALUE;
    if (!a->rows) return HIPSPARSE_STATUS_SUCCESS;
    return checkStorage(*static_cast<Context*>(h), a, {x->values, x->size}, {y->values, y->size},
                        alpha, beta, scratch);
}

struct Matrix {
    unsigned rows, cols, ld;
    float* values;
    hipsparseOrder_t order;
    unsigned rowStride() const { return order == HIPSPARSE_ORDER_ROW ? ld : 1; }
    unsigned colStride() const { return order == HIPSPARSE_ORDER_ROW ? 1 : ld; }
    unsigned elements() const { return rows * cols; }
    Span span() const {
        size_t count = rows && cols ? size_t(rows - 1) * rowStride() +
                                     size_t(cols - 1) * colStride() + 1 : 0;
        return {values, count};
    }
};

hipsparseStatus_t checkMM(hipsparseHandle_t h, hipsparseOperation_t opA, hipsparseOperation_t opB,
                           const void* alpha, hipsparseConstSpMatDescr_t a, const Matrix* b,
                           const void* beta, Matrix* c, hipDataType compute, hipsparseSpMMAlg_t alg,
                           Span scratch = {}) {
    if (!h) return HIPSPARSE_STATUS_NOT_INITIALIZED;
    if (opA != HIPSPARSE_OPERATION_NON_TRANSPOSE ||
        (opB != HIPSPARSE_OPERATION_NON_TRANSPOSE && opB != HIPSPARSE_OPERATION_TRANSPOSE) ||
        compute != HIP_R_32F || alg != HIPSPARSE_SPMM_ALG_DEFAULT)
        return HIPSPARSE_STATUS_NOT_SUPPORTED;
    const bool trans = opB == HIPSPARSE_OPERATION_TRANSPOSE;
    if (!a || !b || !c || !alpha || !beta || c->rows != a->rows ||
        a->cols != (trans ? b->cols : b->rows) || c->cols != (trans ? b->rows : b->cols))
        return HIPSPARSE_STATUS_INVALID_VALUE;
    if (!c->elements()) return HIPSPARSE_STATUS_SUCCESS;
    return checkStorage(*static_cast<Context*>(h), a, b->span(), c->span(), alpha, beta, scratch);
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

// Eight adjacent lanes read consecutive entries. All lanes of a valid
// team participate in the reduction, including tails and empty rows.
__global__ void csr_spmv_team(const int* offsets, const int* columns, const float* values,
                              const float* x, float* y, unsigned rows, unsigned cols, unsigned nnz,
                              int base, float alpha, float beta) {
    unsigned lane = threadIdx.x & 7u;
    for (unsigned row = (blockIdx.x * blockDim.x + threadIdx.x) / 8u; row < rows;
         row += gridDim.x * (blockDim.x / 8u)) {
        int first = offsets[row];
        int last = offsets[row + 1u];
        if (first >= base && first <= last && last <= int(nnz) + base) {
            float sum = 0.0f;
            for (unsigned p = unsigned(first - base) + lane; p < unsigned(last - base); p += 8u) {
                int col = columns[p];
                if (col >= base && unsigned(col) < cols + unsigned(base))
                    sum += values[p] * x[col - base];
            }
            sum += __shfl_xor(sum, 4u);
            sum += __shfl_xor(sum, 2u);
            sum += __shfl_xor(sum, 1u);
            if (lane == 0u) {
                float result = alpha * sum;
                if (beta != 0.0f) result += beta * y[row];
                y[row] = result;
            }
        }
    }
}

// For narrow outputs, pack multiple rows into a block. Staging a row
// would leave many lanes idle and add two barriers per chunk.
__global__ void csr_spmm_narrow(const int* offsets, const int* columns, const float* values,
                                const float* rhs, float* dst, unsigned total, unsigned width,
                                unsigned inner, unsigned nnz, int base, unsigned br, unsigned bc,
                                unsigned cr, unsigned cc, float alpha, float beta) {
    for (unsigned i = blockIdx.x * blockDim.x + threadIdx.x; i < total; i += gridDim.x * blockDim.x) {
        unsigned row = i / width;
        unsigned col = i % width;
        int first = offsets[row];
        int last = offsets[row + 1u];
        if (first >= base && first <= last && last <= int(nnz) + base) {
            float sum = 0.0f;
            for (int p = first - base; p < last - base; ++p) {
                int k = columns[p];
                if (k >= base && unsigned(k) < inner + unsigned(base))
                    sum += values[p] * rhs[unsigned(k - base) * br + col * bc];
            }
            unsigned pos = row * cr + col * cc;
            float result = alpha * sum;
            if (beta != 0.0f) result += beta * dst[pos];
            dst[pos] = result;
        }
    }
}

// Each block shares a row of CSR entries across two adjacent column
// tiles. Effective strides fold a transpose of B into the addressing.
__global__ void csr_spmm(const int* offsets, const int* columns, const float* values,
                         const float* rhs, float* dst, unsigned jobs, unsigned width,
                         unsigned inner, unsigned nnz, int base, unsigned br, unsigned bc,
                         unsigned cr, unsigned cc, float alpha, float beta) {
    __shared__ unsigned rhsRows[64];
    __shared__ float weights[64];
    unsigned tile = 2u * blockDim.x;
    unsigned tiles = (width + tile - 1u) / tile;
    for (unsigned job = blockIdx.x; job < jobs; job += gridDim.x) {
        unsigned row = job / tiles;
        unsigned col = (job % tiles) * tile + threadIdx.x;
        unsigned next = col + blockDim.x;
        int first = offsets[row];
        int last = offsets[row + 1u];
        if (first >= base && first <= last && last <= int(nnz) + base) {
            float sum = 0.0f;
            float sum2 = 0.0f;
            unsigned end = unsigned(last - base);
            for (unsigned start = unsigned(first - base); start < end; start += blockDim.x) {
                unsigned p = start + threadIdx.x;
                if (p < end) {
                    int k = columns[p];
                    rhsRows[threadIdx.x] = k >= base && unsigned(k) < inner + unsigned(base)
                                               ? unsigned(k - base) * br : ~0u;
                    weights[threadIdx.x] = values[p];
                }
                __syncthreads();
                if (col < width) {
                    for (unsigned j = 0u; j < blockDim.x && start + j < end; ++j) {
                        unsigned offset = rhsRows[j];
                        if (offset != ~0u) {
                            sum += weights[j] * rhs[offset + col * bc];
                            if (next < width) sum2 += weights[j] * rhs[offset + next * bc];
                        }
                    }
                }
                __syncthreads();
            }
            if (col < width) {
                unsigned pos = row * cr + col * cc;
                float result = alpha * sum;
                if (beta != 0.0f) result += beta * dst[pos];
                dst[pos] = result;
            }
            if (next < width) {
                unsigned pos = row * cr + next * cc;
                float result = alpha * sum2;
                if (beta != 0.0f) result += beta * dst[pos];
                dst[pos] = result;
            }
        }
    }
}

__global__ void scale_matrix(float* dst, unsigned total, unsigned width, unsigned cr, unsigned cc,
                             float beta) {
    for (unsigned i = blockIdx.x * blockDim.x + threadIdx.x; i < total; i += gridDim.x * blockDim.x) {
        unsigned pos = (i / width) * cr + (i % width) * cc;
        dst[pos] = beta == 0.0f ? 0.0f : beta * dst[pos];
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

hipsparseStatus_t coefficients(const Context& ctx, const void* alpha, const void* beta,
                               float& a, float& b) {
    hipsparseStatus_t result;
    if (ctx.mode == HIPSPARSE_POINTER_MODE_DEVICE) {
        result = require_uncaptured(ctx.stream);
        if (result != HIPSPARSE_STATUS_SUCCESS) return result;
    }
    result = read_scalar(ctx, alpha, a);
    if (result != HIPSPARSE_STATUS_SUCCESS) return result;
    return read_scalar(ctx, beta, b);
}

hipsparseStatus_t preprocess(hipStream_t stream, hipsparseConstSpMatDescr_t mat, void* workspace) {
    auto result = require_uncaptured(stream);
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
    if (mat->offsets != offsets || mat->columns != columns)
        mat->structure = nextStructure.fetch_add(1, std::memory_order_relaxed);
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
    return preprocess(static_cast<Context*>(handle)->stream, mat, workspace);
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
    float a, b;
    result = coefficients(ctx, alpha, beta, a, b);
    if (result != HIPSPARSE_STATUS_SUCCESS) return result;
    unsigned grid = groups(mat->rows);
    if (!mat->nnz || a == 0.0f)
        return status(hipLaunchKernelGGL(scale_output, grid, 128, 0, ctx.stream, output->values,
                                         mat->rows, b));
    hipDeviceProp_t props{};
    if (hipGetDeviceProperties(&props, 0) == hipSuccess && props.hasShuffle && props.warpSize >= 32) {
        const unsigned blocks = std::min(65535u, (mat->rows + 15u) / 16u);
        return status(hipLaunchKernelGGL(csr_spmv_team, blocks, 128, 0, ctx.stream,
                                         mat->offsets, mat->columns, mat->values, input->values,
                                         output->values, mat->rows, mat->cols, mat->nnz, mat->base, a, b));
    }
    return status(hipLaunchKernelGGL(csr_spmv, grid, 128, 0, ctx.stream,
                                     mat->offsets, mat->columns, mat->values, input->values,
                                     output->values, mat->rows, mat->cols, mat->nnz, mat->base, a, b));
}

hipsparseStatus_t hipsparseCreateDnMat(hipsparseDnMatDescr_t* mat, int64_t rows, int64_t cols,
                                       int64_t ld, void* values, hipDataType type,
                                       hipsparseOrder_t order) {
    if (!mat || rows < 0 || cols < 0 || ld < 0 || (rows && cols && !values) ||
        (order != HIPSPARSE_ORDER_ROW && order != HIPSPARSE_ORDER_COL) ||
        (rows && cols && ld < (order == HIPSPARSE_ORDER_ROW ? cols : rows)))
        return HIPSPARSE_STATUS_INVALID_VALUE;
    if (type != HIP_R_32F || rows > INT32_MAX || cols > INT32_MAX || ld > INT32_MAX)
        return HIPSPARSE_STATUS_NOT_SUPPORTED;
    Matrix desc{unsigned(rows), unsigned(cols), unsigned(ld), static_cast<float*>(values), order};
    if (desc.span().count > INT32_MAX) return HIPSPARSE_STATUS_NOT_SUPPORTED;
    *mat = new (std::nothrow) Matrix(desc);
    return *mat ? HIPSPARSE_STATUS_SUCCESS : HIPSPARSE_STATUS_ALLOC_FAILED;
}

hipsparseStatus_t hipsparseCreateConstDnMat(hipsparseConstDnMatDescr_t* mat, int64_t rows,
                                            int64_t cols, int64_t ld, const void* values,
                                            hipDataType type, hipsparseOrder_t order) {
    if (!mat) return HIPSPARSE_STATUS_INVALID_VALUE;
    hipsparseDnMatDescr_t desc{};
    auto result = hipsparseCreateDnMat(&desc, rows, cols, ld, const_cast<void*>(values), type, order);
    if (result == HIPSPARSE_STATUS_SUCCESS) *mat = desc;
    return result;
}

hipsparseStatus_t hipsparseDestroyDnMat(hipsparseConstDnMatDescr_t mat) {
    if (!mat) return HIPSPARSE_STATUS_INVALID_VALUE;
    delete static_cast<const Matrix*>(mat);
    return HIPSPARSE_STATUS_SUCCESS;
}

hipsparseStatus_t hipsparseConstDnMatGet(hipsparseConstDnMatDescr_t mat, int64_t* rows, int64_t* cols,
                                         int64_t* ld, const void** values, hipDataType* type,
                                         hipsparseOrder_t* order) {
    if (!mat || !rows || !cols || !ld || !values || !type || !order)
        return HIPSPARSE_STATUS_INVALID_VALUE;
    auto desc = static_cast<const Matrix*>(mat);
    *rows = desc->rows;
    *cols = desc->cols;
    *ld = desc->ld;
    *values = desc->values;
    *type = HIP_R_32F;
    *order = desc->order;
    return HIPSPARSE_STATUS_SUCCESS;
}

hipsparseStatus_t hipsparseDnMatGet(hipsparseDnMatDescr_t mat, int64_t* rows, int64_t* cols,
                                    int64_t* ld, void** values, hipDataType* type,
                                    hipsparseOrder_t* order) {
    if (!values) return HIPSPARSE_STATUS_INVALID_VALUE;
    const void* ptr{};
    auto result = hipsparseConstDnMatGet(mat, rows, cols, ld, &ptr, type, order);
    if (result == HIPSPARSE_STATUS_SUCCESS) *values = const_cast<void*>(ptr);
    return result;
}

hipsparseStatus_t hipsparseDnMatGetValues(hipsparseDnMatDescr_t mat, void** values) {
    if (!mat || !values) return HIPSPARSE_STATUS_INVALID_VALUE;
    *values = static_cast<Matrix*>(mat)->values;
    return HIPSPARSE_STATUS_SUCCESS;
}

hipsparseStatus_t hipsparseConstDnMatGetValues(hipsparseConstDnMatDescr_t mat, const void** values) {
    if (!mat || !values) return HIPSPARSE_STATUS_INVALID_VALUE;
    *values = static_cast<const Matrix*>(mat)->values;
    return HIPSPARSE_STATUS_SUCCESS;
}

hipsparseStatus_t hipsparseDnMatSetValues(hipsparseDnMatDescr_t mat, void* values) {
    auto desc = static_cast<Matrix*>(mat);
    if (!desc || (desc->elements() && !values)) return HIPSPARSE_STATUS_INVALID_VALUE;
    desc->values = static_cast<float*>(values);
    return HIPSPARSE_STATUS_SUCCESS;
}

hipsparseStatus_t hipsparseSpMM_bufferSize(
    hipsparseHandle_t handle, hipsparseOperation_t opA, hipsparseOperation_t opB, const void* alpha,
    hipsparseConstSpMatDescr_t matA, hipsparseConstDnMatDescr_t matB, const void* beta,
    hipsparseDnMatDescr_t matC, hipDataType compute, hipsparseSpMMAlg_t alg, size_t* bytes) {
    if (!bytes) return HIPSPARSE_STATUS_INVALID_VALUE;
    auto c = static_cast<Matrix*>(matC);
    auto result = checkMM(handle, opA, opB, alpha, matA, static_cast<const Matrix*>(matB),
                          beta, c, compute, alg);
    if (result == HIPSPARSE_STATUS_SUCCESS) *bytes = c->elements() ? sizeof(unsigned) : 0;
    return result;
}

hipsparseStatus_t hipsparseSpMM_preprocess(
    hipsparseHandle_t handle, hipsparseOperation_t opA, hipsparseOperation_t opB, const void* alpha,
    hipsparseConstSpMatDescr_t matA, hipsparseConstDnMatDescr_t matB, const void* beta,
    hipsparseDnMatDescr_t matC, hipDataType compute, hipsparseSpMMAlg_t alg, void* workspace) {
    auto c = static_cast<Matrix*>(matC);
    auto result = checkMM(handle, opA, opB, alpha, matA, static_cast<const Matrix*>(matB),
                          beta, c, compute, alg, {workspace, 1});
    if (result != HIPSPARSE_STATUS_SUCCESS || !c->elements()) return result;
    return preprocess(static_cast<Context*>(handle)->stream, matA, workspace);
}

hipsparseStatus_t hipsparseSpMM(
    hipsparseHandle_t handle, hipsparseOperation_t opA, hipsparseOperation_t opB, const void* alpha,
    hipsparseConstSpMatDescr_t matA, hipsparseConstDnMatDescr_t matB, const void* beta,
    hipsparseDnMatDescr_t matC, hipDataType compute, hipsparseSpMMAlg_t alg, void*) {
    auto b = static_cast<const Matrix*>(matB);
    auto c = static_cast<Matrix*>(matC);
    auto result = checkMM(handle, opA, opB, alpha, matA, b, beta, c, compute, alg);
    if (result != HIPSPARSE_STATUS_SUCCESS || !c->elements()) return result;
    auto& ctx = *static_cast<Context*>(handle);
    float scaleA, scaleC;
    result = coefficients(ctx, alpha, beta, scaleA, scaleC);
    if (result != HIPSPARSE_STATUS_SUCCESS) return result;
    const unsigned grid = groups(c->elements());
    if (!matA->nnz || scaleA == 0.0f)
        return status(hipLaunchKernelGGL(scale_matrix, grid, 128, 0, ctx.stream, c->values,
                                         c->elements(), c->cols, c->rowStride(), c->colStride(), scaleC));
    const bool trans = opB == HIPSPARSE_OPERATION_TRANSPOSE;
    const unsigned br = trans ? b->colStride() : b->rowStride();
    const unsigned bc = trans ? b->rowStride() : b->colStride();
    if (c->cols <= 64)
        return status(hipLaunchKernelGGL(csr_spmm_narrow, grid, 128, 0, ctx.stream,
                                         matA->offsets, matA->columns, matA->values, b->values, c->values,
                                         c->elements(), c->cols, matA->cols, matA->nnz, matA->base,
                                         br, bc, c->rowStride(), c->colStride(), scaleA, scaleC));
    constexpr unsigned threads = 64;
    const unsigned tiles = (c->cols + 2 * threads - 1) / (2 * threads);
    const unsigned jobs = c->rows * tiles;
    return status(hipLaunchKernelGGL(csr_spmm, std::min(65535u, jobs), threads, 0, ctx.stream,
                                     matA->offsets, matA->columns, matA->values, b->values, c->values,
                                     jobs, c->cols, matA->cols, matA->nnz, matA->base,
                                     br, bc, c->rowStride(), c->colStride(), scaleA, scaleC));
}

// Workspace queries have no coefficient arguments. Validate shape without
// dereferencing device-mode scalars or synchronizing the selected stream.
extern "C" uint64_t auroraSpmvStructure(hipsparseConstSpMatDescr_t mat,
                                        hipsparseConstDnVecDescr_t x,
                                        hipsparseConstDnVecDescr_t y) {
    if (!mat || !x || !y || static_cast<const Vector*>(x)->size != mat->cols ||
        static_cast<const Vector*>(y)->size != mat->rows) return 0;
    return mat->structure;
}

namespace {
hipsparseStatus_t checkSDDMM(hipsparseHandle_t h, hipsparseOperation_t opA, hipsparseOperation_t opB,
                              const void* alpha, const Matrix* a, const Matrix* b, const void* beta,
                              hipsparseSpMatDescr_t c, hipDataType compute, hipsparseSDDMMAlg_t alg,
                              Span scratch = {}) {
    if (!h) return HIPSPARSE_STATUS_NOT_INITIALIZED;
    const bool ta = opA == HIPSPARSE_OPERATION_TRANSPOSE;
    const bool tb = opB == HIPSPARSE_OPERATION_TRANSPOSE;
    if ((!ta && opA != HIPSPARSE_OPERATION_NON_TRANSPOSE) ||
        (!tb && opB != HIPSPARSE_OPERATION_NON_TRANSPOSE) ||
        compute != HIP_R_32F || alg != HIPSPARSE_SDDMM_ALG_DEFAULT)
        return HIPSPARSE_STATUS_NOT_SUPPORTED;
    if (!a || !b || !c || !alpha || !beta || (ta ? a->cols : a->rows) != c->rows ||
        (tb ? b->rows : b->cols) != c->cols || (ta ? a->rows : a->cols) != (tb ? b->cols : b->rows))
        return HIPSPARSE_STATUS_INVALID_VALUE;
    if (!c->rows) return HIPSPARSE_STATUS_SUCCESS;
    Span out{c->values, c->nnz};
    if (!out.valid() || !scratch.valid() || out.overlaps(scratch))
        return HIPSPARSE_STATUS_INVALID_VALUE;
    const bool device = static_cast<Context*>(h)->mode == HIPSPARSE_POINTER_MODE_DEVICE;
    for (auto input : {a->span(), b->span(), Span{c->offsets, size_t(c->rows) + 1},
                       Span{c->columns, c->nnz}, Span{const_cast<void*>(alpha), size_t(device)},
                       Span{const_cast<void*>(beta), size_t(device)}}) {
        if (!input.valid() || out.overlaps(input) || scratch.overlaps(input))
            return HIPSPARSE_STATUS_INVALID_VALUE;
    }
    return HIPSPARSE_STATUS_SUCCESS;
}

// Search the row ends for each stored slot. Repeated offsets skip empty rows,
// and duplicate columns still have distinct writers and independent beta terms.
__global__ void csr_sddmm(const int* offsets, const int* columns, float* values,
                          const float* lhs, const float* rhs, unsigned rows, unsigned cols,
                          unsigned nnz, int base, unsigned inner, unsigned ar, unsigned ac,
                          unsigned br, unsigned bc, float alpha, float beta) {
    for (unsigned p = blockIdx.x * blockDim.x + threadIdx.x; p < nnz; p += gridDim.x * blockDim.x) {
        unsigned lo = 0u;
        unsigned hi = rows;
        int slot = int(p) + base;
        while (lo < hi) {
            unsigned mid = lo + (hi - lo) / 2u;
            if (offsets[mid + 1u] <= slot) lo = mid + 1u;
            else hi = mid;
        }
        int index = columns[p];
        if (lo < rows && offsets[lo] <= slot && index >= base && unsigned(index) < cols + unsigned(base)) {
            unsigned col = unsigned(index - base);
            float sum = 0.0f;
            for (unsigned k = 0u; k < inner; ++k)
                sum += lhs[lo * ar + k * ac] * rhs[k * br + col * bc];
            float result = alpha * sum;
            if (beta != 0.0f) result += beta * values[p];
            values[p] = result;
        }
    }
}
} // namespace

hipsparseStatus_t hipsparseSDDMM_bufferSize(
    hipsparseHandle_t handle, hipsparseOperation_t opA, hipsparseOperation_t opB, const void* alpha,
    hipsparseConstDnMatDescr_t matA, hipsparseConstDnMatDescr_t matB, const void* beta,
    hipsparseSpMatDescr_t matC, hipDataType compute, hipsparseSDDMMAlg_t alg, size_t* bytes) {
    if (!bytes) return HIPSPARSE_STATUS_INVALID_VALUE;
    auto result = checkSDDMM(handle, opA, opB, alpha, static_cast<const Matrix*>(matA),
                             static_cast<const Matrix*>(matB), beta, matC, compute, alg);
    if (result == HIPSPARSE_STATUS_SUCCESS) *bytes = matC->rows ? sizeof(unsigned) : 0;
    return result;
}

hipsparseStatus_t hipsparseSDDMM_preprocess(
    hipsparseHandle_t handle, hipsparseOperation_t opA, hipsparseOperation_t opB, const void* alpha,
    hipsparseConstDnMatDescr_t matA, hipsparseConstDnMatDescr_t matB, const void* beta,
    hipsparseSpMatDescr_t matC, hipDataType compute, hipsparseSDDMMAlg_t alg, void* workspace) {
    auto result = checkSDDMM(handle, opA, opB, alpha, static_cast<const Matrix*>(matA),
                             static_cast<const Matrix*>(matB), beta, matC, compute, alg, {workspace, 1});
    if (result != HIPSPARSE_STATUS_SUCCESS || !matC->rows) return result;
    return preprocess(static_cast<Context*>(handle)->stream, matC, workspace);
}

hipsparseStatus_t hipsparseSDDMM(
    hipsparseHandle_t handle, hipsparseOperation_t opA, hipsparseOperation_t opB, const void* alpha,
    hipsparseConstDnMatDescr_t matA, hipsparseConstDnMatDescr_t matB, const void* beta,
    hipsparseSpMatDescr_t matC, hipDataType compute, hipsparseSDDMMAlg_t alg, void*) {
    auto a = static_cast<const Matrix*>(matA);
    auto b = static_cast<const Matrix*>(matB);
    auto result = checkSDDMM(handle, opA, opB, alpha, a, b, beta, matC, compute, alg);
    if (result != HIPSPARSE_STATUS_SUCCESS || !matC->nnz) return result;
    auto& ctx = *static_cast<Context*>(handle);
    float scale, bias;
    result = coefficients(ctx, alpha, beta, scale, bias);
    if (result != HIPSPARSE_STATUS_SUCCESS) return result;
    const bool ta = opA == HIPSPARSE_OPERATION_TRANSPOSE;
    const bool tb = opB == HIPSPARSE_OPERATION_TRANSPOSE;
    const unsigned inner = ta ? a->rows : a->cols;
    const unsigned grid = groups(matC->nnz);
    if (!inner || scale == 0.0f)
        return status(hipLaunchKernelGGL(scale_output, grid, 128, 0, ctx.stream,
                                         matC->values, matC->nnz, bias));
    return status(hipLaunchKernelGGL(csr_sddmm, grid, 128, 0, ctx.stream,
                                     matC->offsets, matC->columns, matC->values, a->values, b->values,
                                     matC->rows, matC->cols, matC->nnz, matC->base, inner,
                                     ta ? a->colStride() : a->rowStride(),
                                     ta ? a->rowStride() : a->colStride(),
                                     tb ? b->colStride() : b->rowStride(),
                                     tb ? b->rowStride() : b->colStride(), scale, bias));
}
