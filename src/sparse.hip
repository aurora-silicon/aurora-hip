#include <rocsparse/rocsparse.h>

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
    // SpGEMM binds the input structures, but C may rebind all three arrays.
    uint64_t product = 0, left = 0, right = 0;
    int* prefix = nullptr;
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

// A logical warp loads consecutive CSR entries once, then broadcasts them
// in storage order. Keep two accumulators for the second half of widths
// 33..64. All lanes participate in the shuffles, including column tails.
template <unsigned Team>
__global__ void csr_spmm_warp(const int* offsets, const int* columns, const float* values,
                              const float* rhs, float* dst, unsigned rows, unsigned width,
                              unsigned inner, unsigned nnz, int base, unsigned br, unsigned bc,
                              unsigned cr, unsigned cc, float alpha, float beta) {
    unsigned lane = threadIdx.x & (Team - 1u);
    for (unsigned row = (blockIdx.x * blockDim.x + threadIdx.x) / Team; row < rows;
         row += gridDim.x * (blockDim.x / Team)) {
        int first = offsets[row];
        int last = offsets[row + 1u];
        if (first >= base && first <= last && last <= int(nnz) + base) {
            float sum = 0.0f;
            float sum2 = 0.0f;
            unsigned end = unsigned(last - base);
            for (unsigned start = unsigned(first - base); start < end; start += Team) {
                unsigned p = start + lane;
                unsigned offset = ~0u;
                float weight = 0.0f;
                if (p < end) {
                    int k = columns[p];
                    if (k >= base && unsigned(k) < inner + unsigned(base))
                        offset = unsigned(k - base) * br;
                    weight = values[p];
                }
                // Independent RHS loads can overlap for complete groups of four.
                unsigned j = 0u;
                for (; j < Team && start + j + 3u < end; j += 4u) {
                    for (unsigned t = 0u; t < 4u; ++t) {
                        unsigned src = __shfl(offset, j + t, Team);
                        float val = __shfl(weight, j + t, Team);
                        if (src != ~0u && lane < width) {
                            sum += val * rhs[src + lane * bc];
                            if (lane + Team < width) sum2 += val * rhs[src + (lane + Team) * bc];
                        }
                    }
                }
                for (; j < Team && start + j < end; ++j) {
                    unsigned src = __shfl(offset, j, Team);
                    float val = __shfl(weight, j, Team);
                    if (src != ~0u && lane < width) {
                        sum += val * rhs[src + lane * bc];
                        if (lane + Team < width) sum2 += val * rhs[src + (lane + Team) * bc];
                    }
                }
            }
            if (lane < width) {
                unsigned pos = row * cr + lane * cc;
                dst[pos] = alpha * sum + (beta == 0.0f ? 0.0f : beta * dst[pos]);
            }
            if (lane + Team < width) {
                unsigned pos = row * cr + (lane + Team) * cc;
                dst[pos] = alpha * sum2 + (beta == 0.0f ? 0.0f : beta * dst[pos]);
            }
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
        // A new SpGEMM output can defer all three allocations until nnz is known.
        (rows && !offsets && (nnz || columns || values)) || (nnz && (!columns || !values)))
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
    if (c->cols >= 8 && c->cols <= 64) {
        hipDeviceProp_t props{};
        if (hipGetDeviceProperties(&props, 0) == hipSuccess && props.hasShuffle && props.warpSize >= 32) {
            // Use the smallest logical warp that covers a row up to 32 columns.
            const unsigned team = c->cols == 8 ? 8 : c->cols <= 16 ? 16 : 32;
            const unsigned perBlock = 128 / team;
            const unsigned blocks = std::min(65535u, (c->rows + perBlock - 1) / perBlock);
            if (team == 8)
                return status(hipLaunchKernelGGL(csr_spmm_warp<8>, blocks, 128, 0, ctx.stream,
                    matA->offsets, matA->columns, matA->values, b->values, c->values,
                    c->rows, c->cols, matA->cols, matA->nnz, matA->base, br, bc,
                    c->rowStride(), c->colStride(), scaleA, scaleC));
            if (team == 16)
                return status(hipLaunchKernelGGL(csr_spmm_warp<16>, blocks, 128, 0, ctx.stream,
                    matA->offsets, matA->columns, matA->values, b->values, c->values,
                    c->rows, c->cols, matA->cols, matA->nnz, matA->base, br, bc,
                    c->rowStride(), c->colStride(), scaleA, scaleC));
            return status(hipLaunchKernelGGL(csr_spmm_warp<32>, blocks, 128, 0, ctx.stream,
                    matA->offsets, matA->columns, matA->values, b->values, c->values,
                    c->rows, c->cols, matA->cols, matA->nnz, matA->base, br, bc,
                    c->rowStride(), c->colStride(), scaleA, scaleC));
        }
    }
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

struct hipsparseMatDescr_st {
    hipsparseIndexBase_t base = HIPSPARSE_INDEX_BASE_ZERO;
    hipsparseMatrixType_t type = HIPSPARSE_MATRIX_TYPE_GENERAL;
};

hipsparseStatus_t hipsparseCreateMatDescr(hipsparseMatDescr_t* descr) {
    if (!descr) return HIPSPARSE_STATUS_INVALID_VALUE;
    *descr = new (std::nothrow) hipsparseMatDescr_st;
    return *descr ? HIPSPARSE_STATUS_SUCCESS : HIPSPARSE_STATUS_ALLOC_FAILED;
}
hipsparseStatus_t hipsparseDestroyMatDescr(hipsparseMatDescr_t descr) {
    if (!descr) return HIPSPARSE_STATUS_INVALID_VALUE;
    delete descr;
    return HIPSPARSE_STATUS_SUCCESS;
}
hipsparseStatus_t hipsparseSetMatIndexBase(hipsparseMatDescr_t descr, hipsparseIndexBase_t base) {
    if (!descr || (base != HIPSPARSE_INDEX_BASE_ZERO && base != HIPSPARSE_INDEX_BASE_ONE))
        return HIPSPARSE_STATUS_INVALID_VALUE;
    descr->base = base;
    return HIPSPARSE_STATUS_SUCCESS;
}
hipsparseIndexBase_t hipsparseGetMatIndexBase(hipsparseMatDescr_t descr) {
    return descr ? descr->base : HIPSPARSE_INDEX_BASE_ZERO;
}
hipsparseStatus_t hipsparseSetMatType(hipsparseMatDescr_t descr, hipsparseMatrixType_t type) {
    if (!descr || type < HIPSPARSE_MATRIX_TYPE_GENERAL || type > HIPSPARSE_MATRIX_TYPE_TRIANGULAR)
        return HIPSPARSE_STATUS_INVALID_VALUE;
    descr->type = type;
    return HIPSPARSE_STATUS_SUCCESS;
}
hipsparseMatrixType_t hipsparseGetMatType(hipsparseMatDescr_t descr) {
    return descr ? descr->type : HIPSPARSE_MATRIX_TYPE_GENERAL;
}

namespace {
// A logical warp handles a block row. Each group of 32 / dim lanes
// reduces one scalar row across both block columns and in-block columns.
__global__ void bsr_spmv(const int* offsets, const int* columns, const float* values,
                         const float* x, float* y, unsigned mb, unsigned nb, unsigned nnzb,
                         unsigned dim, unsigned rs, unsigned cs, int base, float alpha, float beta) {
    unsigned team = 32u / dim;
    unsigned lane = threadIdx.x & (team - 1u);
    unsigned r = (threadIdx.x & 31u) / team;
    for (unsigned row = (blockIdx.x * blockDim.x + threadIdx.x) / 32u; row < mb;
         row += gridDim.x * (blockDim.x / 32u)) {
        int first = offsets[row];
        int last = offsets[row + 1u];
        float sum = 0.0f;
        if (first >= base && first <= last && last <= int(nnzb) + base) {
            for (unsigned i = unsigned(first - base) * dim + lane;
                 i < unsigned(last - base) * dim; i += team) {
                unsigned p = i / dim;
                unsigned c = i % dim;
                int k = columns[p];
                if (k >= base && unsigned(k) < nb + unsigned(base))
                    sum += values[p * dim * dim + r * rs + c * cs] * x[unsigned(k - base) * dim + c];
            }
        }
        for (unsigned step = team / 2u; step != 0u; step >>= 1u)
            sum += __shfl_xor(sum, step, 32);
        if (lane == 0u) {
            unsigned pos = row * dim + r;
            y[pos] = alpha * sum + (beta == 0.0f ? 0.0f : beta * y[pos]);
        }
    }
}
} // namespace

hipsparseStatus_t hipsparseSbsrmv(
    hipsparseHandle_t h, hipsparseDirection_t dir, hipsparseOperation_t op, int mb, int nb, int nnzb,
    const float* alpha, hipsparseMatDescr_t descr, const float* values, const int* offsets,
    const int* columns, int dim, const float* x, const float* beta, float* y) {
    if (!h) return HIPSPARSE_STATUS_NOT_INITIALIZED;
    if (!descr || !alpha || !beta || mb < 0 || nb < 0 || nnzb < 0 || dim <= 0 ||
        (nnzb && (!mb || !nb)) || (dir != HIPSPARSE_DIRECTION_ROW && dir != HIPSPARSE_DIRECTION_COLUMN))
        return HIPSPARSE_STATUS_INVALID_VALUE;
    if (op != HIPSPARSE_OPERATION_NON_TRANSPOSE || descr->type != HIPSPARSE_MATRIX_TYPE_GENERAL ||
        (dim != 2 && dim != 4 && dim != 8) || std::max(mb, nb) > INT32_MAX / dim ||
        nnzb > INT32_MAX / (dim * dim))
        return HIPSPARSE_STATUS_NOT_SUPPORTED;
    if (!mb) return HIPSPARSE_STATUS_SUCCESS;
    auto& ctx = *static_cast<Context*>(h);
    const bool device = ctx.mode == HIPSPARSE_POINTER_MODE_DEVICE;
    Span out{y, size_t(mb) * dim};
    if (!out.valid()) return HIPSPARSE_STATUS_INVALID_VALUE;
    for (Span s : {Span{const_cast<int*>(offsets), size_t(mb) + 1},
                   Span{const_cast<int*>(columns), size_t(nnzb)},
                   Span{const_cast<float*>(values), size_t(nnzb) * dim * dim},
                   Span{const_cast<float*>(x), nnzb ? size_t(nb) * dim : 0},
                   Span{const_cast<float*>(alpha), size_t(device)},
                   Span{const_cast<float*>(beta), size_t(device)}})
        if (!s.valid() || out.overlaps(s)) return HIPSPARSE_STATUS_INVALID_VALUE;
    float a, b;
    auto result = coefficients(ctx, alpha, beta, a, b);
    if (result != HIPSPARSE_STATUS_SUCCESS) return result;
    if (!nnzb || a == 0.0f)
        return status(hipLaunchKernelGGL(scale_output, groups(mb * dim), 128, 0, ctx.stream,
                                         y, mb * dim, b));
    const bool row = dir == HIPSPARSE_DIRECTION_ROW;
    const unsigned grid = std::min(65535u, (unsigned(mb) + 3u) / 4u);
    return status(hipLaunchKernelGGL(bsr_spmv, grid, 128, 0, ctx.stream, offsets, columns, values,
                                     x, y, mb, nb, nnzb, dim, row ? dim : 1, row ? 1 : dim,
                                     descr->base, a, b));
}

namespace {
// One block visits the nonempty 1024-column tiles of a row in order.
// Four teams traverse four contributing B rows at once. Repeated or
// unsorted indices share a bit and a sum, including sums that cancel.
// The first pass only counts bits. The second emits them at scanned
// offsets, with no device allocations or host readback during replay.
template <unsigned Pass>
__global__ void csr_product(const int* ar, const int* ac, const float* av,
                            const int* br, const int* bc, const float* bv,
                            int* offsets, int* columns, float* values,
                            unsigned m, unsigned k, unsigned n, unsigned na, unsigned nb,
                            unsigned nc, int ab, int bb, int cb, float alpha,
                            unsigned writeCols, unsigned writeVals) {
    __shared__ unsigned bits[32];
    __shared__ unsigned nextTile[1];
    __shared__ float sums[1024];
    unsigned lane = threadIdx.x;
    for (unsigned row = blockIdx.x; row < m; row += gridDim.x) {
        int first = ar[row];
        int last = ar[row + 1u];
        unsigned pos = 0u;
        unsigned limit = 0u;
        if (Pass == 2u) {
            pos = unsigned(offsets[row]) - unsigned(cb);
            limit = unsigned(offsets[row + 1u]) - unsigned(cb);
            if (pos > limit || limit > nc) return;
        }
        for (unsigned tile = 0u; tile < n;) {
            bits[lane] = 0u;
            if (lane == 0u) nextTile[0] = n;
            if (Pass == 2u && writeVals != 0u) {
                for (unsigned i = lane; i < 1024u && tile + i < n; i += 32u)
                    sums[i] = 0.0f;
            }
            __syncthreads();
            unsigned next = n;
            if (first >= ab && last <= int(na) + ab && first < last) {
                for (unsigned p = unsigned(first - ab) + lane / 8u;
                     p < unsigned(last - ab); p += 4u) {
                    unsigned r = unsigned(ac[p]) - unsigned(ab);
                    if (r < k) {
                        int lo = br[r];
                        int hi = br[r + 1u];
                        if (lo >= bb && hi <= int(nb) + bb && lo < hi) {
                            for (unsigned q = unsigned(lo - bb) + (lane & 7u);
                                 q < unsigned(hi - bb); q += 8u) {
                                unsigned col = unsigned(bc[q]) - unsigned(bb);
                                unsigned local = col - tile;
                                if (local < 1024u && col < n) {
                                    atomicOr(&bits[local >> 5u], 1u << (local & 31u));
                                    if (Pass == 2u && writeVals != 0u)
                                        atomicAdd(&sums[local], av[p] * bv[q]);
                                } else if (col >= tile + 1024u && col < next) {
                                    next = col;
                                }
                            }
                        }
                    }
                }
            }
            if (next < n) atomicMin(&nextTile[0], next);
            __syncthreads();
            unsigned word = bits[lane];
            unsigned count = __popc(word);
            unsigned prefix = count;
            for (unsigned delta = 1u; delta < 32u; delta <<= 1u) {
                unsigned left = __shfl_up(prefix, delta, 32);
                if (lane >= delta) prefix += left;
            }
            if (Pass == 2u) {
                unsigned slot = pos + prefix - count;
                while (word != 0u && slot < limit) {
                    unsigned i = lane * 32u + unsigned(__ffs(word) - 1);
                    if (writeCols != 0u) columns[slot] = int(tile + i) + cb;
                    if (writeVals != 0u) values[slot] = alpha == 0.0f ? 0.0f : alpha * sums[i];
                    word &= word - 1u;
                    ++slot;
                }
            }
            pos += __shfl(prefix, 31u, 32);
            tile = nextTile[0];
            __syncthreads();
        }
        if (Pass == 1u && lane == 0u) offsets[row + 1u] = int(pos);
    }
}

// Saturation makes an unrepresentable 32-bit final offset observable
// in the same readback that reports nnz. All inputs are at most 2^31.
__device__ unsigned offset_sum(unsigned a, unsigned b) {
    return b > 2147483648u - a ? 2147483648u : a + b;
}

__global__ void product_scan(int* counts, unsigned rows, unsigned base, unsigned empty) {
    __shared__ unsigned totals[4];
    unsigned lane = threadIdx.x & 31u;
    unsigned warp = threadIdx.x / 32u;
    unsigned carry = base;
    if (threadIdx.x == 0u) counts[0] = int(base);
    for (unsigned tile = 0u; tile < rows; tile += 128u) {
        unsigned row = tile + threadIdx.x;
        unsigned sum = row < rows && empty == 0u ? unsigned(counts[row + 1u]) : 0u;
        for (unsigned d = 1u; d < 32u; d <<= 1u) {
            unsigned left = __shfl_up(sum, d, 32);
            if (lane >= d) sum = offset_sum(sum, left);
        }
        if (lane == 31u) totals[warp] = sum;
        __syncthreads();
        for (unsigned w = 0u; w < 4u; ++w) {
            if (w == warp && row < rows)
                counts[row + 1u] = int(offset_sum(carry, sum));
            carry = offset_sum(carry, totals[w]);
        }
        __syncthreads();
    }
}
} // namespace

struct hipsparseSpGEMMDescr_st {
    uint64_t product = 0;
};

hipsparseStatus_t hipsparseSpGEMM_createDescr(hipsparseSpGEMMDescr_t* descr) {
    if (!descr) return HIPSPARSE_STATUS_INVALID_VALUE;
    *descr = new (std::nothrow) hipsparseSpGEMMDescr_st;
    return *descr ? HIPSPARSE_STATUS_SUCCESS : HIPSPARSE_STATUS_ALLOC_FAILED;
}
hipsparseStatus_t hipsparseSpGEMM_destroyDescr(hipsparseSpGEMMDescr_t descr) {
    if (!descr) return HIPSPARSE_STATUS_INVALID_VALUE;
    delete descr;
    return HIPSPARSE_STATUS_SUCCESS;
}

namespace {
enum class ProductStage { Estimate, Count, Materialize, Columns, Values };

hipsparseStatus_t product(hipsparseHandle_t h, const void* alpha, hipsparseConstSpMatDescr_t a,
                          hipsparseConstSpMatDescr_t b, const void* beta, hipsparseSpMatDescr_t c,
                          ProductStage stage, size_t* bytes, void* workspace) {
    if (!h) return HIPSPARSE_STATUS_NOT_INITIALIZED;
    if (!alpha || !a || !b || !c || a == c || b == c || a->cols != b->rows ||
        c->rows != a->rows || c->cols != b->cols)
        return HIPSPARSE_STATUS_INVALID_VALUE;
    const bool estimate = stage == ProductStage::Estimate;
    const bool count = stage == ProductStage::Count;
    const bool emit = !estimate && !count;
    const size_t length = size_t(c->rows) + 1;
    const size_t need = (estimate ? 1 : length) * sizeof(int);
    if (!workspace) {
        if (emit || !bytes) return HIPSPARSE_STATUS_INVALID_VALUE;
        *bytes = need;
        return HIPSPARSE_STATUS_SUCCESS;
    }
    if (bytes && *bytes < need) return HIPSPARSE_STATUS_INSUFFICIENT_RESOURCES;
    if (emit && (!c->product || c->left != a->structure || c->right != b->structure ||
                 c->prefix != workspace))
        return HIPSPARSE_STATUS_INVALID_VALUE;
    auto& ctx = *static_cast<Context*>(h);
    const bool device = ctx.mode == HIPSPARSE_POINTER_MODE_DEVICE;
    const Span outputs[] = {{workspace, need / sizeof(int)},
                            {c->offsets, c->offsets || (emit && c->rows) ? length : 0},
                            {c->columns, emit ? c->nnz : 0},
                            {c->values, emit ? c->nnz : 0}};
    for (const auto& out : outputs) {
        if (!out.valid()) return HIPSPARSE_STATUS_INVALID_VALUE;
        for (const auto& other : outputs)
            if (&other != &out && out.overlaps(other)) return HIPSPARSE_STATUS_INVALID_VALUE;
    }
    for (Span input : {Span{a->offsets, a->rows ? size_t(a->rows) + 1 : 0},
                       Span{a->columns, a->nnz}, Span{a->values, a->nnz},
                       Span{b->offsets, b->rows ? size_t(b->rows) + 1 : 0},
                       Span{b->columns, b->nnz}, Span{b->values, b->nnz},
                       Span{const_cast<void*>(alpha), size_t(device)},
                       Span{const_cast<void*>(beta), size_t(device && beta)}}) {
        if (!input.valid()) return HIPSPARSE_STATUS_INVALID_VALUE;
        for (auto out : outputs)
            if (out.overlaps(input)) return HIPSPARSE_STATUS_INVALID_VALUE;
    }
    if (!emit || device) {
        auto result = require_uncaptured(ctx.stream);
        if (result != HIPSPARSE_STATUS_SUCCESS) return result;
    }
    float scale, bias = 0;
    auto result = read_scalar(ctx, alpha, scale);
    if (result != HIPSPARSE_STATUS_SUCCESS) return result;
    if (beta) {
        result = read_scalar(ctx, beta, bias);
        if (result != HIPSPARSE_STATUS_SUCCESS) return result;
        if (bias != 0.0f) return HIPSPARSE_STATUS_NOT_SUPPORTED;
    }
    if (estimate) {
        for (auto mat : {a, b}) {
            if (!mat->rows) continue;
            result = preprocess(ctx.stream, mat, workspace);
            if (result != HIPSPARSE_STATUS_SUCCESS) return result;
        }
        return HIPSPARSE_STATUS_SUCCESS;
    }
    auto prefix = static_cast<int*>(workspace);
    const unsigned grid = std::min(65535u, c->rows);
    if (count) {
        c->product = 0;
        const bool empty = !a->nnz || !b->nnz;
        if (!empty) {
            // Unused output bindings need valid device addresses even though
            // the count specialization never accesses them.
            auto err = hipLaunchKernelGGL(csr_product<1>, grid, 32, 0, ctx.stream,
                a->offsets, a->columns, a->values, b->offsets, b->columns, b->values,
                prefix, prefix, a->values, a->rows, a->cols, b->cols, a->nnz, b->nnz, 0,
                a->base, b->base, c->base, scale, 0, 0);
            if (err != hipSuccess) return status(err);
        }
        auto err = hipLaunchKernelGGL(product_scan, 1, 128, 0, ctx.stream, prefix, c->rows,
                                      c->base, empty);
        if (err != hipSuccess) return status(err);
        if (c->offsets) {
            err = hipMemcpyAsync(c->offsets, prefix, need, hipMemcpyDeviceToDevice, ctx.stream);
            if (err != hipSuccess) return status(err);
        }
        int end;
        err = hipMemcpyAsync(&end, prefix + c->rows, sizeof(end), hipMemcpyDeviceToHost, ctx.stream);
        if (err == hipSuccess) err = hipStreamSynchronize(ctx.stream);
        if (err != hipSuccess) return status(err);
        if (end < c->base) return HIPSPARSE_STATUS_NOT_SUPPORTED;
        c->nnz = unsigned(end - c->base);
        c->left = a->structure;
        c->right = b->structure;
        c->prefix = prefix;
        c->product = c->structure = nextStructure.fetch_add(1, std::memory_order_relaxed);
        return HIPSPARSE_STATUS_SUCCESS;
    }
    if (c->offsets) {
        auto err = hipMemcpyAsync(c->offsets, prefix, need, hipMemcpyDeviceToDevice, ctx.stream);
        if (err != hipSuccess) return status(err);
    }
    if (!c->nnz) return HIPSPARSE_STATUS_SUCCESS;
    return status(hipLaunchKernelGGL(csr_product<2>, grid, 32, 0, ctx.stream,
        a->offsets, a->columns, a->values, b->offsets, b->columns, b->values,
        prefix, c->columns, c->values, a->rows, a->cols, b->cols, a->nnz, b->nnz, c->nnz,
        a->base, b->base, c->base, scale, stage != ProductStage::Values,
        stage != ProductStage::Columns));
}

hipsparseStatus_t hipProduct(
    hipsparseHandle_t h, hipsparseOperation_t opA, hipsparseOperation_t opB, const void* alpha,
    hipsparseConstSpMatDescr_t a, hipsparseConstSpMatDescr_t b, const void* beta,
    hipsparseSpMatDescr_t c, hipDataType compute, hipsparseSpGEMMAlg_t alg,
    hipsparseSpGEMMDescr_t descr, ProductStage stage, size_t* bytes, void* workspace) {
    if (!h) return HIPSPARSE_STATUS_NOT_INITIALIZED;
    if (opA != HIPSPARSE_OPERATION_NON_TRANSPOSE || opB != HIPSPARSE_OPERATION_NON_TRANSPOSE ||
        compute != HIP_R_32F || alg != HIPSPARSE_SPGEMM_DEFAULT)
        return HIPSPARSE_STATUS_NOT_SUPPORTED;
    if (!descr || !beta || !c) return HIPSPARSE_STATUS_INVALID_VALUE;
    if (stage == ProductStage::Materialize) {
        if (!descr->product || descr->product != c->product) return HIPSPARSE_STATUS_INVALID_VALUE;
        workspace = c->prefix;
    } else if (!bytes) return HIPSPARSE_STATUS_INVALID_VALUE;
    auto result = product(h, alpha, a, b, beta, c, stage, bytes, workspace);
    if (result == HIPSPARSE_STATUS_SUCCESS && stage == ProductStage::Count && workspace)
        descr->product = c->product;
    return result;
}
} // namespace

hipsparseStatus_t hipsparseSpGEMM_workEstimation(
    hipsparseHandle_t h, hipsparseOperation_t opA, hipsparseOperation_t opB, const void* alpha,
    hipsparseConstSpMatDescr_t a, hipsparseConstSpMatDescr_t b, const void* beta,
    hipsparseSpMatDescr_t c, hipDataType compute, hipsparseSpGEMMAlg_t alg,
    hipsparseSpGEMMDescr_t descr, size_t* bytes, void* workspace) {
    return hipProduct(h, opA, opB, alpha, a, b, beta, c, compute, alg, descr,
                      ProductStage::Estimate, bytes, workspace);
}
hipsparseStatus_t hipsparseSpGEMM_compute(
    hipsparseHandle_t h, hipsparseOperation_t opA, hipsparseOperation_t opB, const void* alpha,
    hipsparseConstSpMatDescr_t a, hipsparseConstSpMatDescr_t b, const void* beta,
    hipsparseSpMatDescr_t c, hipDataType compute, hipsparseSpGEMMAlg_t alg,
    hipsparseSpGEMMDescr_t descr, size_t* bytes, void* workspace) {
    return hipProduct(h, opA, opB, alpha, a, b, beta, c, compute, alg, descr,
                      ProductStage::Count, bytes, workspace);
}
hipsparseStatus_t hipsparseSpGEMM_copy(
    hipsparseHandle_t h, hipsparseOperation_t opA, hipsparseOperation_t opB, const void* alpha,
    hipsparseConstSpMatDescr_t a, hipsparseConstSpMatDescr_t b, const void* beta,
    hipsparseSpMatDescr_t c, hipDataType compute, hipsparseSpGEMMAlg_t alg,
    hipsparseSpGEMMDescr_t descr) {
    return hipProduct(h, opA, opB, alpha, a, b, beta, c, compute, alg, descr,
                      ProductStage::Materialize, nullptr, nullptr);
}

rocsparse_status rocsparse_spgemm(
    rocsparse_handle h, rocsparse_operation opA, rocsparse_operation opB, const void* alpha,
    rocsparse_const_spmat_descr a, rocsparse_const_spmat_descr b, const void* beta,
    rocsparse_const_spmat_descr, rocsparse_spmat_descr c, rocsparse_datatype type,
    rocsparse_spgemm_alg alg, rocsparse_spgemm_stage stage, size_t* bytes, void* workspace) {
    if (!h) return rocsparse_status_invalid_handle;
    if (!alpha || !a || !b || !c) return rocsparse_status_invalid_pointer;
    if (opA < rocsparse_operation_none || opA > rocsparse_operation_conjugate_transpose ||
        opB < rocsparse_operation_none || opB > rocsparse_operation_conjugate_transpose ||
        alg != rocsparse_spgemm_alg_default || stage < rocsparse_spgemm_stage_buffer_size ||
        stage > rocsparse_spgemm_stage_numeric)
        return rocsparse_status_invalid_value;
    if (opA != rocsparse_operation_none || opB != rocsparse_operation_none)
        return rocsparse_status_not_implemented;
    if (type != rocsparse_datatype_f32_r) return aurora::rocsparse::typeStatus(type);
    if (a->cols != b->rows || c->rows != a->rows || c->cols != b->cols)
        return rocsparse_status_invalid_size;
    const bool query = stage == rocsparse_spgemm_stage_buffer_size;
    if (query ? !bytes : !workspace) return rocsparse_status_invalid_pointer;
    if (!query && bytes && *bytes < (size_t(c->rows) + 1) * sizeof(int))
        return rocsparse_status_invalid_size;
    ProductStage action = ProductStage::Count;
    if (stage == rocsparse_spgemm_stage_compute) action = ProductStage::Materialize;
    if (stage == rocsparse_spgemm_stage_symbolic) action = ProductStage::Columns;
    if (stage == rocsparse_spgemm_stage_numeric) action = ProductStage::Values;
    return aurora::rocsparse::status(product(h, alpha, a, b, beta, c, action, bytes,
                                            query ? nullptr : workspace));
}
