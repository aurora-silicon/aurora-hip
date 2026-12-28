#include <hipsolver/hipsolver.h>

#include <algorithm>
#include <cmath>
#include <new>

namespace {
struct Context {
    hipStream_t stream{};
};

hipsolverStatus_t status(hipError_t err) {
    switch (err) {
    case hipSuccess: return HIPSOLVER_STATUS_SUCCESS;
    case hipErrorOutOfMemory: return HIPSOLVER_STATUS_ALLOC_FAILED;
    case hipErrorInvalidValue:
    case hipErrorInvalidDevicePointer:
    case hipErrorInvalidResourceHandle: return HIPSOLVER_STATUS_INVALID_VALUE;
    case hipErrorNotSupported: return HIPSOLVER_STATUS_NOT_SUPPORTED;
    default: return HIPSOLVER_STATUS_EXECUTION_FAILED;
    }
}

struct Span {
    const void* ptr;
    uint64_t elements;

    bool valid() const {
        void* base;
        size_t bytes;
        uintptr_t addr = reinterpret_cast<uintptr_t>(ptr);
        if (!ptr || addr % 4 || elements > UINT32_MAX ||
            hipMemGetAddressRange(&base, &bytes, const_cast<void*>(ptr)) != hipSuccess) return false;
        return elements <= (bytes - (addr - reinterpret_cast<uintptr_t>(base))) / 4;
    }
    bool overlaps(Span other) const {
        auto a = reinterpret_cast<uintptr_t>(ptr);
        auto b = reinterpret_cast<uintptr_t>(other.ptr);
        return a <= b ? b - a < elements * 4 : a - b < other.elements * 4;
    }
};

hipsolverStatus_t dimensions(hipsolverHandle_t h, hipsolverFillMode_t uplo, int n, int lda) {
    if (!h) return HIPSOLVER_STATUS_NOT_INITIALIZED;
    if (uplo != HIPSOLVER_FILL_MODE_LOWER && uplo != HIPSOLVER_FILL_MODE_UPPER)
        return HIPSOLVER_STATUS_INVALID_ENUM;
    if (n < 0 || lda < std::max(1, n)) return HIPSOLVER_STATUS_INVALID_VALUE;
    if (n > 256) return HIPSOLVER_STATUS_NOT_SUPPORTED;
    return HIPSOLVER_STATUS_SUCCESS;
}

// A logical row stays with the same lane through every column, so only
// that lane reads back its own writes to device storage. Cross-lane data
// moves through the shared pivot row. Swapping strides factors U as Lᵀ.
__global__ void potrf(float* a, int* info, unsigned n, unsigned rs, unsigned cs) {
    __shared__ float pivot[256];
    __shared__ int failure[1];
    unsigned lane = threadIdx.x;
    if (lane == 0u) failure[0] = 0;
    __syncthreads();
    for (unsigned j = 0u; j < n; ++j) {
        if (lane == j % blockDim.x) {
            if (failure[0] == 0) {
                unsigned diag = j * rs + j * cs;
                float d = a[diag];
                for (unsigned p = 0u; p < j; ++p) {
                    float v = a[j * rs + p * cs];
                    pivot[p] = v;
                    d -= v * v;
                }
                if (d > 0.0f) {
                    pivot[j] = sqrtf(d);
                    a[diag] = pivot[j];
                } else {
                    a[diag] = d;
                    failure[0] = int(j + 1u);
                }
            }
        }
        __syncthreads();
        if (failure[0] == 0) {
            for (unsigned i = lane; i < n; i += blockDim.x) {
                if (i > j) {
                    float v = a[i * rs + j * cs];
                    for (unsigned p = 0u; p < j; ++p)
                        v -= a[i * rs + p * cs] * pivot[p];
                    a[i * rs + j * cs] = v / pivot[j];
                }
            }
        }
        __syncthreads();
    }
    if (lane == 0u) info[0] = failure[0];
}

// One workgroup owns a right-hand side. Each solved component updates all
// remaining equations before the next pivot, first for L and then Lᵀ.
__global__ void potrs(const float* a, float* b, int* info, unsigned n, unsigned nrhs,
                      unsigned rs, unsigned cs, unsigned ldb) {
    __shared__ float rhs[256];
    unsigned lane = threadIdx.x;
    if (blockIdx.x == 0u && lane == 0u) info[0] = 0;
    for (unsigned col = blockIdx.x; col < nrhs; col += gridDim.x) {
        for (unsigned i = lane; i < n; i += blockDim.x) rhs[i] = b[col * ldb + i];
        __syncthreads();
        for (unsigned j = 0u; j < n; ++j) {
            if (lane == j % blockDim.x) rhs[j] /= a[j * rs + j * cs];
            __syncthreads();
            for (unsigned i = lane; i < n; i += blockDim.x)
                if (i > j) rhs[i] -= a[i * rs + j * cs] * rhs[j];
            __syncthreads();
        }
        for (unsigned step = 0u; step < n; ++step) {
            unsigned j = n - 1u - step;
            if (lane == j % blockDim.x) rhs[j] /= a[j * rs + j * cs];
            __syncthreads();
            for (unsigned i = lane; i < j; i += blockDim.x)
                rhs[i] -= a[j * rs + i * cs] * rhs[j];
            __syncthreads();
        }
        for (unsigned i = lane; i < n; i += blockDim.x) b[col * ldb + i] = rhs[i];
        __syncthreads();
    }
}
} // namespace

hipsolverStatus_t hipsolverCreate(hipsolverHandle_t* h) {
    if (!h) return HIPSOLVER_STATUS_HANDLE_IS_NULLPTR;
    *h = new (std::nothrow) Context;
    return *h ? HIPSOLVER_STATUS_SUCCESS : HIPSOLVER_STATUS_ALLOC_FAILED;
}
hipsolverStatus_t hipsolverDestroy(hipsolverHandle_t h) {
    if (!h) return HIPSOLVER_STATUS_NOT_INITIALIZED;
    delete static_cast<Context*>(h);
    return HIPSOLVER_STATUS_SUCCESS;
}
hipsolverStatus_t hipsolverSetStream(hipsolverHandle_t h, hipStream_t stream) {
    if (!h) return HIPSOLVER_STATUS_NOT_INITIALIZED;
    static_cast<Context*>(h)->stream = stream;
    return HIPSOLVER_STATUS_SUCCESS;
}
hipsolverStatus_t hipsolverGetStream(hipsolverHandle_t h, hipStream_t* stream) {
    if (!h) return HIPSOLVER_STATUS_NOT_INITIALIZED;
    if (!stream) return HIPSOLVER_STATUS_INVALID_VALUE;
    *stream = static_cast<Context*>(h)->stream;
    return HIPSOLVER_STATUS_SUCCESS;
}

hipsolverStatus_t hipsolverSpotrf_bufferSize(hipsolverHandle_t h, hipsolverFillMode_t uplo,
    int n, float*, int lda, int* lwork) {
    auto rc = dimensions(h, uplo, n, lda);
    if (rc != HIPSOLVER_STATUS_SUCCESS) return rc;
    if (!lwork) return HIPSOLVER_STATUS_INVALID_VALUE;
    *lwork = 0;
    return HIPSOLVER_STATUS_SUCCESS;
}
hipsolverStatus_t hipsolverSpotrf(hipsolverHandle_t h, hipsolverFillMode_t uplo,
    int n, float* a, int lda, float*, int lwork, int* info) {
    auto rc = dimensions(h, uplo, n, lda);
    if (rc != HIPSOLVER_STATUS_SUCCESS) return rc;
    Span result{info, 1};
    if (lwork < 0 || !result.valid()) return HIPSOLVER_STATUS_INVALID_VALUE;
    auto stream = static_cast<Context*>(h)->stream;
    if (!n) return status(hipMemsetAsync(info, 0, sizeof(int), stream));
    Span matrix{a, uint64_t(n - 1) * lda + n};
    if (!matrix.valid() || matrix.overlaps(result)) return HIPSOLVER_STATUS_INVALID_VALUE;
    bool lower = uplo == HIPSOLVER_FILL_MODE_LOWER;
    return status(hipLaunchKernelGGL(potrf, 1, 128, 0, stream, a, info, n,
                                     lower ? 1 : lda, lower ? lda : 1));
}

hipsolverStatus_t hipsolverSpotrs_bufferSize(hipsolverHandle_t h, hipsolverFillMode_t uplo,
    int n, int nrhs, float*, int lda, float*, int ldb, int* lwork) {
    auto rc = dimensions(h, uplo, n, lda);
    if (rc != HIPSOLVER_STATUS_SUCCESS) return rc;
    if (nrhs < 0 || ldb < std::max(1, n) || !lwork) return HIPSOLVER_STATUS_INVALID_VALUE;
    *lwork = 0;
    return HIPSOLVER_STATUS_SUCCESS;
}
hipsolverStatus_t hipsolverDnSpotrs(hipsolverHandle_t h, hipblasFillMode_t uplo,
    int n, int nrhs, const float* a, int lda, float* b, int ldb, int* info) {
    int lwork;
    auto rc = hipsolverSpotrs_bufferSize(h, uplo, n, nrhs, nullptr, lda, b, ldb, &lwork);
    if (rc != HIPSOLVER_STATUS_SUCCESS) return rc;
    Span result{info, 1};
    if (!result.valid()) return HIPSOLVER_STATUS_INVALID_VALUE;
    auto stream = static_cast<Context*>(h)->stream;
    if (!n || !nrhs) return status(hipMemsetAsync(info, 0, sizeof(int), stream));
    Span matrix{a, uint64_t(n - 1) * lda + n}, rhs{b, uint64_t(nrhs - 1) * ldb + n};
    if (!matrix.valid() || !rhs.valid() || matrix.overlaps(rhs) ||
        matrix.overlaps(result) || rhs.overlaps(result)) return HIPSOLVER_STATUS_INVALID_VALUE;
    bool lower = uplo == HIPSOLVER_FILL_MODE_LOWER;
    return status(hipLaunchKernelGGL(potrs, std::min(nrhs, 65535), 128, 0, stream,
        a, b, info, n, nrhs, lower ? 1 : lda, lower ? lda : 1, ldb));
}
hipsolverStatus_t hipsolverSpotrs(hipsolverHandle_t h, hipsolverFillMode_t uplo,
    int n, int nrhs, float* a, int lda, float* b, int ldb, float*, int lwork, int* info) {
    if (lwork < 0) return HIPSOLVER_STATUS_INVALID_VALUE;
    return hipsolverDnSpotrs(h, uplo, n, nrhs, a, lda, b, ldb, info);
}

hipsolverStatus_t hipsolverDnCreate(hipsolverHandle_t* h) { return hipsolverCreate(h); }
hipsolverStatus_t hipsolverDnDestroy(hipsolverHandle_t h) { return hipsolverDestroy(h); }
hipsolverStatus_t hipsolverDnSetStream(hipsolverHandle_t h, hipStream_t s) { return hipsolverSetStream(h, s); }
hipsolverStatus_t hipsolverDnGetStream(hipsolverHandle_t h, hipStream_t* s) { return hipsolverGetStream(h, s); }
hipsolverStatus_t hipsolverDnSpotrf_bufferSize(hipsolverHandle_t h, hipblasFillMode_t uplo,
    int n, float* a, int lda, int* lwork) {
    return hipsolverSpotrf_bufferSize(h, uplo, n, a, lda, lwork);
}
hipsolverStatus_t hipsolverDnSpotrf(hipsolverHandle_t h, hipblasFillMode_t uplo,
    int n, float* a, int lda, float* work, int lwork, int* info) {
    return hipsolverSpotrf(h, uplo, n, a, lda, work, lwork, info);
}
