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

// A column belongs to one lane for the entire factorization. The owner of
// column j selects the first largest-magnitude pivot, swaps its two entries
// and broadcasts the multipliers through shared memory. Other owners swap
// their columns, including entries already stored in L, before the update.
__global__ void getrf(float* a, int* pivots, int* info, unsigned m, unsigned n, unsigned lda) {
    __shared__ float multipliers[256];
    __shared__ unsigned selected[1];
    __shared__ int failure[1];
    unsigned lane = threadIdx.x;
    if (lane == 0u) failure[0] = 0;
    __syncthreads();
    unsigned count = m < n ? m : n;
    for (unsigned j = 0u; j < count; ++j) {
        if (lane == j % blockDim.x) {
            unsigned base = j * lda;
            unsigned pivot = j;
            float largest = fabsf(a[base + j]);
            for (unsigned r = j + 1u; r < m; ++r) {
                float magnitude = fabsf(a[base + r]);
                if (magnitude > largest) {
                    largest = magnitude;
                    pivot = r;
                }
            }
            selected[0] = pivot;
            pivots[j] = int(pivot + 1u);
            float d = a[base + pivot];
            a[base + pivot] = a[base + j];
            a[base + j] = d;
            if (d == 0.0f && failure[0] == 0) failure[0] = int(j + 1u);
            for (unsigned r = j + 1u; r < m; ++r) {
                float entry = d == 0.0f ? 0.0f : a[base + r] / d;
                a[base + r] = entry;
                multipliers[r] = entry;
            }
        }
        __syncthreads();
        for (unsigned c = lane; c < n; c += blockDim.x) {
            if (c != j) {
                unsigned base = c * lda;
                unsigned p = selected[0];
                float v = a[base + p];
                a[base + p] = a[base + j];
                a[base + j] = v;
                if (c > j) {
                    for (unsigned r = j + 1u; r < m; ++r)
                        a[base + r] -= multipliers[r] * v;
                }
            }
        }
        __syncthreads();
    }
    if (lane == 0u) info[0] = failure[0];
}

// P A = L U. The ordinary solve applies P to B before substitution.
// The transposed solve reverses the triangular factors and undoes P last.
__global__ void getrs(const float* a, const int* pivots, float* b, int* info, unsigned n,
                      unsigned nrhs, unsigned lda, unsigned ldb, unsigned transpose) {
    __shared__ float rhs[256];
    __shared__ unsigned order[256];
    __shared__ unsigned inverse[256];
    __shared__ int invalid[1];
    unsigned lane = threadIdx.x;
    if (lane == 0u) {
        invalid[0] = 0;
        for (unsigned j = 0u; j < n; ++j) order[j] = j;
        for (unsigned j = 0u; j < n; ++j) {
            int ip = pivots[j];
            if (ip <= int(j) || ip > int(n)) {
                invalid[0] = -7;
            } else {
                unsigned p = unsigned(ip - 1);
                unsigned old = order[p];
                order[p] = order[j];
                order[j] = old;
            }
        }
        for (unsigned i = 0u; i < n; ++i) inverse[order[i]] = i;
        if (blockIdx.x == 0u) info[0] = invalid[0];
    }
    __syncthreads();
    if (invalid[0] != 0) return;
    unsigned rs = transpose == 0u ? 1u : lda;
    unsigned cs = transpose == 0u ? lda : 1u;
    for (unsigned col = blockIdx.x; col < nrhs; col += gridDim.x) {
        for (unsigned i = lane; i < n; i += blockDim.x) {
            unsigned r = transpose == 0u ? inverse[i] : i;
            rhs[r] = b[col * ldb + i];
        }
        __syncthreads();
        for (unsigned j = 0u; j < n; ++j) {
            if (transpose != 0u && lane == j % blockDim.x) rhs[j] /= a[j * lda + j];
            __syncthreads();
            for (unsigned i = lane; i < n; i += blockDim.x)
                if (i > j) rhs[i] -= a[i * rs + j * cs] * rhs[j];
            __syncthreads();
        }
        for (unsigned step = 0u; step < n; ++step) {
            unsigned j = n - 1u - step;
            if (transpose == 0u && lane == j % blockDim.x) rhs[j] /= a[j * lda + j];
            __syncthreads();
            for (unsigned i = lane; i < j; i += blockDim.x)
                rhs[i] -= a[i * rs + j * cs] * rhs[j];
            __syncthreads();
        }
        for (unsigned i = lane; i < n; i += blockDim.x) {
            unsigned r = transpose == 0u ? i : inverse[i];
            b[col * ldb + i] = rhs[r];
        }
        __syncthreads();
    }
}

// Both passes apply H = I - tau v vᵀ to columns right of the pivot.
// Factorization constructs reflectors from left to right. Forming Q walks
// backward, consuming each stored reflector before overwriting its column.
// Column ownership never changes, so only shared v and tau cross lanes.
__global__ void householder(float* a, float* tau, int* info, unsigned m, unsigned n,
                            unsigned k, unsigned lda, unsigned generate) {
    __shared__ float v[256];
    __shared__ float coefficient[1];
    unsigned lane = threadIdx.x;
    if (generate != 0u) {
        for (unsigned col = lane; col < n; col += blockDim.x) {
            if (col >= k) {
                for (unsigned row = 0u; row < m; ++row)
                    a[col * lda + row] = row == col ? 1.0f : 0.0f;
            }
        }
    }
    for (unsigned step = 0u; step < k; ++step) {
        unsigned j = generate != 0u ? k - 1u - step : step;
        if (lane == j % blockDim.x) {
            unsigned base = j * lda;
            float t = 0.0f;
            if (generate != 0u) {
                t = tau[j];
                for (unsigned r = 0u; r < j; ++r) a[base + r] = 0.0f;
                a[base + j] = 1.0f - t;
                for (unsigned r = j + 1u; r < m; ++r) {
                    v[r] = t != 0.0f ? a[base + r] : 0.0f;
                    a[base + r] = -t * v[r];
                }
            } else {
                float head = a[base + j];
                float tail = 0.0f;
                for (unsigned r = j + 1u; r < m; ++r)
                    tail = fmaxf(tail, fabsf(a[base + r]));
                // Scaling before squaring avoids overflow and underflow.
                // Choose the opposite sign to avoid subtractive cancellation.
                if (tail != 0.0f) {
                    float scale = fmaxf(tail, fabsf(head));
                    float x = head / scale;
                    float sum = x * x;
                    for (unsigned r = j + 1u; r < m; ++r) {
                        float y = a[base + r] / scale;
                        sum += y * y;
                    }
                    float beta = head < 0.0f ? sqrtf(sum) : -sqrtf(sum);
                    t = 1.0f - x / beta;
                    a[base + j] = scale * beta;
                    for (unsigned r = j + 1u; r < m; ++r) {
                        v[r] = (a[base + r] / scale) / (x - beta);
                        a[base + r] = v[r];
                    }
                }
                tau[j] = t;
            }
            coefficient[0] = t;
        }
        __syncthreads();
        float t = coefficient[0];
        if (t != 0.0f) {
            for (unsigned col = lane; col < n; col += blockDim.x) {
                if (col > j) {
                    unsigned base = col * lda;
                    float dot = a[base + j];
                    for (unsigned r = j + 1u; r < m; r += 2u) {
                        dot += v[r] * a[base + r];
                        if (r + 1u < m) dot += v[r + 1u] * a[base + r + 1u];
                    }
                    float update = t * dot;
                    a[base + j] -= update;
                    for (unsigned r = j + 1u; r < m; r += 2u) {
                        a[base + r] -= v[r] * update;
                        if (r + 1u < m) a[base + r + 1u] -= v[r + 1u] * update;
                    }
                }
            }
        }
        __syncthreads();
    }
    if (lane == 0u) info[0] = 0;
}

hipsolverStatus_t qr_dimensions(hipsolverHandle_t h, int m, int n, int k, int lda, bool generate) {
    if (!h) return HIPSOLVER_STATUS_NOT_INITIALIZED;
    if (m < 0 || n < 0 || k < 0 || lda < std::max(1, m) || (generate && (n > m || k > n)))
        return HIPSOLVER_STATUS_INVALID_VALUE;
    if (m > 256 || n > 256) return HIPSOLVER_STATUS_NOT_SUPPORTED;
    return HIPSOLVER_STATUS_SUCCESS;
}

hipsolverStatus_t qr(hipsolverHandle_t h, int m, int n, int k, float* a, int lda,
                     float* tau, int lwork, int* info, bool generate) {
    auto rc = qr_dimensions(h, m, n, k, lda, generate);
    if (rc != HIPSOLVER_STATUS_SUCCESS) return rc;
    Span result{info, 1};
    if (lwork < 0 || !result.valid()) return HIPSOLVER_STATUS_INVALID_VALUE;
    auto stream = static_cast<Context*>(h)->stream;
    if (!m || !n) return status(hipMemsetAsync(info, 0, sizeof(int), stream));
    Span matrix{a, uint64_t(n - 1) * lda + m}, coeffs{tau, uint64_t(k)};
    if (!matrix.valid() || matrix.overlaps(result)) return HIPSOLVER_STATUS_INVALID_VALUE;
    if (k && (!coeffs.valid() || matrix.overlaps(coeffs) || coeffs.overlaps(result)))
        return HIPSOLVER_STATUS_INVALID_VALUE;
    // With k=0 ORGQR writes identity columns and never references tau.
    return status(hipLaunchKernelGGL(householder, 1, 128, 0, stream, a, k ? tau : a,
                                     info, m, n, k, lda, unsigned(generate)));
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

hipsolverStatus_t hipsolverSgetrf_bufferSize(hipsolverHandle_t h, int m, int n,
    float*, int lda, int* lwork) {
    if (!h) return HIPSOLVER_STATUS_NOT_INITIALIZED;
    if (!lwork || m < 0 || n < 0 || lda < std::max(1, m)) return HIPSOLVER_STATUS_INVALID_VALUE;
    if (m > 256 || n > 256) return HIPSOLVER_STATUS_NOT_SUPPORTED;
    *lwork = 0;
    return HIPSOLVER_STATUS_SUCCESS;
}

hipsolverStatus_t hipsolverSgetrf(hipsolverHandle_t h, int m, int n,
    float* a, int lda, float*, int lwork, int* ipiv, int* info) {
    int required;
    auto rc = hipsolverSgetrf_bufferSize(h, m, n, a, lda, &required);
    if (rc != HIPSOLVER_STATUS_SUCCESS) return rc;
    Span result{info, 1};
    if (lwork < required || !result.valid()) return HIPSOLVER_STATUS_INVALID_VALUE;
    auto stream = static_cast<Context*>(h)->stream;
    if (!m || !n) return status(hipMemsetAsync(info, 0, sizeof(int), stream));
    Span matrix{a, uint64_t(n - 1) * lda + m}, pivots{ipiv, uint64_t(std::min(m, n))};
    if (!matrix.valid() || !pivots.valid() || matrix.overlaps(pivots) ||
        matrix.overlaps(result) || pivots.overlaps(result)) return HIPSOLVER_STATUS_INVALID_VALUE;
    return status(hipLaunchKernelGGL(getrf, 1, 128, 0, stream, a, ipiv, info, m, n, lda));
}

hipsolverStatus_t hipsolverSgetrs_bufferSize(hipsolverHandle_t h, hipsolverOperation_t trans,
    int n, int nrhs, float* a, int lda, int*, float*, int ldb, int* lwork) {
    if (trans != HIPSOLVER_OP_N && trans != HIPSOLVER_OP_T && trans != HIPSOLVER_OP_C)
        return HIPSOLVER_STATUS_INVALID_ENUM;
    if (nrhs < 0 || ldb < std::max(1, n)) return HIPSOLVER_STATUS_INVALID_VALUE;
    return hipsolverSgetrf_bufferSize(h, n, n, a, lda, lwork);
}

hipsolverStatus_t hipsolverDnSgetrs(hipsolverHandle_t h, hipblasOperation_t trans,
    int n, int nrhs, const float* a, int lda, const int* ipiv, float* b, int ldb, int* info) {
    int required;
    auto rc = hipsolverSgetrs_bufferSize(h, trans, n, nrhs, nullptr, lda, nullptr, b, ldb, &required);
    if (rc != HIPSOLVER_STATUS_SUCCESS) return rc;
    Span result{info, 1};
    if (!result.valid()) return HIPSOLVER_STATUS_INVALID_VALUE;
    auto stream = static_cast<Context*>(h)->stream;
    if (!n || !nrhs) return status(hipMemsetAsync(info, 0, sizeof(int), stream));
    Span matrix{a, uint64_t(n - 1) * lda + n}, rhs{b, uint64_t(nrhs - 1) * ldb + n};
    Span pivots{ipiv, uint64_t(n)};
    if (!matrix.valid() || !pivots.valid() || !rhs.valid() || matrix.overlaps(rhs) ||
        matrix.overlaps(pivots) || pivots.overlaps(rhs) || matrix.overlaps(result) ||
        rhs.overlaps(result) || pivots.overlaps(result)) return HIPSOLVER_STATUS_INVALID_VALUE;
    return status(hipLaunchKernelGGL(getrs, std::min(nrhs, 65535), 128, 0, stream, a, ipiv, b,
                                     info, n, nrhs, lda, ldb, trans == HIPSOLVER_OP_N ? 0u : 1u));
}
hipsolverStatus_t hipsolverSgetrs(hipsolverHandle_t h, hipsolverOperation_t trans,
    int n, int nrhs, float* a, int lda, int* ipiv, float* b, int ldb, float*, int lwork, int* info) {
    if (lwork < 0) return HIPSOLVER_STATUS_INVALID_VALUE;
    return hipsolverDnSgetrs(h, trans, n, nrhs, a, lda, ipiv, b, ldb, info);
}

hipsolverStatus_t hipsolverDnSgetrf_bufferSize(hipsolverHandle_t h, int m, int n,
    float* a, int lda, int* lwork) {
    return hipsolverSgetrf_bufferSize(h, m, n, a, lda, lwork);
}
hipsolverStatus_t hipsolverDnSgetrf(hipsolverHandle_t h, int m, int n,
    float* a, int lda, float* work, int* ipiv, int* info) {
    return hipsolverSgetrf(h, m, n, a, lda, work, 0, ipiv, info);
}

hipsolverStatus_t hipsolverSgeqrf_bufferSize(hipsolverHandle_t h, int m, int n,
    float*, int lda, int* lwork) {
    auto rc = qr_dimensions(h, m, n, std::min(m, n), lda, false);
    if (rc != HIPSOLVER_STATUS_SUCCESS) return rc;
    if (!lwork) return HIPSOLVER_STATUS_INVALID_VALUE;
    *lwork = 0;
    return HIPSOLVER_STATUS_SUCCESS;
}
hipsolverStatus_t hipsolverSgeqrf(hipsolverHandle_t h, int m, int n,
    float* a, int lda, float* tau, float*, int lwork, int* info) {
    return qr(h, m, n, std::min(m, n), a, lda, tau, lwork, info, false);
}
hipsolverStatus_t hipsolverDnSgeqrf_bufferSize(hipsolverHandle_t h, int m, int n,
    float* a, int lda, int* lwork) {
    return hipsolverSgeqrf_bufferSize(h, m, n, a, lda, lwork);
}
hipsolverStatus_t hipsolverDnSgeqrf(hipsolverHandle_t h, int m, int n,
    float* a, int lda, float* tau, float* work, int lwork, int* info) {
    return hipsolverSgeqrf(h, m, n, a, lda, tau, work, lwork, info);
}
hipsolverStatus_t hipsolverDnSorgqr_bufferSize(hipsolverHandle_t h, int m, int n, int k,
    const float*, int lda, const float*, int* lwork) {
    auto rc = qr_dimensions(h, m, n, k, lda, true);
    if (rc != HIPSOLVER_STATUS_SUCCESS) return rc;
    if (!lwork) return HIPSOLVER_STATUS_INVALID_VALUE;
    *lwork = 0;
    return HIPSOLVER_STATUS_SUCCESS;
}
hipsolverStatus_t hipsolverDnSorgqr(hipsolverHandle_t h, int m, int n, int k,
    float* a, int lda, const float* tau, float*, int lwork, int* info) {
    // Only GEQRF writes coefficients. ORGQR shares its launch signature.
    return qr(h, m, n, k, a, lda, const_cast<float*>(tau), lwork, info, true);
}
hipsolverStatus_t hipsolverSorgqr_bufferSize(hipsolverHandle_t h, int m, int n, int k,
    float* a, int lda, float* tau, int* lwork) {
    return hipsolverDnSorgqr_bufferSize(h, m, n, k, a, lda, tau, lwork);
}
hipsolverStatus_t hipsolverSorgqr(hipsolverHandle_t h, int m, int n, int k,
    float* a, int lda, float* tau, float* work, int lwork, int* info) {
    return hipsolverDnSorgqr(h, m, n, k, a, lda, tau, work, lwork, info);
}
