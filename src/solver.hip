#include <hipsolver/hipsolver.h>

#include <algorithm>
#include <cmath>
#include <initializer_list>
#include <mutex>
#include <new>

namespace {
struct Context {
    hipStream_t stream{};
    hipblasHandle_t blas{};
    bool shuffle{};
    unsigned max_threads{};
    std::mutex submit;
    float* scratch{};
    uint64_t capacity{};
    hipUserObject_t owner{};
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

// Group 64-column diagonal solves into wider GEMM updates. LU and QR
// first factor eight columns at a time in one workgroup.
constexpr int nb = 64, inner = 16, subpanel = 8;
constexpr int chol_width = 256, lu_width = 128, qr_width = 128;
constexpr int rhs_batch = 1024;
constexpr float one = 1, zero = 0, minus = -1;

hipsolverStatus_t status(hipblasStatus_t err) {
    switch (err) {
    case HIPBLAS_STATUS_SUCCESS: return HIPSOLVER_STATUS_SUCCESS;
    case HIPBLAS_STATUS_ALLOC_FAILED: return HIPSOLVER_STATUS_ALLOC_FAILED;
    case HIPBLAS_STATUS_INVALID_VALUE: return HIPSOLVER_STATUS_INVALID_VALUE;
    case HIPBLAS_STATUS_NOT_SUPPORTED: return HIPSOLVER_STATUS_NOT_SUPPORTED;
    default: return HIPSOLVER_STATUS_EXECUTION_FAILED;
    }
}

#define TRY(expr) do { auto rc_ = (expr); if (rc_ != HIPSOLVER_STATUS_SUCCESS) return rc_; } while (false)

hipsolverStatus_t report(uint64_t count, int* lwork) {
    if (!lwork || count > INT32_MAX) return HIPSOLVER_STATUS_INVALID_VALUE;
    *lwork = int(count);
    return HIPSOLVER_STATUS_SUCCESS;
}

// Caller-owned workspace is measured in floats. For the workspace-free APIs,
// keep a growable buffer on the handle. Like hipFFT, retain it in the graph
// so replay also works after a resize or destruction of a rocSOLVER adapter.
hipsolverStatus_t workspace(Context* ctx, float*& work, int lwork, uint64_t count,
                            std::initializer_list<Span> inputs) {
    if (lwork < 0 || count > UINT32_MAX) return HIPSOLVER_STATUS_INVALID_VALUE;
    if (!count) return HIPSOLVER_STATUS_SUCCESS;
    if (work || lwork) {
        Span buffer{work, count};
        if (uint64_t(lwork) < count || !buffer.valid()) return HIPSOLVER_STATUS_INVALID_VALUE;
        for (auto span : inputs)
            if (span.elements && buffer.overlaps(span)) return HIPSOLVER_STATUS_INVALID_VALUE;
        return HIPSOLVER_STATUS_SUCCESS;
    }
    hipStreamCaptureStatus capture{};
    hipGraph_t graph{};
    TRY(status(hipStreamGetCaptureInfo_v2(ctx->stream, &capture, nullptr, &graph)));
    if (count > ctx->capacity) {
        float* next{};
        hipUserObject_t owner{};
        auto destroy = [](void* p) { hipFree(p); };
        TRY(status(hipMalloc(&next, count * sizeof(float))));
        auto err = hipUserObjectCreate(&owner, next, destroy, 1, hipUserObjectNoDestructorSync);
        if (err != hipSuccess) {
            hipFree(next);
            return status(err);
        }
        if (ctx->owner) hipUserObjectRelease(ctx->owner);
        ctx->owner = owner;
        ctx->scratch = next;
        ctx->capacity = count;
    }
    if (capture == hipStreamCaptureStatusActive)
        TRY(status(hipGraphRetainUserObject(graph, ctx->owner)));
    work = ctx->scratch;
    return HIPSOLVER_STATUS_SUCCESS;
}

unsigned groups(uint64_t elements) {
    return unsigned(std::min<uint64_t>((elements + 127) / 128, 65535));
}

// Solve diagonal blocks by substitution and update all unsolved rows by
// GEMM. This bounds the serial work per TRSM invocation even for one RHS.
hipsolverStatus_t solve(Context* ctx, hipblasFillMode_t fill, hipblasOperation_t op,
                        hipblasDiagType_t diag, int n, int nrhs, const float* a, int lda,
                        float* b, int ldb) {
    bool forward = (fill == HIPBLAS_FILL_MODE_LOWER) == (op == HIPBLAS_OP_N);
    for (int done = 0; done < n;) {
        int w = std::min(inner, n - done);
        int pos = forward ? done : n - done - w;
        TRY(status(hipblasStrsm(ctx->blas, HIPBLAS_SIDE_LEFT, fill, op, diag, w, nrhs,
                                &one, a + size_t(pos) * lda + pos, lda, b + pos, ldb)));
        done += w;
        if (done == n) break;
        int rest = forward ? done : 0;
        auto block = op == HIPBLAS_OP_N ? a + size_t(pos) * lda + rest
                                        : a + size_t(rest) * lda + pos;
        TRY(status(hipblasSgemm(ctx->blas, op, HIPBLAS_OP_N, n - done, nrhs, w, &minus,
                                block, lda, b + pos, ldb, &one, b + rest, ldb)));
    }
    return HIPSOLVER_STATUS_SUCCESS;
}

hipsolverStatus_t dimensions(hipsolverHandle_t h, hipsolverFillMode_t uplo, int n, int lda) {
    if (!h) return HIPSOLVER_STATUS_NOT_INITIALIZED;
    if (uplo != HIPSOLVER_FILL_MODE_LOWER && uplo != HIPSOLVER_FILL_MODE_UPPER)
        return HIPSOLVER_STATUS_INVALID_ENUM;
    if (n < 0 || lda < std::max(1, n)) return HIPSOLVER_STATUS_INVALID_VALUE;
    return HIPSOLVER_STATUS_SUCCESS;
}

// Each lane holds a strip of one row. Double buffering the pivot
// allows the next column to be published while other lanes still read
// the previous one. Only one barrier is needed per rank-one update.
__global__ void potrf(float* a, int* info, unsigned n, unsigned rs, unsigned cs, unsigned offset) {
    __shared__ float pivot[128];
    __shared__ int failure[1];
    unsigned lane = threadIdx.x;
    unsigned i = lane % 64u;
    unsigned group = lane / 64u;
    float tile[16];
    for (unsigned c = 0u; c < 16u; ++c) {
        unsigned col = 4u * c + group;
        tile[c] = i < n && col <= i ? a[i * rs + col * cs] : 0.0f;
    }
    if (lane < 64u) pivot[i] = tile[0];
    if (lane == 0u) failure[0] = offset == 0u ? 0 : info[0];
    __syncthreads();
    int failed = failure[0];
    for (unsigned j = 0u; j < n && failed == 0; ++j) {
        unsigned base = (j % 2u) * 64u;
        float d = pivot[base + j];
        if (!(d > 0.0f)) {
            if (lane == 0u) a[j * (rs + cs)] = d;
            failed = int(offset + j + 1u);
            break;
        }
        float root = sqrtf(d);
        float x = pivot[base + i] / root;
        if (lane < n && i >= j) a[i * rs + j * cs] = i == j ? root : x;
        float next = 0.0f;
        for (unsigned c = 0u; c < 16u; ++c) {
            unsigned col = c * 4u + group;
            tile[c] -= x * (pivot[base + col] / root);
            if (col == j + 1u) next = tile[c];
        }
        if (group == (j + 1u) % 4u) pivot[64u - base + i] = next;
        __syncthreads();
    }
    if (lane == 0u) info[0] = failed;
}

// A left-looking update reads previous panels once per block column.
// A separate product means neither triangle needs saving and restoring.
__global__ void chol_update(float* a, const float* product, const int* info,
                             unsigned r, unsigned rs, unsigned cs) {
    unsigned j = blockIdx.y;
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < r && i >= j && info[0] == 0) a[i * rs + j * cs] -= product[j * r + i];
}

// A logical 16-lane group holds one right hand side in registers.
// Broadcast each solved entry once to all remaining equations. This
// keeps even a failed Cholesky panel entirely untouched.
__global__ void panel_solve(const float* l, float* x, const int* info, unsigned nrhs,
                             unsigned rs, unsigned cs, unsigned stride, unsigned pitch,
                             unsigned unit) {
    unsigned i = threadIdx.x % 16u;
    unsigned col = blockIdx.x * 16u + threadIdx.x / 16u;
    if (unit == 0u && info[0] != 0) return;
    unsigned pos = col * pitch + i * stride;
    float y0 = col < nrhs ? x[pos] : 0.0f;
    float y1 = col < nrhs ? x[pos + 16u * stride] : 0.0f;
    float y2 = col < nrhs ? x[pos + 32u * stride] : 0.0f;
    float y3 = col < nrhs ? x[pos + 48u * stride] : 0.0f;
    __shared__ float coeff[4096];
    for (unsigned k = threadIdx.x; k < 4096u; k += blockDim.x) {
        unsigned r = k % 64u;
        unsigned c = k / 64u;
        float val = 0.0f;
        if (r > c) val = l[r * rs + c * cs];
        if (r == c) val = unit != 0u ? 1.0f : 1.0f / l[r * (rs + cs)];
        coeff[k] = val;
    }
    __syncthreads();
    for (unsigned j = 0u; j < 64u; ++j) {
        unsigned base = j * 64u + i;
        float y = j < 16u ? y0 : j < 32u ? y1 : j < 48u ? y2 : y3;
        float v = __shfl(y, j % 16u, 16) * coeff[j * 65u];
        y0 = i == j ? v : y0 - v * coeff[base];
        y1 = i + 16u == j ? v : y1 - v * coeff[base + 16u];
        y2 = i + 32u == j ? v : y2 - v * coeff[base + 32u];
        y3 = i + 48u == j ? v : y3 - v * coeff[base + 48u];
    }
    if (col < nrhs) {
        x[pos] = y0;
        x[pos + 16u * stride] = y1;
        x[pos + 32u * stride] = y2;
        x[pos + 48u * stride] = y3;
    }
}

// Devices without subgroup shuffles share the solved entry in LDS.
__global__ void chol_solve_shared(const float* l, float* x, const int* info,
                                   unsigned nrhs, unsigned rs, unsigned cs) {
    __shared__ float pivot[4];
    unsigned i = threadIdx.x % 64u;
    unsigned group = threadIdx.x / 64u;
    unsigned col = blockIdx.x * 4u + group;
    if (info[0] != 0) return;
    unsigned pos = col * rs + i * cs;
    float y = col < nrhs ? x[pos] : 0.0f;
    for (unsigned j = 0u; j < 64u; ++j) {
        if (i == j) {
            y /= l[j * (rs + cs)];
            pivot[group] = y;
        }
        __syncthreads();
        if (i > j) y -= pivot[group] * l[i * rs + j * cs];
        __syncthreads();
    }
    if (col < nrhs) x[pos] = y;
}

uint64_t chol_size(int n) {
    return n > nb ? uint64_t(n - nb) * std::min(n - nb, chol_width) : 0;
}

hipsolverStatus_t chol_update_block(Context* ctx, float* base, int n, int lda, int rs, int cs,
                                    int k, int w, float* work, int* info) {
    if (!k) return HIPSOLVER_STATUS_SUCCESS;
    auto op = rs == 1 ? HIPBLAS_OP_N : HIPBLAS_OP_T;
    auto tr = rs == 1 ? HIPBLAS_OP_T : HIPBLAS_OP_N;
    auto panel = base + size_t(k) * rs;
    TRY(status(hipblasSgemm(ctx->blas, op, tr, n - k, w, k, &one, panel, lda, panel, lda,
                            &zero, work, n - k)));
    return status(hipLaunchKernelGGL(chol_update, dim3(groups(n - k), w), 128, 0, ctx->stream,
                                     base + size_t(k) * lda + k, work, info, n - k, rs, cs));
}

// Keep an eight-column panel in registers for up to 4096 rows. Each
// 32-lane partition nominates a pivot, then all partitions independently
// select the same winner. Equal magnitudes always select the first row.
__device__ void pivot_reduce(float& mag, unsigned& row) {
    for (unsigned s = 16u; s > 0u; s >>= 1u) {
        float x = __shfl_xor(mag, s, 32);
        unsigned p = __shfl_xor(row, s, 32);
        if (x > mag || (x == mag && p < row)) {
            row = p;
            mag = x;
        }
    }
}

__global__ void lu_tile(float* a, int* pivots, int* info, unsigned m, unsigned lda, unsigned offset) {
    __shared__ float mags[32];
    __shared__ unsigned rows[32];
    __shared__ float top[8];
    unsigned lane = threadIdx.x;
    unsigned part = lane % 32u;
    float x[64];
    unsigned index[8];
    for (unsigned r = 0u; r < 8u; ++r) {
        unsigned i = r * blockDim.x + lane;
        index[r] = i;
        for (unsigned c = 0u; c < 8u; ++c)
            x[r * 8u + c] = i < m ? a[c * lda + i] : 0.0f;
    }
    for (unsigned j = 0u; j < 8u; ++j) {
        float mag = -1.0f;
        unsigned p = m;
        for (unsigned r = 0u; r < 8u; ++r) {
            unsigned i = index[r];
            // A nonfinite column must still yield a valid permutation.
            float v = fmaxf(0.0f, fabsf(x[r * 8u + j]));
            if (i >= j && i < m && (v > mag || (v == mag && i < p))) {
                mag = v;
                p = i;
            }
        }
        pivot_reduce(mag, p);
        if (part == 0u) {
            mags[lane / 32u] = mag;
            rows[lane / 32u] = p;
        }
        __syncthreads();
        mag = part < blockDim.x / 32u ? mags[part] : -1.0f;
        p = part < blockDim.x / 32u ? rows[part] : m;
        pivot_reduce(mag, p);
        if (lane == 0u) {
            pivots[j] = int(offset + p + 1u);
            if (mag == 0.0f && info[0] == 0) info[0] = int(offset + j + 1u);
        }
        // Exchange logical row numbers instead of moving eight values.
        for (unsigned r = 0u; r < 8u; ++r) {
            if (index[r] == p) {
                for (unsigned c = 0u; c < 8u; ++c) top[c] = x[r * 8u + c];
            }
        }
        __syncthreads();
        float d = top[j];
        for (unsigned r = 0u; r < 8u; ++r) {
            unsigned i = index[r];
            i = i == p ? j : i == j ? p : i;
            index[r] = i;
            float l = d == 0.0f ? 0.0f : x[r * 8u + j] / d;
            for (unsigned c = 0u; c < 8u; ++c) {
                if (i > j && c == j) x[r * 8u + c] = l;
                if (i > j && c > j) x[r * 8u + c] -= l * top[c];
            }
        }
        __syncthreads();
    }
    for (unsigned r = 0u; r < 8u; ++r) {
        unsigned i = index[r];
        if (i < m) {
            for (unsigned c = 0u; c < 8u; ++c) a[c * lda + i] = x[r * 8u + c];
        }
    }
}

__device__ float wave_sum(float x) {
    for (unsigned s = 16u; s > 0u; s >>= 1u) x += __shfl_xor(x, s, 32);
    return x;
}

__device__ float wave_max(float x) {
    for (unsigned s = 16u; s > 0u; s >>= 1u) x = fmaxf(x, __shfl_xor(x, s, 32));
    return x;
}

// Parallelize across rows for every column, reducing the eight dot
// products together. The norm stays scaled even for extreme inputs.
__global__ void qr_tile(float* a, float* tau, unsigned m, unsigned lda) {
    __shared__ float sums[256];
    __shared__ float heads[8];
    unsigned lane = threadIdx.x;
    unsigned part = lane % 32u;
    unsigned group = lane / 32u;
    unsigned count = blockDim.x / 32u;
    float x[64];
    for (unsigned r = 0u; r < 8u; ++r) {
        unsigned i = r * blockDim.x + lane;
        for (unsigned c = 0u; c < 8u; ++c)
            x[r * 8u + c] = i < m ? a[c * lda + i] : 0.0f;
    }
    for (unsigned j = 0u; j < 8u; ++j) {
        float tail = 0.0f;
        for (unsigned r = 0u; r < 8u; ++r) {
            if (r * blockDim.x + lane > j) tail = fmaxf(tail, fabsf(x[r * 8u + j]));
        }
        tail = wave_max(tail);
        if (part == 0u) sums[group] = tail;
        if (lane == j) heads[0] = x[j];
        __syncthreads();
        tail = wave_max(part < count ? sums[part] : 0.0f);
        float head = heads[0];
        __syncthreads();
        if (tail == 0.0f) {
            if (lane == 0u) tau[j] = 0.0f;
            continue;
        }
        float scale = fmaxf(tail, fabsf(head));
        float norm = 0.0f;
        float v[8];
        for (unsigned r = 0u; r < 8u; ++r) {
            unsigned i = r * blockDim.x + lane;
            float y = i >= j ? x[r * 8u + j] / scale : 0.0f;
            norm += y * y;
            v[r] = y;
        }
        norm = wave_sum(norm);
        if (part == 0u) sums[group] = norm;
        __syncthreads();
        norm = wave_sum(part < count ? sums[part] : 0.0f);
        float beta = head < 0.0f ? sqrtf(norm) : -sqrtf(norm);
        float h = head / scale;
        float coeff = 1.0f - h / beta;
        if (lane == 0u) tau[j] = coeff;
        __syncthreads();
        for (unsigned r = 0u; r < 8u; ++r)
            v[r] = r * blockDim.x + lane == j ? 1.0f : v[r] / (h - beta);
        for (unsigned c = 0u; c < 8u; ++c) {
            float dot = 0.0f;
            for (unsigned r = 0u; r < 8u; ++r) dot += v[r] * x[r * 8u + c];
            dot = wave_sum(dot);
            if (part == 0u) sums[c * 32u + group] = dot;
        }
        __syncthreads();
        for (unsigned c = group; c < 8u; c += count) {
            float dot = wave_sum(part < count ? sums[c * 32u + part] : 0.0f);
            if (part == 0u) heads[c] = coeff * dot;
        }
        __syncthreads();
        for (unsigned r = 0u; r < 8u; ++r) {
            unsigned i = r * blockDim.x + lane;
            for (unsigned c = 0u; c < 8u; ++c) {
                if (c == j && i >= j) x[r * 8u + c] = i == j ? scale * beta : v[r];
                if (c > j) x[r * 8u + c] -= v[r] * heads[c];
            }
        }
        __syncthreads();
    }
    for (unsigned r = 0u; r < 8u; ++r) {
        unsigned i = r * blockDim.x + lane;
        if (i < m) {
            for (unsigned c = 0u; c < 8u; ++c) a[c * lda + i] = x[r * 8u + c];
        }
    }
}

unsigned tile_threads(Context* ctx, int m, int w) {
    if (!ctx->shuffle || w != subpanel || m > 4096) return 0;
    unsigned count = m > 2048 ? 512 : 256;
    return count <= ctx->max_threads ? count : 0;
}

// Each lane owns a strided set of rows. Select the first maximum by
// reducing (magnitude, row), then exchange only the panel's rows here.
// The fences publish the swaps and updates to the next pivot's readers.
__global__ void lu_panel(float* a, int* pivots, int* info, unsigned m, unsigned w,
                         unsigned lda, unsigned offset) {
    __shared__ float mag[256];
    __shared__ unsigned row[256];
    __shared__ float top[8];
    unsigned lane = threadIdx.x;
    for (unsigned j = 0u; j < w; ++j) {
        float best = -1.0f;
        unsigned idx = m;
        for (unsigned i = j + lane; i < m; i += blockDim.x) {
            float value = fabsf(a[j * lda + i]);
            if (value > best || idx == m) {
                best = value;
                idx = i;
            }
        }
        mag[lane] = best;
        row[lane] = idx;
        __syncthreads();
        for (unsigned s = blockDim.x / 2u; s != 0u; s >>= 1u) {
            if (lane < s) {
                unsigned other = lane + s;
                if (mag[other] > mag[lane] ||
                    (mag[other] == mag[lane] && row[other] < row[lane])) {
                    mag[lane] = mag[other];
                    row[lane] = row[other];
                }
            }
            __syncthreads();
        }
        unsigned p = row[0];
        if (lane == 0u) {
            pivots[j] = int(offset + p + 1u);
            if (mag[0] == 0.0f && info[0] == 0) info[0] = int(offset + j + 1u);
        }
        if (lane < w) {
            unsigned base = lane * lda;
            float x = a[base + p];
            a[base + p] = a[base + j];
            a[base + j] = x;
            top[lane] = x;
        }
        __threadfence_block();
        __syncthreads();
        float d = top[j];
        for (unsigned i = j + 1u + lane; i < m; i += blockDim.x) {
            float l = d == 0.0f ? 0.0f : a[j * lda + i] / d;
            a[j * lda + i] = l;
            for (unsigned col = j + 1u; col < w; ++col)
                a[col * lda + i] -= l * top[col];
        }
        __threadfence_block();
        __syncthreads();
    }
}

// Pivot and solve the remaining columns of the block in one pass.
// Each lane owns one column, including its full sequence of row swaps.
__global__ void lu_block_row(float* a, const int* pivots, unsigned n, unsigned lda,
                              unsigned start, unsigned offset) {
    __shared__ float l[64];
    unsigned c = threadIdx.x;
    unsigned j = start + offset;
    if (c < 64u)
        l[c] = a[(start + c / 8u) * lda + j + c % 8u];
    __syncthreads();
    if (c < n && (c < start || c >= start + 8u)) {
        unsigned base = c * lda;
        float y[8];
        for (unsigned k = 0u; k < 8u; ++k) {
            unsigned ip = unsigned(pivots[j + k] - 1);
            float v = a[base + ip];
            if (ip != j + k) a[base + ip] = a[base + j + k];
            if (c > start) {
                for (unsigned r = 0u; r < k; ++r) v -= l[r * 8u + k] * y[r];
            }
            y[k] = v;
            a[base + j + k] = v;
        }
    }
}

// Apply the same pivot sequence to already factored and trailing columns.
__global__ void swap_rows(float* a, const int* pivots, unsigned n, unsigned lda,
                          unsigned start, unsigned w, unsigned offset) {
    for (unsigned col = blockIdx.x * blockDim.x + threadIdx.x; col < n; col += gridDim.x * blockDim.x) {
        if (col < start || col >= start + w) {
            unsigned base = col * lda;
            for (unsigned j = offset + start; j < offset + start + w; ++j) {
                unsigned p = unsigned(pivots[j] - 1);
                if (p == j) continue;
                float x = a[base + p];
                a[base + p] = a[base + j];
                a[base + j] = x;
            }
        }
    }
}

// Stage B so a bad device pivot can leave every RHS unchanged without a
// host round trip. Undo P after the transposed solve, in reverse order.
__global__ void permute(float* b, float* tmp, const int* pivots, int* info,
                        unsigned n, unsigned nrhs, unsigned ldb, unsigned trans, unsigned commit) {
    unsigned col = blockIdx.x * blockDim.x + threadIdx.x;
    int result = 0;
    if (col < nrhs) {
        if (commit == 0u) {
            for (unsigned i = 0u; i < n; ++i) tmp[col * n + i] = b[col * ldb + i];
        }
        for (unsigned step = 0u; step < n; ++step) {
            unsigned j = trans != 0u ? n - 1u - step : step;
            int ip = pivots[j];
            if (ip <= int(j) || ip > int(n)) result = -7;
            else if (trans == commit) {
                unsigned p = unsigned(ip - 1);
                float x = tmp[col * n + p];
                tmp[col * n + p] = tmp[col * n + j];
                tmp[col * n + j] = x;
            }
        }
        if (commit != 0u && result == 0) {
            for (unsigned i = 0u; i < n; ++i) b[col * ldb + i] = tmp[col * n + i];
        }
        if (col == 0u) info[0] = result;
    }
}

// A column belongs to one lane for the entire factorization. The owner of
// column j selects the first largest-magnitude pivot, swaps its two entries
// and broadcasts the multipliers through shared memory. Other owners swap
// their columns, including entries already stored in L, before the update.
__global__ void getrf(float* a, int* pivots, int* info, unsigned m, unsigned n, unsigned lda) {
    __shared__ float multipliers[64];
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
    __shared__ float rhs[64];
    __shared__ unsigned order[64];
    __shared__ unsigned inverse[64];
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
    __shared__ float v[64];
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

// A whole workgroup constructs each reflector. The scaled norm uses a
// parallel reduction, then 32 lanes per column update the rest of the
// panel. Vector tails live in A, so the panel height is unbounded.
__global__ void qr_panel(float* a, float* tau, unsigned m, unsigned w, unsigned lda) {
    __shared__ float part[256];
    __shared__ float dots[256];
    __shared__ float update[8];
    __shared__ float coeff[1];
    unsigned lane = threadIdx.x;
    for (unsigned j = 0u; j < w; ++j) {
        unsigned base = j * lda;
        float tail = 0.0f;
        for (unsigned i = j + 1u + lane; i < m; i += blockDim.x)
            tail = fmaxf(tail, fabsf(a[base + i]));
        part[lane] = tail;
        __syncthreads();
        for (unsigned s = blockDim.x / 2u; s > 0u; s >>= 1u) {
            if (lane < s) part[lane] = fmaxf(part[lane], part[lane + s]);
            __syncthreads();
        }
        float head = a[base + j];
        float scale = fmaxf(part[0], fabsf(head));
        bool reflect = part[0] != 0.0f;
        __syncthreads();
        if (reflect) {
            float x = head / scale;
            float sum = lane == 0u ? x * x : 0.0f;
            for (unsigned i = j + 1u + lane; i < m; i += blockDim.x) {
                float y = a[base + i] / scale;
                sum += y * y;
            }
            part[lane] = sum;
            __syncthreads();
            for (unsigned s = blockDim.x / 2u; s > 0u; s >>= 1u) {
                if (lane < s) part[lane] += part[lane + s];
                __syncthreads();
            }
            float beta = head < 0.0f ? sqrtf(part[0]) : -sqrtf(part[0]);
            if (lane == 0u) {
                coeff[0] = 1.0f - x / beta;
                tau[j] = coeff[0];
                a[base + j] = scale * beta;
            }
            for (unsigned i = j + 1u + lane; i < m; i += blockDim.x)
                a[base + i] = (a[base + i] / scale) / (x - beta);
            __threadfence_block();
            __syncthreads();
            unsigned col = j + 1u + lane / 32u;
            unsigned r = lane % 32u;
            if (col < w) {
                float dot = 0.0f;
                for (unsigned i = j + 1u + r; i < m; i += 32u)
                    dot += a[base + i] * a[col * lda + i];
                dots[lane] = dot;
            }
            __syncthreads();
            if (lane + j + 1u < w) {
                unsigned c = lane + j + 1u;
                float dot = a[c * lda + j];
                for (unsigned t = 0u; t < 32u; ++t) dot += dots[lane * 32u + t];
                update[c] = coeff[0] * dot;
                a[c * lda + j] -= update[c];
            }
            __syncthreads();
            if (col < w) {
                for (unsigned i = j + 1u + r; i < m; i += 32u) {
                    a[col * lda + i] -= a[base + i] * update[col];
                }
            }
        } else if (lane == 0u) tau[j] = 0.0f;
        __threadfence_block();
        __syncthreads();
    }
}

__global__ void unpack_v(const float* a, const float* tau, float* v, unsigned m, unsigned lda) {
    unsigned j = blockIdx.y;
    for (unsigned i = blockIdx.x * blockDim.x + threadIdx.x; i < m; i += blockDim.x * gridDim.x) {
        float x = 0.0f;
        if (i == j) x = 1.0f;
        else if (i > j && tau[j] != 0.0f) x = a[j * lda + i];
        v[j * m + i] = x;
    }
}

// A skinny WY block needs many long, independent dot products. Share
// the launch for VᵀV and VᵀC so even eight reflectors occupy the GPU.
__global__ void wy_dots(const float* v, const float* c, float* gram, float* x,
                         unsigned order, unsigned ldc) {
    __shared__ float sums[8];
    unsigned lane = threadIdx.x;
    unsigned row = blockIdx.x;
    unsigned col = blockIdx.y;
    float dot = 0.0f;
    for (unsigned i = lane; i < order; i += blockDim.x) {
        float y = col < 8u ? v[col * order + i] : c[(col - 8u) * ldc + i];
        dot += v[row * order + i] * y;
    }
    dot = wave_sum(dot);
    if (lane % 32u == 0u) sums[lane / 32u] = dot;
    __syncthreads();
    if (lane < 32u) {
        dot = wave_sum(lane < 8u ? sums[lane] : 0.0f);
        if (lane == 0u) {
            if (col < 8u) gram[col * 8u + row] = dot;
            else x[(col - 8u) * 8u + row] = dot;
        }
    }
}

// Solve one row of T per 32-lane group. Broadcast each result as
// soon as it is ready so later columns can accumulate in registers.
__global__ void form_t_wave(const float* gram, const float* tau, float* t, unsigned w) {
    unsigned row = blockIdx.x * 4u + threadIdx.x / 32u;
    unsigned col = threadIdx.x % 32u;
    if (row >= w) return;
    float a = row == col ? tau[row] : 0.0f;
    float b = row == col + 32u ? tau[row] : 0.0f;
    float c = row == col + 64u ? tau[row] : 0.0f;
    float d = row == col + 96u ? tau[row] : 0.0f;
    for (unsigned j = row; j < w; ++j) {
        float x = __shfl(j < 32u ? a : j < 64u ? b : j < 96u ? c : d, j % 32u, 32);
        if (col > j && col < w) a -= x * gram[col * w + j] * tau[col];
        if (col + 32u > j && col + 32u < w) b -= x * gram[(col + 32u) * w + j] * tau[col + 32u];
        if (col + 64u > j && col + 64u < w) c -= x * gram[(col + 64u) * w + j] * tau[col + 64u];
        if (col + 96u > j && col + 96u < w) d -= x * gram[(col + 96u) * w + j] * tau[col + 96u];
    }
    if (col < w) t[col * w + row] = a;
    if (col + 32u < w) t[(col + 32u) * w + row] = b;
    if (col + 64u < w) t[(col + 64u) * w + row] = c;
    if (col + 96u < w) t[(col + 96u) * w + row] = d;
}

// Forward, columnwise LARFT. Each lane owns one row of T. All required
// inner products were computed together in G = VᵀV.
__global__ void form_t(const float* gram, const float* tau, float* t, unsigned w) {
    unsigned i = threadIdx.x;
    if (i < w) {
        for (unsigned j = 0u; j < w; ++j) {
            float x = 0.0f;
            if (i == j) x = tau[j];
            if (i < j) {
                for (unsigned p = i; p < j; ++p)
                    x += t[p * w + i] * gram[j * w + p];
                x *= -tau[j];
            }
            t[j * w + i] = x;
        }
    }
}

__global__ void identity(float* a, unsigned m, unsigned n, unsigned lda, unsigned start) {
    for (unsigned j = blockIdx.y; j < n; j += gridDim.y) {
        for (unsigned i = blockIdx.x * blockDim.x + threadIdx.x; i < m; i += blockDim.x * gridDim.x)
            a[j * lda + i] = i == start + j ? 1.0f : 0.0f;
    }
}

uint64_t wy_size(int order, int other, int k, int width = nb) {
    uint64_t w = std::min(k, width);
    return w * (order + 2ull * other + 2 * w);
}

// View a right-side application as a left-side application to Cᵀ.
// ORGQR may overwrite its packed columns once V has been materialized.
hipsolverStatus_t apply_block(Context* ctx, int order, int other, int w, const float* a,
                              int lda, const float* tau, float* c, int ldc, float* v,
                              bool right, bool transpose, int identity_rows = 0) {
    float* gram = v + size_t(order) * w;
    float* t = gram + w * w;
    float* x = t + w * w;
    float* y = x + size_t(w) * other;
    TRY(status(hipLaunchKernelGGL(unpack_v, dim3(groups(order), w), 128, 0, ctx->stream,
                                  a, tau, v, order, lda)));
    if (identity_rows) {
        int start = identity_rows - order;
        TRY(status(hipLaunchKernelGGL(identity, dim3(groups(identity_rows), w), 128, 0,
                                      ctx->stream, c - start, identity_rows, w, ldc, start)));
    }
    bool narrow = ctx->shuffle && w == subpanel && !right && other <= qr_width;
    if (narrow)
        TRY(status(hipLaunchKernelGGL(wy_dots, dim3(w, other + w), 256, 0, ctx->stream,
                                      v, c, gram, x, order, ldc)));
    else
        TRY(status(hipblasSgemm(ctx->blas, HIPBLAS_OP_T, HIPBLAS_OP_N, w, w, order,
                                &one, v, order, v, order, &zero, gram, w)));
    if (ctx->shuffle)
        TRY(status(hipLaunchKernelGGL(form_t_wave, (w + 3) / 4, 128, 0, ctx->stream, gram, tau, t, w)));
    else
        TRY(status(hipLaunchKernelGGL(form_t, 1, qr_width, 0, ctx->stream, gram, tau, t, w)));
    auto op = transpose != right ? HIPBLAS_OP_T : HIPBLAS_OP_N;
    if (!narrow)
        TRY(status(hipblasSgemm(ctx->blas, HIPBLAS_OP_T, right ? HIPBLAS_OP_T : HIPBLAS_OP_N,
                                w, other, order, &one, v, order, c, ldc, &zero, x, w)));
    TRY(status(hipblasSgemm(ctx->blas, op, HIPBLAS_OP_N, w, other, w, &one, t, w,
                            x, w, &zero, y, w)));
    if (right)
        return status(hipblasSgemm(ctx->blas, HIPBLAS_OP_T, HIPBLAS_OP_T, other, order, w,
                                   &minus, y, w, v, order, &one, c, ldc));
    return status(hipblasSgemm(ctx->blas, HIPBLAS_OP_N, HIPBLAS_OP_N, order, other, w,
                               &minus, v, order, y, w, &one, c, ldc));
}

uint64_t qr_size(int m, int n, int k, bool generate) {
    if (m <= nb && n <= nb) return 0;
    if (generate) return wy_size(m, n, k);
    int w = std::min(k, qr_width);
    uint64_t panel = w > subpanel ? wy_size(m, w - subpanel, subpanel) : 0;
    uint64_t trailing = n > w ? wy_size(m, n - w, w, qr_width) : 0;
    return std::max(panel, trailing);
}

hipsolverStatus_t qr_dimensions(hipsolverHandle_t h, int m, int n, int k, int lda, bool generate) {
    if (!h) return HIPSOLVER_STATUS_NOT_INITIALIZED;
    if (m < 0 || n < 0 || k < 0 || lda < std::max(1, m) || (generate && (n > m || k > n)))
        return HIPSOLVER_STATUS_INVALID_VALUE;
    return HIPSOLVER_STATUS_SUCCESS;
}

hipsolverStatus_t qr(hipsolverHandle_t h, int m, int n, int k, float* a, int lda,
                     float* tau, float* work, int lwork, int* info, bool generate) {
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
    if (m <= nb && n <= nb)
        return status(hipLaunchKernelGGL(householder, 1, 128, 0, stream, a, k ? tau : a,
                                         info, m, n, k, lda, unsigned(generate)));
    auto ctx = static_cast<Context*>(h);
    std::lock_guard lock(ctx->submit);
    TRY(workspace(ctx, work, lwork, qr_size(m, n, k, generate), {matrix, coeffs, result}));
    TRY(status(hipMemsetAsync(info, 0, sizeof(int), stream)));
    if (generate && n > k)
        TRY(status(hipLaunchKernelGGL(identity, dim3(groups(m), std::min(n - k, 65535)), 128,
                                      0, stream, a + size_t(k) * lda, m, n - k, lda, k)));
    for (int done = 0; done < k;) {
        int j = generate ? (k - done - 1) / nb * nb : done;
        int w = std::min(generate ? nb : qr_width, k - j);
        float* panel = a + size_t(j) * lda + j;
        if (!generate) {
            // Factor narrow subpanels, then combine their reflectors
            // into a single WY update of the remaining columns.
            for (int p = j; p < j + w; p += subpanel) {
                int b = std::min(subpanel, j + w - p);
                float* sub = a + size_t(p) * lda + p;
                if (auto threads = tile_threads(ctx, m - p, b))
                    TRY(status(hipLaunchKernelGGL(qr_tile, 1, threads, 0, stream, sub, tau + p, m - p, lda)));
                else
                    TRY(status(hipLaunchKernelGGL(qr_panel, 1, 256, 0, stream, sub, tau + p, m - p, b, lda)));
                if (p + b < j + w)
                    TRY(apply_block(ctx, m - p, j + w - p - b, b, sub, lda, tau + p,
                                    sub + size_t(b) * lda, lda, work, false, true));
            }
        }
        int first = generate ? j : j + w;
        if (first < n)
            TRY(apply_block(ctx, m - j, n - first, w, panel, lda, tau + j,
                            a + size_t(first) * lda + j, lda, work, false, !generate, generate ? m : 0));
        done += w;
    }
    return HIPSOLVER_STATUS_SUCCESS;
}
} // namespace

hipsolverStatus_t hipsolverCreate(hipsolverHandle_t* h) {
    if (!h) return HIPSOLVER_STATUS_HANDLE_IS_NULLPTR;
    auto ctx = new (std::nothrow) Context;
    *h = nullptr;
    if (!ctx) return HIPSOLVER_STATUS_ALLOC_FAILED;
    hipDeviceProp_t props{};
    ctx->shuffle = hipGetDeviceProperties(&props, 0) == hipSuccess &&
                   props.hasShuffle && props.warpSize >= 32;
    ctx->max_threads = props.maxThreadsPerBlock;
    auto rc = status(hipblasCreate(&ctx->blas));
    if (rc == HIPSOLVER_STATUS_SUCCESS) *h = ctx;
    else delete ctx;
    return rc;
}
hipsolverStatus_t hipsolverDestroy(hipsolverHandle_t h) {
    if (!h) return HIPSOLVER_STATUS_NOT_INITIALIZED;
    auto ctx = static_cast<Context*>(h);
    auto rc = status(hipblasDestroy(ctx->blas));
    if (ctx->owner) {
        auto release = status(hipUserObjectRelease(ctx->owner));
        if (rc == HIPSOLVER_STATUS_SUCCESS) rc = release;
    }
    delete ctx;
    return rc;
}
hipsolverStatus_t hipsolverSetStream(hipsolverHandle_t h, hipStream_t stream) {
    if (!h) return HIPSOLVER_STATUS_NOT_INITIALIZED;
    auto ctx = static_cast<Context*>(h);
    TRY(status(hipblasSetStream(ctx->blas, stream)));
    ctx->stream = stream;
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
    return report(chol_size(n), lwork);
}
hipsolverStatus_t hipsolverSpotrf(hipsolverHandle_t h, hipsolverFillMode_t uplo,
    int n, float* a, int lda, float* work, int lwork, int* info) {
    auto rc = dimensions(h, uplo, n, lda);
    if (rc != HIPSOLVER_STATUS_SUCCESS) return rc;
    Span result{info, 1};
    if (lwork < 0 || !result.valid()) return HIPSOLVER_STATUS_INVALID_VALUE;
    auto stream = static_cast<Context*>(h)->stream;
    if (!n) return status(hipMemsetAsync(info, 0, sizeof(int), stream));
    Span matrix{a, uint64_t(n - 1) * lda + n};
    if (!matrix.valid() || matrix.overlaps(result)) return HIPSOLVER_STATUS_INVALID_VALUE;
    bool lower = uplo == HIPSOLVER_FILL_MODE_LOWER;
    auto ctx = static_cast<Context*>(h);
    std::lock_guard lock(ctx->submit);
    TRY(workspace(ctx, work, lwork, chol_size(n), {matrix, result}));
    int rs = lower ? 1 : lda, cs = lower ? lda : 1;
    for (int j = 0; j < n; j += chol_width) {
        int width = std::min(chol_width, n - j);
        TRY(chol_update_block(ctx, a, n, lda, rs, cs, j, width, work, info));
        auto base = a + size_t(j) * lda + j;
        for (int p = 0; p < width; p += nb) {
            int w = std::min(nb, width - p);
            TRY(chol_update_block(ctx, base, n - j, lda, rs, cs, p, w, work, info));
            auto d = base + size_t(p) * lda + p;
            TRY(status(hipLaunchKernelGGL(potrf, 1, 256, 0, stream, d, info, w, rs, cs, j + p)));
            int r = n - j - p - w;
            if (!r) break;
            auto panel = d + size_t(w) * rs;
            if (ctx->shuffle)
                TRY(status(hipLaunchKernelGGL(panel_solve, (r + 15) / 16, 256, 0, stream,
                                              d, panel, info, r, rs, cs, cs, rs, 0)));
            else
                TRY(status(hipLaunchKernelGGL(chol_solve_shared, (r + 3) / 4, 256, 0, stream,
                                              d, panel, info, r, rs, cs)));
        }
    }
    return HIPSOLVER_STATUS_SUCCESS;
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
    auto ctx = static_cast<Context*>(h);
    TRY(status(hipMemsetAsync(info, 0, sizeof(int), stream)));
    TRY(solve(ctx, uplo, lower ? HIPBLAS_OP_N : HIPBLAS_OP_T, HIPBLAS_DIAG_NON_UNIT,
              n, nrhs, a, lda, b, ldb));
    return solve(ctx, uplo, lower ? HIPBLAS_OP_T : HIPBLAS_OP_N, HIPBLAS_DIAG_NON_UNIT,
                 n, nrhs, a, lda, b, ldb);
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
    if (m <= nb && n <= nb)
        return status(hipLaunchKernelGGL(getrf, 1, 64, 0, stream, a, ipiv, info, m, n, lda));
    auto ctx = static_cast<Context*>(h);
    TRY(status(hipMemsetAsync(info, 0, sizeof(int), stream)));
    for (int j = 0; j < std::min(m, n);) {
        int w = std::min(lu_width, std::min(m, n) - j);
        float* panel = a + size_t(j) * lda + j;
        // Pivot within the panel first. Columns outside it receive all
        // swaps together, in order, before the block row solve.
        for (int p = j; p < j + w; p += subpanel) {
            int b = std::min(subpanel, j + w - p);
            float* sub = a + size_t(p) * lda + p;
            if (auto threads = tile_threads(ctx, m - p, b))
                TRY(status(hipLaunchKernelGGL(lu_tile, 1, threads, 0, stream, sub, ipiv + p,
                                              info, m - p, lda, p)));
            else
                TRY(status(hipLaunchKernelGGL(lu_panel, 1, 256, 0, stream, sub, ipiv + p,
                                              info, m - p, b, lda, p)));
            if (w > b && b == subpanel)
                TRY(status(hipLaunchKernelGGL(lu_block_row, 1, lu_width, 0, stream, a + size_t(j) * lda,
                                              ipiv, w, lda, p - j, j)));
            else if (w > b)
                TRY(status(hipLaunchKernelGGL(swap_rows, 1, lu_width, 0, stream, a + size_t(j) * lda,
                                              ipiv, w, lda, p - j, b, j)));
            int rest = j + w - p - b;
            if (rest) {
                float* u = sub + size_t(b) * lda;
                TRY(status(hipblasSgemm(ctx->blas, HIPBLAS_OP_N, HIPBLAS_OP_N, m - p - b, rest,
                                        b, &minus, sub + b, lda, u, lda, &one, u + b, lda)));
            }
        }
        if (n > w)
            TRY(status(hipLaunchKernelGGL(swap_rows, groups(n), 128, 0, stream, a, ipiv, n, lda, j, w, 0)));
        j += w;
        if (j == n) break;
        float* u = panel + size_t(w) * lda;
        if (ctx->shuffle && w % nb == 0 && n - j <= 65535 * 16) {
            for (int p = 0; p < w; p += nb) {
                auto l = panel + size_t(p) * lda + p;
                TRY(status(hipLaunchKernelGGL(panel_solve, (n - j + 15) / 16, 256, 0, stream,
                                              l, u + p, info, n - j, 1, lda, 1, lda, 1)));
                if (p + nb < w)
                    TRY(status(hipblasSgemm(ctx->blas, HIPBLAS_OP_N, HIPBLAS_OP_N, w - p - nb,
                                            n - j, nb, &minus, l + nb, lda, u + p, lda,
                                            &one, u + p + nb, lda)));
            }
        } else {
            TRY(solve(ctx, HIPBLAS_FILL_MODE_LOWER, HIPBLAS_OP_N, HIPBLAS_DIAG_UNIT,
                      w, n - j, panel, lda, u, lda));
        }
        if (j < m)
            TRY(status(hipblasSgemm(ctx->blas, HIPBLAS_OP_N, HIPBLAS_OP_N, m - j, n - j,
                                    w, &minus, panel + w, lda, u, lda, &one, u + w, lda)));
    }
    return HIPSOLVER_STATUS_SUCCESS;
}

hipsolverStatus_t hipsolverSgetrs_bufferSize(hipsolverHandle_t h, hipsolverOperation_t trans,
    int n, int nrhs, float* a, int lda, int*, float*, int ldb, int* lwork) {
    if (trans != HIPSOLVER_OP_N && trans != HIPSOLVER_OP_T && trans != HIPSOLVER_OP_C)
        return HIPSOLVER_STATUS_INVALID_ENUM;
    if (nrhs < 0 || ldb < std::max(1, n)) return HIPSOLVER_STATUS_INVALID_VALUE;
    TRY(hipsolverSgetrf_bufferSize(h, n, n, a, lda, lwork));
    return report(n > nb ? uint64_t(n) * std::min(nrhs, rhs_batch) : 0, lwork);
}

static hipsolverStatus_t lu_solve(hipsolverHandle_t h, hipblasOperation_t trans,
    int n, int nrhs, const float* a, int lda, const int* ipiv, float* b, int ldb,
    float* work, int lwork, int* info) {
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
    bool tr = trans != HIPSOLVER_OP_N;
    if (n <= nb)
        return status(hipLaunchKernelGGL(getrs, std::min(nrhs, 65535), 128, 0, stream, a, ipiv, b,
                                         info, n, nrhs, lda, ldb, unsigned(tr)));
    auto ctx = static_cast<Context*>(h);
    std::lock_guard lock(ctx->submit);
    TRY(workspace(ctx, work, lwork, required, {matrix, rhs, pivots, result}));
    for (int j = 0; j < nrhs;) {
        int cols = std::min(rhs_batch, nrhs - j);
        auto src = b + size_t(j) * ldb;
        TRY(status(hipLaunchKernelGGL(permute, groups(cols), 128, 0, stream, src, work, ipiv, info,
                                      n, cols, ldb, unsigned(tr), 0)));
        for (int pass = 0; pass < 2; ++pass) {
            bool upper = tr != (pass == 1);
            TRY(solve(ctx, upper ? HIPBLAS_FILL_MODE_UPPER : HIPBLAS_FILL_MODE_LOWER, trans,
                      upper ? HIPBLAS_DIAG_NON_UNIT : HIPBLAS_DIAG_UNIT, n, cols, a, lda, work, n));
        }
        TRY(status(hipLaunchKernelGGL(permute, groups(cols), 128, 0, stream, src, work, ipiv, info,
                                      n, cols, ldb, unsigned(tr), 1)));
        j += cols;
    }
    return HIPSOLVER_STATUS_SUCCESS;
}
hipsolverStatus_t hipsolverDnSgetrs(hipsolverHandle_t h, hipblasOperation_t trans,
    int n, int nrhs, const float* a, int lda, const int* ipiv, float* b, int ldb, int* info) {
    return lu_solve(h, trans, n, nrhs, a, lda, ipiv, b, ldb, nullptr, 0, info);
}
hipsolverStatus_t hipsolverSgetrs(hipsolverHandle_t h, hipsolverOperation_t trans,
    int n, int nrhs, float* a, int lda, int* ipiv, float* b, int ldb, float* work, int lwork, int* info) {
    if (lwork < 0) return HIPSOLVER_STATUS_INVALID_VALUE;
    return lu_solve(h, trans, n, nrhs, a, lda, ipiv, b, ldb, work, lwork, info);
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
    return report(qr_size(m, n, std::min(m, n), false), lwork);
}
hipsolverStatus_t hipsolverSgeqrf(hipsolverHandle_t h, int m, int n,
    float* a, int lda, float* tau, float* work, int lwork, int* info) {
    return qr(h, m, n, std::min(m, n), a, lda, tau, work, lwork, info, false);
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
    return report(qr_size(m, n, k, true), lwork);
}
hipsolverStatus_t hipsolverDnSorgqr(hipsolverHandle_t h, int m, int n, int k,
    float* a, int lda, const float* tau, float* work, int lwork, int* info) {
    // Only GEQRF writes coefficients.
    return qr(h, m, n, k, a, lda, const_cast<float*>(tau), work, lwork, info, true);
}
hipsolverStatus_t hipsolverSorgqr_bufferSize(hipsolverHandle_t h, int m, int n, int k,
    float* a, int lda, float* tau, int* lwork) {
    return hipsolverDnSorgqr_bufferSize(h, m, n, k, a, lda, tau, lwork);
}
hipsolverStatus_t hipsolverSorgqr(hipsolverHandle_t h, int m, int n, int k,
    float* a, int lda, float* tau, float* work, int lwork, int* info) {
    return hipsolverDnSorgqr(h, m, n, k, a, lda, tau, work, lwork, info);
}

hipsolverStatus_t hipsolverSormqr_bufferSize(hipsolverHandle_t h, hipblasSideMode_t side,
    hipblasOperation_t trans, int m, int n, int k, float*, int lda, float*, float*, int ldc, int* lwork) {
    if (!h) return HIPSOLVER_STATUS_NOT_INITIALIZED;
    if ((side != HIPBLAS_SIDE_LEFT && side != HIPBLAS_SIDE_RIGHT) ||
        (trans != HIPBLAS_OP_N && trans != HIPBLAS_OP_T && trans != HIPBLAS_OP_C))
        return HIPSOLVER_STATUS_INVALID_ENUM;
    bool right = side == HIPBLAS_SIDE_RIGHT;
    int order = right ? n : m;
    if (m < 0 || n < 0 || k < 0 || k > order || lda < std::max(1, order) || ldc < std::max(1, m))
        return HIPSOLVER_STATUS_INVALID_VALUE;
    return report(m && n ? wy_size(order, right ? m : n, k) : 0, lwork);
}

hipsolverStatus_t hipsolverSormqr(hipsolverHandle_t h, hipblasSideMode_t side, hipblasOperation_t trans,
    int m, int n, int k, float* a, int lda, float* tau, float* c, int ldc, float* work, int lwork, int* info) {
    int required;
    TRY(hipsolverSormqr_bufferSize(h, side, trans, m, n, k, a, lda, tau, c, ldc, &required));
    Span result{info, 1};
    if (lwork < 0 || !result.valid()) return HIPSOLVER_STATUS_INVALID_VALUE;
    auto ctx = static_cast<Context*>(h);
    if (!required) return status(hipMemsetAsync(info, 0, sizeof(int), ctx->stream));
    bool right = side == HIPBLAS_SIDE_RIGHT, transpose = trans != HIPBLAS_OP_N;
    int order = right ? n : m;
    Span matrix{a, uint64_t(k - 1) * lda + order}, coeffs{tau, uint64_t(k)};
    Span target{c, uint64_t(n - 1) * ldc + m};
    if (!matrix.valid() || !coeffs.valid() || !target.valid() || matrix.overlaps(coeffs) ||
        matrix.overlaps(target) || coeffs.overlaps(target) || result.overlaps(matrix) ||
        result.overlaps(coeffs) || result.overlaps(target)) return HIPSOLVER_STATUS_INVALID_VALUE;
    std::lock_guard lock(ctx->submit);
    TRY(workspace(ctx, work, lwork, required, {matrix, coeffs, target, result}));
    TRY(status(hipMemsetAsync(info, 0, sizeof(int), ctx->stream)));
    for (int done = 0; done < k;) {
        int j = right != transpose ? done : (k - done - 1) / nb * nb;
        int w = std::min(nb, k - j);
        TRY(apply_block(ctx, order - j, right ? m : n, w, a + size_t(j) * lda + j, lda,
                        tau + j, c + (right ? size_t(j) * ldc : j), ldc, work, right, transpose));
        done += w;
    }
    return HIPSOLVER_STATUS_SUCCESS;
}

namespace {
// Reduce A to a symmetric tridiagonal matrix by Householder similarity.
// Each lane owns one row throughout. Store the reflector under the diagonal
// of B and its coefficient in the corresponding diagonal slot for replay.
__global__ void sytrd(const float* a, float* b, float* d, float* e,
                       unsigned n, unsigned rs, unsigned cs) {
    __shared__ float v[512];
    __shared__ float u[512];
    __shared__ float part[512];
    unsigned i = threadIdx.x;
    float largest = 0.0f;
    if (i < n) {
        for (unsigned j = 0u; j < n; ++j) {
            float x = i >= j ? a[i * rs + j * cs] : a[j * rs + i * cs];
            b[j * n + i] = x;
            largest = fmaxf(largest, fabsf(x));
        }
    }
    part[i] = largest;
    __syncthreads();
    for (unsigned s = blockDim.x / 2u; s > 0u; s >>= 1u) {
        if (i < s) part[i] = fmaxf(part[i], part[i + s]);
        __syncthreads();
    }
    float scale = part[0] == 0.0f ? 1.0f : part[0];
    if (i == 0u) b[n * n] = scale;
    if (i < n) {
        for (unsigned j = 0u; j < n; ++j) b[j * n + i] /= scale;
    }
    __syncthreads();
    for (unsigned k = 0u; k < n; ++k) {
        if (i == k) d[k] = b[k * n + k];
        float x = i > k && i < n ? b[k * n + i] : 0.0f;
        v[i] = x;
        part[i] = x * x;
        __syncthreads();
        for (unsigned s = blockDim.x / 2u; s > 0u; s >>= 1u) {
            if (i < s) part[i] += part[i + s];
            __syncthreads();
        }
        float head = k + 1u < n ? v[k + 1u] : 0.0f;
        float beta = head < 0.0f ? sqrtf(part[0]) : -sqrtf(part[0]);
        __syncthreads();
        float tau = beta == 0.0f ? 0.0f : 1.0f - head / beta;
        if (i == k) {
            e[k] = beta;
            b[k * n + k] = tau;
        }
        if (tau != 0.0f) {
            if (i > k && i < n) {
                v[i] = i == k + 1u ? 1.0f : x / (head - beta);
                b[k * n + i] = v[i];
            }
            __syncthreads();
            float y = 0.0f;
            if (i > k && i < n) {
                float err = 0.0f;
                for (unsigned j = k + 1u; j < n; ++j) {
                    float value = __fsub_rn(b[j * n + i] * v[j], err);
                    float next = __fsub_rn(y, -value);
                    err = __fsub_rn(__fsub_rn(next, y), value);
                    y = next;
                }
            }
            y *= tau;
            part[i] = y * v[i];
            __syncthreads();
            for (unsigned s = blockDim.x / 2u; s > 0u; s >>= 1u) {
                if (i < s) part[i] += part[i + s];
                __syncthreads();
            }
            u[i] = y - (0.5f * tau * part[0]) * v[i];
            __syncthreads();
            if (i > k && i < n) {
                for (unsigned j = k + 1u; j < n; ++j)
                    b[j * n + i] -= v[i] * u[j] + u[i] * v[j];
            }
        }
        __syncthreads();
    }
}

// Implicit shifted QL. Only the tridiagonal recurrence is serial. Each
// row of the eigenvector matrix follows the same sequence of rotations.
__global__ void tridiag_ql(float* a, float* w, float* off, float* b, int* info,
                            unsigned n, unsigned lda, unsigned vectors) {
    __shared__ float d[512];
    __shared__ float e[512];
    __shared__ float sn[512];
    __shared__ float cs[512];
    __shared__ unsigned endcol[1];
    __shared__ unsigned fail[1];
    unsigned row = threadIdx.x;
    if (row == 0u) fail[0] = 0u;
    if (row < n) {
        d[row] = w[row];
        e[row] = off[row];
        if (vectors != 0u) {
            for (unsigned j = 0u; j < n; ++j) a[j * lda + row] = row == j ? 1.0f : 0.0f;
        }
    }
    __syncthreads();
    for (unsigned l = 0u; l < n; ++l) {
        for (unsigned iter = 0u; iter <= 48u; ++iter) {
            if (row == 0u) {
                unsigned m = l;
                while (m + 1u < n &&
                       fabsf(e[m]) > fmaxf(1.0e-18f, 6.0e-8f * (fabsf(d[m]) + fabsf(d[m + 1u]))))
                    ++m;
                endcol[0] = m;
                e[m] = 0.0f;
                if (m > l && iter == 48u) {
                    // LAPACK reports the failed submatrix in vector mode,
                    // otherwise the number of remaining off-diagonals.
                    if (vectors != 0u) fail[0] = (l + 1u) * (n + 1u) + m + 1u;
                    else {
                        for (unsigned i = l; i + 1u < n; ++i)
                            if (e[i] != 0.0f) ++fail[0];
                    }
                } else if (m > l) {
                    float h = 0.5f * (d[l + 1u] - d[l]);
                    float r = sqrtf(h * h + e[l] * e[l]);
                    float g = d[m] - d[l] + e[l] * (e[l] / (h < 0.0f ? h - r : h + r));
                    float s = 1.0f;
                    float c = 1.0f;
                    float p = 0.0f;
                    for (unsigned j = m; j > l; --j) {
                        unsigned i = j - 1u;
                        float f = s * e[i];
                        float t = c * e[i];
                        r = sqrtf(f * f + g * g);
                        e[j] = r;
                        s = r == 0.0f ? 0.0f : f / r;
                        c = r == 0.0f ? 1.0f : g / r;
                        // Correct drift in long chains of single-precision rotations.
                        float corr = 0.5f * fmaf(-s, s, fmaf(-c, c, 1.0f));
                        s = fmaf(corr, s, s);
                        c = fmaf(corr, c, c);
                        sn[i] = s;
                        cs[i] = c;
                        g = d[j] - p;
                        r = (d[i] - g) * s + 2.0f * c * t;
                        p = s * r;
                        d[j] = g + p;
                        g = c * r - t;
                    }
                    d[l] -= p;
                    e[l] = g;
                    e[m] = 0.0f;
                }
            }
            __syncthreads();
            unsigned last = endcol[0];
            if (last == l || fail[0] != 0u) break;
            if (vectors != 0u && row < n) {
                float right = a[last * lda + row];
                for (unsigned j = last; j > l; --j) {
                    float left = a[(j - 1u) * lda + row];
                    a[j * lda + row] = sn[j - 1u] * left + cs[j - 1u] * right;
                    right = cs[j - 1u] * left - sn[j - 1u] * right;
                }
                a[l * lda + row] = right;
            }
            __syncthreads();
        }
        __syncthreads();
        if (fail[0] != 0u) break;
    }
    __syncthreads();
    // Reject nonfinite results before sorting. A NaN would otherwise
    // compare unordered and collide with another column at rank zero.
    if (row == 0u && fail[0] == 0u) {
        for (unsigned j = 0u; j < n; ++j) {
            if (!isfinite(d[j])) fail[0] = j + 1u;
        }
    }
    __syncthreads();
    // Rank ties by original column so every lane has a unique destination.
    if (row < n) {
        unsigned rank = 0u;
        for (unsigned j = 0u; j < n; ++j) {
            if (d[j] < d[row] || (d[j] == d[row] && j < row)) ++rank;
        }
        if (fail[0] != 0u) rank = row;
        float scale = b[n * n];
        w[rank] = d[row] * scale;
        off[row] = e[row] * scale;
        b[n * n + 1u + row] = float(rank);
    }
    if (row == 0u) info[0] = int(fail[0]);
}

// Apply the stored Householder reflectors in reverse to each eigenvector.
__global__ void eigen_backtransform(const float* a, const float* b, float* q, unsigned n, unsigned lda) {
    __shared__ float part[512];
    unsigned i = threadIdx.x;
    unsigned base = blockIdx.x * lda;
    float x = i < n ? a[base + i] : 0.0f;
    for (unsigned k = n - 1u; k > 0u; --k) {
        unsigned col = (k - 1u) * n;
        float v = i >= k && i < n ? b[col + i] : 0.0f;
        part[i] = v * x;
        __syncthreads();
        for (unsigned s = blockDim.x / 2u; s > 0u; s >>= 1u) {
            if (i < s) part[i] += part[i + s];
            __syncthreads();
        }
        x -= (b[col + k - 1u] * part[0]) * v;
        __syncthreads();
    }
    if (i < n) q[unsigned(b[n * n + 1u + blockIdx.x]) * n + i] = x;
}

// One polar refinement Q <- Q + Q (I - QᵀQ)/2 removes roundoff from the
// long product of single-precision rotations. Accumulate the small residual
// separately so the final correction costs only one rounding of each entry.
__global__ void eigen_gram(const float* q, float* g, unsigned n) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned j = blockIdx.y;
    if (i <= j) {
        float sum = 0.0f;
        float err = 0.0f;
        for (unsigned k = 0u; k < n; ++k) {
            float value = __fsub_rn(q[i * n + k] * q[j * n + k], err);
            float next = __fsub_rn(sum, -value);
            err = __fsub_rn(__fsub_rn(next, sum), value);
            sum = next;
        }
        float x = 0.5f * ((i == j ? 1.0f : 0.0f) - sum);
        g[i * n + j] = x;
        if (i != j) g[j * n + i] = x;
    }
}

__global__ void eigen_refine(const float* q, const float* g, float* a, unsigned n, unsigned lda) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned j = blockIdx.y;
    if (i < n) {
        float x = 0.0f;
        for (unsigned k = 0u; k < n; ++k) x += q[k * n + i] * g[j * n + k];
        a[j * lda + i] = q[j * n + i] + x;
    }
}

hipsolverStatus_t eigen_size(hipsolverHandle_t h, hipsolverEigMode_t mode,
                             hipsolverFillMode_t uplo, int n, int lda, int* lwork) {
    TRY(dimensions(h, uplo, n, lda));
    if (mode != HIPSOLVER_EIG_MODE_VECTOR && mode != HIPSOLVER_EIG_MODE_NOVECTOR)
        return HIPSOLVER_STATUS_INVALID_ENUM;
    if (n > 512 || unsigned(n) > static_cast<Context*>(h)->max_threads)
        return HIPSOLVER_STATUS_NOT_SUPPORTED;
    return report(n ? (mode == HIPSOLVER_EIG_MODE_VECTOR ? 2 : 1) * n * n + 2 * n + 1 : 0, lwork);
}

hipsolverStatus_t eigen(hipsolverHandle_t h, hipsolverEigMode_t mode, hipsolverFillMode_t uplo,
                        int n, float* a, int lda, float* d, float* e, float* work, int lwork, int* info) {
    int required;
    TRY(eigen_size(h, mode, uplo, n, lda, &required));
    Span result{info, 1};
    if (lwork < 0 || !result.valid()) return HIPSOLVER_STATUS_INVALID_VALUE;
    auto ctx = static_cast<Context*>(h);
    auto stream = ctx->stream;
    if (!n) return status(hipMemsetAsync(info, 0, sizeof(int), stream));
    Span matrix{a, uint64_t(n - 1) * lda + n}, values{d, uint64_t(n)}, off{e, e ? uint64_t(n) : 0};
    if (!matrix.valid() || !values.valid() || matrix.overlaps(values) || matrix.overlaps(result) ||
        values.overlaps(result) || (e && (!off.valid() || off.overlaps(matrix) ||
        off.overlaps(values) || off.overlaps(result)))) return HIPSOLVER_STATUS_INVALID_VALUE;
    std::lock_guard lock(ctx->submit);
    TRY(workspace(ctx, work, lwork, required, {matrix, values, off, result}));
    // B stores the tridiagonal reduction and then the Gram correction.
    // Scale and permutation follow B, then E and the sorted basis Q.
    if (!e) e = work + n * n + n + 1;
    bool lower = uplo == HIPSOLVER_FILL_MODE_LOWER;
    bool vectors = mode == HIPSOLVER_EIG_MODE_VECTOR;
    unsigned threads = 32;
    while (threads < unsigned(n)) threads *= 2;
    TRY(status(hipLaunchKernelGGL(sytrd, 1, threads, 0, stream, a, work, d, e, n,
                                  lower ? 1 : lda, lower ? lda : 1)));
    TRY(status(hipLaunchKernelGGL(tridiag_ql, 1, threads, 0, stream, a, d, e, work, info,
                                  n, lda, unsigned(vectors))));
    if (vectors) {
        auto q = work + n * n + 2 * n + 1;
        TRY(status(hipLaunchKernelGGL(eigen_backtransform, n, threads, 0, stream, a, work, q, n, lda)));
        dim3 grid(groups(n), n);
        TRY(status(hipLaunchKernelGGL(eigen_gram, grid, 128, 0, stream, q, work, n)));
        TRY(status(hipLaunchKernelGGL(eigen_refine, grid, 128, 0, stream, q, work, a, n, lda)));
    }
    return HIPSOLVER_STATUS_SUCCESS;
}
} // namespace

hipsolverStatus_t hipsolverSsyevd_bufferSize(hipsolverHandle_t h, hipsolverEigMode_t mode,
    hipsolverFillMode_t uplo, int n, float*, int lda, float*, int* lwork) {
    return eigen_size(h, mode, uplo, n, lda, lwork);
}
hipsolverStatus_t hipsolverDnSsyevd_bufferSize(hipsolverHandle_t h, hipsolverEigMode_t mode,
    hipblasFillMode_t uplo, int n, const float*, int lda, const float*, int* lwork) {
    return eigen_size(h, mode, uplo, n, lda, lwork);
}
hipsolverStatus_t hipsolverSsyevd(hipsolverHandle_t h, hipsolverEigMode_t mode,
    hipsolverFillMode_t uplo, int n, float* a, int lda, float* d, float* work, int lwork, int* info) {
    return eigen(h, mode, uplo, n, a, lda, d, nullptr, work, lwork, info);
}
hipsolverStatus_t hipsolverDnSsyevd(hipsolverHandle_t h, hipsolverEigMode_t mode,
    hipblasFillMode_t uplo, int n, float* a, int lda, float* d, float* work, int lwork, int* info) {
    return hipsolverSsyevd(h, mode, uplo, n, a, lda, d, work, lwork, info);
}

namespace aurora::rocsolver {
hipsolverStatus_t syevd(hipsolverHandle_t h, hipsolverEigMode_t mode, hipsolverFillMode_t fill,
                        int n, float* a, int lda, float* d, float* e, int* info) {
    return eigen(h, mode, fill, n, a, lda, d, e, nullptr, 0, info);
}
} // namespace aurora::rocsolver
