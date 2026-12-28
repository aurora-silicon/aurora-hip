#include <hipblas/hipblas.h>

#include <algorithm>
#include <new>

namespace {
constexpr unsigned max_partials = 512;

struct Context {
    hipStream_t stream = nullptr;
    float* workspace = nullptr;
    hipblasPointerMode_t mode = HIPBLAS_POINTER_MODE_HOST;
};

hipblasStatus_t status(hipError_t result) {
    switch (result) {
    case hipSuccess: return HIPBLAS_STATUS_SUCCESS;
    case hipErrorOutOfMemory: return HIPBLAS_STATUS_ALLOC_FAILED;
    case hipErrorInvalidValue:
    case hipErrorInvalidMemcpyDirection:
    case hipErrorInvalidDevicePointer: return HIPBLAS_STATUS_INVALID_VALUE;
    case hipErrorNotSupported: return HIPBLAS_STATUS_NOT_SUPPORTED;
    default: return HIPBLAS_STATUS_EXECUTION_FAILED;
    }
}

hipblasStatus_t scalar(hipblasHandle_t handle, const float* ptr, float& value) {
    if (!ptr) return HIPBLAS_STATUS_INVALID_VALUE;
    auto ctx = static_cast<Context*>(handle);
    if (ctx->mode == HIPBLAS_POINTER_MODE_DEVICE) {
        auto err = hipMemcpyAsync(&value, ptr, sizeof(value), hipMemcpyDeviceToHost, ctx->stream);
        return status(err == hipSuccess ? hipStreamSynchronize(ctx->stream) : err);
    }
    value = *ptr;
    return HIPBLAS_STATUS_SUCCESS;
}

// Descriptor offsets may require stricter alignment than a float. Bind the
// whole allocation and add the subview offset inside the kernel instead.
struct View {
    float* base;
    unsigned offset;
};

bool view(const float* ptr, uint64_t last, View& result) {
    void* base;
    size_t size;
    if (!ptr || hipMemGetAddressRange(&base, &size, const_cast<float*>(ptr)) != hipSuccess)
        return false;
    size_t bytes = reinterpret_cast<uintptr_t>(ptr) - reinterpret_cast<uintptr_t>(base);
    uint64_t offset = bytes / sizeof(float);
    if (bytes % sizeof(float) || offset + last > UINT32_MAX ||
        offset + last >= size / sizeof(float))
        return false;
    result = {static_cast<float*>(base), static_cast<unsigned>(offset)};
    return true;
}

// Negative BLAS increments start at the far end of the vector. The shader
// uses unsigned arithmetic modulo 2^32 after we check both endpoints here.
bool vector_view(const float* ptr, int n, int inc, View& result) {
    uint64_t last = uint64_t(n - 1) * (inc < 0 ? -int64_t(inc) : inc);
    if (!inc || !view(ptr, last, result)) return false;
    if (inc < 0) result.offset += static_cast<unsigned>(last);
    return true;
}

// All Vulkan 1.1 devices support at least 65535 groups per dimension.
// Grid-stride loops cover longer vectors and tall or wide matrices too.
unsigned groups(unsigned count, unsigned width) {
    return std::min(65535u, (count + width - 1) / width);
}

__global__ void transform_kernel(unsigned n, float alpha, const float* x, unsigned x0,
                                 unsigned incx, float* y, unsigned y0, unsigned incy, unsigned add) {
    for (unsigned i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += blockDim.x * gridDim.x) {
        unsigned xi = x0 + i * incx;
        unsigned yi = y0 + i * incy;
        float value = x[xi];
        if (alpha != 1.0f) value *= alpha;
        if (add != 0u) value += y[yi];
        y[yi] = value;
    }
}

hipblasStatus_t transform(Context* ctx, int n, float scale, const float* x, int incx,
                          float* y, int incy, bool add) {
    View vx, vy;
    if (!vector_view(x, n, incx, vx) || !vector_view(y, n, incy, vy))
        return HIPBLAS_STATUS_INVALID_VALUE;
    return status(hipLaunchKernelGGL(transform_kernel, dim3(groups(n, 128)), dim3(128), 0, ctx->stream,
                                     n, scale, vx.base, vx.offset, incx, vy.base, vy.offset, incy, add));
}

// The first launch writes one partial dot product per block. A second launch
// sums those partials without floating-point atomics or a CPU reduction.
__global__ void reduce_kernel(unsigned n, const float* x, unsigned x0, unsigned incx,
                              const float* y, unsigned y0, unsigned incy, unsigned product,
                              float* result, unsigned start) {
    __shared__ float sums[128];
    unsigned lane = threadIdx.x;
    float sum = 0.0f;
    for (unsigned i = blockIdx.x * blockDim.x + lane; i < n; i += blockDim.x * gridDim.x) {
        float term = x[x0 + i * incx];
        if (product != 0u) term *= y[y0 + i * incy];
        sum += term;
    }
    sums[lane] = sum;
    __syncthreads();
    for (unsigned step = 64u; step > 0u; step >>= 1u) {
        if (lane < step) sums[lane] += sums[lane + step];
        __syncthreads();
    }
    if (lane == 0u) result[start + blockIdx.x] = sums[0];
}

bool operation(hipblasOperation_t op) {
    return op == HIPBLAS_OP_N || op == HIPBLAS_OP_T || op == HIPBLAS_OP_C;
}

uint64_t last_element(int rows, int cols, int ld) {
    return uint64_t(cols - 1) * ld + rows - 1;
}

// Require disjoint output spans. Input batches may overlap, including a
// stride of zero for a matrix shared by every batch. Bound the stride before
// multiplying by a 32-bit batch count so the host calculation cannot wrap.
bool matrix_view(const float* ptr, int rows, int cols, int ld, int count, long long stride,
                 bool output, View& result) {
    uint64_t last = last_element(rows, cols, ld);
    if (count == 1) return view(ptr, last, result);
    if (stride < 0 || stride > UINT32_MAX || (output && uint64_t(stride) <= last))
        return false;
    return view(ptr, last + uint64_t(stride) * (count - 1), result);
}

__global__ void sgemm_kernel(unsigned m, unsigned n, unsigned k, float alpha,
                             const float* a, unsigned a0, unsigned ar, unsigned ac,
                             const float* b, unsigned b0, unsigned br, unsigned bc,
                             float beta, float* c, unsigned c0, unsigned cr, unsigned ldc,
                             unsigned batches, unsigned sa, unsigned sb, unsigned sc) {
    for (unsigned batch = blockIdx.z; batch < batches; batch += gridDim.z) {
        unsigned ai = a0 + batch * sa;
        unsigned bi = b0 + batch * sb;
        unsigned ci = c0 + batch * sc;
        for (unsigned col = blockIdx.y * blockDim.y + threadIdx.y; col < n; col += gridDim.y * blockDim.y) {
            for (unsigned row = blockIdx.x * blockDim.x + threadIdx.x; row < m; row += gridDim.x * blockDim.x) {
                float sum = 0.0f;
                for (unsigned p = 0u; p < k; ++p)
                    sum += a[ai + row * ar + p * ac] * b[bi + p * br + col * bc];
                unsigned i = ci + col * ldc + row * cr;
                // BLAS permits uninitialized C when beta is zero, including NaNs.
                float result = alpha * sum;
                if (beta != 0.0f) result += beta * c[i];
                c[i] = result;
            }
        }
    }
}
} // namespace

hipblasStatus_t hipblasCreate(hipblasHandle_t* handle) {
    if (!handle) return HIPBLAS_STATUS_INVALID_VALUE;
    *handle = new (std::nothrow) Context;
    return *handle ? HIPBLAS_STATUS_SUCCESS : HIPBLAS_STATUS_ALLOC_FAILED;
}

hipblasStatus_t hipblasDestroy(hipblasHandle_t handle) {
    if (!handle) return HIPBLAS_STATUS_NOT_INITIALIZED;
    auto ctx = static_cast<Context*>(handle);
    auto err = hipFree(ctx->workspace);
    delete ctx;
    return status(err);
}

hipblasStatus_t hipblasSetStream(hipblasHandle_t handle, hipStream_t stream) {
    if (!handle) return HIPBLAS_STATUS_NOT_INITIALIZED;
    auto ctx = static_cast<Context*>(handle);
    if (ctx->stream != stream && ctx->workspace) {
        auto err = hipStreamSynchronize(ctx->stream);
        if (err != hipSuccess) return status(err);
    }
    ctx->stream = stream;
    return HIPBLAS_STATUS_SUCCESS;
}

hipblasStatus_t hipblasGetStream(hipblasHandle_t handle, hipStream_t* stream) {
    if (!handle) return HIPBLAS_STATUS_NOT_INITIALIZED;
    if (!stream) return HIPBLAS_STATUS_INVALID_VALUE;
    *stream = static_cast<Context*>(handle)->stream;
    return HIPBLAS_STATUS_SUCCESS;
}

hipblasStatus_t hipblasSetPointerMode(hipblasHandle_t handle, hipblasPointerMode_t mode) {
    if (!handle) return HIPBLAS_STATUS_NOT_INITIALIZED;
    if (mode != HIPBLAS_POINTER_MODE_HOST && mode != HIPBLAS_POINTER_MODE_DEVICE)
        return HIPBLAS_STATUS_INVALID_ENUM;
    static_cast<Context*>(handle)->mode = mode;
    return HIPBLAS_STATUS_SUCCESS;
}

hipblasStatus_t hipblasGetPointerMode(hipblasHandle_t handle, hipblasPointerMode_t* mode) {
    if (!handle) return HIPBLAS_STATUS_NOT_INITIALIZED;
    if (!mode) return HIPBLAS_STATUS_INVALID_VALUE;
    *mode = static_cast<Context*>(handle)->mode;
    return HIPBLAS_STATUS_SUCCESS;
}

hipblasStatus_t hipblasSaxpy(hipblasHandle_t handle, int n, const float* alpha,
                             const float* x, int incx, float* y, int incy) {
    if (!handle) return HIPBLAS_STATUS_NOT_INITIALIZED;
    if (n <= 0) return HIPBLAS_STATUS_SUCCESS;
    if (!incx || !incy) return HIPBLAS_STATUS_INVALID_VALUE;
    float scale;
    auto err = scalar(handle, alpha, scale);
    if (err != HIPBLAS_STATUS_SUCCESS || scale == 0) return err;

    return transform(static_cast<Context*>(handle), n, scale, x, incx, y, incy, true);
}

hipblasStatus_t hipblasScopy(hipblasHandle_t handle, int n, const float* x, int incx,
                             float* y, int incy) {
    if (!handle) return HIPBLAS_STATUS_NOT_INITIALIZED;
    if (n <= 0) return HIPBLAS_STATUS_SUCCESS;
    return transform(static_cast<Context*>(handle), n, 1, x, incx, y, incy, false);
}

hipblasStatus_t hipblasSscal(hipblasHandle_t handle, int n, const float* alpha, float* x, int incx) {
    if (!handle) return HIPBLAS_STATUS_NOT_INITIALIZED;
    if (n <= 0 || incx <= 0) return HIPBLAS_STATUS_SUCCESS;
    float scale;
    auto err = scalar(handle, alpha, scale);
    if (err != HIPBLAS_STATUS_SUCCESS || scale == 1) return err;
    return transform(static_cast<Context*>(handle), n, scale, x, incx, x, incx, false);
}

hipblasStatus_t hipblasSdot(hipblasHandle_t handle, int n, const float* x, int incx,
                            const float* y, int incy, float* result) {
    if (!handle) return HIPBLAS_STATUS_NOT_INITIALIZED;
    if (!result) return HIPBLAS_STATUS_INVALID_VALUE;
    auto ctx = static_cast<Context*>(handle);
    bool host = ctx->mode == HIPBLAS_POINTER_MODE_HOST;
    if (n <= 0) {
        if (!host) return status(hipMemsetAsync(result, 0, sizeof(float), ctx->stream));
        *result = 0;
        return HIPBLAS_STATUS_SUCCESS;
    }
    View vx, vy, dst{};
    if (!vector_view(x, n, incx, vx) || !vector_view(y, n, incy, vy) ||
        (!host && !view(result, 0, dst))) return HIPBLAS_STATUS_INVALID_VALUE;
    unsigned count = std::min(max_partials, groups(n, 512));
    if ((host || count > 1) && !ctx->workspace) {
        auto err = hipMalloc(&ctx->workspace, (max_partials + 1) * sizeof(float));
        if (err != hipSuccess) return status(err);
    }
    if (host) dst = {ctx->workspace, max_partials};
    View partial = count == 1 ? dst : View{ctx->workspace, 0};
    auto err = hipLaunchKernelGGL(reduce_kernel, dim3(count), dim3(128), 0, ctx->stream, n,
                                  vx.base, vx.offset, incx, vy.base, vy.offset, incy, 1,
                                  partial.base, partial.offset);
    if (err != hipSuccess) return status(err);
    if (count > 1) {
        err = hipLaunchKernelGGL(reduce_kernel, dim3(1), dim3(128), 0, ctx->stream, count,
                                 partial.base, 0, 1, partial.base, 0, 1, 0, dst.base, dst.offset);
        if (err != hipSuccess) return status(err);
    }
    if (!host) return HIPBLAS_STATUS_SUCCESS;
    err = hipMemcpyAsync(result, dst.base + dst.offset, sizeof(float), hipMemcpyDeviceToHost, ctx->stream);
    return status(err == hipSuccess ? hipStreamSynchronize(ctx->stream) : err);
}

hipblasStatus_t hipblasSgemv(hipblasHandle_t handle, hipblasOperation_t trans, int m, int n,
                             const float* alpha, const float* a, int lda, const float* x,
                             int incx, const float* beta, float* y, int incy) {
    if (!handle) return HIPBLAS_STATUS_NOT_INITIALIZED;
    if (!operation(trans)) return HIPBLAS_STATUS_INVALID_ENUM;
    if (m < 0 || n < 0 || lda < std::max(1, m) || !incx || !incy)
        return HIPBLAS_STATUS_INVALID_VALUE;
    if (!m || !n) return HIPBLAS_STATUS_SUCCESS;
    float scaleA, scaleY;
    auto err = scalar(handle, alpha, scaleA);
    if (err != HIPBLAS_STATUS_SUCCESS) return err;
    err = scalar(handle, beta, scaleY);
    if (err != HIPBLAS_STATUS_SUCCESS) return err;
    if (scaleA == 0 && scaleY == 1) return HIPBLAS_STATUS_SUCCESS;

    bool ta = trans != HIPBLAS_OP_N;
    int rows = ta ? n : m;
    int k = scaleA == 0 ? 0 : (ta ? m : n);
    View vy;
    if (!vector_view(y, rows, incy, vy)) return HIPBLAS_STATUS_INVALID_VALUE;
    View va = vy, vx = vy;
    if (k && (!view(a, last_element(m, n, lda), va) || !vector_view(x, k, incx, vx)))
        return HIPBLAS_STATUS_INVALID_VALUE;
    // The vector is a single column. Its row stride is the BLAS increment.
    auto stream = static_cast<Context*>(handle)->stream;
    return status(hipLaunchKernelGGL(sgemm_kernel, dim3(groups(rows, 128)), dim3(128), 0, stream,
                                     rows, 1, k, scaleA, va.base, va.offset, ta ? lda : 1, ta ? 1 : lda,
                                     vx.base, vx.offset, incx, 0, scaleY, vy.base, vy.offset, incy, 0,
                                     1, 0, 0, 0));
}

hipblasStatus_t hipblasSgemm(hipblasHandle_t handle, hipblasOperation_t transA,
                             hipblasOperation_t transB, int m, int n, int k,
                             const float* alpha, const float* a, int lda,
                             const float* b, int ldb, const float* beta, float* c, int ldc) {
    return hipblasSgemmStridedBatched(handle, transA, transB, m, n, k, alpha, a, lda, 0,
                                      b, ldb, 0, beta, c, ldc, 0, 1);
}

hipblasStatus_t hipblasSgemmStridedBatched(
    hipblasHandle_t handle, hipblasOperation_t transA, hipblasOperation_t transB,
    int m, int n, int k, const float* alpha, const float* a, int lda, long long strideA,
    const float* b, int ldb, long long strideB, const float* beta, float* c, int ldc,
    long long strideC, int batchCount) {
    if (!handle) return HIPBLAS_STATUS_NOT_INITIALIZED;
    if (!operation(transA) || !operation(transB)) return HIPBLAS_STATUS_INVALID_ENUM;
    bool ta = transA != HIPBLAS_OP_N, tb = transB != HIPBLAS_OP_N;
    if (m < 0 || n < 0 || k < 0 || batchCount < 0 || lda < std::max(1, ta ? k : m) ||
        ldb < std::max(1, tb ? n : k) || ldc < std::max(1, m))
        return HIPBLAS_STATUS_INVALID_VALUE;
    if (!m || !n || !batchCount) return HIPBLAS_STATUS_SUCCESS;
    float scaleA = 0, scaleC;
    auto err = scalar(handle, beta, scaleC);
    if (err != HIPBLAS_STATUS_SUCCESS) return err;
    if (k) {
        err = scalar(handle, alpha, scaleA);
        if (err != HIPBLAS_STATUS_SUCCESS) return err;
    }
    if (scaleA == 0) k = 0;
    if (!k && scaleC == 1) return HIPBLAS_STATUS_SUCCESS;

    View vc;
    if (!matrix_view(c, m, n, ldc, batchCount, strideC, true, vc))
        return HIPBLAS_STATUS_INVALID_VALUE;
    // With no product, A and B need not exist. Supply valid descriptors for
    // the unused shader arguments and let the empty reduction produce zero.
    View va = vc, vb = vc;
    if (k && (!matrix_view(a, ta ? k : m, ta ? m : k, lda, batchCount, strideA, false, va) ||
              !matrix_view(b, tb ? n : k, tb ? k : n, ldb, batchCount, strideB, false, vb)))
        return HIPBLAS_STATUS_INVALID_VALUE;
    auto stream = static_cast<Context*>(handle)->stream;
    dim3 grid(groups(m, 16), groups(n, 8), groups(batchCount, 1));
    return status(hipLaunchKernelGGL(sgemm_kernel, grid, dim3(16, 8), 0, stream, m, n, k, scaleA,
                                     va.base, va.offset, ta ? lda : 1, ta ? 1 : lda,
                                     vb.base, vb.offset, tb ? ldb : 1, tb ? 1 : ldb,
                                     scaleC, vc.base, vc.offset, 1, ldc, batchCount,
                                     strideA, strideB, strideC));
}
