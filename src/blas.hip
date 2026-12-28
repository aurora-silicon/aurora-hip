#include <hipblas/hipblas.h>

#include <algorithm>
#include <new>

namespace {
struct Context {
    hipblasPointerMode_t mode = HIPBLAS_POINTER_MODE_HOST;
};

hipblasStatus_t status(hipError_t result) {
    switch (result) {
    case hipSuccess: return HIPBLAS_STATUS_SUCCESS;
    case hipErrorOutOfMemory: return HIPBLAS_STATUS_ALLOC_FAILED;
    case hipErrorInvalidValue:
    case hipErrorInvalidDevicePointer: return HIPBLAS_STATUS_INVALID_VALUE;
    case hipErrorNotSupported: return HIPBLAS_STATUS_NOT_SUPPORTED;
    default: return HIPBLAS_STATUS_EXECUTION_FAILED;
    }
}

hipblasStatus_t scalar(hipblasHandle_t handle, const float* ptr, float& value) {
    if (!ptr) return HIPBLAS_STATUS_INVALID_VALUE;
    if (static_cast<Context*>(handle)->mode == HIPBLAS_POINTER_MODE_DEVICE)
        return status(hipMemcpy(&value, ptr, sizeof(value), hipMemcpyDeviceToHost));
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

// All Vulkan 1.1 devices support at least 65535 groups per dimension.
// Grid-stride loops cover longer vectors and tall or wide matrices too.
unsigned groups(unsigned count, unsigned width) {
    return std::min(65535u, (count + width - 1) / width);
}

__global__ void saxpy_kernel(unsigned n, float alpha, const float* x, unsigned x0,
                             unsigned incx, float* y, unsigned y0, unsigned incy) {
    for (unsigned i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += blockDim.x * gridDim.x) {
        unsigned xi = x0 + i * incx;
        unsigned yi = y0 + i * incy;
        y[yi] = alpha * x[xi] + y[yi];
    }
}

bool operation(hipblasOperation_t op) {
    return op == HIPBLAS_OP_N || op == HIPBLAS_OP_T || op == HIPBLAS_OP_C;
}

uint64_t last_element(int rows, int cols, int ld) {
    return uint64_t(cols - 1) * ld + rows - 1;
}

__global__ void sgemm_kernel(unsigned m, unsigned n, unsigned k, float alpha,
                             const float* a, unsigned a0, unsigned ar, unsigned ac,
                             const float* b, unsigned b0, unsigned br, unsigned bc,
                             float beta, float* c, unsigned c0, unsigned ldc) {
    for (unsigned col = blockIdx.y * blockDim.y + threadIdx.y; col < n; col += gridDim.y * blockDim.y) {
        for (unsigned row = blockIdx.x * blockDim.x + threadIdx.x; row < m; row += gridDim.x * blockDim.x) {
            float sum = 0.0f;
            for (unsigned p = 0u; p < k; ++p)
                sum += a[a0 + row * ar + p * ac] * b[b0 + p * br + col * bc];
            unsigned i = c0 + col * ldc + row;
            // BLAS permits uninitialized C when beta is zero, including NaNs.
            float result = alpha * sum;
            if (beta != 0.0f) result += beta * c[i];
            c[i] = result;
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
    delete static_cast<Context*>(handle);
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

    // Negative BLAS increments start at the far end of the given allocation.
    // Unsigned 32-bit addition in the shader implements the signed step modulo
    // 2^32 after validation of both endpoints here.
    auto span = [n](int inc) { return uint64_t(n - 1) * (inc < 0 ? -int64_t(inc) : inc); };
    View vx, vy;
    if (!view(x, span(incx), vx) || !view(y, span(incy), vy))
        return HIPBLAS_STATUS_INVALID_VALUE;
    if (incx < 0) vx.offset += static_cast<unsigned>(span(incx));
    if (incy < 0) vy.offset += static_cast<unsigned>(span(incy));
    hipLaunchKernelGGL(saxpy_kernel, dim3(groups(n, 128)), dim3(128), 0, nullptr,
                       n, scale, vx.base, vx.offset, incx, vy.base, vy.offset, incy);
    return status(hipGetLastError());
}

hipblasStatus_t hipblasSgemm(hipblasHandle_t handle, hipblasOperation_t transA,
                             hipblasOperation_t transB, int m, int n, int k,
                             const float* alpha, const float* a, int lda,
                             const float* b, int ldb, const float* beta, float* c, int ldc) {
    if (!handle) return HIPBLAS_STATUS_NOT_INITIALIZED;
    if (!operation(transA) || !operation(transB)) return HIPBLAS_STATUS_INVALID_ENUM;
    bool ta = transA != HIPBLAS_OP_N, tb = transB != HIPBLAS_OP_N;
    if (m < 0 || n < 0 || k < 0 || lda < std::max(1, ta ? k : m) ||
        ldb < std::max(1, tb ? n : k) || ldc < std::max(1, m))
        return HIPBLAS_STATUS_INVALID_VALUE;
    if (!m || !n) return HIPBLAS_STATUS_SUCCESS;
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
    if (!view(c, last_element(m, n, ldc), vc)) return HIPBLAS_STATUS_INVALID_VALUE;
    // With no product, A and B need not exist. Supply valid descriptors for
    // the unused shader arguments and let the empty reduction produce zero.
    View va = vc, vb = vc;
    if (k && (!view(a, last_element(ta ? k : m, ta ? m : k, lda), va) ||
              !view(b, last_element(tb ? n : k, tb ? k : n, ldb), vb)))
        return HIPBLAS_STATUS_INVALID_VALUE;
    hipLaunchKernelGGL(sgemm_kernel, dim3(groups(m, 16), groups(n, 8)), dim3(16, 8), 0, nullptr,
                       m, n, k, scaleA, va.base, va.offset, ta ? lda : 1, ta ? 1 : lda,
                       vb.base, vb.offset, tb ? ldb : 1, tb ? 1 : ldb, scaleC, vc.base, vc.offset, ldc);
    return status(hipGetLastError());
}
