// SPDX-License-Identifier: MIT
// Host launch validation and row-major dispatch to Aurora's hipBLAS.
#define AURORA_MOE_INTERNAL
#include <algorithm>
#include <aurora/moe.h>
#include <hipblas/hipblas.h>

namespace {
using namespace aurora::moe;
using I = int64_t;
using S = hipStream_t;
using E = hipError_t;
using D = hipDataType;
constexpr E invalid = hipErrorInvalidValue;
bool fp(D d) { return d == HIP_R_32F || d == HIP_R_16F || d == HIP_R_16BF; }
bool slots(I rows, int k) { return k >= 1 && k <= 16 && rows >= 0 && rows <= INT32_MAX / k; }
bool routing(I rows, int e, int k, int renorm) {
    return slots(rows, k) && e >= 2 && e <= 256 && k <= e && (renorm == 0 || renorm == 1);
}
bool matrix(D d, I rows, int k, I dim) {
    return fp(d) && slots(rows, k) && dim > 0 && rows * k <= INT64_MAX / 4 / dim;
}
int vectorize(D d, const void* x, const void* y, I dim) {
    return !(dim % (d == HIP_R_32F ? 4 : 8)) &&
           !((reinterpret_cast<uintptr_t>(x) | reinterpret_cast<uintptr_t>(y)) & 15);
}
template <class... Args> E launch(Kernel op, D d, I grid, S stream, Args... args) {
    if (!grid)
        return hipSuccess;
    void* params[] = {&args...};
    // Use a second grid dimension for large optimizer tensors so independent
    // 256-element blocks need not serialize at the Vulkan X limit.
    I y = op == Adam ? std::min<I>(65535, (grid + 65534) / 65535) : 1;
    I x = std::min<I>(65535, (grid + y - 1) / y);
    return hipLaunchKernel(kernel(op, d), dim3(unsigned(x), unsigned(y)), dim3(block), params, 0,
                           stream);
}

E status(hipblasStatus_t rc) {
    switch (rc) {
    case HIPBLAS_STATUS_SUCCESS:
        return hipSuccess;
    case HIPBLAS_STATUS_ALLOC_FAILED:
        return hipErrorOutOfMemory;
    case HIPBLAS_STATUS_INVALID_VALUE:
        return invalid;
    case HIPBLAS_STATUS_NOT_SUPPORTED:
        return hipErrorNotSupported;
    default:
        return hipErrorUnknown;
    }
}
} // namespace

extern "C" {
E auroraMoeTopkSoftmaxForward(const void* x, int* ids, float* w, D d, I rows, int e, int k,
                              int renorm, S s) {
    if (!fp(d) || !routing(rows, e, k, renorm) || (rows && (!x || !ids || !w)))
        return invalid;
    return launch(Router, d, rows, s, x, ids, w, rows, e, k, renorm);
}
E auroraMoeTopkSoftmaxBackward(const float* dw, const void* x, const int* ids, const float* w,
                               void* dx, D d, I rows, int e, int k, int renorm, S s) {
    if (!fp(d) || !routing(rows, e, k, renorm) || (rows && (!dw || !x || !ids || !w || !dx)))
        return invalid;
    return launch(RouterGrad, d, rows, s, dw, x, ids, w, dx, rows, e, k, renorm);
}
E auroraMoeCountAndSort(const int* ids, int* counts, int* offsets, int* map, int* inv, I rows,
                        int k, int e, S s) {
    if (!routing(rows, e, k, 0) || !counts || !offsets || (rows && (!ids || !map || !inv)))
        return invalid;
    if (auto rc = launch(Count, HIP_R_32F, e, s, ids, counts, rows * k))
        return rc;
    return launch(Sort, HIP_R_32F, e, s, ids, counts, offsets, map, inv, rows * k);
}
E auroraMoePermute(const void* x, const int* map, void* y, D d, I rows, int k, I dim, S s) {
    if (!matrix(d, rows, k, dim) || (rows && (!x || !map || !y)))
        return invalid;
    return launch(Gather, d, rows * k, s, x, map, y, rows * k, k, dim, vectorize(d, x, y, dim));
}
E auroraMoeUnpermuteWeighted(const void* x, const int* inv, const float* w, void* y, D d, I rows,
                             int k, I dim, S s) {
    if (!matrix(d, rows, k, dim) || (rows && (!x || !inv || !w || !y)))
        return invalid;
    return launch(Combine, d, rows, s, x, inv, w, y, rows, k, dim, vectorize(d, x, y, dim));
}
E auroraMoeUnpermuteBackward(const void* dy, const void* x, const int* inv, const float* w,
                             void* dx, float* dw, D d, I rows, int k, I dim, S s) {
    if (!matrix(d, rows, k, dim) || (rows && (!dy || !x || !inv || !w || !dx || !dw)))
        return invalid;
    return launch(CombineGrad, d, rows * k, s, dy, x, inv, w, dx, dw, rows * k, k, dim);
}

E auroraMoeGroupedGemm(const void* A, const void* B, void* C, const int* offsets, D d, int experts,
                       int K, int N, int mode, float alpha, float beta, S stream) {
    if (!fp(d) || !offsets || experts < 1 || experts > 256 || K <= 0 || N <= 0 ||
        mode < AURORA_MOE_FWD || mode > AURORA_MOE_BWD_W)
        return invalid;
    const int bytes = d == HIP_R_32F ? 4 : 2;
    const I plane = I(K) * N;
    if (plane > INT64_MAX / bytes / experts)
        return invalid;
    hipPointerAttribute_t attr{};
    if (auto rc = hipPointerGetAttributes(&attr, offsets))
        return rc;
    int host[257];
    if (attr.devicePointer) {
        hipStreamCaptureStatus capture;
        if (auto rc = hipStreamIsCapturing(stream, &capture))
            return rc;
        if (capture != hipStreamCaptureStatusNone)
            return hipErrorStreamCaptureUnsupported;
        if (auto rc = hipMemcpyAsync(host, offsets, (experts + 1) * sizeof(int), hipMemcpyDefault,
                                     stream))
            return rc;
        if (auto rc = hipStreamSynchronize(stream))
            return rc;
        offsets = host;
    }
    if (offsets[0] != 0)
        return invalid;
    for (int e = 0; e < experts; ++e)
        if (offsets[e + 1] < offsets[e])
            return invalid;
    const bool fwd = mode == AURORA_MOE_FWD, dw = mode == AURORA_MOE_BWD_W;
    const I total = offsets[experts];
    if (total > INT64_MAX / bytes / std::max(K, N) || (total && (!A || !B || !C)) || (dw && !C))
        return invalid;
    hipblasHandle_t h;
    if (auto rc = status(hipblasCreate(&h)))
        return rc;
    E rc = status(hipblasSetStream(h, stream));
    for (int e = 0; e < experts && !rc; ++e) {
        I start = offsets[e];
        int m = offsets[e + 1] - start;
        if (!m) {
            if (dw && beta != 1.f) {
                // Coalesce consecutive empty planes, common with small batches.
                I first = e;
                while (e + 1 < experts && offsets[e + 2] == start)
                    ++e;
                I n = (e - first + 1) * plane;
                auto dst = static_cast<char*>(C) + first * plane * bytes;
                rc = beta == 0.f ? hipMemsetAsync(dst, 0, n * bytes, stream)
                                 : auroraBinaryOp(dst, nullptr, dst, d, AURORA_MUL, 1.f, beta, 0,
                                                  nullptr, nullptr, nullptr, n, stream);
            }
            continue;
        }
        // Column-major hipBLAS computes C^T. The three products are
        // W X^T, W^T dY^T and X^T dY, respectively.
        const int inner = fwd ? K : N;
        const int out = fwd ? N : K;
        auto a = static_cast<const char*>(A) + start * inner * bytes;
        auto b = static_cast<const char*>(B) + (dw ? start * K : e * plane) * bytes;
        auto c = static_cast<char*>(C) + (dw ? e * plane : start * out) * bytes;
        rc = status(hipblasGemmEx(h, fwd ? HIPBLAS_OP_T : HIPBLAS_OP_N,
                                  dw ? HIPBLAS_OP_T : HIPBLAS_OP_N, out, dw ? N : m, dw ? m : inner,
                                  &alpha, b, d, K, a, d, inner, &beta, c, d, out,
                                  HIPBLAS_COMPUTE_32F, HIPBLAS_GEMM_DEFAULT));
    }
    E destroy = status(hipblasDestroy(h));
    return rc ? rc : destroy;
}

E auroraAdamW8bitStep(void* p, const void* g, int8_t* mq, float* ms, uint8_t* vq, float* vs,
                      float* master, D d, D gt, I n, int size, float lr, float b1, float b2,
                      float eps, float decay, float bc1, float bc2, float scale, S s) {
    if (!fp(d) || !fp(gt) || n < 0 || n > INT64_MAX / 4 || size != block ||
        (n && (!p || !g || !mq || !ms || !vq || !vs)) ||
        !(lr >= 0 && b1 >= 0 && b1 < 1 && b2 >= 0 && b2 < 1 && eps >= 0 && decay >= 0 && bc1 > 0 &&
          bc2 > 0))
        return invalid;
    return launch(Adam, d, (n + block - 1) / block, s, p, g, mq, ms, vq, vs, master, int(gt), n, lr,
                  b1, b2, eps, decay, bc1, bc2, scale);
}
} // extern "C"
