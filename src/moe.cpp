// SPDX-License-Identifier: MIT
// Host validation, device-routed grouped GEMMs and host-offset hipBLAS dispatch.
#define AURORA_MOE_INTERNAL
#include <algorithm>
#include <aurora/moe.h>
#include <hipblas/hipblas.h>
#include <cstdlib>
#include <cstring>
#include "moe_shaders.hpp"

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

// Device offsets are dynamic graph inputs. Bound the row count by all
// activation allocations without reading any routing data on the host.
E grouped(const void* a, const void* b, void* c, const int* offsets, D d, int experts,
          unsigned k, unsigned n, int mode, float alpha, float beta, S stream) {
    const bool fwd = mode == AURORA_MOE_FWD, dw = mode == AURORA_MOE_BWD_W;
    const unsigned bytes = d == HIP_R_32F ? 4 : 2;
    const unsigned inner = fwd ? k : n, cols = fwd ? n : k;
    hipDeviceProp_t props{};
    if (auto rc = hipGetDeviceProperties(&props, 0))
        return rc;
    auto available = [](const void* ptr, unsigned alignment) -> size_t {
        void* base{};
        size_t size{};
        if (!ptr || uintptr_t(ptr) % alignment ||
            hipMemGetAddressRange(&base, &size, const_cast<void*>(ptr)) != hipSuccess)
            return 0;
        return size - (uintptr_t(ptr) - uintptr_t(base));
    };
    const size_t as = available(a, bytes), bs = available(b, bytes), cs = available(c, bytes);
    if (available(offsets, 4) < (experts + 1) * sizeof(int) || (a && !as) || (b && !bs) ||
        (c && !cs) || (dw && !c))
        return hipErrorInvalidDevicePointer;
    size_t capacity = std::min<size_t>(INT32_MAX, as / bytes / inner);
    capacity = std::min(capacity, dw ? bs / bytes / k : cs / bytes / cols);
    if ((dw ? cs : bs) / bytes < size_t(experts) * k * n) {
        if (dw || b)
            return hipErrorInvalidValue;
        capacity = 0;
    }

    if (!dw && !capacity)
        return hipSuccess;
    // Limit the number of workers for tensor views into large allocations.
    // Each worker strides until its expert is exhausted.
    const unsigned workers = std::clamp(1024u / experts, 4u, 128u);
    const auto addresses = uintptr_t(a) | uintptr_t(b) | uintptr_t(c);
    // launch() may bind up to 255 extra bytes before an unaligned subview.
    const size_t window = (props.memPitch - 255) / bytes;
    if ((addresses & 3) || size_t(experts) * k * n > window ||
        capacity * std::max(k, n) > window || cols > 65535 * 64 || (dw && n > 65535 * 32)) {
        I K = k, N = n;
        int limit = int(capacity);
        if (!a) a = c;
        if (!b) b = c;
        void* args[] = {&a, &b, &c, &offsets, &K, &N, &mode, &alpha, &beta, &limit};
        dim3 grid(std::min(65535u, (cols + 15) / 16),
                  dw ? std::min(65535u, (n + 15) / 16) : workers, experts);
        return hipLaunchKernel(kernel(WideGemm, d), grid, dim3(block), args, 0, stream);
    }
    const auto caps = aurora::coopMatrixCaps();
    const auto feature = d == HIP_R_16BF ? aurora::CoopMatBF16_16x16x16_F32
                                          : aurora::CoopMatFP16_16x16x16_F32;
    const unsigned sg = caps.subgroupSize;
    const bool aligned = !(addresses & 15);
    const bool coop = d != HIP_R_32F && (caps.mask & feature) && (sg == 32 || sg == 64) &&
                      aligned && cols % 64 == 0 && (dw ? n % 64 == 0 : inner % 16 == 0);
    const unsigned type = d == HIP_R_32F ? 2 : d == HIP_R_16BF ? 1 : 0;
    const auto* variants = aurora::moe_spv::shaders + 9 * type + mode;
    const bool packed = !coop && d == HIP_R_16BF && aligned && !(k % 64 || n % 64);
    const auto& shader = packed ? aurora::moe_spv::shaders[21 + mode]
                                : variants[coop ? (sg == 32 ? 3 : 6) : 0];
    if (shader.shared > props.sharedMemPerBlock || shader.threads > caps.maxInvocations)
        return hipErrorNotSupported;
    const unsigned tiles = (unsigned(capacity) + shader.rows - 1) / shader.rows;
    dim3 grid((cols + 63) / 64, dw ? (n + shader.rows - 1) / shader.rows
                                  : std::min(workers, tiles), experts);
    // Adjacent forward tiles reuse the same transposed weight panel.
    if (coop && fwd)
        std::swap(grid.x, grid.y);
    // With no input rows, dW still scales every plane. Bind the unused
    // input descriptors to C so zero-sized tensors may have null pointers.
    return aurora::launch(grid, dim3(shader.threads), 0, stream, shader.words, shader.bytes,
                          {a ? a : c, b ? b : c, c, offsets},
                          {k, n, unsigned(capacity), aurora::bits(alpha), aurora::bits(beta)},
                          shader.shared, false, true, packed ? 4u : bytes == 2 ? 7u : 0u, bytes == 2,
                          coop ? 1u : 0u, coop ? sg : 0u, packed ? 3u : 0u);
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
        const char* toggle = std::getenv("AURORA_MOE_GROUPED_COOP");
        if (!toggle || std::strcmp(toggle, "0"))
            return grouped(A, B, C, offsets, d, experts, K, N, mode, alpha, beta, stream);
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
