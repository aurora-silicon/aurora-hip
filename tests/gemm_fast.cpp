// Verify cooperative-matrix, portable shared-memory tiled, register-tiled and
// batched GEMM paths across all four transpose modes, subview offsets, padded
// leading dimensions, non-zero beta, NaN-poisoned beta==0 outputs, and
// batched command-buffer query/event flush semantics.
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#define HIPBLAS_USE_HIP_HALF
#include <hipblas/hipblas.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <vector>

#define CHECK(x) do { \
    if (!(x)) { \
        std::fprintf(stderr, "gemm_fast failed at line %d: %s\n", __LINE__, #x); \
        std::exit(1); \
    } \
} while (false)

namespace {

template <class T>
struct DevBuf {
    T* ptr{};
    size_t count{};
    explicit DevBuf(size_t n) : count(n) { CHECK(hipMalloc(&ptr, n * sizeof(T)) == hipSuccess); }
    ~DevBuf() { if (ptr) hipFree(ptr); }
    void upload(const std::vector<T>& h) {
        CHECK(hipMemcpy(ptr, h.data(), h.size() * sizeof(T), hipMemcpyHostToDevice) == hipSuccess);
    }
    std::vector<T> download() const {
        std::vector<T> h(count);
        CHECK(hipMemcpy(h.data(), ptr, count * sizeof(T), hipMemcpyDeviceToHost) == hipSuccess);
        return h;
    }
};

double val(float x) { return double(x); }
double val(hipblasHalf x) { return double(float(x)); }

template <class T> T fromFloat(float x);
template <> float fromFloat<float>(float x) { return x; }
template <> hipblasHalf fromFloat<hipblasHalf>(float x) { return __float2half(x); }

template <class In, class Out>
void checkGemm(hipblasHandle_t h, hipblasOperation_t opA, hipblasOperation_t opB,
               int m, int n, int k, int lda, int ldb, int ldc,
               int offA, int offB, int offC,
               int batches, int extraStrideA, int extraStrideB, int extraStrideC,
               float alpha, float beta, bool nanC, double tol, bool useEx) {
    const bool ta = opA != HIPBLAS_OP_N;
    const bool tb = opB != HIPBLAS_OP_N;
    const int colsA = ta ? m : k;
    const int colsB = tb ? k : n;
    const long long strideA = static_cast<long long>(lda) * colsA + extraStrideA;
    const long long strideB = static_cast<long long>(ldb) * colsB + extraStrideB;
    const long long strideC = static_cast<long long>(ldc) * n + extraStrideC;
    const size_t totalA = size_t(offA) + size_t(batches) * size_t(strideA);
    const size_t totalB = size_t(offB) + size_t(batches) * size_t(strideB);
    const size_t totalC = size_t(offC) + size_t(batches) * size_t(strideC);

    std::vector<In> hA(totalA), hB(totalB);
    std::vector<Out> hC(totalC);
    for (size_t i = 0; i < totalA; ++i)
        hA[i] = fromFloat<In>(float(int((i * 17 + 3) % 11) - 5) * 0.125f);
    for (size_t i = 0; i < totalB; ++i)
        hB[i] = fromFloat<In>(float(int((i * 13 + 7) % 9) - 4) * 0.125f);
    for (size_t i = 0; i < totalC; ++i) {
        if (nanC) hC[i] = fromFloat<Out>(std::numeric_limits<float>::quiet_NaN());
        else hC[i] = fromFloat<Out>(float(int((i * 5 + 1) % 7) - 3) * 0.25f);
    }

    DevBuf<In> dA(totalA), dB(totalB);
    DevBuf<Out> dC(totalC);
    dA.upload(hA);
    dB.upload(hB);
    dC.upload(hC);

    hipblasStatus_t st = HIPBLAS_STATUS_SUCCESS;
    if constexpr (std::is_same_v<In, float> && std::is_same_v<Out, float>) {
        if (batches == 1 && !useEx) {
            st = hipblasSgemm(h, opA, opB, m, n, k, &alpha, dA.ptr + offA, lda,
                              dB.ptr + offB, ldb, &beta, dC.ptr + offC, ldc);
        } else if (!useEx) {
            st = hipblasSgemmStridedBatched(h, opA, opB, m, n, k, &alpha,
                                            dA.ptr + offA, lda, strideA,
                                            dB.ptr + offB, ldb, strideB, &beta,
                                            dC.ptr + offC, ldc, strideC, batches);
        } else {
            st = hipblasGemmStridedBatchedEx(h, opA, opB, m, n, k, &alpha,
                                             dA.ptr + offA, HIP_R_32F, lda, strideA,
                                             dB.ptr + offB, HIP_R_32F, ldb, strideB, &beta,
                                             dC.ptr + offC, HIP_R_32F, ldc, strideC,
                                             batches, HIPBLAS_COMPUTE_32F, HIPBLAS_GEMM_DEFAULT);
        }
    } else if constexpr (std::is_same_v<In, hipblasHalf> && std::is_same_v<Out, hipblasHalf>) {
        hipblasHalf ha = __float2half(alpha), hb = __float2half(beta);
        if (batches == 1 && !useEx) {
            st = hipblasHgemm(h, opA, opB, m, n, k, &ha, dA.ptr + offA, lda,
                              dB.ptr + offB, ldb, &hb, dC.ptr + offC, ldc);
        } else if (!useEx) {
            st = hipblasHgemmStridedBatched(h, opA, opB, m, n, k, &ha,
                                            dA.ptr + offA, lda, strideA,
                                            dB.ptr + offB, ldb, strideB, &hb,
                                            dC.ptr + offC, ldc, strideC, batches);
        } else {
            st = hipblasGemmStridedBatchedEx(h, opA, opB, m, n, k, &alpha,
                                             dA.ptr + offA, HIP_R_16F, lda, strideA,
                                             dB.ptr + offB, HIP_R_16F, ldb, strideB, &beta,
                                             dC.ptr + offC, HIP_R_16F, ldc, strideC,
                                             batches, HIPBLAS_COMPUTE_32F, HIPBLAS_GEMM_DEFAULT);
        }
    } else {
        st = hipblasGemmStridedBatchedEx(h, opA, opB, m, n, k, &alpha,
                                         dA.ptr + offA, HIP_R_16F, lda, strideA,
                                         dB.ptr + offB, HIP_R_16F, ldb, strideB, &beta,
                                         dC.ptr + offC, HIP_R_32F, ldc, strideC,
                                         batches, HIPBLAS_COMPUTE_32F, HIPBLAS_GEMM_DEFAULT);
    }
    CHECK(st == HIPBLAS_STATUS_SUCCESS);

    auto got = dC.download();
    for (int b = 0; b < batches; ++b) {
        const size_t a0 = size_t(offA) + size_t(b) * size_t(strideA);
        const size_t b0 = size_t(offB) + size_t(b) * size_t(strideB);
        const size_t c0 = size_t(offC) + size_t(b) * size_t(strideC);
        for (int col = 0; col < n; ++col) {
            for (int row = 0; row < m; ++row) {
                double sum = 0.0;
                for (int p = 0; p < k; ++p) {
                    double av = val(hA[a0 + (ta ? size_t(row) * lda + p : size_t(p) * lda + row)]);
                    double bv = val(hB[b0 + (tb ? size_t(p) * ldb + col : size_t(col) * ldb + p)]);
                    sum += av * bv;
                }
                double ref = double(alpha) * sum;
                if (beta != 0.0f) ref += double(beta) * val(hC[c0 + size_t(col) * ldc + row]);
                double actual = val(got[c0 + size_t(col) * ldc + row]);
                if (!(std::isfinite(actual) && std::fabs(actual - ref) <= tol)) {
                    std::fprintf(stderr,
                        "mismatch op=(%d,%d) m=%d n=%d k=%d b=%d (%d,%d): got=%g ref=%g\n",
                        int(opA), int(opB), m, n, k, b, row, col, actual, ref);
                    std::exit(1);
                }
            }
        }
    }
}

void testQueryFlushAndBatchOverflow(hipblasHandle_t h) {
    // Polling hipEventQuery without calling hipDeviceSynchronize must flush
    // the open command buffer and reach hipSuccess instead of deadlocking.
    DevBuf<float> a(64 * 64), b(64 * 64), c(64 * 64);
    std::vector<float> ones(64 * 64, 0.5f), zeros(64 * 64, 0.0f);
    a.upload(ones);
    b.upload(ones);
    c.upload(zeros);

    hipStream_t s{};
    CHECK(hipStreamCreate(&s) == hipSuccess);
    CHECK(hipblasSetStream(h, s) == HIPBLAS_STATUS_SUCCESS);
    hipEvent_t start{}, stop{};
    CHECK(hipEventCreate(&start) == hipSuccess);
    CHECK(hipEventCreate(&stop) == hipSuccess);

    float alpha = 1.0f, beta = 1.0f;
    CHECK(hipEventRecord(start, s) == hipSuccess);
    // Launch 75 GEMMs (> max_batch_ops=64) to exercise automatic batch split + flush.
    for (int i = 0; i < 75; ++i) {
        CHECK(hipblasSgemm(h, HIPBLAS_OP_N, HIPBLAS_OP_N, 64, 64, 64, &alpha,
                           a.ptr, 64, b.ptr, 64, &beta, c.ptr, 64) == HIPBLAS_STATUS_SUCCESS);
    }
    CHECK(hipEventRecord(stop, s) == hipSuccess);

    hipError_t q = hipErrorNotReady;
    while ((q = hipEventQuery(stop)) == hipErrorNotReady) {}
    CHECK(q == hipSuccess);
    CHECK(hipStreamQuery(s) == hipSuccess);

    float ms = -1.0f;
    auto er = hipEventElapsedTime(&ms, start, stop);
    CHECK(er == hipSuccess || er == hipErrorNotSupported);
    if (er == hipSuccess) CHECK(ms >= 0.0f);

    auto out = c.download();
    // Each GEMM adds 64 * 0.5 * 0.5 = 16.0 -> 75 * 16 = 1200.0.
    for (float v : out) CHECK(std::fabs(v - 1200.0f) < 1e-3f);

    CHECK(hipblasSetStream(h, nullptr) == HIPBLAS_STATUS_SUCCESS);
    CHECK(hipEventDestroy(stop) == hipSuccess);
    CHECK(hipEventDestroy(start) == hipSuccess);
    CHECK(hipStreamDestroy(s) == hipSuccess);
}

} // namespace

int main() {
    hipblasHandle_t h{};
    CHECK(hipblasCreate(&h) == HIPBLAS_STATUS_SUCCESS);

    const hipblasOperation_t ops[2] = {HIPBLAS_OP_N, HIPBLAS_OP_T};

    // FP32: all 4 transpose modes, aligned/padded ld, subview offsets, beta==0 with NaNs, beta!=0, batched.
    for (auto opA : ops) {
        for (auto opB : ops) {
            // 64x64x32 hits both S8 coopmat (M5) and portable 64x64 shmem (8060S/M1/M4).
            checkGemm<float, float>(h, opA, opB, 64, 64, 32,
                                    (opA == HIPBLAS_OP_N ? 64 : 32) + 8,
                                    (opB == HIPBLAS_OP_N ? 32 : 64) + 12,
                                    64 + 8, 16, 24, 12, 1, 0, 0, 0, 1.5f, 0.0f, true, 1e-4, false);
            checkGemm<float, float>(h, opA, opB, 64, 64, 48,
                                    (opA == HIPBLAS_OP_N ? 64 : 48),
                                    (opB == HIPBLAS_OP_N ? 48 : 64),
                                    64, 0, 0, 0, 3, 16, 8, 12, -0.75f, 0.5f, false, 1e-4, false);
            // Single K-step (k == 8) + non-8-multiple tilesN (n=96 -> 3 tiles) exercises swizzle & prefetch epilogue.
            checkGemm<float, float>(h, opA, opB, 64, 96, 8,
                                    (opA == HIPBLAS_OP_N ? 64 : 8) + 4,
                                    (opB == HIPBLAS_OP_N ? 8 : 96) + 4,
                                    64 + 4, 8, 4, 4, 1, 0, 0, 0, 1.0f, 0.25f, false, 1e-4, false);
        }
    }
    // Unaligned lda/offset hits gemm_tile fallback cleanly.
    checkGemm<float, float>(h, HIPBLAS_OP_N, HIPBLAS_OP_N, 32, 32, 64, 33, 65, 35,
                            3, 5, 7, 1, 0, 0, 0, 1.25f, 0.5f, false, 1e-4, false);
    // Non-multiple size hits scalar fallback cleanly.
    checkGemm<float, float>(h, HIPBLAS_OP_T, HIPBLAS_OP_N, 37, 29, 41, 41, 41, 37,
                            0, 0, 0, 2, 0, 0, 0, 0.5f, -0.25f, false, 1e-4, true);

    // FP16 -> FP16 and FP16 -> FP32 (when supported by device).
    hipDeviceProp_t props{};
    CHECK(hipGetDeviceProperties(&props, 0) == hipSuccess);
    if (props.hasHalf) {
        for (auto opA : ops) {
            for (auto opB : ops) {
                checkGemm<hipblasHalf, hipblasHalf>(h, opA, opB, 64, 64, 64,
                    64 + 8, 64 + 16, 64 + 8, 16, 24, 16, 1, 0, 0, 0, 1.0f, 0.0f, true, 2e-2, false);
                // Single K-step (k == 16) + non-8-multiple tilesN (n=192 -> 3 tiles) exercises swizzle & prefetch epilogue.
                checkGemm<hipblasHalf, hipblasHalf>(h, opA, opB, 64, 192, 16,
                    (opA == HIPBLAS_OP_N ? 64 : 16) + 8,
                    (opB == HIPBLAS_OP_N ? 16 : 192) + 8,
                    64 + 8, 8, 8, 8, 1, 0, 0, 0, 0.75f, 0.5f, false, 2e-2, false);
                checkGemm<hipblasHalf, hipblasHalf>(h, opA, opB, 32, 64, 32,
                    (opA == HIPBLAS_OP_N ? 32 : 32) + 8,
                    (opB == HIPBLAS_OP_N ? 32 : 64) + 8,
                    32 + 8, 8, 16, 8, 2, 16, 8, 16, 0.5f, 0.5f, false, 2e-2, false);
                checkGemm<hipblasHalf, float>(h, opA, opB, 64, 64, 64,
                    64, 64, 64, 0, 0, 0, 2, 0, 0, 0, 1.25f, -0.5f, false, 1e-3, true);
            }
        }
        // Unaligned NN FP16 hits gemm_tile<__half> fallback.
        checkGemm<hipblasHalf, hipblasHalf>(h, HIPBLAS_OP_N, HIPBLAS_OP_N, 32, 32, 64,
            34, 66, 34, 2, 2, 2, 1, 0, 0, 0, 1.0f, 0.5f, false, 2e-2, false);
    }

    testQueryFlushAndBatchOverflow(h);

    CHECK(hipblasDestroy(h) == HIPBLAS_STATUS_SUCCESS);
    auto caps = aurora::coopMatrixCaps();
    std::printf("gemm_fast passed (coopMask=0x%x subgroup=%u)\n", caps.mask, caps.subgroupSize);
    return 0;
}
