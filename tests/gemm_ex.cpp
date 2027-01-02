// GemmEx coefficients use the compute type. Both coefficients here round to
// different values in binary16, so reusing HGEMM's scalar path would fail.
#include <hipblas/hipblas.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <initializer_list>
#include <limits>
#include <type_traits>
#include <vector>

#define CHECK(expr) do { if (!(expr)) { \
    std::fprintf(stderr, "line %d: %s failed\n", __LINE__, #expr); std::exit(1); \
} } while (false)

namespace {
constexpr auto op = HIPBLAS_OP_N;
constexpr auto compute = HIPBLAS_COMPUTE_32F;
constexpr auto algo = HIPBLAS_GEMM_DEFAULT;
constexpr float alpha = 1.0f + 0x1p-12f;
constexpr float beta = -0.5f + 0x1p-13f;

template<class T> struct Buffer {
    T* ptr{};
    std::vector<T> expected;

    Buffer(std::initializer_list<float> values) {
        for (auto x : values) expected.push_back(static_cast<T>(x));
        size_t bytes = expected.size() * sizeof(T);
        CHECK(hipMalloc(&ptr, bytes) == hipSuccess);
        CHECK(hipMemcpy(ptr, expected.data(), bytes, hipMemcpyHostToDevice) == hipSuccess);
    }
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;
    ~Buffer() { CHECK(hipFree(ptr) == hipSuccess); }

    void check() const {
        std::vector<T> actual(expected.size());
        CHECK(hipMemcpy(actual.data(), ptr, actual.size() * sizeof(T), hipMemcpyDeviceToHost)
              == hipSuccess);
        for (size_t i = 0; i < actual.size(); ++i) {
            if (actual[i] != expected[i]) {
                std::fprintf(stderr, "index %zu: expected %.9g, got %.9g\n", i,
                             double(expected[i]), double(actual[i]));
                std::exit(1);
            }
        }
    }
};

template<class In, class Out>
void product(hipblasHandle_t handle, hipDataType input, hipDataType output, bool device) {
    // A is stored transposed. The second batch negates B and shares A.
    Buffer<In> a{99, 1, 2, 3, 99, -1, 4, -2};
    Buffer<In> b{88, 2, 0, 1, 88, 0, 2, -3, -2, 0, -1, 88, 0, -2, 3};
    Buffer<Out> c{77, 10, 7, 77, 11, 13, 10, 7, 77, 11, 13, 77};
    Buffer<float> factors{100, alpha, beta};
    if (device) {
        CHECK(hipblasSetPointerMode(handle, HIPBLAS_POINTER_MODE_DEVICE) == HIPBLAS_STATUS_SUCCESS);
        CHECK(hipblasGemmStridedBatchedEx(handle, HIPBLAS_OP_T, op, 2, 2, 3, factors.ptr + 1,
                                          a.ptr + 1, input, 4, 0, b.ptr + 1, input, 4, 7,
                                          factors.ptr + 2, c.ptr + 1, output, 3, 5,
                                          2, compute, algo) == HIPBLAS_STATUS_SUCCESS);
        CHECK(hipblasSetPointerMode(handle, HIPBLAS_POINTER_MODE_HOST) == HIPBLAS_STATUS_SUCCESS);
    } else {
        CHECK(hipblasGemmEx(handle, HIPBLAS_OP_T, op, 2, 2, 3, &alpha, a.ptr + 1, input, 4,
                            b.ptr + 1, input, 4, &beta, c.ptr + 1, output, 3, compute, algo)
              == HIPBLAS_STATUS_SUCCESS);
    }

    // Logical A B = [[5, -5], [-4, 14]]. The first result is nonzero only
    // when the full FP32 coefficients survive through the final addition.
    constexpr float dots[2][2] = {{5, -5}, {-4, 14}};
    for (int batch = 0; batch < (device ? 2 : 1); ++batch)
        for (int row = 0; row < 2; ++row)
            for (int col = 0; col < 2; ++col) {
                auto& value = c.expected[1 + 5 * batch + row + 3 * col];
                float sum = (batch ? -1 : 1) * dots[row][col];
                value = static_cast<Out>(alpha * sum + beta * float(value));
            }
    c.check();
    a.check();
    b.check();
}

// The outer products have magnitude 4096. Both inputs are outside the
// binary16 range, and a BF16 accumulator would lose the middle addend.
void bfloatReplay(hipblasHandle_t h) {
    constexpr float one = 1.0f, zero = 0.0f;
    Buffer<hipblasBfloat16> a{99, 0x1p60f, 1, -0x1p60f};
    Buffer<hipblasBfloat16> b{88, 0x1p-48f, 1, 0x1p-48f};
    Buffer<float> c{77, std::numeric_limits<float>::quiet_NaN(), 66};
    hipStream_t stream{};
    CHECK(hipStreamCreate(&stream) == hipSuccess);
    CHECK(hipblasSetStream(h, stream) == HIPBLAS_STATUS_SUCCESS);
    hipGraph_t graph{};
    hipGraphExec_t exec{};
    CHECK(hipStreamBeginCapture(stream, hipStreamCaptureModeGlobal) == hipSuccess);
    CHECK(hipblasGemmEx(h, op, op, 1, 1, 3, &one, a.ptr + 1, HIP_R_16BF, 1,
                        b.ptr + 1, HIP_R_16BF, 3, &zero, c.ptr + 1, HIP_R_32F, 1,
                        compute, algo) == HIPBLAS_STATUS_SUCCESS);
    CHECK(hipStreamEndCapture(stream, &graph) == hipSuccess);
    CHECK(hipGraphInstantiate(&exec, graph, nullptr, nullptr, 0) == hipSuccess);
    CHECK(hipGraphDestroy(graph) == hipSuccess);
    for (float middle : {1.0f, -2.5f}) {
        a.expected[2] = hipblasBfloat16(middle);
        CHECK(hipMemcpy(a.ptr + 2, &a.expected[2], sizeof(hipblasBfloat16),
                        hipMemcpyHostToDevice) == hipSuccess);
        CHECK(hipGraphLaunch(exec, stream) == hipSuccess);
        CHECK(hipStreamSynchronize(stream) == hipSuccess);
        c.expected[1] = middle;
        c.check();
    }
    CHECK(hipGraphExecDestroy(exec) == hipSuccess);
    CHECK(hipblasSetStream(h, nullptr) == HIPBLAS_STATUS_SUCCESS);
    CHECK(hipStreamDestroy(stream) == hipSuccess);
    a.check();
    b.check();
}

void unsupported(hipblasHandle_t h) {
    auto check = [&](hipDataType a, hipDataType b, hipDataType c,
                     hipblasComputeType_t type = compute, hipblasGemmAlgo_t algorithm = algo) {
        CHECK(hipblasGemmEx(h, op, op, 1, 1, 1, nullptr, nullptr, a, 1, nullptr, b, 1,
                            nullptr, nullptr, c, 1, type, algorithm) == HIPBLAS_STATUS_NOT_SUPPORTED);
    };
    check(HIP_R_16F, HIP_R_32F, HIP_R_32F);
    check(HIP_R_32F, HIP_R_32F, HIP_R_16F);
    check(HIP_R_16F, HIP_R_16F, HIP_R_16BF);
    check(HIP_R_16BF, HIP_R_16BF, HIP_R_16F);
    check(HIP_R_16BF, HIP_R_16F, HIP_R_32F);
    check(HIP_R_16F, HIP_R_16F, HIP_R_16F, HIPBLAS_COMPUTE_64F);
    check(HIP_R_32F, HIP_R_32F, HIP_R_32F, compute, static_cast<hipblasGemmAlgo_t>(161));
}
template<class In, class Out>
void checkTransformerShape(hipblasHandle_t handle, hipDataType input, hipDataType output,
                           hipblasComputeType_t ct, hipblasOperation_t opA, hipblasOperation_t opB,
                           int m, int n, int k, int batches, float aScale, float bScale, double tol) {
    const bool ta = opA != HIPBLAS_OP_N;
    const bool tb = opB != HIPBLAS_OP_N;
    const int lda = ta ? k : m;
    const int ldb = tb ? n : k;
    const int ldc = m;
    const long long strideA = static_cast<long long>(lda) * (ta ? m : k);
    const long long strideB = static_cast<long long>(ldb) * (tb ? k : n);
    const long long strideC = static_cast<long long>(ldc) * n;
    const size_t sizeA = size_t(batches) * size_t(strideA);
    const size_t sizeB = size_t(batches) * size_t(strideB);
    const size_t sizeC = size_t(batches) * size_t(strideC);

    std::vector<In> hA(sizeA), hB(sizeB);
    std::vector<Out> hC(sizeC);
    // Periodic inputs (mod 7 along M, mod 5 along N, mod 13 along K) let us
    // verify every output element exactly in O(7*5*k + m*n) time.
    for (int b = 0; b < batches; ++b) {
        const size_t a0 = size_t(b) * size_t(strideA);
        const size_t b0 = size_t(b) * size_t(strideB);
        const size_t c0 = size_t(b) * size_t(strideC);
        const float bSign = (b & 1) ? -1.0f : 1.0f;
        for (int p = 0; p < k; ++p) {
            for (int r = 0; r < m; ++r) {
                float v = bSign * float(((r % 7) * 3 + (p % 13)) % 9 - 4) * 0.0625f;
                hA[a0 + (ta ? size_t(r) * lda + p : size_t(p) * lda + r)] = static_cast<In>(v);
            }
            for (int c = 0; c < n; ++c) {
                float v = float(((c % 5) * 5 + (p % 13)) % 7 - 3) * 0.0625f;
                hB[b0 + (tb ? size_t(p) * ldb + c : size_t(c) * ldb + p)] = static_cast<In>(v);
            }
        }
        for (int c = 0; c < n; ++c)
            for (int r = 0; r < m; ++r)
                hC[c0 + size_t(c) * ldc + r] =
                    bScale == 0.0f ? static_cast<Out>(std::numeric_limits<float>::quiet_NaN())
                                   : static_cast<Out>(float((r + c + b) % 5 - 2) * 0.25f);
    }

    In *dA{}, *dB{};
    Out *dC{};
    CHECK(hipMalloc(&dA, sizeA * sizeof(In)) == hipSuccess);
    CHECK(hipMalloc(&dB, sizeB * sizeof(In)) == hipSuccess);
    CHECK(hipMalloc(&dC, sizeC * sizeof(Out)) == hipSuccess);
    CHECK(hipMemcpy(dA, hA.data(), sizeA * sizeof(In), hipMemcpyHostToDevice) == hipSuccess);
    CHECK(hipMemcpy(dB, hB.data(), sizeB * sizeof(In), hipMemcpyHostToDevice) == hipSuccess);
    CHECK(hipMemcpy(dC, hC.data(), sizeC * sizeof(Out), hipMemcpyHostToDevice) == hipSuccess);

    const bool halfCoeff = ct == HIPBLAS_COMPUTE_16F || ct == HIPBLAS_COMPUTE_16F_PEDANTIC;
    const half ah = static_cast<half>(aScale), bh = static_cast<half>(bScale);
    const void* pa = halfCoeff ? static_cast<const void*>(&ah) : static_cast<const void*>(&aScale);
    const void* pb = halfCoeff ? static_cast<const void*>(&bh) : static_cast<const void*>(&bScale);
    const float effAlpha = halfCoeff ? float(ah) : aScale;
    const float effBeta = halfCoeff ? float(bh) : bScale;

    hipblasStatus_t st = batches == 1
        ? hipblasGemmEx(handle, opA, opB, m, n, k, pa, dA, input, lda, dB, input, ldb,
                        pb, dC, output, ldc, ct, algo)
        : hipblasGemmStridedBatchedEx(handle, opA, opB, m, n, k, pa, dA, input, lda, strideA,
                                      dB, input, ldb, strideB, pb, dC, output, ldc, strideC,
                                      batches, ct, algo);
    CHECK(st == HIPBLAS_STATUS_SUCCESS);

    std::vector<Out> got(sizeC);
    CHECK(hipMemcpy(got.data(), dC, sizeC * sizeof(Out), hipMemcpyDeviceToHost) == hipSuccess);

    double dots[5][7]{};
    for (int c = 0; c < std::min(5, n); ++c) {
        for (int r = 0; r < std::min(7, m); ++r) {
            double s = 0.0;
            for (int p = 0; p < k; ++p) {
                double av = double(float(static_cast<In>(float(((r % 7) * 3 + (p % 13)) % 9 - 4) * 0.0625f)));
                double bv = double(float(static_cast<In>(float(((c % 5) * 5 + (p % 13)) % 7 - 3) * 0.0625f)));
                s += av * bv;
            }
            dots[c][r] = s;
        }
    }
    for (int b = 0; b < batches; ++b) {
        const double bSign = (b & 1) ? -1.0 : 1.0;
        const size_t c0 = size_t(b) * size_t(strideC);
        for (int c = 0; c < n; ++c) {
            for (int r = 0; r < m; ++r) {
                double ref = double(effAlpha) * bSign * dots[c % 5][r % 7];
                if (effBeta != 0.0f) ref += double(effBeta) * double(float(hC[c0 + size_t(c) * ldc + r]));
                // Zero tolerance asks for the exact rounded output. These
                // dyadic inputs and their sums are representable in FP32.
                if (tol == 0.0) ref = double(float(static_cast<Out>(float(ref))));
                double actual = double(float(got[c0 + size_t(c) * ldc + r]));
                if (!(std::isfinite(actual) && std::fabs(actual - ref) <= tol)) {
                    std::fprintf(stderr, "transformer shape %dx%dx%d b=%d (%d,%d): got=%g ref=%g\n",
                                 m, n, k, b, r, c, actual, ref);
                    std::exit(1);
                }
            }
        }
    }
    CHECK(hipFree(dA) == hipSuccess);
    CHECK(hipFree(dB) == hipSuccess);
    CHECK(hipFree(dC) == hipSuccess);
}

// Verify stridedBatched with broadcast operands (strideA == 0 or strideB == 0),
// allocating only a single batch for the broadcast matrix so any OOB batch index fails.
template<class In, class Out>
void checkStridedBroadcast(hipblasHandle_t handle, hipDataType input, hipDataType output,
                           hipblasComputeType_t ct, hipblasOperation_t opA, hipblasOperation_t opB,
                           int m, int n, int k, int batches, bool zeroStrideA, bool zeroStrideB,
                           float aScale, float bScale, double tol) {
    const bool ta = opA != HIPBLAS_OP_N;
    const bool tb = opB != HIPBLAS_OP_N;
    const int lda = ta ? k : m;
    const int ldb = tb ? n : k;
    const int ldc = m;
    const long long unitA = static_cast<long long>(lda) * (ta ? m : k);
    const long long unitB = static_cast<long long>(ldb) * (tb ? k : n);
    const long long strideA = zeroStrideA ? 0 : unitA;
    const long long strideB = zeroStrideB ? 0 : unitB;
    const long long strideC = static_cast<long long>(ldc) * n;
    const size_t sizeA = size_t(zeroStrideA ? 1 : batches) * size_t(unitA);
    const size_t sizeB = size_t(zeroStrideB ? 1 : batches) * size_t(unitB);
    const size_t sizeC = size_t(batches) * size_t(strideC);

    std::vector<In> hA(sizeA), hB(sizeB);
    std::vector<Out> hC(sizeC);
    for (int b = 0; b < (zeroStrideA ? 1 : batches); ++b) {
        const size_t a0 = size_t(b) * size_t(unitA);
        const float bSign = (b & 1) ? -1.0f : 1.0f;
        for (int p = 0; p < k; ++p)
            for (int r = 0; r < m; ++r) {
                float v = bSign * float(((r % 7) * 3 + (p % 13)) % 9 - 4) * 0.0625f;
                hA[a0 + (ta ? size_t(r) * lda + p : size_t(p) * lda + r)] = static_cast<In>(v);
            }
    }
    for (int b = 0; b < (zeroStrideB ? 1 : batches); ++b) {
        const size_t b0 = size_t(b) * size_t(unitB);
        const float bSign = (b & 1) ? -1.0f : 1.0f;
        for (int p = 0; p < k; ++p)
            for (int c = 0; c < n; ++c) {
                float v = bSign * float(((c % 5) * 5 + (p % 13)) % 7 - 3) * 0.0625f;
                hB[b0 + (tb ? size_t(p) * ldb + c : size_t(c) * ldb + p)] = static_cast<In>(v);
            }
    }
    for (int b = 0; b < batches; ++b) {
        const size_t c0 = size_t(b) * size_t(strideC);
        for (int c = 0; c < n; ++c)
            for (int r = 0; r < m; ++r)
                hC[c0 + size_t(c) * ldc + r] =
                    bScale == 0.0f ? static_cast<Out>(std::numeric_limits<float>::quiet_NaN())
                                   : static_cast<Out>(float((r + c + b) % 5 - 2) * 0.25f);
    }

    In *dA{}, *dB{};
    Out *dC{};
    CHECK(hipMalloc(&dA, sizeA * sizeof(In)) == hipSuccess);
    CHECK(hipMalloc(&dB, sizeB * sizeof(In)) == hipSuccess);
    CHECK(hipMalloc(&dC, sizeC * sizeof(Out)) == hipSuccess);
    CHECK(hipMemcpy(dA, hA.data(), sizeA * sizeof(In), hipMemcpyHostToDevice) == hipSuccess);
    CHECK(hipMemcpy(dB, hB.data(), sizeB * sizeof(In), hipMemcpyHostToDevice) == hipSuccess);
    CHECK(hipMemcpy(dC, hC.data(), sizeC * sizeof(Out), hipMemcpyHostToDevice) == hipSuccess);

    const bool halfCoeff = ct == HIPBLAS_COMPUTE_16F || ct == HIPBLAS_COMPUTE_16F_PEDANTIC;
    const half ah = static_cast<half>(aScale), bh = static_cast<half>(bScale);
    const void* pa = halfCoeff ? static_cast<const void*>(&ah) : static_cast<const void*>(&aScale);
    const void* pb = halfCoeff ? static_cast<const void*>(&bh) : static_cast<const void*>(&bScale);
    const float effAlpha = halfCoeff ? float(ah) : aScale;
    const float effBeta = halfCoeff ? float(bh) : bScale;

    CHECK(hipblasGemmStridedBatchedEx(handle, opA, opB, m, n, k, pa, dA, input, lda, strideA,
                                      dB, input, ldb, strideB, pb, dC, output, ldc, strideC,
                                      batches, ct, algo) == HIPBLAS_STATUS_SUCCESS);

    std::vector<Out> got(sizeC);
    CHECK(hipMemcpy(got.data(), dC, sizeC * sizeof(Out), hipMemcpyDeviceToHost) == hipSuccess);

    double dots[5][7]{};
    for (int c = 0; c < std::min(5, n); ++c) {
        for (int r = 0; r < std::min(7, m); ++r) {
            double s = 0.0;
            for (int p = 0; p < k; ++p) {
                double av = double(float(static_cast<In>(float(((r % 7) * 3 + (p % 13)) % 9 - 4) * 0.0625f)));
                double bv = double(float(static_cast<In>(float(((c % 5) * 5 + (p % 13)) % 7 - 3) * 0.0625f)));
                s += av * bv;
            }
            dots[c][r] = s;
        }
    }
    for (int b = 0; b < batches; ++b) {
        const double sA = (!zeroStrideA && (b & 1)) ? -1.0 : 1.0;
        const double sB = (!zeroStrideB && (b & 1)) ? -1.0 : 1.0;
        const size_t c0 = size_t(b) * size_t(strideC);
        for (int c = 0; c < n; ++c) {
            for (int r = 0; r < m; ++r) {
                double ref = double(effAlpha) * sA * sB * dots[c % 5][r % 7];
                if (effBeta != 0.0f) ref += double(effBeta) * double(float(hC[c0 + size_t(c) * ldc + r]));
                double actual = double(float(got[c0 + size_t(c) * ldc + r]));
                if (!(std::isfinite(actual) && std::fabs(actual - ref) <= tol)) {
                    std::fprintf(stderr, "broadcast shape %dx%dx%d b=%d zA=%d zB=%d (%d,%d): got=%g ref=%g\n",
                                 m, n, k, b, int(zeroStrideA), int(zeroStrideB), r, c, actual, ref);
                    std::exit(1);
                }
            }
        }
    }
    CHECK(hipFree(dA) == hipSuccess);
    CHECK(hipFree(dB) == hipSuccess);
    CHECK(hipFree(dC) == hipSuccess);
}

// Verify Split-K-eligible GEMMs work cleanly under HIP graph capture both before
// scratch allocation (must skip Split-K without hipMalloc) and after warmup.
template<class In, class Out>
void checkSplitKGraphCapture(hipDataType input, hipDataType output, bool prewarm, double tol) {
    constexpr int m = 512, n = 16, k = 2048;
    std::vector<In> hA(size_t(m) * k), hB(size_t(n) * k);
    std::vector<Out> hC(size_t(m) * n, static_cast<Out>(0.5f));
    for (size_t i = 0; i < hA.size(); ++i)
        hA[i] = static_cast<In>(float(int((i * 7 + 1) % 9) - 4) * 0.0625f);
    for (size_t i = 0; i < hB.size(); ++i)
        hB[i] = static_cast<In>(float(int((i * 5 + 3) % 7) - 3) * 0.0625f);

    In *dA{}, *dB{};
    Out *dC{};
    CHECK(hipMalloc(&dA, hA.size() * sizeof(In)) == hipSuccess);
    CHECK(hipMalloc(&dB, hB.size() * sizeof(In)) == hipSuccess);
    CHECK(hipMalloc(&dC, hC.size() * sizeof(Out)) == hipSuccess);
    CHECK(hipMemcpy(dA, hA.data(), hA.size() * sizeof(In), hipMemcpyHostToDevice) == hipSuccess);
    CHECK(hipMemcpy(dB, hB.data(), hB.size() * sizeof(In), hipMemcpyHostToDevice) == hipSuccess);
    CHECK(hipMemcpy(dC, hC.data(), hC.size() * sizeof(Out), hipMemcpyHostToDevice) == hipSuccess);

    hipblasHandle_t h{};
    CHECK(hipblasCreate(&h) == HIPBLAS_STATUS_SUCCESS);
    hipStream_t stream{};
    CHECK(hipStreamCreate(&stream) == hipSuccess);
    CHECK(hipblasSetStream(h, stream) == HIPBLAS_STATUS_SUCCESS);
    float one = 1.0f, zero = 0.0f;
    if (prewarm) {
        CHECK(hipblasGemmEx(h, HIPBLAS_OP_N, HIPBLAS_OP_T, m, n, k, &one,
                            dA, input, m, dB, input, n, &zero,
                            dC, output, m, compute, algo) == HIPBLAS_STATUS_SUCCESS);
        CHECK(hipStreamSynchronize(stream) == hipSuccess);
    }

    hipGraph_t graph{};
    hipGraphExec_t exec{};
    CHECK(hipStreamBeginCapture(stream, hipStreamCaptureModeGlobal) == hipSuccess);
    CHECK(hipblasGemmEx(h, HIPBLAS_OP_N, HIPBLAS_OP_T, m, n, k, &one,
                        dA, input, m, dB, input, n, &one,
                        dC, output, m, compute, algo) == HIPBLAS_STATUS_SUCCESS);
    CHECK(hipStreamEndCapture(stream, &graph) == hipSuccess);
    CHECK(hipGraphInstantiate(&exec, graph, nullptr, nullptr, 0) == hipSuccess);
    CHECK(hipGraphDestroy(graph) == hipSuccess);

    CHECK(hipMemcpy(dC, hC.data(), hC.size() * sizeof(Out), hipMemcpyHostToDevice) == hipSuccess);
    CHECK(hipGraphLaunch(exec, stream) == hipSuccess);
    CHECK(hipStreamSynchronize(stream) == hipSuccess);

    std::vector<Out> got(hC.size());
    CHECK(hipMemcpy(got.data(), dC, got.size() * sizeof(Out), hipMemcpyDeviceToHost) == hipSuccess);
    for (int col : {0, 7, 15}) {
        for (int row : {0, 17, 255, 511}) {
            double sum = 0.0;
            for (int p = 0; p < k; ++p)
                sum += double(float(hA[size_t(p) * m + row])) * double(float(hB[size_t(p) * n + col]));
            double ref = sum + 0.5;
            double actual = double(float(got[size_t(col) * m + row]));
            if (!(std::isfinite(actual) && std::fabs(actual - ref) <= tol)) {
                std::fprintf(stderr, "splitk capture prewarm=%d (%d,%d): got=%g ref=%g\n",
                             int(prewarm), row, col, actual, ref);
                std::exit(1);
            }
        }
    }

    CHECK(hipGraphExecDestroy(exec) == hipSuccess);
    CHECK(hipblasDestroy(h) == HIPBLAS_STATUS_SUCCESS);
    CHECK(hipStreamDestroy(stream) == hipSuccess);
    CHECK(hipFree(dA) == hipSuccess);
    CHECK(hipFree(dB) == hipSuccess);
    CHECK(hipFree(dC) == hipSuccess);
}
} // namespace

int main() {
    hipblasHandle_t handle;
    CHECK(hipblasCreate(&handle) == HIPBLAS_STATUS_SUCCESS);
    unsupported(handle);
    hipDeviceProp_t props{};
    CHECK(hipGetDeviceProperties(&props, 0) == hipSuccess);
    for (bool device : {false, true}) {
        product<float, float>(handle, HIP_R_32F, HIP_R_32F, device);
        if (props.hasHalf) {
            product<half, half>(handle, HIP_R_16F, HIP_R_16F, device);
            product<half, float>(handle, HIP_R_16F, HIP_R_32F, device);
            product<hipblasBfloat16, float>(handle, HIP_R_16BF, HIP_R_32F, device);
            product<hipblasBfloat16, hipblasBfloat16>(handle, HIP_R_16BF, HIP_R_16BF, device);
        }
    }
    // Realistic transformer OP_T/OP_N shapes (llama.cpp / PyTorch).
    checkTransformerShape<float, float>(handle, HIP_R_32F, HIP_R_32F, HIPBLAS_COMPUTE_32F,
                                        HIPBLAS_OP_T, HIPBLAS_OP_N, 2570, 130, 512, 1, 1.0f, 0.5f, 1e-3);
    if (props.hasHalf) {
        checkTransformerShape<half, half>(handle, HIP_R_16F, HIP_R_16F, HIPBLAS_COMPUTE_16F,
                                          HIPBLAS_OP_T, HIPBLAS_OP_N, 2560, 128, 2560, 1, 1.0f, 0.0f, 0.05);
        checkTransformerShape<half, float>(handle, HIP_R_16F, HIP_R_32F, HIPBLAS_COMPUTE_32F,
                                           HIPBLAS_OP_T, HIPBLAS_OP_N, 2560, 128, 2560, 1, 1.0f, -0.5f, 1e-2);
        checkTransformerShape<half, half>(handle, HIP_R_16F, HIP_R_16F, HIPBLAS_COMPUTE_16F,
                                          HIPBLAS_OP_T, HIPBLAS_OP_N, 6912, 128, 2560, 1, 1.0f, 0.0f, 0.05);
        checkTransformerShape<half, half>(handle, HIP_R_16F, HIP_R_16F, HIPBLAS_COMPUTE_16F,
                                          HIPBLAS_OP_T, HIPBLAS_OP_N, 6912, 32, 2560, 1, 1.0f, 0.25f, 0.05);
        checkTransformerShape<half, half>(handle, HIP_R_16F, HIP_R_16F, HIPBLAS_COMPUTE_16F,
                                          HIPBLAS_OP_T, HIPBLAS_OP_N, 2570, 130, 2560, 1, 1.0f, 0.0f, 0.05);
        checkTransformerShape<half, float>(handle, HIP_R_16F, HIP_R_32F, HIPBLAS_COMPUTE_32F,
                                           HIPBLAS_OP_T, HIPBLAS_OP_N, 2570, 130, 2560, 1, 0.75f, -0.25f, 1e-2);
        checkTransformerShape<half, half>(handle, HIP_R_16F, HIP_R_16F, HIPBLAS_COMPUTE_16F,
                                          HIPBLAS_OP_T, HIPBLAS_OP_N, 2570, 24, 512, 1, 1.0f, 0.5f, 0.05);
        checkTransformerShape<hipblasBfloat16, hipblasBfloat16>(
            handle, HIP_R_16BF, HIP_R_16BF, HIPBLAS_COMPUTE_32F,
            HIPBLAS_OP_T, HIPBLAS_OP_N, 2570, 130, 512, 1, 1.0f, 0.5f, 0.15);
        checkTransformerShape<half, half>(handle, HIP_R_16F, HIP_R_16F, HIPBLAS_COMPUTE_16F,
                                          HIPBLAS_OP_T, HIPBLAS_OP_N, 130, 70, 128, 4, 0.5f, -0.25f, 0.05);
        // Opt in on large devices to avoid a trillion operations on
        // software backends. Tile 129 exercises a one-tile final strip.
        if (std::getenv("AURORA_HIP_TEST_LARGE_GEMM")) {
            std::printf("Large BF16 projection on %s (%d compute units)\n", props.name,
                        props.multiProcessorCount);
            checkTransformerShape<hipblasBfloat16, hipblasBfloat16>(
                handle, HIP_R_16BF, HIP_R_16BF, HIPBLAS_COMPUTE_32F,
                HIPBLAS_OP_T, HIPBLAS_OP_N, 8192, 8256, 8192, 1, 0.5f, 1.0f, 0.0);
        }
        // Vocab-scale GEMV (m > 65535) exercises grid-strided SKINNY reduction.
        checkTransformerShape<half, half>(handle, HIP_R_16F, HIP_R_16F, HIPBLAS_COMPUTE_16F,
                                          HIPBLAS_OP_T, HIPBLAS_OP_N, 70000, 1, 128, 1, 1.0f, 0.0f, 0.05);

        // Training backward & LoRA GEMM coverage: NN (dX), NT (dW, beta=0/1), TT,
        // LoRA r=8/16/32 (16x64, 64x16, small-K Y += H @ B^T, large-K Split-K),
        // aligned & unaligned K/M/N, and BF16 vectorized vs odd-M scalar epilogues.
        for (float b : {0.0f, 1.0f}) {
            // Backward dX (NN), dW (NT), and TT across FP16, BF16, and FP32.
            checkTransformerShape<half, half>(handle, HIP_R_16F, HIP_R_16F, HIPBLAS_COMPUTE_32F,
                                              HIPBLAS_OP_N, HIPBLAS_OP_N, 512, 128, 512, 1, 1.0f, b, 0.05);
            checkTransformerShape<half, half>(handle, HIP_R_16F, HIP_R_16F, HIPBLAS_COMPUTE_32F,
                                              HIPBLAS_OP_N, HIPBLAS_OP_T, 512, 128, 512, 1, 1.0f, b, 0.05);
            checkTransformerShape<half, half>(handle, HIP_R_16F, HIP_R_16F, HIPBLAS_COMPUTE_32F,
                                              HIPBLAS_OP_T, HIPBLAS_OP_T, 512, 128, 512, 1, 1.0f, b, 0.05);
            checkTransformerShape<hipblasBfloat16, hipblasBfloat16>(
                handle, HIP_R_16BF, HIP_R_16BF, HIPBLAS_COMPUTE_32F,
                HIPBLAS_OP_N, HIPBLAS_OP_T, 512, 128, 512, 1, 1.0f, b, 0.25);

            // Small-K LoRA Y += H @ B^T and dX += dH @ A (r=8/16/32, even & odd M).
            checkTransformerShape<half, half>(handle, HIP_R_16F, HIP_R_16F, HIPBLAS_COMPUTE_32F,
                                              HIPBLAS_OP_N, HIPBLAS_OP_N, 1024, 128, 16, 1, 0.5f, b, 0.05);
            checkTransformerShape<hipblasBfloat16, hipblasBfloat16>(
                handle, HIP_R_16BF, HIP_R_16BF, HIPBLAS_COMPUTE_32F,
                HIPBLAS_OP_N, HIPBLAS_OP_T, 1024, 128, 16, 1, 0.5f, b, 0.15);
            checkTransformerShape<hipblasBfloat16, hipblasBfloat16>(
                handle, HIP_R_16BF, HIP_R_16BF, HIPBLAS_COMPUTE_32F,
                HIPBLAS_OP_N, HIPBLAS_OP_N, 2570, 64, 16, 1, 0.5f, b, 0.15);
            checkTransformerShape<hipblasBfloat16, hipblasBfloat16>(
                handle, HIP_R_16BF, HIP_R_16BF, HIPBLAS_COMPUTE_32F,
                HIPBLAS_OP_N, HIPBLAS_OP_N, 2571, 65, 16, 1, 0.5f, b, 0.15);
            checkTransformerShape<hipblasBfloat16, hipblasBfloat16>(
                handle, HIP_R_16BF, HIP_R_16BF, HIPBLAS_COMPUTE_32F,
                HIPBLAS_OP_N, HIPBLAS_OP_T, 16, 1024, 32, 1, 0.5f, b, 0.15);
            checkTransformerShape<hipblasBfloat16, hipblasBfloat16>(
                handle, HIP_R_16BF, HIP_R_16BF, HIPBLAS_COMPUTE_32F,
                HIPBLAS_OP_N, HIPBLAS_OP_T, 1024, 16, 32, 1, 0.5f, b, 0.15);

            // Split-K LoRA dA/dB/dW: 512x16, 1024x16, 16x1024, 4096x16, 4096x32,
            // LoRA r=8 (4096x8, 8x1024), 768x768, and unaligned K/M/N.
            checkTransformerShape<half, half>(handle, HIP_R_16F, HIP_R_16F, HIPBLAS_COMPUTE_32F,
                                              HIPBLAS_OP_N, HIPBLAS_OP_T, 512, 16, 2048, 1, 1.0f, b, 0.05);
            checkTransformerShape<half, float>(handle, HIP_R_16F, HIP_R_32F, HIPBLAS_COMPUTE_32F,
                                               HIPBLAS_OP_N, HIPBLAS_OP_T, 512, 16, 2048, 1, 1.0f, b, 1e-2);
            checkTransformerShape<hipblasBfloat16, hipblasBfloat16>(
                handle, HIP_R_16BF, HIP_R_16BF, HIPBLAS_COMPUTE_32F,
                HIPBLAS_OP_N, HIPBLAS_OP_T, 512, 16, 2048, 1, 1.0f, b, 0.25);
            checkTransformerShape<hipblasBfloat16, float>(
                handle, HIP_R_16BF, HIP_R_32F, HIPBLAS_COMPUTE_32F,
                HIPBLAS_OP_N, HIPBLAS_OP_T, 512, 16, 2048, 1, 1.0f, b, 1e-2);
            checkTransformerShape<half, half>(handle, HIP_R_16F, HIP_R_16F, HIPBLAS_COMPUTE_32F,
                                              HIPBLAS_OP_N, HIPBLAS_OP_N, 16, 1024, 2048, 1, 1.0f, b, 0.05);
            checkTransformerShape<half, float>(handle, HIP_R_16F, HIP_R_32F, HIPBLAS_COMPUTE_32F,
                                               HIPBLAS_OP_T, HIPBLAS_OP_T, 16, 1024, 2048, 1, 1.0f, b, 1e-2);
            checkTransformerShape<hipblasBfloat16, hipblasBfloat16>(
                handle, HIP_R_16BF, HIP_R_16BF, HIPBLAS_COMPUTE_32F,
                HIPBLAS_OP_N, HIPBLAS_OP_N, 16, 1024, 2048, 1, 1.0f, b, 0.25);
            checkTransformerShape<half, half>(handle, HIP_R_16F, HIP_R_16F, HIPBLAS_COMPUTE_32F,
                                              HIPBLAS_OP_N, HIPBLAS_OP_T, 4096, 16, 2048, 1, 1.0f, b, 0.05);
            checkTransformerShape<half, half>(handle, HIP_R_16F, HIP_R_16F, HIPBLAS_COMPUTE_32F,
                                              HIPBLAS_OP_N, HIPBLAS_OP_T, 4096, 32, 2048, 1, 1.0f, b, 0.05);
            checkTransformerShape<half, half>(handle, HIP_R_16F, HIP_R_16F, HIPBLAS_COMPUTE_32F,
                                              HIPBLAS_OP_N, HIPBLAS_OP_T, 4096, 8, 2048, 1, 1.0f, b, 0.05);
            checkTransformerShape<half, float>(handle, HIP_R_16F, HIP_R_32F, HIPBLAS_COMPUTE_32F,
                                               HIPBLAS_OP_T, HIPBLAS_OP_N, 8, 1024, 2048, 1, 1.0f, b, 1e-2);
            checkTransformerShape<hipblasBfloat16, hipblasBfloat16>(
                handle, HIP_R_16BF, HIP_R_16BF, HIPBLAS_COMPUTE_32F,
                HIPBLAS_OP_N, HIPBLAS_OP_T, 1024, 8, 2048, 1, 1.0f, b, 0.25);
            checkTransformerShape<half, half>(handle, HIP_R_16F, HIP_R_16F, HIPBLAS_COMPUTE_32F,
                                              HIPBLAS_OP_N, HIPBLAS_OP_T, 768, 768, 2048, 1, 1.0f, b, 0.05);
            checkTransformerShape<hipblasBfloat16, hipblasBfloat16>(
                handle, HIP_R_16BF, HIP_R_16BF, HIPBLAS_COMPUTE_32F,
                HIPBLAS_OP_N, HIPBLAS_OP_T, 768, 768, 2048, 1, 1.0f, b, 0.25);
            // BF16 projection stores and their accumulating fallback. The
            // periodic reference checks every element in both orientations.
            for (auto opA : {HIPBLAS_OP_N, HIPBLAS_OP_T})
                for (auto opB : {HIPBLAS_OP_N, HIPBLAS_OP_T})
                    checkTransformerShape<hipblasBfloat16, hipblasBfloat16>(
                        handle, HIP_R_16BF, HIP_R_16BF, HIPBLAS_COMPUTE_32F,
                        opA, opB, 768, 2048, 2048, 1, 1.0f, b, 0.0);
            // Unaligned K and odd M/N Split-K (exercises TAIL Split-K + scalar BF16 reduce).
            checkTransformerShape<half, half>(handle, HIP_R_16F, HIP_R_16F, HIPBLAS_COMPUTE_32F,
                                              HIPBLAS_OP_N, HIPBLAS_OP_T, 515, 19, 2055, 1, 1.0f, b, 0.05);
            checkTransformerShape<hipblasBfloat16, hipblasBfloat16>(
                handle, HIP_R_16BF, HIP_R_16BF, HIPBLAS_COMPUTE_32F,
                HIPBLAS_OP_N, HIPBLAS_OP_T, 515, 19, 2055, 1, 1.0f, b, 0.25);
        }

        // Direct BF16->BF16 H_COOP_DIR suite across all 4 transpose modes (NN, NT, TN, TT),
        // tile geometries (64x64, 64x32, 32x64, 64x16, 16x64), K=16 (PREFETCH=1 edge),
        // Split-K (K=1024), and lm_head vocabulary scale (151936x1024x64).
        for (auto opA : {HIPBLAS_OP_N, HIPBLAS_OP_T}) {
            for (auto opB : {HIPBLAS_OP_N, HIPBLAS_OP_T}) {
                for (float b : {0.0f, 1.0f}) {
                    // 64x64, 64x32, 32x64, 64x16, 16x64 direct tiles
                    checkTransformerShape<hipblasBfloat16, hipblasBfloat16>(
                        handle, HIP_R_16BF, HIP_R_16BF, HIPBLAS_COMPUTE_32F,
                        opA, opB, 128, 128, 64, 1, 1.0f, b, 0.15);
                    checkTransformerShape<hipblasBfloat16, hipblasBfloat16>(
                        handle, HIP_R_16BF, HIP_R_16BF, HIPBLAS_COMPUTE_32F,
                        opA, opB, 128, 32, 64, 1, 1.0f, b, 0.15);
                    checkTransformerShape<hipblasBfloat16, hipblasBfloat16>(
                        handle, HIP_R_16BF, HIP_R_16BF, HIPBLAS_COMPUTE_32F,
                        opA, opB, 32, 128, 64, 1, 1.0f, b, 0.15);
                    checkTransformerShape<hipblasBfloat16, hipblasBfloat16>(
                        handle, HIP_R_16BF, HIP_R_16BF, HIPBLAS_COMPUTE_32F,
                        opA, opB, 128, 16, 64, 1, 1.0f, b, 0.15);
                    checkTransformerShape<hipblasBfloat16, hipblasBfloat16>(
                        handle, HIP_R_16BF, HIP_R_16BF, HIPBLAS_COMPUTE_32F,
                        opA, opB, 16, 128, 64, 1, 1.0f, b, 0.15);
                    // K=16 (LoRA Y += H @ B^T): 1 prefetch load, 0 inner loop iters, 1 FMA
                    checkTransformerShape<hipblasBfloat16, hipblasBfloat16>(
                        handle, HIP_R_16BF, HIP_R_16BF, HIPBLAS_COMPUTE_32F,
                        opA, opB, 128, 128, 16, 1, 0.5f, b, 0.15);
                    checkTransformerShape<hipblasBfloat16, hipblasBfloat16>(
                        handle, HIP_R_16BF, HIP_R_16BF, HIPBLAS_COMPUTE_32F,
                        opA, opB, 128, 16, 16, 1, 0.5f, b, 0.15);
                    checkTransformerShape<hipblasBfloat16, hipblasBfloat16>(
                        handle, HIP_R_16BF, HIP_R_16BF, HIPBLAS_COMPUTE_32F,
                        opA, opB, 16, 128, 16, 1, 0.5f, b, 0.15);
                    // Split-K eligible aligned LoRA tiles (also hits direct when SPLITK=0)
                    checkTransformerShape<hipblasBfloat16, hipblasBfloat16>(
                        handle, HIP_R_16BF, HIP_R_16BF, HIPBLAS_COMPUTE_32F,
                        opA, opB, 256, 32, 1024, 1, 1.0f, b, 0.25);
                    checkTransformerShape<hipblasBfloat16, hipblasBfloat16>(
                        handle, HIP_R_16BF, HIP_R_16BF, HIPBLAS_COMPUTE_32F,
                        opA, opB, 32, 256, 1024, 1, 1.0f, b, 0.25);
                    checkTransformerShape<hipblasBfloat16, hipblasBfloat16>(
                        handle, HIP_R_16BF, HIP_R_16BF, HIPBLAS_COMPUTE_32F,
                        opA, opB, 256, 16, 1024, 1, 1.0f, b, 0.25);
                    checkTransformerShape<hipblasBfloat16, hipblasBfloat16>(
                        handle, HIP_R_16BF, HIP_R_16BF, HIPBLAS_COMPUTE_32F,
                        opA, opB, 16, 256, 1024, 1, 1.0f, b, 0.25);
                }
            }
        }
        // lm_head vocabulary scale (m=151936, tilesM=2374) BF16->BF16.
        for (float b : {0.0f, 1.0f}) {
            checkTransformerShape<hipblasBfloat16, hipblasBfloat16>(
                handle, HIP_R_16BF, HIP_R_16BF, HIPBLAS_COMPUTE_32F,
                HIPBLAS_OP_T, HIPBLAS_OP_N, 151936, 1024, 64, 1, 1.0f, b, 0.15);
        }

        // StridedBatched with broadcast operands (strideA == 0 or strideB == 0),
        // covering both standard and Split-K batched paths.
        checkStridedBroadcast<half, half>(handle, HIP_R_16F, HIP_R_16F, HIPBLAS_COMPUTE_32F,
                                          HIPBLAS_OP_N, HIPBLAS_OP_N, 128, 64, 128, 4, true, false,
                                          1.0f, 0.0f, 0.05);
        checkStridedBroadcast<half, half>(handle, HIP_R_16F, HIP_R_16F, HIPBLAS_COMPUTE_32F,
                                          HIPBLAS_OP_N, HIPBLAS_OP_T, 128, 16, 2048, 4, false, true,
                                          1.0f, 1.0f, 0.05);
        checkStridedBroadcast<hipblasBfloat16, hipblasBfloat16>(
            handle, HIP_R_16BF, HIP_R_16BF, HIPBLAS_COMPUTE_32F,
            HIPBLAS_OP_T, HIPBLAS_OP_N, 128, 16, 2048, 4, true, false, 1.0f, 1.0f, 0.25);
        checkStridedBroadcast<half, float>(handle, HIP_R_16F, HIP_R_32F, HIPBLAS_COMPUTE_32F,
                                           HIPBLAS_OP_T, HIPBLAS_OP_T, 16, 128, 2048, 3, false, true,
                                           0.75f, 0.5f, 1e-2);

        for (bool prewarm : {false, true}) {
            checkSplitKGraphCapture<half, half>(HIP_R_16F, HIP_R_16F, prewarm, 0.05);
            checkSplitKGraphCapture<half, float>(HIP_R_16F, HIP_R_32F, prewarm, 1e-2);
            checkSplitKGraphCapture<hipblasBfloat16, hipblasBfloat16>(HIP_R_16BF, HIP_R_16BF, prewarm, 0.25);
        }
    }
    // FP32 backward, Split-K, broadcast stridedBatched, and graph capture.
    for (float b : {0.0f, 1.0f}) {
        checkTransformerShape<float, float>(handle, HIP_R_32F, HIP_R_32F, HIPBLAS_COMPUTE_32F,
                                            HIPBLAS_OP_N, HIPBLAS_OP_N, 256, 64, 2048, 1, 1.0f, b, 1e-2);
        checkTransformerShape<float, float>(handle, HIP_R_32F, HIP_R_32F, HIPBLAS_COMPUTE_32F,
                                            HIPBLAS_OP_N, HIPBLAS_OP_T, 512, 16, 2048, 1, 1.0f, b, 1e-2);
        checkTransformerShape<float, float>(handle, HIP_R_32F, HIP_R_32F, HIPBLAS_COMPUTE_32F,
                                            HIPBLAS_OP_T, HIPBLAS_OP_T, 515, 67, 2055, 1, 1.0f, b, 1e-2);
    }
    checkStridedBroadcast<float, float>(handle, HIP_R_32F, HIP_R_32F, HIPBLAS_COMPUTE_32F,
                                        HIPBLAS_OP_N, HIPBLAS_OP_T, 128, 64, 2048, 3, true, false,
                                        1.0f, 1.0f, 1e-2);
    checkStridedBroadcast<float, float>(handle, HIP_R_32F, HIP_R_32F, HIPBLAS_COMPUTE_32F,
                                        HIPBLAS_OP_N, HIPBLAS_OP_N, 128, 64, 2048, 3, false, true,
                                        1.0f, 0.0f, 1e-2);
    checkSplitKGraphCapture<float, float>(HIP_R_32F, HIP_R_32F, false, 1e-2);
    checkSplitKGraphCapture<float, float>(HIP_R_32F, HIP_R_32F, true, 1e-2);
    if (props.hasHalf) {
        bfloatReplay(handle);
        constexpr float zero = 0, two = 2;
        Buffer<float> c{8, 7, 9};
        CHECK(hipblasGemmEx(handle, op, op, 1, 1, 2, &zero, nullptr, HIP_R_16F, 1,
                            nullptr, HIP_R_16F, 2, &two, c.ptr + 1, HIP_R_32F, 1, compute, algo)
              == HIPBLAS_STATUS_SUCCESS);
        c.expected[1] = 14;
        c.check();
        // A valid half-sized range is too short for an FP32 result.
        Buffer<half> tiny{1};
        CHECK(hipblasGemmEx(handle, op, op, 1, 1, 2, &zero, nullptr, HIP_R_16F, 1,
                            nullptr, HIP_R_16F, 2, &two, tiny.ptr, HIP_R_32F, 1, compute, algo)
              == HIPBLAS_STATUS_INVALID_VALUE);
    }
    CHECK(hipblasDestroy(handle) == HIPBLAS_STATUS_SUCCESS);
    std::puts(props.hasHalf ? "FP32, FP16 and BF16 GemmEx passed"
                           : "FP32 GemmEx passed, FP16/BF16 unavailable");
}
