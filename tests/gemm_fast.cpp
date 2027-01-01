// Verify cooperative-matrix, portable shared-memory tiled, register-tiled and
// batched GEMM paths across all four transpose modes, subview offsets, padded
// leading dimensions, non-zero beta, NaN-poisoned beta==0 outputs, and
// batched command-buffer query/event flush semantics.
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#define HIPBLAS_USE_HIP_HALF
#include <hipblas/hipblas.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <string_view>
#include <type_traits>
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

double val(hipblasBfloat16 x) { return double(float(x)); }
double val(float x) { return double(x); }
double val(hipblasHalf x) { return double(float(x)); }

template <class T> T fromFloat(float x);
template <> hipblasBfloat16 fromFloat<hipblasBfloat16>(float x) { return hipblasBfloat16(x); }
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
    // Opposite powers of two preserve the reference products while putting
    // both BF16 operands outside the representable nonzero FP16 range.
    constexpr bool bf = std::is_same_v<In, hipblasBfloat16>;
    constexpr float scaleA = bf ? 0x1p37f : 0.125f;
    constexpr float scaleB = bf ? 0x1p-43f : 0.125f;
    for (size_t i = 0; i < totalA; ++i)
        hA[i] = fromFloat<In>(float(int((i * 17 + 3) % 11) - 5) * scaleA);
    for (size_t i = 0; i < totalB; ++i)
        hB[i] = fromFloat<In>(float(int((i * 13 + 7) % 9) - 4) * scaleB);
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
        constexpr auto input = std::is_same_v<In, hipblasBfloat16> ? HIP_R_16BF : HIP_R_16F;
        st = hipblasGemmStridedBatchedEx(h, opA, opB, m, n, k, &alpha,
                                         dA.ptr + offA, input, lda, strideA,
                                         dB.ptr + offB, input, ldb, strideB, &beta,
                                         dC.ptr + offC, HIP_R_32F, ldc, strideC,
                                         batches, HIPBLAS_COMPUTE_32F, HIPBLAS_GEMM_DEFAULT);
    }
    CHECK(st == HIPBLAS_STATUS_SUCCESS);

    auto got = dC.download();
    // Subview prefix, row padding and batch gaps must remain untouched.
    for (size_t i = 0; i < totalC; ++i) {
        size_t offset = (i - offC) % strideC;
        if (i >= size_t(offC) && offset / ldc < size_t(n) && offset % ldc < size_t(m)) continue;
        CHECK(nanC ? std::isnan(val(got[i])) : val(got[i]) == val(hC[i]));
    }
    for (int b = 0; b < batches; ++b) {
        const size_t a0 = size_t(offA) + size_t(b) * size_t(strideA);
        const size_t b0 = size_t(offB) + size_t(b) * size_t(strideB);
        const size_t c0 = size_t(offC) + size_t(b) * size_t(strideC);
        // The input generators repeat every 11 A rows and 9 B columns
        // in either orientation. Reuse identical dots on large CM2 cases
        // while still checking every output, including its own beta term.
        double dots[9][11]{};
        for (int col = 0; col < n; ++col) {
            for (int row = 0; row < m; ++row) {
                if (row < 11 && col < 9) {
                    for (int p = 0; p < k; ++p) {
                        double av = val(hA[a0 + (ta ? size_t(row) * lda + p : size_t(p) * lda + row)]);
                        double bv = val(hB[b0 + (tb ? size_t(p) * ldb + col : size_t(col) * ldb + p)]);
                        dots[col][row] += av * bv;
                    }
                }
                double ref = double(alpha) * dots[col % 9][row % 11];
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

// Exercise independent tails in all three dimensions, including both
// orientations of the parallel reduction and partial row groups.
template<class In, class Out>
void checkEdges(hipblasHandle_t h, hipblasOperation_t opA, hipblasOperation_t opB) {
    struct Shape { int m, n, k; };
    const Shape shapes[] = {
        {100, 137, 73}, {257, 313, 193}, {33, 65, 17}, {65, 67, 8},
        {16, 16, 16}, {64, 64, 64}, {1, 256, 512}, {4, 256, 512},
        {8, 256, 512}, {16, 256, 512}, {256, 1, 512}, {256, 4, 512},
        {31, 139, 131}, {129, 5, 67},
    };
    for (auto [m, n, k] : shapes) {
        if (k == 8 && !std::is_same_v<In, float>) continue;
        const int lda = (opA == HIPBLAS_OP_N ? m : k) + 3;
        const int ldb = (opB == HIPBLAS_OP_N ? k : n) + 5;
        for (float beta : {0.0f, -0.5f}) {
            checkGemm<In, Out>(h, opA, opB, m, n, k, lda, ldb, m + 7, 3, 5, 7,
                               beta == 0 ? 1 : 2, 3, 7, 5, 0.75f, beta, beta == 0,
                               std::is_same_v<Out, hipblasHalf> ? 0.02 : 1e-4, true);
        }
    }
}

void checkGemv(hipblasHandle_t h, hipblasOperation_t op, int m, int n, float beta) {
    const int lda = m + 3;
    const bool ta = op != HIPBLAS_OP_N;
    const int rows = ta ? n : m, k = ta ? m : n;
    const float alpha = -1.25f;
    std::vector<float> a(3 + lda * n), x(1 + k), y(5 + rows + 1, 77.0f);
    for (size_t i = 0; i < a.size(); ++i) a[i] = (int((i * 13) % 31) - 15) / 16.f;
    for (int i = 0; i < k; ++i) x[1 + i] = ((i * 17) % 23 - 11) / 8.f;
    for (int i = 0; i < rows; ++i)
        y[5 + i] = beta == 0 ? std::numeric_limits<float>::quiet_NaN() : i * 0.125f;
    DevBuf<float> da(a.size()), dx(x.size()), dy(y.size());
    da.upload(a);
    dx.upload(x);
    dy.upload(y);
    CHECK(hipblasSgemv(h, op, m, n, &alpha, da.ptr + 3, lda, dx.ptr + 1, 1, &beta,
                       dy.ptr + 5, 1) == HIPBLAS_STATUS_SUCCESS);
    auto got = dy.download();
    CHECK(got[4] == 77 && got.back() == 77);
    for (int i = 0; i < rows; ++i) {
        double sum = 0;
        for (int p = 0; p < k; ++p)
            sum += double(a[3 + (ta ? i * lda + p : p * lda + i)]) * x[1 + p];
        double ref = alpha * sum;
        if (beta != 0) ref += double(beta) * y[5 + i];
        CHECK(std::fabs(got[5 + i] - ref) <= 1e-4);
    }
}

void checkPointerBatches(hipblasHandle_t h, bool half) {
    constexpr int n = 64, size = n * n;
    constexpr auto normal = HIPBLAS_OP_N;
    constexpr auto success = HIPBLAS_STATUS_SUCCESS;
    constexpr auto invalid = HIPBLAS_STATUS_INVALID_VALUE;
    hipStream_t stream{};
    CHECK(hipStreamCreate(&stream) == hipSuccess);
    CHECK(hipblasSetStream(h, stream) == success);

    // Reverse the input table, repeat B and leave a gap between outputs.
    // Publish A via a queued device copy on a non-default stream.
    DevBuf<float> a(2 * size), b(size), c(3 * size), factors(2);
    std::vector<float> inputs(2 * size, 2.f);
    std::fill_n(inputs.begin(), size, -1.f);
    a.upload(inputs);
    b.upload(std::vector<float>(size, 0.5f));
    c.upload(std::vector<float>(3 * size, 7.f));
    factors.upload({0.5f, -1.f});
    DevBuf<const float*> src(2), aa(3), bb(2);
    src.upload({a.ptr + size, a.ptr});
    bb.upload({b.ptr, b.ptr});
    float** cc{};
    CHECK(hipMallocManaged(&cc, 2 * sizeof(float*)) == hipSuccess);
    cc[0] = c.ptr;
    cc[1] = c.ptr + 2 * size;
    CHECK(hipMemcpyAsync(aa.ptr + 1, src.ptr, 2 * sizeof(float*),
                         hipMemcpyDeviceToDevice, stream) == hipSuccess);
    CHECK(hipblasSetPointerMode(h, HIPBLAS_POINTER_MODE_DEVICE) == success);
    auto run = [&](int count) {
        return hipblasSgemmBatched(h, HIPBLAS_OP_T, normal, n, n, n, factors.ptr,
                                   aa.ptr + 1, n, bb.ptr, n, factors.ptr + 1, cc, n, count);
    };
    CHECK(run(2) == success);
    CHECK(hipStreamSynchronize(stream) == hipSuccess);
    auto result = c.download();
    for (int i = 0; i < size; ++i) {
        CHECK(result[i] == 25 && result[size + i] == 7 && result[2 * size + i] == -23);
    }
    CHECK(run(0) == success);
    CHECK(run(-1) == invalid);
    CHECK(run(3) == invalid);
    cc[1] = c.ptr + 1;
    CHECK(run(2) == invalid);
    cc[1] = nullptr;
    CHECK(run(2) == invalid);
    CHECK(c.download() == result); // Invalid second entry must not launch the first GEMM.
    cc[1] = c.ptr + 2 * size;
    hipGraph_t graph{};
    CHECK(hipStreamBeginCapture(stream, hipStreamCaptureModeGlobal) == hipSuccess);
    CHECK(run(2) == HIPBLAS_STATUS_NOT_SUPPORTED);
    CHECK(hipStreamEndCapture(stream, &graph) == hipSuccess);
    CHECK(hipGraphDestroy(graph) == hipSuccess);
    CHECK(hipblasSetPointerMode(h, HIPBLAS_POINTER_MODE_HOST) == success);
    float alpha = 1, zero = 0;
    CHECK(hipblasSgemmBatched(h, normal, normal, n, n, n, &zero, nullptr, n, nullptr, n,
                              &zero, cc, n, 2) == success);
    result = c.download();
    CHECK(result.front() == 0 && result[size] == 7 && result.back() == 0);
    CHECK(hipFree(cc) == hipSuccess);

    DevBuf<hipComplex> ca(2 * size), cb(size), out(2 * size);
    std::vector<hipComplex> values(2 * size, {2, -1});
    std::fill_n(values.begin(), size, hipComplex{1, 2});
    ca.upload(values);
    cb.upload(std::vector<hipComplex>(size, {0, 1}));
    DevBuf<const hipComplex*> x(2), y(2);
    DevBuf<hipComplex*> z(2);
    x.upload({ca.ptr, ca.ptr + size});
    y.upload({cb.ptr, cb.ptr});
    z.upload({out.ptr + size, out.ptr});
    hipComplex oneC{1, 0}, zeroC{0, 0};
    CHECK(hipblasCgemmBatched(h, HIPBLAS_OP_C, normal, n, n, n, &oneC, x.ptr, n,
                              y.ptr, n, &zeroC, z.ptr, n, 2) == success);
    auto complex = out.download();
    for (int i = 0; i < size; ++i) {
        CHECK(complex[i].x == -n && complex[i].y == 2 * n);
        CHECK(complex[size + i].x == 2 * n && complex[size + i].y == n);
    }

    if (half) {
        DevBuf<hipblasHalf> ha(2 * size), hb(size), hc(2 * size);
        std::vector<hipblasHalf> data(2 * size, __float2half(0.5f));
        std::fill_n(data.begin(), size, __float2half(2.f));
        ha.upload(data);
        hb.upload(std::vector<hipblasHalf>(size, __float2half(0.25f)));
        DevBuf<const hipblasHalf*> pa(2), pb(2);
        DevBuf<hipblasHalf*> pc(2);
        pa.upload({ha.ptr, ha.ptr + size});
        pb.upload({hb.ptr, hb.ptr});
        pc.upload({hc.ptr, hc.ptr + size});
        hipblasHalf oneH = __float2half(1.f), zeroH = __float2half(0.f);
        CHECK(hipblasHgemmBatched(h, normal, normal, n, n, n, &oneH, pa.ptr, n,
                                  pb.ptr, n, &zeroH, pc.ptr, n, 2) == success);
        auto output = hc.download();
        DevBuf<const void*> ea(2), eb(2);
        DevBuf<void*> ec(2);
        ea.upload({ha.ptr, ha.ptr + size});
        eb.upload({hb.ptr, hb.ptr});
        ec.upload({c.ptr, c.ptr + 2 * size});
        CHECK(hipblasGemmBatchedEx(h, normal, normal, n, n, n, &alpha, ea.ptr, HIP_R_16F, n,
                                   eb.ptr, HIP_R_16F, n, &zero, ec.ptr, HIP_R_32F, n, 2,
                                   HIPBLAS_COMPUTE_32F, HIPBLAS_GEMM_DEFAULT) == success);
        auto mixed = c.download();
        for (int i = 0; i < size; ++i) {
            CHECK(val(output[i]) == 32 && val(output[size + i]) == 8);
            CHECK(mixed[i] == 32 && mixed[2 * size + i] == 8);
        }
    }
    CHECK(hipblasSetStream(h, nullptr) == success);
    CHECK(hipStreamDestroy(stream) == hipSuccess);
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

// Use exact binary fractions so a CPU dot product can check the BF16
// rounding boundary independently of both the fused and split GPU paths.
void checkLoraGemm(bool forward, bool eligible) {
    using T = hipblasBfloat16;
    constexpr int m = 128, n = 64, k = 144, r = 16, off = 8;
    auto pattern = [](int count, int seed) {
        std::vector<T> v(count + off);
        for (int i = 0; i < count; ++i)
            v[i + off] = T(float(((i * seed + i / 19) % 23) - 11) / 32);
        return v;
    };
    auto w = pattern(m * k, 3), x = pattern(k * n, 5);
    auto adapter = pattern(m * r, 7), mid = pattern(r * n, 11);
    DevBuf<T> dw(w.size()), dx(x.size()), da(adapter.size()), dh(mid.size()), dy(m * n + off);
    dw.upload(w);
    dx.upload(x);
    da.upload(adapter);
    dh.upload(mid);
    bool launched = false;
    CHECK(auroraTryLoraGemmBF16(forward, m, n, k, dw.ptr + off, dx.ptr + off,
                                da.ptr + off, dh.ptr + off, dy.ptr + off,
                                nullptr, &launched) == hipSuccess);
    CHECK(launched == eligible);
    if (!launched) return;
    auto y = dy.download();
    for (int j = 0; j < n; ++j) {
        for (int i = 0; i < m; ++i) {
            float base = 0, delta = 0;
            for (int l = 0; l < k; ++l)
                base += float(w[off + (forward ? i * k + l : l * m + i)]) * float(x[off + j * k + l]);
            for (int l = 0; l < r; ++l)
                delta += float(adapter[off + (forward ? i * r + l : l * m + i)]) * float(mid[off + j * r + l]);
            CHECK(float(y[off + j * m + i]) == float(T(float(T(base)) + delta)));
        }
    }
}

// The captured weight gradient uses an 8 MiB split-K allocation. A narrower
// projection uses more slices and grows the same handle's workspace to 16 MiB.
// Replay must still target the original allocation, even before the first launch.
void checkSplitKReplay() {
    constexpr int m = 768, k = 8192;
    using T = hipblasBfloat16;
    DevBuf<T> a(m * k), b(m * k), c(m * m);
    a.upload(std::vector<T>(m * k, T(1.f)));
    b.upload(std::vector<T>(m * k, T(1.f / 256)));
    hipStream_t stream{};
    hipblasHandle_t h{};
    CHECK(hipStreamCreate(&stream) == hipSuccess);
    CHECK(hipblasCreate(&h) == HIPBLAS_STATUS_SUCCESS);
    CHECK(hipblasSetStream(h, stream) == HIPBLAS_STATUS_SUCCESS);
    auto run = [&](int n) {
        float one = 1, zero = 0;
        CHECK(hipblasGemmEx(h, HIPBLAS_OP_N, HIPBLAS_OP_T, m, n, k, &one,
                            a.ptr, HIP_R_16BF, m, b.ptr, HIP_R_16BF, n, &zero,
                            c.ptr, HIP_R_16BF, m, HIPBLAS_COMPUTE_32F,
                            HIPBLAS_GEMM_DEFAULT) == HIPBLAS_STATUS_SUCCESS);
    };
    run(m);
    CHECK(hipStreamSynchronize(stream) == hipSuccess);
    hipGraph_t graph{};
    hipGraphExec_t exec{};
    CHECK(hipStreamBeginCapture(stream, hipStreamCaptureModeGlobal) == hipSuccess);
    run(m);
    CHECK(hipStreamEndCapture(stream, &graph) == hipSuccess);
    size_t nodes = 0;
    CHECK(hipGraphGetNodes(graph, nullptr, &nodes) == hipSuccess && nodes == 2);
    CHECK(hipGraphInstantiate(&exec, graph, nullptr, nullptr, 0) == hipSuccess);
    CHECK(hipGraphDestroy(graph) == hipSuccess);
    run(256);
    CHECK(hipStreamSynchronize(stream) == hipSuccess);
    for (int i = 0; i < 2; ++i) {
        CHECK(hipMemset(c.ptr, 0, c.count * sizeof(T)) == hipSuccess);
        CHECK(hipGraphLaunch(exec, stream) == hipSuccess);
        CHECK(hipStreamSynchronize(stream) == hipSuccess);
        for (T v : c.download()) CHECK(val(v) == 32.);
    }
    CHECK(hipGraphExecDestroy(exec) == hipSuccess);
    CHECK(hipblasDestroy(h) == HIPBLAS_STATUS_SUCCESS);
    CHECK(hipStreamDestroy(stream) == hipSuccess);
    std::puts("split-K replay after workspace growth passed");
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
    // Unaligned lda/offset with complete tiles.
    checkGemm<float, float>(h, HIPBLAS_OP_N, HIPBLAS_OP_N, 32, 32, 64, 33, 65, 35,
                            3, 5, 7, 1, 0, 0, 0, 1.25f, 0.5f, false, 1e-4, false);
    // Non-multiple size with an unpadded output.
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
        // CM2 tensor views and their non-CM2 fallbacks must round only
        // after FP32 scaling, and ignore poisoned C when beta is zero.
        checkGemm<hipblasHalf, hipblasHalf>(h, HIPBLAS_OP_N, HIPBLAS_OP_N, 1000, 1000, 1000,
            1000, 1000, 1000, 0, 0, 0, 1, 0, 0, 0, 0.75f, 0.0f, true, 0.001, true);
        checkGemm<hipblasHalf, hipblasHalf>(h, HIPBLAS_OP_T, HIPBLAS_OP_N, 513, 769, 127,
            127, 127, 513, 1, 3, 5, 1, 0, 0, 0, -0.75f, 0.5f, false, 0.001, true);
        // Unaligned NN FP16 with complete tiles.
        checkGemm<hipblasHalf, hipblasHalf>(h, HIPBLAS_OP_N, HIPBLAS_OP_N, 32, 32, 64,
            34, 66, 34, 2, 2, 2, 1, 0, 0, 0, 1.0f, 0.5f, false, 2e-2, false);
    }

    for (auto opA : ops) {
        for (auto opB : ops) {
            checkEdges<float, float>(h, opA, opB);
            if (props.hasHalf) {
                // Aligned pitches with an eight-element K remainder and
                // overlapping last tiles in M and N. Check both store widths.
                for (float beta : {0.0f, -0.5f}) {
                    checkGemm<hipblasHalf, hipblasHalf>(h, opA, opB, 104, 72, 88,
                        112, 96, 112, 8, 16, 8, 2, 8, 16, 8, 0.75f, beta, !beta, 0.02, true);
                    checkGemm<hipblasHalf, float>(h, opA, opB, 104, 72, 88,
                        112, 96, 112, 8, 16, 4, 2, 8, 16, 4, 0.75f, beta, !beta, 1e-4, true);
                    checkGemm<hipblasBfloat16, float>(h, opA, opB, 104, 72, 88,
                        112, 96, 112, 8, 16, 4, 2, 8, 16, 4, 0.75f, beta, !beta, 1e-4, true);
                }
                // Tensor addressing must also handle a single partial K fragment.
                checkGemm<hipblasHalf, float>(h, opA, opB, 35, 39, 7,
                    41, 43, 37, 1, 3, 5, 2, 5, 9, 3, 0.75f, 0.0f, true, 1e-4, true);
                checkGemm<hipblasBfloat16, float>(h, opA, opB, 35, 39, 7,
                    41, 43, 37, 1, 3, 5, 2, 5, 9, 3, 0.75f, -0.5f, false, 1e-4, true);
                checkEdges<hipblasHalf, hipblasHalf>(h, opA, opB);
                checkEdges<hipblasHalf, float>(h, opA, opB);
                checkEdges<hipblasBfloat16, float>(h, opA, opB);
                checkGemm<hipblasBfloat16, float>(h, opA, opB, 64, 192, 64, 72,
                    opB == HIPBLAS_OP_N ? 72 : 200, 68, 8, 16, 4, 2, 8, 16, 4,
                    1.25f, -0.5f, false, 1e-4, true);
            }
        }
        for (float beta : {0.0f, 0.5f}) {
            checkGemv(h, opA, 512, 1024, beta);
            checkGemv(h, opA, 137, 251, beta);
        }
    }

    checkPointerBatches(h, props.hasHalf);
    testQueryFlushAndBatchOverflow(h);

    CHECK(hipblasDestroy(h) == HIPBLAS_STATUS_SUCCESS);
    auto caps = aurora::coopMatrixCaps();
    constexpr unsigned mask = aurora::CoopMatBF16_16x16x16_F32 | aurora::CoopMat2;
    const char* splitK = std::getenv("AURORA_HIP_GEMM_SPLITK");
    if ((caps.mask & mask) == mask && caps.subgroupSize == 32 &&
        (!splitK || std::string_view(splitK) != "0"))
        checkSplitKReplay();
    for (bool forward : {false, true})
        checkLoraGemm(forward, (caps.mask & mask) == mask && caps.subgroupSize == 32 &&
                                   props.maxThreadsPerBlock >= 64 && props.sharedMemPerBlock >= 8192);
    if (std::getenv("AURORA_HIP_DISABLE_COOPMAT")) CHECK((caps.mask & ~aurora::SubgroupArithmetic) == 0);
    if (std::getenv("AURORA_HIP_DISABLE_COOPMAT2")) CHECK(!(caps.mask & aurora::CoopMat2));
    std::printf("gemm_fast passed (coopMask=0x%x subgroup=%u)\n", caps.mask, caps.subgroupSize);
    return 0;
}
