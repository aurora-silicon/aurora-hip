// Signed integer GEMM and single-dispatch FP32 epilogues. Run both with
// device capabilities enabled and with AURORA_HIP_DISABLE_COOPMAT=1.
#include <hipblas/hipblas.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <type_traits>
#include <vector>

#define CHECK(x) do { if (!(x)) { \
    std::fprintf(stderr, "gemm_int8_lt line %d: %s\n", __LINE__, #x); \
    std::exit(1); \
} } while (false)

namespace {
constexpr auto nn = HIPBLAS_OP_N;
constexpr auto tt = HIPBLAS_OP_T;
constexpr auto algo = HIPBLAS_GEMM_DEFAULT;

template<class T> struct Buffer {
    std::vector<T> host;
    T* ptr{};
    explicit Buffer(size_t count) : host(count) {
        CHECK(hipMalloc(&ptr, count * sizeof(T)) == hipSuccess);
    }
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;
    ~Buffer() { CHECK(hipFree(ptr) == hipSuccess); }
    void upload() {
        CHECK(hipMemcpy(ptr, host.data(), host.size() * sizeof(T), hipMemcpyHostToDevice) == hipSuccess);
    }
    std::vector<T> download() const {
        std::vector<T> result(host.size());
        CHECK(hipMemcpy(result.data(), ptr, result.size() * sizeof(T), hipMemcpyDeviceToHost) == hipSuccess);
        return result;
    }
};

void integer(hipblasHandle_t h, hipblasOperation_t opA, hipblasOperation_t opB,
             int m, int n, int k, int batches, int32_t alpha, int32_t beta) {
    bool ta = opA == tt, tb = opB == tt;
    bool padded = batches > 1;
    int lda = (ta ? k : m) + (padded ? 3 : 0);
    int ldb = (tb ? n : k) + (padded ? 5 : 0);
    int ldc = m + (padded ? 7 : 0);
    int offA = padded ? 3 : 0, offB = padded ? 1 : 0, offC = padded ? 5 : 0;
    int sa = lda * (ta ? m : k), sb = ldb * (tb ? k : n) + (padded ? 3 : 0);
    int sc = ldc * n + (padded ? 9 : 0);
    Buffer<int8_t> a(offA + sa), b(offB + batches * sb);
    Buffer<int32_t> c(offC + batches * sc);
    // Vary the high and low bits independently across rows and K.
    unsigned state = 123;
    auto sample = [&] { state = state * 1664525u + 1013904223u; return int(state >> 24) - 128; };
    for (auto& x : a.host) x = sample();
    for (auto& x : b.host) x = sample();
    for (auto& x : c.host) x = sample();
    a.upload();
    b.upload();
    c.upload();
    if (padded) {
        // Shared A, non-word-aligned B batches and device coefficients.
        Buffer<int32_t> scale(2);
        scale.host = {alpha, beta};
        scale.upload();
        CHECK(hipblasSetPointerMode(h, HIPBLAS_POINTER_MODE_DEVICE) == HIPBLAS_STATUS_SUCCESS);
        CHECK(hipblasGemmStridedBatchedEx(h, opA, opB, m, n, k, scale.ptr,
            a.ptr + offA, HIP_R_8I, lda, 0, b.ptr + offB, HIP_R_8I, ldb, sb, scale.ptr + 1,
            c.ptr + offC, HIP_R_32I, ldc, sc, batches, HIPBLAS_COMPUTE_32I, algo)
            == HIPBLAS_STATUS_SUCCESS);
        CHECK(hipblasSetPointerMode(h, HIPBLAS_POINTER_MODE_HOST) == HIPBLAS_STATUS_SUCCESS);
    } else {
        CHECK(hipblasGemmEx(h, opA, opB, m, n, k, &alpha, a.ptr, HIPBLAS_R_8I, lda,
            b.ptr, HIPBLAS_R_8I, ldb, &beta, c.ptr, HIPBLAS_R_32I, ldc, HIPBLAS_COMPUTE_32I, algo)
            == HIPBLAS_STATUS_SUCCESS);
    }
    auto out = c.download();
    // Normalize A once to keep the full 1024^3 reference contiguous.
    std::vector<int64_t> left(m * k), dot(m);
    for (int p = 0; p < k; ++p)
        for (int r = 0; r < m; ++r)
            left[p*m+r] = a.host[offA + (ta ? r*lda+p : p*lda+r)];
    for (int z = 0; z < batches; ++z) {
        for (int j = 0; j < n; ++j) {
            std::fill(dot.begin(), dot.end(), 0);
            for (int p = 0; p < k; ++p) {
                int64_t right = b.host[offB + z*sb + (tb ? p*ldb+j : j*ldb+p)];
                for (int r = 0; r < m; ++r) dot[r] += left[p*m+r] * right;
            }
            for (int r = 0; r < m; ++r) {
                int i = offC + z*sc + j*ldc + r;
                c.host[i] = int32_t(alpha * dot[r] + int64_t(beta) * c.host[i]);
            }
        }
    }
    for (size_t i = 0; i < out.size(); ++i) {
        if (out[i] == c.host[i]) continue;
        std::fprintf(stderr, "INT8 %d %d %dx%dx%d at %zu got %d expected %d\n",
                     opA, opB, m, n, k, i, out[i], c.host[i]);
        std::exit(1);
    }
}

double activation(double x, auroraGemmEpilogue_t ep) {
    switch (ep & ~AURORA_EPILOGUE_BIAS) {
    case AURORA_EPILOGUE_RELU: return std::max(0.0, x);
    case AURORA_EPILOGUE_GELU:
        return 0.5 * x * (1.0 + std::tanh(std::sqrt(2.0 / std::acos(-1.0)) * (x + 0.044715*x*x*x)));
    case AURORA_EPILOGUE_SILU: return x / (1.0 + std::exp(-x));
    default: return x;
    }
}

template<class In, class Out>
void fused(hipblasHandle_t h, hipStream_t stream, hipblasOperation_t opA, hipblasOperation_t opB,
           int m, int n, int k) {
    constexpr bool bf = std::is_same_v<In, hipblasBfloat16>;
    constexpr bool half = std::is_same_v<Out, hipblasHalf>;
    constexpr auto input = bf ? HIP_R_16BF : std::is_same_v<In, float> ? HIP_R_32F : HIP_R_16F;
    constexpr auto output = half ? HIP_R_16F : HIP_R_32F;
    bool ta = opA == tt, tb = opB == tt;
    int pad = m % 2, lda = (ta ? k : m) + pad, ldb = (tb ? n : k) + pad, ldc = m + 2*pad;
    Buffer<In> a(pad + lda * (ta ? m : k)), b(pad + ldb * (tb ? k : n));
    Buffer<Out> c(pad + ldc*n);
    int offBias = pad ? 3 : 0;
    Buffer<float> bias(m + offBias);
    for (size_t i = 0; i < a.host.size(); ++i)
        a.host[i] = In((int(i * 13 % 29) - 14) * (bf ? 0x1p23f : 0x1p-5f));
    for (size_t i = 0; i < b.host.size(); ++i)
        b.host[i] = In((int(i * 11 % 23) - 11) * (bf ? 0x1p-33f : 0x1p-5f));
    for (int i = 0; i < m; ++i) bias.host[i+offBias] = (i % 19 - 9) * 0.125f;
    a.upload();
    b.upload();
    bias.upload();
    std::vector<double> dot(m*n);
    for (int j = 0; j < n; ++j)
        for (int r = 0; r < m; ++r)
            for (int p = 0; p < k; ++p)
                dot[j*m+r] += double(float(a.host[pad + (ta ? r*lda+p : p*lda+r)])) *
                              double(float(b.host[pad + (tb ? p*ldb+j : j*ldb+p)]));
    for (auto ep : {AURORA_EPILOGUE_NONE, AURORA_EPILOGUE_BIAS, AURORA_EPILOGUE_RELU,
                    AURORA_EPILOGUE_GELU, AURORA_EPILOGUE_SILU, AURORA_EPILOGUE_BIAS_RELU,
                    AURORA_EPILOGUE_BIAS_GELU, AURORA_EPILOGUE_BIAS_SILU}) {
        bool add = (ep & AURORA_EPILOGUE_BIAS) != 0;
        float alpha = 0.750244140625f, beta = add ? -0.5001220703125f : 0.f;
        for (size_t i = 0; i < c.host.size(); ++i)
            c.host[i] = Out(beta ? (int(i % 11) - 5) * 0.25f : std::numeric_limits<float>::quiet_NaN());
        c.upload();
        hipGraph_t graph{};
        hipGraphExec_t exec{};
        CHECK(hipStreamBeginCapture(stream, hipStreamCaptureModeGlobal) == hipSuccess);
        CHECK(auroraGemmFusedEx(h, opA, opB, m, n, k, &alpha, a.ptr + pad, input, lda,
            b.ptr + pad, input, ldb, &beta, c.ptr + pad, output, ldc, HIPBLAS_COMPUTE_32F,
            algo, ep, add ? bias.ptr + offBias : nullptr) == HIPBLAS_STATUS_SUCCESS);
        CHECK(hipStreamEndCapture(stream, &graph) == hipSuccess);
        size_t nodes = 0;
        CHECK(hipGraphGetNodes(graph, nullptr, &nodes) == hipSuccess && nodes == 1);
        CHECK(hipGraphInstantiate(&exec, graph, nullptr, nullptr, 0) == hipSuccess);
        CHECK(hipGraphDestroy(graph) == hipSuccess);
        CHECK(hipGraphLaunch(exec, stream) == hipSuccess);
        CHECK(hipStreamSynchronize(stream) == hipSuccess);
        CHECK(hipGraphExecDestroy(exec) == hipSuccess);
        auto got = c.download();
        for (int i = 0; i < int(got.size()); ++i) {
            int r = (i-pad) % ldc, j = (i-pad) / ldc;
            if (i < pad || r >= m) {
                CHECK(beta ? got[i] == c.host[i] : std::isnan(float(got[i])));
                continue;
            }
            double x = alpha * dot[j*m+r];
            if (beta) x += double(beta) * float(c.host[i]);
            if (add) x += bias.host[r+offBias];
            double ref = activation(x, ep), actual = float(got[i]);
            double tol = (half ? 0.001 : 0.00001) * std::max(1.0, std::abs(ref));
            if (std::abs(actual - ref) <= tol) continue;
            std::fprintf(stderr, "fused %d->%d ep=%d op=%d,%d m=%d (%d,%d) got %g expected %g\n",
                         input, output, ep, opA, opB, m, r, j, actual, ref);
            std::exit(1);
        }
    }
}

void zeroProduct(hipblasHandle_t h) {
    Buffer<float> c(2), bias(2);
    c.host = {-3, 2};
    bias.host = {1, 4};
    c.upload();
    bias.upload();
    float zero = 0, one = 1;
    auto run = [&](const float* b) {
        return auroraGemmFusedEx(h, nn, nn, 2, 1, 3, &zero, nullptr, HIP_R_32F, 2,
            nullptr, HIP_R_32F, 3, &one, c.ptr, HIP_R_32F, 2, HIPBLAS_COMPUTE_32F,
            algo, AURORA_EPILOGUE_BIAS_RELU, b);
    };
    CHECK(run(nullptr) == HIPBLAS_STATUS_INVALID_VALUE);
    CHECK(run(bias.ptr + 1) == HIPBLAS_STATUS_INVALID_VALUE);
    CHECK(run(bias.ptr) == HIPBLAS_STATUS_SUCCESS);
    CHECK(c.download() == std::vector<float>({0, 6}));
}
} // namespace

int main() {
    hipblasHandle_t h{};
    hipStream_t stream{};
    CHECK(hipblasCreate(&h) == HIPBLAS_STATUS_SUCCESS);
    CHECK(hipStreamCreate(&stream) == hipSuccess);
    CHECK(hipblasSetStream(h, stream) == HIPBLAS_STATUS_SUCCESS);
    hipDeviceProp_t props{};
    CHECK(hipGetDeviceProperties(&props, 0) == hipSuccess);
    auto caps = aurora::coopMatrixCaps();
    if (std::getenv("AURORA_HIP_DISABLE_COOPMAT")) CHECK((caps.mask & ~aurora::SubgroupArithmetic) == 0);
    std::printf("%s coopMask=0x%x subgroup=%u\n", props.name, caps.mask, caps.subgroupSize);
    for (auto opA : {nn, tt}) {
        for (auto opB : {nn, tt}) {
            integer(h, opA, opB, 256, 256, 256, 1, -3, 2);
            integer(h, opA, opB, 1024, 1024, 1024, 1, 1, 0);
            integer(h, opA, opB, 137, 193, 71, 1, -2, 3);
            integer(h, opA, opB, 137, 193, 71, 3, 2, -1);
            for (bool odd : {false, true}) {
                int m = odd ? 69 : 128, n = odd ? 101 : 128, k = odd ? 47 : 64;
                fused<float, float>(h, stream, opA, opB, m, n, k);
                if (props.hasHalf) {
                    fused<hipblasHalf, hipblasHalf>(h, stream, opA, opB, m, n, k);
                    fused<hipblasHalf, float>(h, stream, opA, opB, m, n, k);
                    fused<hipblasBfloat16, float>(h, stream, opA, opB, m, n, k);
                }
            }
        }
    }
    // Exercise all short final words and a coefficient not representable in FP32.
    for (int k : {1, 2, 3}) integer(h, nn, nn, 1, 1, k, 1, 1, 16777217);
    integer(h, nn, nn, 17, 23, 19, 1, 0, -3);
    zeroProduct(h);
    CHECK(hipblasDestroy(h) == HIPBLAS_STATUS_SUCCESS);
    CHECK(hipStreamDestroy(stream) == hipSuccess);
    std::puts("gemm_int8_lt passed");
}
