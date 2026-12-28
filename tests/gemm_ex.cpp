// GemmEx coefficients use the compute type. Both coefficients here round to
// different values in binary16, so reusing HGEMM's scalar path would fail.
#include <hipblas/hipblas.h>

#include <cstdio>
#include <cstdlib>
#include <initializer_list>
#include <limits>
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
    check(HIP_R_16BF, HIP_R_16BF, HIP_R_16BF);
    check(HIP_R_16BF, HIP_R_16BF, HIP_R_16F);
    check(HIP_R_16BF, HIP_R_16F, HIP_R_32F);
    check(HIP_R_16F, HIP_R_16F, HIP_R_16F, HIPBLAS_COMPUTE_16F);
    check(HIP_R_32F, HIP_R_32F, HIP_R_32F, compute, static_cast<hipblasGemmAlgo_t>(161));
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
        }
    }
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
