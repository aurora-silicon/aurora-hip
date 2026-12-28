// Exercise first-index tie breaking across lanes, blocks and graph replays.
#include <hip/hip_runtime.h>
#include <hipblas/hipblas.h>
#include <rocblas/rocblas.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <vector>

#define CHECK(expr) do { if (!(expr)) { \
    std::fprintf(stderr, "line %d: %s failed\n", __LINE__, #expr); std::exit(1); \
} } while (false)
#define HIP(call) CHECK((call) == hipSuccess)
#define BLAS(call) CHECK((call) == HIPBLAS_STATUS_SUCCESS)
#define ROC(call) CHECK((call) == rocblas_status_success)

namespace {
int reference(const float* x, int n, int inc, bool minimum) {
    int best = -1;
    for (int i = 0; i < n; ++i) {
        float value = std::abs(x[i * inc]);
        if (std::isnan(value)) continue;
        if (best < 0 || (minimum ? value < std::abs(x[best * inc]) : value > std::abs(x[best * inc])))
            best = i;
    }
    return best < 0 ? 1 : best + 1;
}

void host_cases(hipblasHandle_t h, rocblas_handle r, float* storage) {
    constexpr float inf = std::numeric_limits<float>::infinity();
    constexpr float nan = std::numeric_limits<float>::quiet_NaN();
    constexpr float tiny = std::numeric_limits<float>::denorm_min();
    for (const auto& x : std::vector<std::vector<float>>{
             {-2}, {-3, 1, 3, -1}, {0.f, -0.f, 0.f}, {inf, -inf, inf},
             {inf, -tiny, 2 * tiny, -inf}, {nan, -4, 4, nan, -2}, {nan, nan}}) {
        HIP(hipMemcpy(storage, x.data(), x.size() * sizeof(float), hipMemcpyHostToDevice));
        int n = int(x.size()), hi = -1, lo = -1;
        BLAS(hipblasIsamax(h, n, storage, 1, &hi));
        BLAS(hipblasIsamin(h, n, storage, 1, &lo));
        CHECK(hi == reference(x.data(), n, 1, false));
        CHECK(lo == reference(x.data(), n, 1, true));
        rocblas_int high = -1, low = -1;
        ROC(rocblas_isamax(r, n, storage, 1, &high));
        ROC(rocblas_isamin(r, n, storage, 1, &low));
        CHECK(high == hi && low == lo);
    }
    int result = -1;
    BLAS(hipblasIsamax(h, 0, nullptr, 1, &result));
    CHECK(result == 0);
    result = -1;
    BLAS(hipblasIsamin(h, 3, nullptr, -1, &result));
    CHECK(result == 0);
    result = -1;
    ROC(rocblas_isamax(r, 7, nullptr, 0, &result));
    CHECK(result == 0);
    CHECK(hipblasIsamax(nullptr, 1, storage, 1, &result) == HIPBLAS_STATUS_NOT_INITIALIZED);
    CHECK(hipblasIsamin(h, 1, storage, 1, nullptr) == HIPBLAS_STATUS_INVALID_VALUE);
    CHECK(hipblasIsamax(h, 4, storage, INT32_MAX, &result) == HIPBLAS_STATUS_INVALID_VALUE);
    CHECK(rocblas_isamax(nullptr, 2, storage, 1, &result) == rocblas_status_invalid_handle);
    CHECK(rocblas_isamin(r, 2, nullptr, 1, &result) == rocblas_status_invalid_pointer);
}

void replay(hipblasHandle_t h, rocblas_handle r, hipStream_t stream, int n, int inc) {
    std::vector<float> x(2 + (n - 1) * inc, 1000.f);
    float* base{};
    int* indices{};
    HIP(hipMalloc(&base, x.size() * sizeof(float)));
    HIP(hipMalloc(&indices, 8 * sizeof(int)));
    float* input = base + 1;
    hipGraph_t graph{};
    hipGraphExec_t exec{};
    HIP(hipStreamBeginCapture(stream, hipStreamCaptureModeGlobal));
    int host = -1;
    CHECK(hipblasIsamax(h, n, input, inc, &host) == HIPBLAS_STATUS_NOT_SUPPORTED);
    CHECK(host == -1);
    BLAS(hipblasSetPointerMode(h, HIPBLAS_POINTER_MODE_DEVICE));
    ROC(rocblas_set_pointer_mode(r, rocblas_pointer_mode_device));
    BLAS(hipblasIsamax(h, n, input, inc, indices + 1));
    BLAS(hipblasIsamin(h, n, input, inc, indices + 2));
    ROC(rocblas_isamax(r, n, input, inc, indices + 3));
    ROC(rocblas_isamin(r, n, input, inc, indices + 4));
    BLAS(hipblasIsamax(h, -1, nullptr, 1, indices + 5));
    ROC(rocblas_isamin(r, 9, nullptr, 0, indices + 6));
    HIP(hipStreamEndCapture(stream, &graph));
    HIP(hipGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
    HIP(hipGraphDestroy(graph));
    CHECK(hipblasIsamin(h, n + 1, input, inc, indices) == HIPBLAS_STATUS_INVALID_VALUE);
    CHECK(hipblasIsamax(h, n, input, inc, &host) == HIPBLAS_STATUS_INVALID_VALUE);
    BLAS(hipblasSetPointerMode(h, HIPBLAS_POINTER_MODE_HOST));
    ROC(rocblas_set_pointer_mode(r, rocblas_pointer_mode_host));
    for (int pass = 0; pass < 2; ++pass) {
        for (int i = 0; i < n; ++i) x[1 + i * inc] = float(1 + i % 23);
        // Later tied elements occupy lower lanes or earlier partial slots.
        x[1 + (pass ? n - 2 : 127) * inc] = -100;
        x[1 + (pass ? n - 1 : 128) * inc] = 100;
        x[1 + (pass ? n - 4 : 63) * inc] = -0.f;
        x[1 + (pass ? n - 3 : 64) * inc] = 0.f;
        HIP(hipMemcpy(base, x.data(), x.size() * sizeof(float), hipMemcpyHostToDevice));
        HIP(hipMemsetAsync(indices, 0xff, 8 * sizeof(int), stream));
        HIP(hipGraphLaunch(exec, stream));
        HIP(hipStreamSynchronize(stream));
        int got[8]{};
        HIP(hipMemcpy(got, indices, sizeof(got), hipMemcpyDeviceToHost));
        const int hi = reference(x.data() + 1, n, inc, false);
        const int lo = reference(x.data() + 1, n, inc, true);
        CHECK(got[0] == -1 && got[7] == -1);
        CHECK(got[1] == hi && got[2] == lo && got[3] == hi && got[4] == lo);
        CHECK(got[5] == 0 && got[6] == 0);
        BLAS(hipblasIsamin(h, n, input, inc, &host));
        CHECK(host == lo);
        ROC(rocblas_isamax(r, n, input, inc, &host));
        CHECK(host == hi);
    }
    HIP(hipGraphExecDestroy(exec));
    HIP(hipFree(indices));
    HIP(hipFree(base));
}
} // namespace

int main() {
    hipStream_t stream{};
    hipblasHandle_t h{};
    rocblas_handle r{};
    HIP(hipStreamCreate(&stream));
    BLAS(hipblasCreate(&h));
    ROC(rocblas_create_handle(&r));
    BLAS(hipblasSetStream(h, stream));
    ROC(rocblas_set_stream(r, stream));
    replay(h, r, stream, 270003, 3);
    replay(h, r, stream, 512, 2);
    replay(h, r, stream, 513, 1);
    float* x{};
    HIP(hipMalloc(&x, 16 * sizeof(float)));
    host_cases(h, r, x);
    HIP(hipFree(x));
    ROC(rocblas_destroy_handle(r));
    BLAS(hipblasDestroy(h));
    HIP(hipStreamDestroy(stream));
    std::puts("hipBLAS and rocBLAS magnitude extrema, ties and graph checks passed");
}
