// Check accumulated packed updates against FP64 cross products. Traverse
// columns sequentially to avoid sharing the GPU's index formula.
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
using Values = std::vector<float>;
const float poison = std::numeric_limits<float>::quiet_NaN();

struct Buffer {
    float* data{};
    size_t count;
    explicit Buffer(size_t n) : count(n) { HIP(hipMalloc(&data, n * sizeof(float))); }
    ~Buffer() { HIP(hipFree(data)); }
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;
    void write(const Values& input) {
        CHECK(count == input.size());
        HIP(hipMemcpy(data, input.data(), count * sizeof(float), hipMemcpyHostToDevice));
    }
    void check(const Values& expected) {
        Values got(count);
        HIP(hipMemcpy(got.data(), data, count * sizeof(float), hipMemcpyDeviceToHost));
        for (size_t i = 0; i < count; ++i) {
            if (std::isnan(expected[i])) CHECK(std::isnan(got[i]));
            else CHECK(got[i] == expected[i]);
        }
    }
};

int indexOf(int i, int n, int inc) {
    return 1 + (inc < 0 ? n - 1 - i : i) * std::abs(inc);
}

void run(hipblasHandle_t h, rocblas_handle r, hipStream_t stream, bool upper, int n, int inc,
         int iy, bool same = false) {
    const auto uplo = upper ? HIPBLAS_FILL_MODE_UPPER : HIPBLAS_FILL_MODE_LOWER;
    const auto fill = upper ? rocblas_fill_upper : rocblas_fill_lower;
    Buffer a(n * (n + 1) / 2 + 4), b(a.count), x(n * std::abs(inc) + 2), coefficient(3);
    Buffer y(n * std::abs(iy) + 2);
    auto yp = same ? x.data + 1 : y.data + 1;
    Values host(a.count, -47), device(b.count, 49);
    for (size_t k = 3; k + 1 < a.count; ++k) {
        host[k] = float(int(k % 29) - 14) / 8;
        device[k] = float(int(k % 31) - 15) / 4;
    }
    a.write(host);
    b.write(device);
    float alpha = -0.75f;
    BLAS(hipblasSetPointerMode(h, HIPBLAS_POINTER_MODE_HOST));
    ROC(rocblas_set_pointer_mode(r, rocblas_pointer_mode_device));
    auto submit = [&]() {
        BLAS(hipblasSspr2(h, uplo, n, &alpha, x.data + 1, inc, yp, iy, a.data + 3));
        ROC(rocblas_sspr2(r, fill, n, coefficient.data + 1, x.data + 1, inc, yp, iy, b.data + 3));
    };
#ifndef __HIP_PLATFORM_AMD__
    hipGraph_t graph{};
    hipGraphExec_t exec{};
    HIP(hipStreamBeginCapture(stream, hipStreamCaptureModeGlobal));
    submit();
    HIP(hipStreamEndCapture(stream, &graph));
    HIP(hipGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
    HIP(hipGraphDestroy(graph));
    alpha = poison;
#endif
    // Dyadic inputs make each update exactly representable. Accumulate
    // across replays so an accidental overwrite also fails the comparison.
    for (int pass = 0; pass < 3; ++pass) {
        Values logical(n), input(x.count, poison), other(n), second(y.count, poison);
        Values scale{91, pass == 0 ? 1.5f : pass == 1 ? 0.f : -0.25f, -83};
        for (int i = 0; i < n; ++i) {
            logical[i] = float((i * 7 + pass * 5) % 23 - 11) / 8;
            input[indexOf(i, n, inc)] = logical[i];
            other[i] = same ? logical[i] : float((i * 13 + pass * 3) % 19 - 9) / 4;
            second[indexOf(i, n, iy)] = other[i];
        }
        x.write(input);
        if (!same) y.write(second);
        coefficient.write(scale);
#ifdef __HIP_PLATFORM_AMD__
        submit();
#else
        HIP(hipGraphLaunch(exec, stream));
#endif
        HIP(hipStreamSynchronize(stream));
        size_t k = 3;
        for (int j = 0; j < n; ++j) {
            for (int i = upper ? 0 : j; i < (upper ? j + 1 : n); ++i) {
                double term = double(logical[i]) * other[j] + double(other[i]) * logical[j];
                host[k] += float(-0.75 * term);
                device[k] += float(scale[1] * term);
                ++k;
            }
        }
        CHECK(k + 1 == a.count);
        a.check(host);
        b.check(device);
        x.check(input);
        if (!same) y.check(second);
        coefficient.check(scale);
    }
#ifndef __HIP_PLATFORM_AMD__
    HIP(hipGraphExecDestroy(exec));
#endif

    // A zero multiplier must leave the matrix untouched even for NaN x.
    alpha = 0;
    x.write(Values(x.count, poison));
    coefficient.write({12, 0, -15});
    submit();
    HIP(hipStreamSynchronize(stream));
    a.check(host);
    b.check(device);
}

#ifndef __HIP_PLATFORM_AMD__
void errors(hipblasHandle_t h, rocblas_handle r) {
    constexpr auto upper = HIPBLAS_FILL_MODE_UPPER;
    constexpr auto bad = HIPBLAS_STATUS_INVALID_VALUE;
    const float one = 1, zero = 0;
    Buffer x(8), a(24), scale(2);
    scale.write({zero, one});
    CHECK(hipblasSspr2(h, upper, 4, &one, x.data, 1, x.data, 1, a.data + 15) == bad);
    CHECK(hipblasSspr2(h, upper, 4, &one, a.data + 2, -2, x.data, 1, a.data) == bad);
    CHECK(rocblas_sspr2(r, rocblas_fill_upper, 4, a.data + 9, x.data, 1, x.data, 1, a.data)
          == rocblas_status_invalid_pointer);
    BLAS(hipblasSspr2(h, upper, 0, nullptr, nullptr, 1, nullptr, -2, nullptr));
    BLAS(hipblasSspr2(h, upper, 4, &zero, nullptr, 1, nullptr, -2, nullptr));
    CHECK(hipblasSspr2(h, upper, 4, &one, x.data, 1, nullptr, 1, a.data) == bad);
    CHECK(hipblasSspr2(h, upper, 4, &one, x.data, 1, x.data, 0, a.data) == bad);
    CHECK(hipblasSspr2(h, upper, 4, &one, x.data, 1, x.data + 2, -2, a.data) == bad);
    CHECK(hipblasSspr2(h, upper, 4, &one, x.data, 1, a.data + 6, -1, a.data) == bad);
    ROC(rocblas_sspr2(r, rocblas_fill_upper, 4, scale.data, x.data, 1, nullptr, -2, a.data));
    CHECK(rocblas_sspr2(r, rocblas_fill_lower, 4, scale.data + 1, x.data, 1, nullptr, 1, a.data)
          == rocblas_status_invalid_pointer);
    CHECK(rocblas_sspr2(r, rocblas_fill_upper, 4, scale.data, x.data, 1, x.data, 0, a.data)
          == rocblas_status_invalid_size);
    CHECK(rocblas_sspr2(r, rocblas_fill_full, 4, scale.data, x.data, 1, x.data, 1, a.data)
          == rocblas_status_invalid_value);
}
#endif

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
    run(h, r, stream, true, 141, -2, 3);
    run(h, r, stream, false, 67, 3, -4);
    run(h, r, stream, false, 19, -1, -3);
    run(h, r, stream, true, 9, 2, 2, true);
    run(h, r, stream, false, 1, 1, -1);
#ifndef __HIP_PLATFORM_AMD__
    errors(h, r);
#endif
    ROC(rocblas_destroy_handle(r));
    BLAS(hipblasDestroy(h));
    HIP(hipStreamDestroy(stream));
    std::puts("hipBLAS and rocBLAS packed SPR2 and graph checks passed");
}
