// Compare captured symmetric rank-one and rank-two updates against FP64 outer
// products, including all unstored entries, padding and allocation guards.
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
         int iy = 0, bool same = false) {
    const bool rankTwo = iy != 0;
    const int lda = n + 5;
    const auto uplo = upper ? HIPBLAS_FILL_MODE_UPPER : HIPBLAS_FILL_MODE_LOWER;
    const auto fill = upper ? rocblas_fill_upper : rocblas_fill_lower;
    Buffer a(lda * n + 4), b(a.count), x(n * std::abs(inc) + 2), coefficient(3);
    Buffer y(n * std::abs(iy) + 2);
    auto yp = same ? x.data + 1 : y.data + 1;
    Values host(a.count, -47), device(b.count, 49);
    for (int i = 0; i < n; ++i) {
        for (int j = 0; j < n; ++j) {
            int k = 3 + i + j * lda;
            host[k] = float((i * 7 + j * 19) % 29 - 14) / 8;
            device[k] = float((i * 5 + j * 11) % 31 - 15) / 4;
        }
    }
    a.write(host);
    b.write(device);
    float alpha = -0.75f;
    BLAS(hipblasSetPointerMode(h, HIPBLAS_POINTER_MODE_HOST));
    ROC(rocblas_set_pointer_mode(r, rocblas_pointer_mode_device));
    hipGraph_t graph{};
    hipGraphExec_t exec{};
    HIP(hipStreamBeginCapture(stream, hipStreamCaptureModeGlobal));
    if (rankTwo) {
        BLAS(hipblasSsyr2(h, uplo, n, &alpha, x.data + 1, inc, yp, iy, a.data + 3, lda));
        ROC(rocblas_ssyr2(r, fill, n, coefficient.data + 1, x.data + 1, inc, yp, iy, b.data + 3, lda));
    } else {
        BLAS(hipblasSsyr(h, uplo, n, &alpha, x.data + 1, inc, a.data + 3, lda));
        ROC(rocblas_ssyr(r, fill, n, coefficient.data + 1, x.data + 1, inc, b.data + 3, lda));
    }
    HIP(hipStreamEndCapture(stream, &graph));
    HIP(hipGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
    HIP(hipGraphDestroy(graph));
    alpha = poison;
    // Dyadic inputs make each update exactly representable. Accumulate
    // across replays so an accidental overwrite also fails the comparison.
    for (int pass = 0; pass < 3; ++pass) {
        Values logical(n), input(x.count, poison), other(n), second(y.count, poison);
        Values scale{91, pass == 0 ? 1.5f : pass == 1 ? 0.f : -0.25f, -83};
        for (int i = 0; i < n; ++i) {
            logical[i] = float((i * 7 + pass * 5) % 23 - 11) / 8;
            input[indexOf(i, n, inc)] = logical[i];
            if (rankTwo) {
                other[i] = same ? logical[i] : float((i * 13 + pass * 3) % 19 - 9) / 4;
                second[indexOf(i, n, iy)] = other[i];
            }
        }
        x.write(input);
        if (rankTwo && !same) y.write(second);
        coefficient.write(scale);
        HIP(hipGraphLaunch(exec, stream));
        HIP(hipStreamSynchronize(stream));
        for (int i = 0; i < n; ++i) {
            for (int j = 0; j < n; ++j) {
                if (upper ? i > j : i < j) continue;
                int k = 3 + i + j * lda;
                double term = double(logical[i]) * logical[j];
                if (rankTwo)
                    term = double(logical[i]) * other[j] + double(other[i]) * logical[j];
                host[k] += float(-0.75 * term);
                device[k] += float(scale[1] * term);
            }
        }
        a.check(host);
        b.check(device);
        x.check(input);
        if (rankTwo && !same) y.check(second);
        coefficient.check(scale);
    }
    HIP(hipGraphExecDestroy(exec));

    // A zero multiplier must leave the matrix untouched even for NaN x.
    const float zero = 0;
    x.write(Values(x.count, poison));
    coefficient.write({12, zero, -15});
    if (rankTwo) {
        BLAS(hipblasSsyr2(h, uplo, n, &zero, x.data + 1, inc, yp, iy, a.data + 3, lda));
        ROC(rocblas_ssyr2(r, fill, n, coefficient.data + 1, x.data + 1, inc, yp, iy, b.data + 3, lda));
    } else {
        BLAS(hipblasSsyr(h, uplo, n, &zero, x.data + 1, inc, a.data + 3, lda));
        ROC(rocblas_ssyr(r, fill, n, coefficient.data + 1, x.data + 1, inc, b.data + 3, lda));
    }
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
    BLAS(hipblasSsyr(h, upper, 0, nullptr, nullptr, 1, nullptr, 1));
    BLAS(hipblasSsyr(h, upper, 4, &zero, nullptr, -1, nullptr, 4));
    CHECK(hipblasSsyr(nullptr, upper, 4, &one, x.data, 1, a.data, 4) == HIPBLAS_STATUS_NOT_INITIALIZED);
    CHECK(hipblasSsyr(h, HIPBLAS_FILL_MODE_FULL, 4, &one, x.data, 1, a.data, 4)
          == HIPBLAS_STATUS_INVALID_ENUM);
    CHECK(hipblasSsyr(h, upper, -1, &one, x.data, 1, a.data, 4) == bad);
    CHECK(hipblasSsyr(h, upper, 4, &one, x.data, 0, a.data, 4) == bad);
    CHECK(hipblasSsyr(h, upper, 4, &one, x.data, 1, a.data, 3) == bad);
    CHECK(hipblasSsyr(h, upper, 4, nullptr, x.data, 1, a.data, 4) == bad);
    CHECK(hipblasSsyr(h, upper, 4, &one, x.data + 2, -2, a.data, 4) == bad);
    CHECK(hipblasSsyr(h, upper, 4, &one, x.data, 1, a.data + 9, 4) == bad);
    CHECK(hipblasSsyr(h, upper, 4, &one, a.data + 2, -2, a.data, 4) == bad);
    ROC(rocblas_ssyr(r, rocblas_fill_upper, 4, scale.data, nullptr, 1, nullptr, 4));
    CHECK(rocblas_ssyr(r, rocblas_fill_lower, 4, scale.data + 1, nullptr, 1, a.data, 4)
          == rocblas_status_invalid_pointer);
    CHECK(rocblas_ssyr(r, rocblas_fill_upper, 4, a.data, x.data, 1, a.data, 4)
          == rocblas_status_invalid_pointer);
    CHECK(rocblas_ssyr(r, rocblas_fill_full, 4, scale.data, x.data, 1, a.data, 4)
          == rocblas_status_invalid_value);
    CHECK(rocblas_ssyr(r, rocblas_fill_upper, 4, scale.data, x.data, 0, a.data, 4)
          == rocblas_status_invalid_size);

    BLAS(hipblasSsyr2(h, upper, 0, nullptr, nullptr, 1, nullptr, -2, nullptr, 1));
    BLAS(hipblasSsyr2(h, upper, 4, &zero, nullptr, 1, nullptr, -2, nullptr, 4));
    CHECK(hipblasSsyr2(h, upper, 4, &one, x.data, 1, nullptr, 1, a.data, 4) == bad);
    CHECK(hipblasSsyr2(h, upper, 4, &one, x.data, 1, x.data, 0, a.data, 4) == bad);
    CHECK(hipblasSsyr2(h, upper, 4, &one, x.data, 1, x.data + 2, -2, a.data, 4) == bad);
    CHECK(hipblasSsyr2(h, upper, 4, &one, x.data, 1, a.data + 10, -1, a.data, 4) == bad);
    ROC(rocblas_ssyr2(r, rocblas_fill_upper, 4, scale.data, x.data, 1, nullptr, -2, a.data, 4));
    CHECK(rocblas_ssyr2(r, rocblas_fill_lower, 4, scale.data + 1, x.data, 1, nullptr, 1, a.data, 4)
          == rocblas_status_invalid_pointer);
    CHECK(rocblas_ssyr2(r, rocblas_fill_upper, 4, scale.data, x.data, 1, x.data, 0, a.data, 4)
          == rocblas_status_invalid_size);
    CHECK(rocblas_ssyr2(r, rocblas_fill_full, 4, scale.data, x.data, 1, x.data, 1, a.data, 4)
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
    run(h, r, stream, true, 137, -3);
    run(h, r, stream, false, 35, 2);
    run(h, r, stream, false, 17, -1);
    run(h, r, stream, true, 1, 1);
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
    std::puts("hipBLAS and rocBLAS SYR, SYR2 and graph checks passed");
}
