// Generate logical entries independently of storage order, then check the
// complete output allocation to catch transposed indexing and padding writes.
#include <hip/hip_runtime.h>
#include <hipblas/hipblas.h>
#if __has_include(<cublas_v2.h>) && !defined(__HIP_PLATFORM_AMD__)
#include <cublas_v2.h>
#define CHECK_CUBLAS_ALIAS 1
#endif

#include <cstdio>
#include <cstdlib>
#include <limits>
#include <vector>

#define CHECK(expr) do { if (!(expr)) { \
    std::fprintf(stderr, "line %d: %s failed\n", __LINE__, #expr); std::exit(1); \
} } while (false)
#define OK(call) CHECK((call) == HIPBLAS_STATUS_SUCCESS)
#define HIP(call) CHECK((call) == hipSuccess)

namespace {
using Values = std::vector<float>;
constexpr auto normal = HIPBLAS_OP_N;
constexpr auto transpose = HIPBLAS_OP_T;
constexpr auto conjugate = HIPBLAS_OP_C;
constexpr float poison = std::numeric_limits<float>::quiet_NaN();

struct Buffer {
    float* ptr{};
    size_t count;
    explicit Buffer(const Values& values) : count(values.size()) {
        HIP(hipMalloc(&ptr, count * sizeof(float)));
        write(values);
    }
    void write(const Values& values) {
        CHECK(values.size() == count);
        HIP(hipMemcpy(ptr, values.data(), count * sizeof(float), hipMemcpyHostToDevice));
    }
    void check(const Values& expected) {
        CHECK(expected.size() == count);
        Values actual(count);
        HIP(hipMemcpy(actual.data(), ptr, count * sizeof(float), hipMemcpyDeviceToHost));
        for (size_t i = 0; i < count; ++i) {
            if (actual[i] != expected[i]) {
                std::fprintf(stderr, "element %zu expected %g, got %g\n", i, expected[i], actual[i]);
                std::exit(1);
            }
        }
    }
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;
    ~Buffer() { HIP(hipFree(ptr)); }
};

void layout(hipblasHandle_t h, hipblasOperation_t ta, hipblasOperation_t tb) {
    constexpr int m = 35, n = 19, ldc = m + 7;
    const int lda = (ta == normal ? m : n) + 3;
    const int ldb = (tb == normal ? m : n) + 5;
    const float alpha = -0.75f, beta = 1.25f;
    Values a(lda * (ta == normal ? n : m) + 2, 91);
    Values b(ldb * (tb == normal ? n : m) + 4, 92);
    Values expected(ldc * n + 3, 93);
    Values initial = expected;
    for (int i = 0; i < m; ++i)
        for (int j = 0; j < n; ++j) {
            float x = (i - 3 * j) / 4.f, y = (i * 7 + j) / 8.f;
            a[1 + (ta == normal ? i + j * lda : j + i * lda)] = x;
            b[3 + (tb == normal ? i + j * ldb : j + i * ldb)] = y;
            expected[2 + i + j * ldc] = alpha * x + beta * y;
            initial[2 + i + j * ldc] = poison;
        }
    Buffer da(a), db(b), dc(initial);
    OK(hipblasSgeam(h, ta, tb, m, n, &alpha, da.ptr + 1, lda, &beta, db.ptr + 3, ldb,
                     dc.ptr + 2, ldc));
    dc.check(expected);
    da.check(a);
    db.check(b);
}

void capture(hipblasHandle_t h, hipStream_t stream, bool device) {
    Buffer a({1, 2, 3, 4, 5, 6}), b({7, 8, 9, 10, 11, 12}), out(Values(6, poison));
    Buffer coefficients({83, -1, 2, 84});
    float alpha = -1, beta = 2;
    OK(hipblasSetPointerMode(h, device ? HIPBLAS_POINTER_MODE_DEVICE : HIPBLAS_POINTER_MODE_HOST));
    hipGraph_t graph{};
    hipGraphExec_t exec{};
    HIP(hipStreamBeginCapture(stream, hipStreamCaptureModeGlobal));
    if (device) {
        CHECK(hipblasSgeam(h, transpose, normal, 2, 3, coefficients.ptr + 1, nullptr, 3,
                           coefficients.ptr + 2, b.ptr, 2, out.ptr, 2) == HIPBLAS_STATUS_NOT_SUPPORTED);
    }
    OK(hipblasSgeam(h, transpose, normal, 2, 3, device ? coefficients.ptr + 1 : &alpha, a.ptr, 3,
                     device ? coefficients.ptr + 2 : &beta, b.ptr, 2, out.ptr, 2));
    HIP(hipStreamEndCapture(stream, &graph));
    HIP(hipGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
    HIP(hipGraphDestroy(graph));
    OK(hipblasSetPointerMode(h, HIPBLAS_POINTER_MODE_HOST));
    alpha = 7;
    beta = 8;
    for (int pass = 0; pass < 3; ++pass) {
        const float x = device ? float(pass - 1) : -1;
        const float y = device ? float(2 - pass) : 2;
        coefficients.write({83, x, y, 84});
        Values left(6), right(6), expected(6);
        for (int j = 0; j < 3; ++j)
            for (int i = 0; i < 2; ++i) {
                float u = float(i + j * 3 + pass), v = float(2 * i - j - pass);
                left[i * 3 + j] = x ? u : poison;
                right[i + j * 2] = y ? v : poison;
                expected[i + j * 2] = x * u + y * v;
            }
        a.write(left);
        b.write(right);
        HIP(hipGraphLaunch(exec, stream));
        HIP(hipStreamSynchronize(stream));
        out.check(expected);
    }
    HIP(hipGraphExecDestroy(exec));
}

void edges(hipblasHandle_t h) {
    const float one = 1, zero = 0, two = 2, neg = -1;
    Buffer a({88, 1, 2, 89, 3, 4, 90}), b({5, 6, 7, 8});
    OK(hipblasSgeam(h, normal, transpose, 2, 2, &two, a.ptr + 1, 3, &neg, b.ptr, 2, a.ptr + 1, 3));
    a.check({88, -3, -3, 89, 0, 0, 90});
    OK(hipblasSgeam(h, normal, normal, 2, 2, &one, a.ptr + 1, 3, &two, b.ptr, 2, b.ptr, 2));
    b.check({7, 9, 14, 16});
    OK(hipblasSgeam(h, normal, normal, 2, 2, &two, b.ptr, 2, &one, b.ptr, 2, b.ptr, 2));
    b.check({21, 27, 42, 48});
    OK(hipblasSgeam(h, normal, normal, 2, 2, &zero, nullptr, 2, &zero, nullptr, 2, b.ptr, 2));
    b.check({0, 0, 0, 0});
    OK(hipblasSgeam(h, normal, normal, 0, 2, nullptr, nullptr, 1, nullptr, nullptr, 1, nullptr, 1));
    CHECK(hipblasSgeam(h, transpose, normal, 2, 2, &one, a.ptr, 2, &one, b.ptr, 2, a.ptr, 2)
          == HIPBLAS_STATUS_INVALID_VALUE);
    CHECK(hipblasSgeam(h, normal, normal, 2, 2, &one, b.ptr, 2, &one, a.ptr, 2, a.ptr, 3)
          == HIPBLAS_STATUS_INVALID_VALUE);
    CHECK(hipblasSgeam(h, normal, normal, 2, 2, &one, a.ptr, 2, &one, b.ptr, 2, a.ptr + 1, 2)
          == HIPBLAS_STATUS_INVALID_VALUE);
    CHECK(hipblasSgeam(h, normal, normal, 2, 2, &zero, nullptr, 2, &one, b.ptr + 1, 2, a.ptr, 2)
          == HIPBLAS_STATUS_INVALID_VALUE);
    CHECK(hipblasSgeam(h, normal, normal, 2, 2, &one, a.ptr, 2, &zero, nullptr, 2, b.ptr + 1, 2)
          == HIPBLAS_STATUS_INVALID_VALUE);
    CHECK(hipblasSgeam(h, transpose, normal, 2, 3, &one, a.ptr, 2, &zero, nullptr, 2, a.ptr + 1, 2)
          == HIPBLAS_STATUS_INVALID_VALUE);
    CHECK(hipblasSgeam(h, normal, normal, 2, 2, &one, nullptr, 2, &zero, nullptr, 2, b.ptr, 2)
          == HIPBLAS_STATUS_INVALID_VALUE);
    Buffer scales({0, 2});
    OK(hipblasSetPointerMode(h, HIPBLAS_POINTER_MODE_DEVICE));
    CHECK(hipblasSgeam(h, normal, normal, 2, 2, b.ptr, a.ptr, 2, scales.ptr, b.ptr, 2, b.ptr, 2)
          == HIPBLAS_STATUS_INVALID_VALUE);
    OK(hipblasSgeam(h, normal, normal, 2, 2, scales.ptr, nullptr, 2, scales.ptr + 1, a.ptr + 1,
                     3, b.ptr, 2));
    b.check({-6, -6, 0, 0});
    OK(hipblasSetPointerMode(h, HIPBLAS_POINTER_MODE_HOST));
#if defined(CHECK_CUBLAS_ALIAS)
    CHECK(cublasSgeam(h, CUBLAS_OP_C, CUBLAS_OP_N, 2, 2, &neg, a.ptr + 1, 3,
                      &zero, nullptr, 2, b.ptr, 2) == CUBLAS_STATUS_SUCCESS);
    b.check({3, 0, 3, 0});
    CHECK(cublasSgeam(h, CUBLAS_OP_T, CUBLAS_OP_N, 2, 2, &one, b.ptr, 2, &one, a.ptr, 2,
                      b.ptr, 2) == CUBLAS_STATUS_INVALID_VALUE);
#endif
}
} // namespace

int main() {
    hipblasHandle_t handle{};
    hipStream_t stream{};
    HIP(hipStreamCreate(&stream));
    OK(hipblasCreate(&handle));
    OK(hipblasSetStream(handle, stream));
    for (auto ta : {normal, transpose, conjugate})
        for (auto tb : {normal, transpose, conjugate}) layout(handle, ta, tb);
    capture(handle, stream, false);
    capture(handle, stream, true);
    edges(handle);
    OK(hipblasDestroy(handle));
    HIP(hipStreamDestroy(stream));
    std::puts("hipBLAS GEAM transpose, alias, device scalar and graph checks passed");
}
