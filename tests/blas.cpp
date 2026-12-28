#include <hipblas/hipblas.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <vector>

#define CHECK(expr) do { if (!(expr)) { \
    std::fprintf(stderr, "line %d: %s failed\n", __LINE__, #expr); std::exit(1); \
} } while (false)

namespace {
using Vector = std::vector<float>;

struct Buffer {
    float* ptr = nullptr;
    size_t size;

    explicit Buffer(const Vector& v) : size(v.size()) {
        CHECK(hipMalloc(&ptr, size * sizeof(float)) == hipSuccess);
        CHECK(hipMemcpy(ptr, v.data(), size * sizeof(float), hipMemcpyHostToDevice) == hipSuccess);
    }
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;
    ~Buffer() { CHECK(hipFree(ptr) == hipSuccess); }

    void check(const Vector& expected) const {
        CHECK(size == expected.size());
        Vector actual(size);
        CHECK(hipMemcpy(actual.data(), ptr, size * sizeof(float), hipMemcpyDeviceToHost) == hipSuccess);
        for (size_t i = 0; i < size; ++i) {
            // Inputs are small dyadic fractions, so every intermediate is exact.
            if (actual[i] != expected[i]) {
                std::fprintf(stderr, "element %zu: expected %g, got %g\n", i, expected[i], actual[i]);
                std::exit(1);
            }
        }
    }
};

void axpy(hipblasHandle_t handle, int incx, int incy) {
    constexpr int n = 257;
    constexpr float alpha = -0.75f;
    Vector x(2 + (n - 1) * std::abs(incx), 99);
    Vector y(4 + (n - 1) * std::abs(incy), 88);
    for (int i = 0; i < n; ++i) {
        x[1 + i * std::abs(incx)] = i - 17;
        y[3 + i * std::abs(incy)] = 2 * i;
    }
    Buffer dx(x), dy(y);
    CHECK(hipblasSaxpy(handle, n, &alpha, dx.ptr + 1, incx, dy.ptr + 3, incy) == HIPBLAS_STATUS_SUCCESS);
    for (int i = 0; i < n; ++i) {
        int xi = incx < 0 ? n - 1 - i : i;
        int yi = incy < 0 ? n - 1 - i : i;
        y[3 + yi * std::abs(incy)] += alpha * x[1 + xi * std::abs(incx)];
    }
    dx.check(x);
    dy.check(y);
}

void gemm(hipblasHandle_t handle, hipblasOperation_t ta, hipblasOperation_t tb, float beta) {
    constexpr int m = 31, n = 17, k = 19, ldc = m + 4;
    constexpr float alpha = -0.5f;
    const int lda = (ta == HIPBLAS_OP_N ? m : k) + 2;
    const int ldb = (tb == HIPBLAS_OP_N ? k : n) + 3;
    Vector a(1 + lda * (ta == HIPBLAS_OP_N ? k : m), 99);
    Vector b(2 + ldb * (tb == HIPBLAS_OP_N ? n : k), 88);
    Vector c(3 + ldc * n, 77);
    // Populate logical matrices independently of their physical storage order.
    auto left = [](int i, int p) { return ((5 * i + 3 * p) % 13 - 6) * 0.25f; };
    auto right = [](int p, int j) { return ((p + 7 * j) % 17 - 8) * 0.5f; };
    for (int p = 0; p < k; ++p) {
        for (int i = 0; i < m; ++i) a[1 + (ta == HIPBLAS_OP_N ? i + p * lda : p + i * lda)] = left(i, p);
        for (int j = 0; j < n; ++j) b[2 + (tb == HIPBLAS_OP_N ? p + j * ldb : j + p * ldb)] = right(p, j);
    }
    for (int j = 0; j < n; ++j)
        for (int i = 0; i < m; ++i)
            c[3 + j * ldc + i] = beta ? i - j : std::numeric_limits<float>::quiet_NaN();

    Buffer da(a), db(b), dc(c);
    CHECK(hipblasSgemm(handle, ta, tb, m, n, k, &alpha, da.ptr + 1, lda, db.ptr + 2, ldb,
                       &beta, dc.ptr + 3, ldc) == HIPBLAS_STATUS_SUCCESS);
    for (int j = 0; j < n; ++j) {
        for (int i = 0; i < m; ++i) {
            double sum = 0;
            for (int p = 0; p < k; ++p) sum += left(i, p) * right(p, j);
            c[3 + j * ldc + i] = static_cast<float>(alpha * sum + beta * (i - j));
        }
    }
    da.check(a);
    db.check(b);
    dc.check(c);
}

void batched(hipblasHandle_t h) {
    constexpr float alpha = 2, beta = 1;
    constexpr auto n = HIPBLAS_OP_N;
    constexpr auto t = HIPBLAS_OP_T;
    Buffer a({1, 2, 3, 4}), b({1, 0, 0, 1, 99, 2, 1, 3, 4});
    Buffer c({9, 1, 1, 1, 1, 9, 9, 2, 2, 2, 2, 9});
    // Broadcast A across two B matrices. Guard elements separate outputs.
    CHECK(hipblasSgemmStridedBatched(h, n, t, 2, 2, 2, &alpha, a.ptr, 2, 0, b.ptr, 2, 5,
                                    &beta, c.ptr + 1, 2, 6, 2) == HIPBLAS_STATUS_SUCCESS);
    c.check({9, 3, 5, 7, 9, 9, 9, 24, 34, 28, 38, 9});
    CHECK(hipblasSgemmStridedBatched(h, n, t, 2, 2, 2, &alpha, a.ptr, 2, 0, b.ptr, 2, 5,
                                    &beta, c.ptr + 1, 2, 3, 2) == HIPBLAS_STATUS_INVALID_VALUE);
    CHECK(hipblasSgemmStridedBatched(h, n, t, 2, 2, 2, &alpha, a.ptr, 2, 0, b.ptr, 2,
                                    std::numeric_limits<long long>::max(), &beta, c.ptr, 2, 6, 2)
          == HIPBLAS_STATUS_INVALID_VALUE);
    CHECK(hipblasSgemmStridedBatched(h, n, n, 2, 2, 2, nullptr, nullptr, 2, 0, nullptr, 2, 0,
                                    nullptr, nullptr, 2, 0, 0) == HIPBLAS_STATUS_SUCCESS);
}

void vectors(hipblasHandle_t h) {
    Buffer x({1, 9, 2, 9, 3}), y({8, 0, 8, 0, 8, 0});
    const float alpha = -2;
    CHECK(hipblasScopy(h, 3, x.ptr, -2, y.ptr + 1, 2) == HIPBLAS_STATUS_SUCCESS);
    y.check({8, 3, 8, 2, 8, 1});
    CHECK(hipblasSscal(h, 3, &alpha, y.ptr + 1, 2) == HIPBLAS_STATUS_SUCCESS);
    CHECK(hipblasSscal(h, 3, &alpha, y.ptr + 1, -2) == HIPBLAS_STATUS_SUCCESS);
    y.check({8, -6, 8, -4, 8, -2});

    float result = 1;
    CHECK(hipblasSdot(h, 3, x.ptr, -2, y.ptr + 1, 2, &result) == HIPBLAS_STATUS_SUCCESS);
    CHECK(result == -28);
    CHECK(hipblasSdot(h, 0, nullptr, 1, nullptr, 1, &result) == HIPBLAS_STATUS_SUCCESS);
    CHECK(result == 0);

    // Exceed the number of lanes in the first pass and leave a tail.
    const int n = 270001;
    Vector a(n), b(n);
    float expected = 0;
    for (int i = 0; i < n; ++i) {
        a[i] = i % 9 - 3;
        b[i] = i % 5 - 1;
        expected += a[i] * b[i];
    }
    Buffer da(a), db(b), dst({7, 0, 7});
    CHECK(hipblasSdot(h, n, da.ptr, 1, db.ptr, 1, &result) == HIPBLAS_STATUS_SUCCESS);
    CHECK(result == expected);
    CHECK(hipblasSetPointerMode(h, HIPBLAS_POINTER_MODE_DEVICE) == HIPBLAS_STATUS_SUCCESS);
    CHECK(hipblasSdot(h, n, da.ptr, 1, db.ptr, 1, dst.ptr + 1) == HIPBLAS_STATUS_SUCCESS);
    dst.check({7, expected, 7});
    CHECK(hipblasSdot(h, 0, nullptr, 1, nullptr, 1, dst.ptr + 1) == HIPBLAS_STATUS_SUCCESS);
    dst.check({7, 0, 7});
    CHECK(hipblasSetPointerMode(h, HIPBLAS_POINTER_MODE_HOST) == HIPBLAS_STATUS_SUCCESS);
}

void swap_and_rank_one(hipblasHandle_t h) {
    Buffer x({1, 7, 2}), y({3, 8, 4, 8, 5}), a({1, 2, 9, 3, 4, 9, 5, 6, 9});
    const float alpha = -2, zero = 0;
    CHECK(hipblasSger(h, 2, 3, &alpha, x.ptr, -2, y.ptr, 2, a.ptr, 3) == HIPBLAS_STATUS_SUCCESS);
    CHECK(hipblasSger(h, 2, 3, &zero, nullptr, -2, nullptr, 2, nullptr, 3) == HIPBLAS_STATUS_SUCCESS);
    a.check({-11, -4, 9, -13, -4, 9, -15, -4, 9});
    CHECK(hipblasSswap(h, 2, x.ptr, -2, y.ptr, 2) == HIPBLAS_STATUS_SUCCESS);
    x.check({4, 7, 3});
    y.check({2, 8, 1, 8, 5});
    CHECK(hipblasSswap(h, 2, x.ptr, 3, y.ptr, 1) == HIPBLAS_STATUS_INVALID_VALUE);
}

void norms(hipblasHandle_t h) {
    float out = 1;
    CHECK(hipblasSnrm2(h, 4, nullptr, -1, &out) == HIPBLAS_STATUS_SUCCESS && out == 0);
    CHECK(hipblasSasum(h, 4, nullptr, 0, &out) == HIPBLAS_STATUS_SUCCESS && out == 0);
    Buffer small({-3, 99, 4}), dst({1, 1, 1});
    CHECK(hipblasSasum(h, 2, small.ptr, 2, &out) == HIPBLAS_STATUS_SUCCESS && out == 7);
    CHECK(hipblasSnrm2(h, 2, small.ptr, 2, &out) == HIPBLAS_STATUS_SUCCESS && out == 5);
    CHECK(hipblasSetPointerMode(h, HIPBLAS_POINTER_MODE_DEVICE) == HIPBLAS_STATUS_SUCCESS);
    CHECK(hipblasSnrm2(h, 2, small.ptr, 2, dst.ptr + 1) == HIPBLAS_STATUS_SUCCESS);
    CHECK(hipblasSasum(h, 2, small.ptr, 2, dst.ptr + 2) == HIPBLAS_STATUS_SUCCESS);
    dst.check({1, 5, 7});
    CHECK(hipblasSetPointerMode(h, HIPBLAS_POINTER_MODE_HOST) == HIPBLAS_STATUS_SUCCESS);

    // Force separate blocks to hold large magnitudes. Squaring a single
    // component directly would overflow or underflow even though the true
    // norm is representable and normal in FP32.
    for (float scale : {1.0e-30f, 1.0e30f}) {
        Vector values(2049, 0);
        values[1] = -3 * scale;
        values[400] = 4 * scale;
        Buffer v(values);
        CHECK(hipblasSnrm2(h, int(values.size()), v.ptr, 1, &out) == HIPBLAS_STATUS_SUCCESS);
        CHECK(std::abs(out / scale - 5) < 1e-5f);
        CHECK(hipblasSasum(h, int(values.size()), v.ptr, 1, &out) == HIPBLAS_STATUS_SUCCESS);
        CHECK(std::abs(out / scale - 7) < 1e-5f);
    }
}

void gemv(hipblasHandle_t h) {
    // A = [[1, 3, 5], [2, 4, 6]] with a padding element after each column.
    Buffer a({1, 2, 9, 3, 4, 9, 5, 6, 9}), x({1, 9, 2, 9, 3}), y({3, 9, 4, 9, 5});
    const float alpha = -2, beta = 0.5f, zero = 0;
    CHECK(hipblasSgemv(h, HIPBLAS_OP_N, 2, 3, &alpha, a.ptr, 3, x.ptr, -2,
                       &beta, y.ptr, -2) == HIPBLAS_STATUS_SUCCESS);
    y.check({-38.5f, 9, -26, 9, 5});
    CHECK(hipblasSgemv(h, HIPBLAS_OP_T, 2, 3, &alpha, a.ptr, 3, x.ptr, 2,
                       &zero, y.ptr, 2) == HIPBLAS_STATUS_SUCCESS);
    y.check({-10, 9, -22, 9, -34});
    CHECK(hipblasSgemv(h, HIPBLAS_OP_C, 2, 3, &zero, nullptr, 3, nullptr, 2,
                       &beta, y.ptr, 2) == HIPBLAS_STATUS_SUCCESS);
    y.check({-5, 9, -11, 9, -17});
    CHECK(hipblasSgemv(h, HIPBLAS_OP_N, 2, 3, &alpha, a.ptr, 3, x.ptr, 3,
                       &zero, y.ptr, 1) == HIPBLAS_STATUS_INVALID_VALUE);
}

void edge_cases(hipblasHandle_t h) {
    constexpr auto op = HIPBLAS_OP_N;
    constexpr float zero = 0, one = 1, two = 2;
    Buffer v({1, 2, 3, 4});
    CHECK(hipblasSaxpy(nullptr, 0, nullptr, nullptr, 1, nullptr, 1) == HIPBLAS_STATUS_NOT_INITIALIZED);
    CHECK(hipblasSaxpy(h, 0, nullptr, nullptr, 1, nullptr, 1) == HIPBLAS_STATUS_SUCCESS);
    CHECK(hipblasSaxpy(h, 4, &zero, nullptr, 1, nullptr, 1) == HIPBLAS_STATUS_SUCCESS);
    CHECK(hipblasSaxpy(h, 4, &one, v.ptr, 0, v.ptr, 1) == HIPBLAS_STATUS_INVALID_VALUE);
    CHECK(hipblasSaxpy(h, 4, &one, v.ptr, 1, v.ptr + 1, 1) == HIPBLAS_STATUS_INVALID_VALUE);
    CHECK(hipblasSaxpy(h, 4, &one, v.ptr, std::numeric_limits<int>::min(), v.ptr, 1)
          == HIPBLAS_STATUS_INVALID_VALUE);
    CHECK(hipblasSgemm(h, op, op, 2, 2, 2, &one, v.ptr, 1, v.ptr, 2, &zero, v.ptr, 2)
          == HIPBLAS_STATUS_INVALID_VALUE);
    CHECK(hipblasSgemm(h, op, op, 2, 2, 2, &one, v.ptr, 2, v.ptr, 2, &zero, v.ptr, 3)
          == HIPBLAS_STATUS_INVALID_VALUE);
    CHECK(hipblasSgemm(h, op, op, 0, 2, 2, nullptr, nullptr, 1, nullptr, 2, nullptr, nullptr, 1)
          == HIPBLAS_STATUS_SUCCESS);
    CHECK(hipblasSgemm(h, op, op, 2, 2, 2, &zero, nullptr, 2, nullptr, 2, &one, nullptr, 2)
          == HIPBLAS_STATUS_SUCCESS);
    CHECK(hipblasSgemm(h, op, op, 2, 2, 0, nullptr, nullptr, 2, nullptr, 1, &two, v.ptr, 2)
          == HIPBLAS_STATUS_SUCCESS);
    v.check({2, 4, 6, 8});
    CHECK(hipblasSgemm(h, op, op, 2, 2, 2, &zero, nullptr, 2, nullptr, 2, &zero, v.ptr, 2)
          == HIPBLAS_STATUS_SUCCESS);
    v.check({0, 0, 0, 0});

    Buffer scalar({-2, 1}), x({1, 2, 3, 4});
    CHECK(hipblasSetPointerMode(h, HIPBLAS_POINTER_MODE_DEVICE) == HIPBLAS_STATUS_SUCCESS);
    CHECK(hipblasSaxpy(h, 4, scalar.ptr, x.ptr, 1, v.ptr, 1) == HIPBLAS_STATUS_SUCCESS);
    v.check({-2, -4, -6, -8});
    CHECK(hipblasSgemm(h, op, op, 2, 2, 2, scalar.ptr, x.ptr, 2, x.ptr, 2, scalar.ptr + 1, v.ptr, 2)
          == HIPBLAS_STATUS_SUCCESS);
    v.check({-16, -24, -36, -52});
    CHECK(hipblasSetPointerMode(h, HIPBLAS_POINTER_MODE_HOST) == HIPBLAS_STATUS_SUCCESS);
}
} // namespace

int main() {
    hipblasHandle_t handle;
    CHECK(hipblasCreate(nullptr) == HIPBLAS_STATUS_INVALID_VALUE);
    CHECK(hipblasCreate(&handle) == HIPBLAS_STATUS_SUCCESS);
    hipblasPointerMode_t mode;
    CHECK(hipblasGetPointerMode(handle, &mode) == HIPBLAS_STATUS_SUCCESS);
    CHECK(mode == HIPBLAS_POINTER_MODE_HOST);
    axpy(handle, 1, 1);
    axpy(handle, -3, 2);
    axpy(handle, 2, -3);
    for (auto ta : {HIPBLAS_OP_N, HIPBLAS_OP_T, HIPBLAS_OP_C})
        for (auto tb : {HIPBLAS_OP_N, HIPBLAS_OP_T, HIPBLAS_OP_C})
            gemm(handle, ta, tb, ta == tb ? 0.0f : 0.25f);
    hipStream_t stream, selected;
    CHECK(hipblasGetStream(handle, &selected) == HIPBLAS_STATUS_SUCCESS && !selected);
    CHECK(hipStreamCreate(&stream) == hipSuccess);
    CHECK(hipblasSetStream(handle, stream) == HIPBLAS_STATUS_SUCCESS);
    CHECK(hipblasGetStream(handle, &selected) == HIPBLAS_STATUS_SUCCESS && selected == stream);
    batched(handle);
    vectors(handle);
    swap_and_rank_one(handle);
    norms(handle);
    gemv(handle);
    edge_cases(handle);
    CHECK(hipblasSetStream(handle, nullptr) == HIPBLAS_STATUS_SUCCESS);
    CHECK(hipStreamDestroy(stream) == hipSuccess);
    CHECK(hipblasDestroy(handle) == HIPBLAS_STATUS_SUCCESS);
    std::puts("hipBLAS FP32 checks passed");
}
