// Verify signed vector increments independently of inter-batch strides. The
// reference computes logical entries without reading the padded GPU layouts.
#include <cublas_v2.h>
#include <hipblas/hipblas.h>

#include <cstdio>
#include <cstdlib>
#include <limits>
#include <vector>

#define CHECK(expr) do { if (!(expr)) { \
    std::fprintf(stderr, "line %d: %s failed\n", __LINE__, #expr); std::exit(1); \
} } while (false)

namespace {
using Values = std::vector<float>;

struct Buffer {
    float* ptr{};
    size_t size;
    explicit Buffer(const Values& data) : size(data.size()) {
        CHECK(hipMalloc(&ptr, size * sizeof(float)) == hipSuccess);
        CHECK(hipMemcpy(ptr, data.data(), size * sizeof(float), hipMemcpyHostToDevice) == hipSuccess);
    }
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;
    ~Buffer() { CHECK(hipFree(ptr) == hipSuccess); }

    void check(const Values& expected) const {
        Values data(size);
        CHECK(hipMemcpy(data.data(), ptr, size * sizeof(float), hipMemcpyDeviceToHost) == hipSuccess);
        for (size_t i = 0; i < size; ++i) {
            if (data[i] != expected[i]) {
                std::fprintf(stderr, "index %zu: expected %g, got %g\n", i, expected[i], data[i]);
                std::exit(1);
            }
        }
    }
};

int position(int i, int count, int increment) {
    return (increment < 0 ? count - 1 - i : i) * std::abs(increment);
}

void gemv(hipblasHandle_t h, hipblasOperation_t op, bool cuda, bool batch, int ix, int iy) {
    constexpr int m = 131, n = 139, lda = m + 5;
    const bool trans = op != HIPBLAS_OP_N;
    const int nx = trans ? m : n, ny = trans ? n : m;
    const int count = batch ? 3 : 1;
    // Reuse the matrix for transposed batches and the vector otherwise.
    const int sa = trans ? 0 : lda * n + 3;
    const int sx = trans ? nx * std::abs(ix) + 5 : 0;
    const int sy = ny * std::abs(iy) + 7;
    const float alpha = -0.75f, beta = cuda ? 0.0f : 0.5f;

    Values a(1 + (count - 1) * sa + lda * n, 99);
    Values x(2 + (count - 1) * sx + nx * std::abs(ix), 88);
    Values y(3 + count * sy, 77);
    auto matrix = [=](int q, int i, int j) {
        return ((5 * i + 3 * j + (sa ? q : 0)) % 17 - 8) / 8.0f;
    };
    auto input = [=](int q, int i) { return ((i + (sx ? q : 0)) % 13 - 6) / 4.0f; };
    for (int q = 0; q < count; ++q) {
        for (int j = 0; j < n; ++j)
            for (int i = 0; i < m; ++i)
                a[1 + q * sa + j * lda + i] = matrix(q, i, j);
        for (int i = 0; i < nx; ++i) x[2 + q * sx + position(i, nx, ix)] = input(q, i);
        for (int i = 0; i < ny; ++i)
            y[3 + q * sy + position(i, ny, iy)] = beta ? i - q : std::numeric_limits<float>::quiet_NaN();
    }

    Buffer da(a), dx(x), dy(y), factors({alpha, beta});
    auto cu = op == HIPBLAS_OP_N ? CUBLAS_OP_N : (op == HIPBLAS_OP_T ? CUBLAS_OP_T : CUBLAS_OP_C);
    if (batch) {
        CHECK(hipblasSetPointerMode(h, HIPBLAS_POINTER_MODE_DEVICE) == HIPBLAS_STATUS_SUCCESS);
        if (cuda) {
            CHECK(cublasSgemvStridedBatched(h, cu, m, n, factors.ptr, da.ptr + 1, lda, sa,
                                            dx.ptr + 2, ix, sx, factors.ptr + 1, dy.ptr + 3,
                                            iy, sy, count) == CUBLAS_STATUS_SUCCESS);
        } else {
            CHECK(hipblasSgemvStridedBatched(h, op, m, n, factors.ptr, da.ptr + 1, lda, sa,
                                             dx.ptr + 2, ix, sx, factors.ptr + 1, dy.ptr + 3,
                                             iy, sy, count) == HIPBLAS_STATUS_SUCCESS);
        }
        CHECK(hipblasSetPointerMode(h, HIPBLAS_POINTER_MODE_HOST) == HIPBLAS_STATUS_SUCCESS);
    } else if (cuda) {
        CHECK(cublasSgemv(h, cu, m, n, &alpha, da.ptr + 1, lda, dx.ptr + 2, ix,
                          &beta, dy.ptr + 3, iy) == CUBLAS_STATUS_SUCCESS);
    } else {
        CHECK(hipblasSgemv(h, op, m, n, &alpha, da.ptr + 1, lda, dx.ptr + 2, ix,
                           &beta, dy.ptr + 3, iy) == HIPBLAS_STATUS_SUCCESS);
    }

    for (int q = 0; q < count; ++q)
        for (int i = 0; i < ny; ++i) {
            double sum = 0;
            for (int p = 0; p < nx; ++p)
                sum += (trans ? matrix(q, p, i) : matrix(q, i, p)) * input(q, p);
            y[3 + q * sy + position(i, ny, iy)] = float(alpha * sum + beta * (i - q));
        }
    da.check(a);
    dx.check(x);
    dy.check(y);
}

void ger(hipblasHandle_t h, bool cuda) {
    constexpr int m = 37, n = 19, lda = 41;
    const int ix = cuda ? 2 : -2, iy = cuda ? -3 : 3;
    const float alpha = -0.5f;
    Values x(1 + 2 * m, 99), y(2 + 3 * n, 88), a(3 + lda * n, 77);
    for (int i = 0; i < m; ++i) x[1 + position(i, m, ix)] = i - 5;
    for (int j = 0; j < n; ++j) y[2 + position(j, n, iy)] = j + 2;
    for (int j = 0; j < n; ++j)
        for (int i = 0; i < m; ++i) a[3 + j * lda + i] = i + 2 * j;
    Buffer dx(x), dy(y), da(a);
    if (cuda) {
        CHECK(cublasSger(h, m, n, &alpha, dx.ptr + 1, ix, dy.ptr + 2, iy,
                         da.ptr + 3, lda) == CUBLAS_STATUS_SUCCESS);
    } else {
        CHECK(hipblasSger(h, m, n, &alpha, dx.ptr + 1, ix, dy.ptr + 2, iy,
                          da.ptr + 3, lda) == HIPBLAS_STATUS_SUCCESS);
    }
    for (int j = 0; j < n; ++j)
        for (int i = 0; i < m; ++i)
            a[3 + j * lda + i] += alpha * (i - 5) * (j + 2);
    dx.check(x);
    dy.check(y);
    da.check(a);
}

void errors(hipblasHandle_t h) {
    constexpr float one = 1, zero = 0;
    constexpr auto op = HIPBLAS_OP_N;
    constexpr auto invalid = HIPBLAS_STATUS_INVALID_VALUE;
    Buffer a({1, 2, 3, 4}), x({1, 2}), y({3, 4, 5, 6});
    CHECK(hipblasSgemv(nullptr, op, 2, 2, &one, a.ptr, 2, x.ptr, 1, &zero, y.ptr, 1)
          == HIPBLAS_STATUS_NOT_INITIALIZED);
    CHECK(hipblasSgemv(h, op, 2, 2, &one, a.ptr, 2, x.ptr, 0, &zero, y.ptr, 1) == invalid);
    CHECK(hipblasSgemv(h, op, 2, 2, &one, a.ptr + 1, 2, x.ptr, 1, &zero, y.ptr, 1) == invalid);
    CHECK(hipblasSgemv(h, op, 2, 2, &one, a.ptr, 2, x.ptr, -2, &zero, y.ptr, 1) == invalid);
    CHECK(cublasSgemv(h, CUBLAS_OP_T, 2, 2, &one, a.ptr, 1, x.ptr, 1, &zero, y.ptr, 1)
          == CUBLAS_STATUS_INVALID_VALUE);
    CHECK(hipblasSger(h, 2, 2, &one, x.ptr, 1, y.ptr, 1, a.ptr, 1) == invalid);
    CHECK(cublasSger(h, 2, 2, &one, x.ptr, 1, y.ptr, 0, a.ptr, 2) == CUBLAS_STATUS_INVALID_VALUE);

    auto batch = [&](hipblasStride sa, hipblasStride sx, hipblasStride sy, int count) {
        return hipblasSgemvStridedBatched(h, op, 2, 2, &one, a.ptr, 2, sa, x.ptr, 1, sx,
                                          &zero, y.ptr, 1, sy, count);
    };
    CHECK(batch(0, 0, 1, 2) == invalid);
    CHECK(batch(0, 0, 3, 2) == invalid);
    CHECK(batch(0, 0, 2, -1) == invalid);
    CHECK(batch(0, -1, 2, 2) == invalid);
    CHECK(batch(std::numeric_limits<hipblasStride>::max(), 0, 2, 2) == invalid);
    CHECK(batch(0, 0, 0, 0) == HIPBLAS_STATUS_SUCCESS);
    a.check({1, 2, 3, 4});
    y.check({3, 4, 5, 6});
    CHECK(hipblasSgemvStridedBatched(h, op, 2, 2, &zero, nullptr, 2, 0, nullptr, 1, 0,
                                     &zero, y.ptr, -1, 2, 2) == HIPBLAS_STATUS_SUCCESS);
    y.check({0, 0, 0, 0});
}
} // namespace

int main() {
    hipblasHandle_t h;
    hipStream_t stream;
    CHECK(hipblasCreate(&h) == HIPBLAS_STATUS_SUCCESS);
    CHECK(hipStreamCreate(&stream) == hipSuccess);
    CHECK(hipblasSetStream(h, stream) == HIPBLAS_STATUS_SUCCESS);
    for (bool cuda : {false, true}) {
        for (auto op : {HIPBLAS_OP_N, HIPBLAS_OP_T, HIPBLAS_OP_C}) {
            gemv(h, op, cuda, false, 1, 1);
            gemv(h, op, cuda, true, 2, -3);
            gemv(h, op, cuda, true, -2, 3);
        }
        ger(h, cuda);
    }
    errors(h);
    CHECK(hipblasDestroy(h) == HIPBLAS_STATUS_SUCCESS);
    CHECK(hipStreamDestroy(stream) == hipSuccess);
    std::puts("GEMV, strided-batched GEMV and GER CPU reference checks passed");
}
