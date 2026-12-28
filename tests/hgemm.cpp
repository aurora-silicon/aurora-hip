// Exercise the public HIP and CUDA interfaces against an independent
// logical matrix product. Padding makes wrong leading dimensions visible.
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
using Values = std::vector<hipblasHalf>;

struct Buffer {
    hipblasHalf* ptr{};
    size_t size;

    explicit Buffer(const Values& values) : size(values.size()) {
        CHECK(hipMalloc(&ptr, size * sizeof(hipblasHalf)) == hipSuccess);
        CHECK(hipMemcpy(ptr, values.data(), size * sizeof(hipblasHalf), hipMemcpyHostToDevice)
              == hipSuccess);
    }
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;
    ~Buffer() { CHECK(hipFree(ptr) == hipSuccess); }

    void check(const Values& expected) const {
        CHECK(size == expected.size());
        Values actual(size);
        CHECK(hipMemcpy(actual.data(), ptr, size * sizeof(hipblasHalf), hipMemcpyDeviceToHost)
              == hipSuccess);
        for (size_t i = 0; i < size; ++i) {
            if (actual[i] != expected[i]) {
                std::fprintf(stderr, "half element %zu: expected %g, got %g\n", i,
                             double(expected[i]), double(actual[i]));
                std::exit(1);
            }
        }
    }
};

void product(hipblasHandle_t h, hipblasOperation_t ta, hipblasOperation_t tb, bool batched) {
    constexpr int m = 17, n = 9, k = 15, ldc = m + 2;
    const int lda = (ta == HIPBLAS_OP_N ? m : k) + 1;
    const int ldb = (tb == HIPBLAS_OP_N ? k : n) + 1;
    const int strideB = ldb * (tb == HIPBLAS_OP_N ? n : k) + 1;
    const int strideC = ldc * n + 2;
    const int count = batched ? 3 : 1;
    const hipblasHalf alpha = half(-0.75f), beta = half(ta == tb ? 0 : 0.5f);
    Values a(1 + lda * (ta == HIPBLAS_OP_N ? k : m), 77);
    Values b(3 + count * strideB, 88), c(1 + count * strideC, 99);

    auto left = [](int i, int p) { return ((i + 3 * p) % 9 - 4) / 8.0f; };
    auto right = [](int p, int j, int batch) { return ((5 * p + j + batch) % 13 - 6) / 4.0f; };
    for (int p = 0; p < k; ++p)
        for (int i = 0; i < m; ++i)
            a[1 + (ta == HIPBLAS_OP_N ? i + p * lda : p + i * lda)] = half(left(i, p));
    for (int batch = 0; batch < count; ++batch) {
        for (int j = 0; j < n; ++j) {
            for (int p = 0; p < k; ++p)
                b[3 + batch * strideB + (tb == HIPBLAS_OP_N ? p + j * ldb : j + p * ldb)]
                    = half(right(p, j, batch));
            for (int i = 0; i < m; ++i)
                c[1 + batch * strideC + i + j * ldc] =
                    half(beta == 0 ? std::numeric_limits<float>::quiet_NaN() : i - j);
        }
    }

    Buffer da(a), db(b), dc(c), factors({9, alpha, beta});
    if (batched) {
        // Both strides are odd. A is reused, and beta is the final half in
        // its allocation, which also checks the scalar copy width.
        CHECK(hipblasSetPointerMode(h, HIPBLAS_POINTER_MODE_DEVICE) == HIPBLAS_STATUS_SUCCESS);
        CHECK(hipblasHgemmStridedBatched(h, ta, tb, m, n, k, factors.ptr + 1, da.ptr + 1, lda, 0,
                                         db.ptr + 3, ldb, strideB, factors.ptr + 2,
                                         dc.ptr + 1, ldc, strideC, count) == HIPBLAS_STATUS_SUCCESS);
        CHECK(hipblasSetPointerMode(h, HIPBLAS_POINTER_MODE_HOST) == HIPBLAS_STATUS_SUCCESS);
    } else {
        CHECK(hipblasHgemm(h, ta, tb, m, n, k, &alpha, da.ptr + 1, lda, db.ptr + 3, ldb,
                           &beta, dc.ptr + 1, ldc) == HIPBLAS_STATUS_SUCCESS);
    }
    // Dyadic inputs make the FP32 products and sums exact. The output
    // rounds to binary16 once, after applying alpha and beta.
    for (int batch = 0; batch < count; ++batch)
        for (int j = 0; j < n; ++j)
            for (int i = 0; i < m; ++i) {
                double sum = 0;
                for (int p = 0; p < k; ++p)
                    sum += left(i, p) * right(p, j, batch);
                c[1 + batch * strideC + i + j * ldc] =
                    static_cast<half>(double(alpha) * sum + double(beta) * (i - j));
            }
    da.check(a);
    db.check(b);
    dc.check(c);
}

void edges(hipblasHandle_t h) {
    constexpr half one = 1, zero = 0, two = 2;
    constexpr auto op = HIPBLAS_OP_N;
    // FP16 accumulation would discard the 1. Keeping it tests the intermediate
    // precision independently of the choice of transposes or batch strides.
    Buffer a({4096, 1, -4096}), b({1, 1, 1}), c({5, 9, 7});
    CHECK(cublasHgemm(h, CUBLAS_OP_T, CUBLAS_OP_N, 1, 1, 3, &one, a.ptr, 3,
                      b.ptr, 3, &zero, c.ptr + 1, 1) == CUBLAS_STATUS_SUCCESS);
    c.check({5, 1, 7});
    CHECK(cublasHgemmStridedBatched(h, CUBLAS_OP_N, CUBLAS_OP_N, 1, 1, 1, &zero, nullptr, 1, 0,
                                    nullptr, 1, 0, &two, c.ptr, 1, 1, 3) == CUBLAS_STATUS_SUCCESS);
    c.check({10, 2, 14});
    CHECK(hipblasHgemm(h, op, op, 1, 3, 0, nullptr, nullptr, 1, nullptr, 1,
                       &zero, c.ptr, 1) == HIPBLAS_STATUS_SUCCESS);
    c.check({0, 0, 0});

    // Exactly halfway between adjacent half values, first toward the lower
    // even significand and then toward the higher one.
    Buffer ties({1, 1, half(0x1p-11f), half(0x1.8p-10f)});
    CHECK(hipblasHgemm(h, op, op, 2, 1, 2, &one, ties.ptr, 2, b.ptr, 2,
                       &zero, c.ptr, 2) == HIPBLAS_STATUS_SUCCESS);
    c.check({1, half(1.001953125f), 0});
    CHECK(hipblasHgemm(h, op, op, 1, 3, 1, &one, a.ptr, 1, b.ptr, 1,
                       &zero, c.ptr + 1, 1) == HIPBLAS_STATUS_INVALID_VALUE);
    CHECK(hipblasHgemmStridedBatched(h, op, op, 1, 1, 1, &one, a.ptr, 1, 1,
                                     b.ptr, 1, 1, &zero, c.ptr, 1, 0, 3)
          == HIPBLAS_STATUS_INVALID_VALUE);
}
} // namespace

int main() {
    hipblasHandle_t h;
    CHECK(hipblasCreate(&h) == HIPBLAS_STATUS_SUCCESS);
    hipDeviceProp_t props{};
    CHECK(hipGetDeviceProperties(&props, 0) == hipSuccess);
    if (!props.hasHalf) {
        Buffer a({1}), b({1}), c({0});
        const half one = 1, zero = 0;
        CHECK(hipblasHgemm(h, HIPBLAS_OP_N, HIPBLAS_OP_N, 1, 1, 1, &one, a.ptr, 1, b.ptr, 1,
                           &zero, c.ptr, 1) == HIPBLAS_STATUS_NOT_SUPPORTED);
        CHECK(hipblasDestroy(h) == HIPBLAS_STATUS_SUCCESS);
        std::puts("FP16 unavailable, skipping HGEMM numeric checks");
        return 77;
    }
    for (auto ta : {HIPBLAS_OP_N, HIPBLAS_OP_T, HIPBLAS_OP_C})
        for (auto tb : {HIPBLAS_OP_N, HIPBLAS_OP_T, HIPBLAS_OP_C})
            for (bool batched : {false, true})
                product(h, ta, tb, batched);
    edges(h);
    CHECK(hipblasDestroy(h) == HIPBLAS_STATUS_SUCCESS);
    std::puts("FP16 GEMM, strided batches and FP32 accumulation passed");
}
