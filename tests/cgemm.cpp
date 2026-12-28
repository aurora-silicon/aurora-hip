// Pack the requested transposes into the physical matrices and compute the
// logical product independently with std::complex<double>.
#include <hip/hip_complex.h>
#include <hip/hip_runtime.h>
#include <hipblas/hipblas.h>
#ifndef __HIP_PLATFORM_AMD__
#include <cublas_v2.h>
#endif

#include <complex>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <vector>

#define CHECK(expr) do { if (!(expr)) { \
    std::fprintf(stderr, "line %d: %s failed\n", __LINE__, #expr); std::exit(1); \
} } while (false)
#define BLAS(call) CHECK((call) == HIPBLAS_STATUS_SUCCESS)
#define HIP(call) CHECK((call) == hipSuccess)

namespace {
using Complex = std::complex<double>;
using Values = std::vector<hipComplex>;
static_assert(sizeof(hipComplex) == 2 * sizeof(float));

hipComplex pack(Complex v) { return make_hipComplex(float(v.real()), float(v.imag())); }
Complex unpack(hipComplex v) { return {hipCrealf(v), hipCimagf(v)}; }

struct Buffer {
    hipComplex* ptr{};
    size_t count;
    explicit Buffer(const Values& data) : count(data.size()) {
        HIP(hipMalloc(&ptr, count * sizeof(hipComplex)));
        HIP(hipMemcpy(ptr, data.data(), count * sizeof(hipComplex), hipMemcpyHostToDevice));
    }
    void check(const Values& expected) const {
        CHECK(count == expected.size());
        Values actual(count);
        HIP(hipMemcpy(actual.data(), ptr, count * sizeof(hipComplex), hipMemcpyDeviceToHost));
        for (size_t i = 0; i < count; ++i) {
            if (unpack(actual[i]) != unpack(expected[i])) {
                std::fprintf(stderr, "index %zu expected (%g,%g), got (%g,%g)\n", i,
                    expected[i].x, expected[i].y, actual[i].x, actual[i].y);
                std::exit(1);
            }
        }
    }
    ~Buffer() { HIP(hipFree(ptr)); }
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;
};

void store(hipComplex* matrix, int ld, hipblasOperation_t op, int row, int col, Complex value) {
    if (op == HIPBLAS_OP_N) matrix[row + col * ld] = pack(value);
    else matrix[col + row * ld] = pack(op == HIPBLAS_OP_C ? std::conj(value) : value);
}

void run(hipblasHandle_t h, hipblasOperation_t ta, hipblasOperation_t tb, bool batched,
         int m, int n, int k, bool capture = false) {
    const int ldc = m + 3;
    const int count = batched ? 3 : 1;
    const int lda = (ta == HIPBLAS_OP_N ? m : k) + 2;
    const int ldb = (tb == HIPBLAS_OP_N ? k : n) + 3;
    const int sizeA = lda * (ta == HIPBLAS_OP_N ? k : m);
    const int sizeB = ldb * (tb == HIPBLAS_OP_N ? n : k);
    const int strideA = ta == HIPBLAS_OP_C ? 0 : sizeA + 4;
    const int strideB = tb == HIPBLAS_OP_T ? 0 : sizeB + 3;
    const int strideC = ldc * n + 5;
    const auto alpha = make_hipFloatComplex(-0.75f, 0.5f);
    const auto beta = batched ? make_hipComplex(0.25f, -0.5f) : make_hipComplex(0, 0);
    auto left = [strideA](int batch, int row, int p) -> Complex {
        if (!strideA) batch = 0;
        return {((row * 3 + p * 7 + batch) % 13 - 6) / 4., ((row + 2 * p - batch) % 19 - 9) / 8.};
    };
    auto right = [strideB](int batch, int p, int col) -> Complex {
        if (!strideB) batch = 0;
        return {((p - 2 * col + batch) % 17) / 8., ((p + col * 5 + batch * 3) % 11 - 4) / 4.};
    };
    Values a(1 + (count - 1) * strideA + sizeA + 1, make_hipComplex(48, -73));
    Values b(3 + (count - 1) * strideB + sizeB + 1, make_hipComplex(67, -39));
    Values c(2 + count * strideC + 1, make_hipComplex(25, -51));
    const float nan = std::numeric_limits<float>::quiet_NaN();
    for (int batch = 0; batch < count; ++batch) {
        for (int p = 0; p < k; ++p) {
            for (int i = 0; i < m; ++i)
                store(a.data() + 1 + batch * strideA, lda, ta, i, p, left(batch, i, p));
            for (int j = 0; j < n; ++j)
                store(b.data() + 3 + batch * strideB, ldb, tb, p, j, right(batch, p, j));
        }
        for (int j = 0; j < n; ++j)
            for (int i = 0; i < m; ++i)
                c[2 + batch * strideC + i + j * ldc] = batched ?
                    make_hipComplex(float(i - j), float(batch + j)) : make_hipComplex(nan, nan);
    }
    Buffer da(a), db(b), dc(c);
    if (capture) {
        hipStream_t stream{};
        hipGraph_t graph{};
        hipGraphExec_t exec{};
        BLAS(hipblasGetStream(h, &stream));
        HIP(hipStreamBeginCapture(stream, hipStreamCaptureModeGlobal));
        BLAS(hipblasCgemmStridedBatched(h, ta, tb, m, n, k, &alpha, da.ptr + 1, lda,
            strideA, db.ptr + 3, ldb, strideB, &beta, dc.ptr + 2, ldc, strideC, count));
        HIP(hipStreamEndCapture(stream, &graph));
#ifndef __HIP_PLATFORM_AMD__
        size_t nodes = 0;
        HIP(hipGraphGetNodes(graph, nullptr, &nodes));
        CHECK(nodes == 1); // No references to the handle's cached planes.
#endif
        HIP(hipGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
        HIP(hipGraphDestroy(graph));
        HIP(hipGraphLaunch(exec, stream));
        HIP(hipMemcpyAsync(dc.ptr, c.data(), c.size() * sizeof(hipComplex), hipMemcpyHostToDevice, stream));
        HIP(hipGraphLaunch(exec, stream));
        HIP(hipStreamSynchronize(stream));
        HIP(hipGraphExecDestroy(exec));
    } else if (batched) {
        Buffer scales({beta, alpha});
        BLAS(hipblasSetPointerMode(h, HIPBLAS_POINTER_MODE_DEVICE));
        BLAS(hipblasCgemmStridedBatched(h, ta, tb, m, n, k, scales.ptr + 1, da.ptr + 1, lda,
            strideA, db.ptr + 3, ldb, strideB, scales.ptr, dc.ptr + 2, ldc, strideC, count));
        BLAS(hipblasSetPointerMode(h, HIPBLAS_POINTER_MODE_HOST));
    } else {
        BLAS(hipblasCgemm(h, ta, tb, m, n, k, &alpha, da.ptr + 1, lda, db.ptr + 3, ldb,
                          &beta, dc.ptr + 2, ldc));
    }
    // Every intermediate is dyadic and small enough for exact FP32 results.
    for (int batch = 0; batch < count; ++batch)
        for (int j = 0; j < n; ++j)
            for (int i = 0; i < m; ++i) {
                Complex sum{};
                for (int p = 0; p < k; ++p) sum += left(batch, i, p) * right(batch, p, j);
                auto& dst = c[2 + batch * strideC + i + j * ldc];
                Complex value = unpack(alpha) * sum;
                if (batched) value += unpack(beta) * unpack(dst);
                dst = pack(value);
            }
    da.check(a);
    db.check(b);
    dc.check(c);
}

void edges(hipblasHandle_t h) {
    const auto zero = make_hipComplex(0, 0), one = make_hipComplex(1, 0), imag = make_hipComplex(0, 1);
    constexpr auto op = HIPBLAS_OP_N;
    Buffer data({one, imag, one});
    BLAS(hipblasCgemm(h, op, op, 1, 3, 0, nullptr, nullptr, 1, nullptr, 1, &imag, data.ptr, 1));
    data.check({imag, make_hipComplex(-1, 0), imag});
    BLAS(hipblasCgemm(h, op, op, 1, 3, 2, &zero, nullptr, 1, nullptr, 2, &zero, data.ptr, 1));
    data.check({zero, zero, zero});
    BLAS(hipblasCgemm(h, op, op, 1, 1, 3, &zero, nullptr, 1, nullptr, 3, &one, nullptr, 1));
    CHECK(hipblasCgemm(h, op, op, 1, 1, 1, &one, data.ptr, 1, data.ptr, 1, &zero,
                       data.ptr + 3, 1) == HIPBLAS_STATUS_INVALID_VALUE);
    CHECK(hipblasCgemmStridedBatched(h, op, op, 1, 1, 1, &one, data.ptr, 1, 1, data.ptr, 1, 0,
          &zero, data.ptr, 1, 0, 3) == HIPBLAS_STATUS_INVALID_VALUE);
    CHECK(hipblasCgemm(h, HIPBLAS_OP_C, op, 1, 1, 3, &one, data.ptr, 1, data.ptr, 3,
                       &zero, data.ptr, 1) == HIPBLAS_STATUS_INVALID_VALUE);
#ifndef __HIP_PLATFORM_AMD__
    const cuComplex a = make_cuComplex(2, 3), b = make_cuFloatComplex(-1, 2);
    Buffer ca({a, b}), cb({b});
    CHECK(cublasCgemm(h, CUBLAS_OP_C, CUBLAS_OP_N, 1, 1, 1, &imag, ca.ptr, 1, cb.ptr, 1,
                      &zero, data.ptr, 1) == CUBLAS_STATUS_SUCCESS);
    data.check({pack(unpack(imag) * std::conj(unpack(a)) * unpack(b)), zero, zero});
    CHECK(cublasCgemmStridedBatched(h, CUBLAS_OP_T, CUBLAS_OP_C, 1, 1, 1, &one, ca.ptr,
          1, 1, cb.ptr, 1, 0, &zero, data.ptr + 1, 1, 1, 2) == CUBLAS_STATUS_SUCCESS);
    data.check({pack(unpack(imag) * std::conj(unpack(a)) * unpack(b)),
                pack(unpack(a) * std::conj(unpack(b))), pack(unpack(b) * std::conj(unpack(b)))});
#endif
}
} // namespace

int main() {
    hipblasHandle_t handle{};
    hipStream_t stream{};
    HIP(hipStreamCreate(&stream));
    BLAS(hipblasCreate(&handle));
    BLAS(hipblasSetStream(handle, stream));
    for (auto ta : {HIPBLAS_OP_N, HIPBLAS_OP_T, HIPBLAS_OP_C})
        for (auto tb : {HIPBLAS_OP_N, HIPBLAS_OP_T, HIPBLAS_OP_C}) {
            for (bool batched : {false, true}) {
                run(handle, ta, tb, batched, 19, 11, 7);
                run(handle, ta, tb, batched, 65, 71, 67);
                run(handle, ta, tb, batched, 65, 71, 67, true);
                run(handle, ta, tb, batched, 128, 64, 80);
            }
        }
    edges(handle);
    BLAS(hipblasDestroy(handle));
    HIP(hipStreamDestroy(stream));
    std::puts("CGEMM transpose, conjugation, batched strides and coefficient checks passed");
}
