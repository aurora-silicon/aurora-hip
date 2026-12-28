// Exercise both BLAS interfaces against explicit dense products. Inputs
// use different padded layouts, with NaNs in unused matrix storage.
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

void run(hipblasHandle_t h, rocblas_handle r, hipStream_t stream, bool upper,
         hipblasOperation_t op, int n, int k) {
    const bool trans = op != HIPBLAS_OP_N;
    const auto uplo = upper ? HIPBLAS_FILL_MODE_UPPER : HIPBLAS_FILL_MODE_LOWER;
    const auto fill = upper ? rocblas_fill_upper : rocblas_fill_lower;
    const auto operation = op == HIPBLAS_OP_N ? rocblas_operation_none :
        op == HIPBLAS_OP_T ? rocblas_operation_transpose : rocblas_operation_conjugate_transpose;
    const int rows = trans ? k : n, cols = trans ? n : k;
    const int lda = rows + 3, ldb = rows + 5, ldc = n + 7;
    Buffer a(lda * cols + 4), b(ldb * cols + 5), host(ldc * n + 6), device(host.count), coeff(4);
    float alpha = -0.75f, beta = 0.5f;
    hipGraph_t graph{};
    hipGraphExec_t exec{};
    HIP(hipStreamBeginCapture(stream, hipStreamCaptureModeGlobal));
    BLAS(hipblasSsyr2k(h, uplo, op, n, k, &alpha, a.data + 1, lda, b.data + 2, ldb,
                       &beta, host.data + 3, ldc));
    // On gfx1151 native rocBLAS returns internal_error when recording
    // device-mode SYR2K. Exercise it directly after each host-mode replay.
#ifndef __HIP_PLATFORM_AMD__
    ROC(rocblas_ssyr2k(r, fill, operation, n, k, coeff.data + 1, a.data + 1, lda,
                        b.data + 2, ldb, coeff.data + 2, device.data + 3, ldc));
#endif
    HIP(hipStreamEndCapture(stream, &graph));
    HIP(hipGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
    HIP(hipGraphDestroy(graph));
    alpha = beta = poison;
    for (int pass = 0; pass < 3; ++pass) {
        Values av(a.count, poison), bv(b.count, poison), x(n * k), y(n * k);
        Values first(host.count, -91), second(device.count, 89);
        Values scales{-211, pass == 2 ? 0.f : 1.25f, pass == 0 ? 0.f : -0.25f, 213};
        for (int i = 0; i < n; ++i) {
            for (int p = 0; p < k; ++p) {
                const int logical = i * k + p;
                x[logical] = float((i * 7 + p * 3 + pass * 5) % 17 - 8) / 8;
                y[logical] = float((i * 11 + p * 7 + pass * 3) % 23 - 9) / 4;
                av[1 + (trans ? p + i * lda : i + p * lda)] = x[logical];
                bv[2 + (trans ? p + i * ldb : i + p * ldb)] = y[logical];
            }
            for (int j = 0; j < n; ++j) {
                const int index = 3 + i + j * ldc;
                first[index] = float((i * 11 + j * 19) % 37 - 12) / 8;
                second[index] = pass == 0 && (upper ? i <= j : i >= j) ? poison :
                    float((i * 13 + j * 5) % 23 - 7) / 8;
            }
        }
        a.write(av);
        b.write(bv);
        host.write(first);
        device.write(second);
        coeff.write(scales);
        HIP(hipGraphLaunch(exec, stream));
#ifdef __HIP_PLATFORM_AMD__
        ROC(rocblas_ssyr2k(r, fill, operation, n, k, coeff.data + 1, a.data + 1, lda,
                            b.data + 2, ldb, coeff.data + 2, device.data + 3, ldc));
#endif
        HIP(hipStreamSynchronize(stream));

        // Form XY^T independently. The second term is its transpose.
        // Dyadic data keeps each finite result exactly representable.
        std::vector<double> product(n * n);
        for (int p = 0; p < k; ++p)
            for (int i = 0; i < n; ++i)
                for (int j = 0; j < n; ++j)
                    product[i * n + j] += double(x[i * k + p]) * y[j * k + p];
        for (int i = 0; i < n; ++i) {
            for (int j = 0; j < n; ++j) {
                if (upper ? i > j : i < j) continue;
                const int index = 3 + i + j * ldc;
                double term = product[i * n + j] + product[j * n + i];
                first[index] = float(-0.75 * term + 0.5 * first[index]);
                second[index] = float(scales[1] * term + (scales[2] ? scales[2] * second[index] : 0));
            }
        }
        host.check(first);
        device.check(second);
        a.check(av);
        b.check(bv);
        coeff.check(scales);
    }
    HIP(hipGraphExecDestroy(exec));

    // A zero multiplier must also suppress NaN reads in both operands.
    Values expected(host.count, 8);
    host.write(expected);
    device.write(expected);
    a.write(Values(a.count, poison));
    b.write(Values(b.count, poison));
    const float zero = 0, halfScale = 0.5f;
    coeff.write({1, zero, halfScale, 1});
    BLAS(hipblasSsyr2k(h, uplo, op, n, k, &zero, a.data + 1, lda, b.data + 2, ldb,
                       &halfScale, host.data + 3, ldc));
    ROC(rocblas_ssyr2k(r, fill, operation, n, k, coeff.data + 1, a.data + 1, lda,
                        b.data + 2, ldb, coeff.data + 2, device.data + 3, ldc));
    HIP(hipStreamSynchronize(stream));
    for (int i = 0; i < n; ++i)
        for (int j = 0; j < n; ++j)
            if (upper ? i <= j : i >= j) expected[3 + i + j * ldc] = 4;
    host.check(expected);
    device.check(expected);
}

void strided(hipblasHandle_t h, rocblas_handle r, hipStream_t stream, bool trans) {
    constexpr int n = 13, k = 7, batches = 3, lda = 15, ldb = 17, ldc = 16;
    const int sa = trans ? 0 : lda * k + 3;
    const int sb = trans ? ldb * n + 5 : 0;
    const int sc = ldc * n + 7;
    const auto op = trans ? HIPBLAS_OP_T : HIPBLAS_OP_N;
    const auto fill = trans ? HIPBLAS_FILL_MODE_LOWER : HIPBLAS_FILL_MODE_UPPER;
    const auto rop = trans ? rocblas_operation_transpose : rocblas_operation_none;
    const auto ruplo = trans ? rocblas_fill_lower : rocblas_fill_upper;
    Buffer a(2 * sa + lda * n + 2), b(2 * sb + ldb * n + 3);
    Buffer c(sc * batches), d(c.count), coeff(4);
    const float alpha = -0.5f, beta = 0.25f;
    hipGraph_t graph{};
    hipGraphExec_t exec{};
    HIP(hipStreamBeginCapture(stream, hipStreamCaptureModeGlobal));
    BLAS(hipblasSsyr2kStridedBatched(h, fill, op, n, k, &alpha, a.data + 1, lda, sa,
        b.data + 2, ldb, sb, &beta, c.data + 3, ldc, sc, batches));
#ifndef __HIP_PLATFORM_AMD__
    ROC(rocblas_ssyr2k_strided_batched(r, ruplo, rop, n, k, coeff.data + 1, a.data + 1,
        lda, sa, b.data + 2, ldb, sb, coeff.data + 2, d.data + 3, ldc, sc, batches));
#endif
    HIP(hipStreamEndCapture(stream, &graph));
    HIP(hipGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
    HIP(hipGraphDestroy(graph));
    for (int pass = 0; pass < 2; ++pass) {
        Values av(a.count, poison), bv(b.count, poison), host(c.count, 3), device(d.count, 3);
        Values scales{11, pass ? 1.f : -0.5f, pass ? 0.f : 0.25f, 13};
        c.write(host);
        d.write(device);
        coeff.write(scales);
        for (int batch = 0; batch < batches; ++batch) {
            Values x(n * k), y(n * k);
            for (int i = 0; i < n; ++i) {
                for (int p = 0; p < k; ++p) {
                    x[i * k + p] = float(i - p + pass + (sa ? batch : 0)) / 8;
                    y[i * k + p] = float(i + p - 5 - (sb ? batch : 0)) / 4;
                    av[1 + batch * sa + (trans ? p + i * lda : i + p * lda)] = x[i * k + p];
                    bv[2 + batch * sb + (trans ? p + i * ldb : i + p * ldb)] = y[i * k + p];
                }
            }
            for (int i = 0; i < n; ++i) {
                for (int j = 0; j < n; ++j) {
                    if (trans ? i < j : i > j) continue;
                    double sum = 0;
                    for (int p = 0; p < k; ++p)
                        sum += double(x[i*k+p]) * y[j*k+p] + double(y[i*k+p]) * x[j*k+p];
                    int pos = 3 + batch * sc + i + j * ldc;
                    host[pos] = float(alpha * sum + beta * host[pos]);
                    device[pos] = float(scales[1] * sum + scales[2] * device[pos]);
                }
            }
        }
        a.write(av);
        b.write(bv);
        HIP(hipGraphLaunch(exec, stream));
#ifdef __HIP_PLATFORM_AMD__
        ROC(rocblas_ssyr2k_strided_batched(r, ruplo, rop, n, k, coeff.data + 1, a.data + 1,
            lda, sa, b.data + 2, ldb, sb, coeff.data + 2, d.data + 3, ldc, sc, batches));
#endif
        HIP(hipStreamSynchronize(stream));
        c.check(host);
        d.check(device);
        a.check(av);
        b.check(bv);
    }
    HIP(hipGraphExecDestroy(exec));
}

#ifndef __HIP_PLATFORM_AMD__
void errors(hipblasHandle_t h, rocblas_handle r) {
    constexpr auto upper = HIPBLAS_FILL_MODE_UPPER;
    constexpr auto op = HIPBLAS_OP_N;
    constexpr auto bad = HIPBLAS_STATUS_INVALID_VALUE;
    const float one = 1, zero = 0;
    Buffer x(16), c(16), scale(2);
    CHECK(hipblasSsyr2kStridedBatched(h, upper, op, 2, 2, &one, x.data, 2, 0,
        x.data, 2, 4, &zero, c.data, 2, 3, 2) == bad);
    CHECK(hipblasSsyr2kStridedBatched(h, upper, op, 2, 2, &one, x.data, 2, 0,
        x.data, 2, 13, &zero, c.data, 2, 4, 2) == bad);
    CHECK(rocblas_ssyr2k_strided_batched(r, rocblas_fill_upper, rocblas_operation_none,
        2, 2, scale.data, x.data, 2, 0, x.data, 2, -1, scale.data + 1, c.data, 2, 4, 2)
        == rocblas_status_invalid_size);
    scale.write({zero, one});
    BLAS(hipblasSsyr2k(h, upper, op, 0, 2, nullptr, nullptr, 1, nullptr, 1, nullptr, nullptr, 1));
    BLAS(hipblasSsyr2k(h, upper, op, 4, 0, nullptr, nullptr, 4, nullptr, 4, &one, nullptr, 4));
    BLAS(hipblasSsyr2k(h, upper, op, 4, 2, &zero, nullptr, 4, nullptr, 4, &one, nullptr, 4));
    CHECK(hipblasSsyr2k(h, HIPBLAS_FILL_MODE_FULL, op, 4, 2, &one, x.data, 4, x.data, 4,
                        &zero, c.data, 4) == HIPBLAS_STATUS_INVALID_ENUM);
    CHECK(hipblasSsyr2k(h, upper, op, 4, 2, &one, x.data, 4, x.data, 3, &zero, c.data, 4) == bad);
    CHECK(hipblasSsyr2k(h, upper, op, 4, 2, &one, x.data, 4, x.data + 9, 4, &zero, c.data, 4) == bad);
    CHECK(hipblasSsyr2k(h, upper, op, 4, 2, &one, x.data, 4, c.data, 4, &zero, c.data, 4) == bad);
    CHECK(hipblasSsyr2k(h, upper, op, 4, 2, &one, x.data, 4, x.data, 4, &zero, c.data + 1, 4) == bad);
    CHECK(rocblas_ssyr2k(r, rocblas_fill_upper, rocblas_operation_transpose, 2, 4,
                         scale.data, x.data, 4, x.data, 3, scale.data + 1, c.data, 2)
          == rocblas_status_invalid_size);
    CHECK(rocblas_ssyr2k(r, rocblas_fill_lower, rocblas_operation_none, 4, 2,
                         scale.data, x.data, 4, x.data, 4, c.data, c.data, 4)
          == rocblas_status_invalid_pointer);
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
    BLAS(hipblasSetPointerMode(h, HIPBLAS_POINTER_MODE_HOST));
    ROC(rocblas_set_pointer_mode(r, rocblas_pointer_mode_device));
    strided(h, r, stream, false);
    strided(h, r, stream, true);
    for (bool upper : {false, true}) {
        run(h, r, stream, upper, HIPBLAS_OP_N, 37, 11);
        run(h, r, stream, upper, HIPBLAS_OP_T, 19, 43);
        run(h, r, stream, upper, HIPBLAS_OP_C, 17, 7);
        run(h, r, stream, upper, HIPBLAS_OP_N, 5, 0);
    }
#ifndef __HIP_PLATFORM_AMD__
    errors(h, r);
#endif
    ROC(rocblas_destroy_handle(r));
    BLAS(hipblasDestroy(h));
    HIP(hipStreamDestroy(stream));
    std::puts("hipBLAS and rocBLAS SYR2K triangle, transpose and graph checks passed");
}
