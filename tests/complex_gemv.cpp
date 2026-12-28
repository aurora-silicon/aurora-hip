// Use the SDK's HIP-compatible complex typedef so both libraries can share
// one matrix and vector. Build the reference with std::complex<double>.
#ifndef ROCM_MATHLIBS_API_USE_HIP_COMPLEX
#define ROCM_MATHLIBS_API_USE_HIP_COMPLEX
#endif
#include <hip/hip_complex.h>
#include <hip/hip_runtime.h>
#include <hipblas/hipblas.h>
#include <rocblas/rocblas.h>

#include <complex>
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
using Complex = std::complex<double>;
using Values = std::vector<hipComplex>;
const float nanValue = std::numeric_limits<float>::quiet_NaN();
const auto poison = make_hipComplex(nanValue, nanValue);
hipComplex pack(Complex z) { return make_hipComplex(float(z.real()), float(z.imag())); }
Complex unpack(hipComplex z) { return {hipCrealf(z), hipCimagf(z)}; }

struct Buffer {
    hipComplex* data{};
    size_t count;
    explicit Buffer(size_t n) : count(n) { HIP(hipMalloc(&data, n * sizeof(hipComplex))); }
    ~Buffer() { HIP(hipFree(data)); }
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;
    void write(const Values& v) {
        CHECK(v.size() == count);
        HIP(hipMemcpy(data, v.data(), count * sizeof(hipComplex), hipMemcpyHostToDevice));
    }
    void check(const Values& v) {
        CHECK(v.size() == count);
        Values got(count);
        HIP(hipMemcpy(got.data(), data, count * sizeof(hipComplex), hipMemcpyDeviceToHost));
        for (size_t i = 0; i < count; ++i) {
            if (std::isnan(v[i].x)) CHECK(std::isnan(got[i].x) && std::isnan(got[i].y));
            else CHECK(unpack(got[i]) == unpack(v[i]));
        }
    }
};

int at(int i, int length, int step) {
    return 1 + (step < 0 ? length - 1 - i : i) * std::abs(step);
}

void run(hipblasHandle_t h, rocblas_handle r, hipStream_t stream, hipblasOperation_t op,
         int m, int n, int ix, int iy) {
    const auto trans = op == HIPBLAS_OP_N ? rocblas_operation_none :
        op == HIPBLAS_OP_T ? rocblas_operation_transpose : rocblas_operation_conjugate_transpose;
    const int lda = m + 3;
    const int inner = op == HIPBLAS_OP_N ? n : m;
    const int rows = op == HIPBLAS_OP_N ? m : n;
    Buffer a(lda * n + 5), x((inner - 1) * std::abs(ix) + 3);
    Buffer y((rows - 1) * std::abs(iy) + 3), z(y.count), coeff(4);
    const Complex ha(-0.75, 0.5), hb(0.25, -0.5);
    auto alpha = pack(ha), beta = pack(hb);
    auto submit = [&]() {
        BLAS(hipblasCgemv(h, op, m, n, &alpha, a.data + 3, lda, x.data + 1, ix,
                          &beta, y.data + 1, iy));
        ROC(rocblas_cgemv(r, trans, m, n, coeff.data + 1, a.data + 3, lda, x.data + 1, ix,
                          coeff.data + 2, z.data + 1, iy));
    };
#ifndef __HIP_PLATFORM_AMD__
    hipGraph_t graph{};
    hipGraphExec_t exec{};
    HIP(hipStreamBeginCapture(stream, hipStreamCaptureModeGlobal));
    submit();
    HIP(hipStreamEndCapture(stream, &graph));
    HIP(hipGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
    HIP(hipGraphDestroy(graph));
    alpha = beta = poison;
#endif
    for (int pass = 0; pass < 3; ++pass) {
        // Dyadic inputs keep every intermediate exactly representable.
        const Complex da = pass == 0 ? Complex(0, -1) : pass == 1 ? Complex(1.25, 0.5) : Complex();
        const Complex db = pass == 0 ? Complex() : pass == 1 ? Complex(-0.5, 1) : Complex(0, 0.5);
        Values scales{poison, pack(da), pack(db), poison};
        Values matrix(a.count, poison), input(x.count, poison);
        Values host(y.count, pack({-29, 41})), device(z.count, pack({19, -73}));
        std::vector<Complex> sums(rows);
        for (int j = 0; j < inner; ++j)
            input[at(j, inner, ix)] = pack({(j % 9 - 4) / 4., ((j + pass) % 15 - 7) / 8.});
        for (int i = 0; i < m; ++i) {
            for (int j = 0; j < n; ++j) {
                Complex v(((i + 5 * j + pass) % 17 - 8) / 4., ((3 * i + j) % 11 - 5) / 8.);
                matrix[3 + i + j * lda] = pack(v);
                if (op == HIPBLAS_OP_N) sums[i] += v * unpack(input[at(j, inner, ix)]);
                else sums[j] += (op == HIPBLAS_OP_C ? std::conj(v) : v) * unpack(input[at(i, inner, ix)]);
            }
        }
        for (int i = 0; i < rows; ++i) {
            const int q = at(i, rows, iy);
            host[q] = pack({(i % 7 - 3) / 4., (i % 9 - 4) / 8.});
            device[q] = pass ? host[q] : poison;
        }
        a.write(matrix);
        x.write(input);
        y.write(host);
        z.write(device);
        coeff.write(scales);
#ifdef __HIP_PLATFORM_AMD__
        submit();
#else
        HIP(hipGraphLaunch(exec, stream));
#endif
        HIP(hipStreamSynchronize(stream));
        for (int i = 0; i < rows; ++i) {
            const int q = at(i, rows, iy);
            host[q] = pack(ha * sums[i] + hb * unpack(host[q]));
            device[q] = pack(da * sums[i] + (pass ? db * unpack(device[q]) : Complex()));
        }
        y.check(host);
        z.check(device);
        a.check(matrix);
        x.check(input);
        coeff.check(scales);
    }
#ifndef __HIP_PLATFORM_AMD__
    HIP(hipGraphExecDestroy(exec));
#endif
}

#ifndef __HIP_PLATFORM_AMD__
void errors(hipblasHandle_t h, rocblas_handle r) {
    const auto one = pack(1), zero = pack(0);
    constexpr auto bad = HIPBLAS_STATUS_INVALID_VALUE;
    constexpr auto op = HIPBLAS_OP_N;
    Buffer a(12), x(3), y(4), s(2);
    s.write({zero, one});
    BLAS(hipblasCgemv(h, op, 4, 0, nullptr, nullptr, 4, nullptr, 1, nullptr, nullptr, 1));
    BLAS(hipblasCgemv(h, op, 4, 3, &zero, nullptr, 4, nullptr, 1, &one, nullptr, 1));
    CHECK(hipblasCgemv(h, op, 4, 3, &one, a.data, 3, x.data, 1, &one, y.data, 1) == bad);
    CHECK(hipblasCgemv(h, op, 4, 3, &one, a.data + 1, 4, x.data, 1, &one, y.data, 1) == bad);
    CHECK(hipblasCgemv(h, op, 4, 3, &one, a.data, 4, x.data, -2, &one, y.data, 1) == bad);
    CHECK(hipblasCgemv(h, op, 4, 3, &one, a.data, 4, y.data, -1, &one, y.data, 1) == bad);
    CHECK(hipblasCgemv(h, op, 4, 3, &one, a.data, 4, x.data, 1, &one, a.data + 3, -1) == bad);
    CHECK(rocblas_cgemv(r, rocblas_operation_none, 4, 3, s.data, a.data, 4, x.data, 1,
                        s.data + 1, y.data, 0) == rocblas_status_invalid_size);
    CHECK(rocblas_cgemv(r, rocblas_operation_none, 4, 3, y.data, a.data, 4, x.data, 1,
                        s.data + 1, y.data, 1) == rocblas_status_invalid_pointer);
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
    ROC(rocblas_set_pointer_mode(r, rocblas_pointer_mode_device));
    for (auto op : {HIPBLAS_OP_N, HIPBLAS_OP_T, HIPBLAS_OP_C}) {
        run(h, r, stream, op, 137, 11, -3, 2);
        run(h, r, stream, op, 7, 131, 2, -3);
        run(h, r, stream, op, 1, 1, -1, -1);
    }
#ifndef __HIP_PLATFORM_AMD__
    errors(h, r);
#endif
    ROC(rocblas_destroy_handle(r));
    BLAS(hipblasDestroy(h));
    HIP(hipStreamDestroy(stream));
    std::puts("hipBLAS and rocBLAS complex GEMV checks passed");
}
