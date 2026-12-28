// Parseval's identity for complex signals. Compare a frequency-domain
// GPU Gram matrix against time-domain inner products in double precision.
#include <hip/hip_runtime.h>
#include <hipblas/hipblas.h>
#include <hipfft/hipfft.h>

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstdio>
#include <cstdlib>
#include <vector>

#define CHECK(call) do { if (auto err = (call)) { \
    std::fprintf(stderr, "%s failed with status %d\n", #call, int(err)); std::exit(1); \
} } while (false)

int main() {
    constexpr int channels = 11, length = 256;
    std::vector<hipComplex> signals(length * channels), gram(channels * channels);
    for (int j = 0; j < channels; ++j) {
        for (int i = 0; i < length; ++i) {
            float phase = 0.031f * i * (j + 1);
            signals[j * length + i] = make_hipComplex(std::cos(phase) + 0.13f * j,
                                                       std::sin(phase + 0.11f * j) - 0.17f);
        }
    }
    hipComplex *input{}, *freq{}, *out{};
    const size_t bytes = signals.size() * sizeof(hipComplex);
    CHECK(hipMalloc(&input, bytes));
    CHECK(hipMalloc(&freq, bytes));
    CHECK(hipMalloc(&out, gram.size() * sizeof(hipComplex)));
    CHECK(hipMemcpy(input, signals.data(), bytes, hipMemcpyHostToDevice));
    hipStream_t stream{};
    hipfftHandle plan{};
    hipblasHandle_t blas{};
    CHECK(hipStreamCreate(&stream));
    CHECK(hipfftPlan1d(&plan, length, HIPFFT_C2C, channels));
    CHECK(hipfftSetStream(plan, stream));
    CHECK(hipblasCreate(&blas));
    CHECK(hipblasSetStream(blas, stream));
    CHECK(hipfftExecC2C(plan, input, freq, HIPFFT_FORWARD));
    // Each signal forms a column. Normalize for both FFT length and
    // sample count to compute the mean of each cross product.
    const auto alpha = make_hipComplex(1.f / (length * length), 0);
    const auto beta = make_hipComplex(0, 0);
    CHECK(hipblasCgemm(blas, HIPBLAS_OP_C, HIPBLAS_OP_N, channels, channels, length,
                       &alpha, freq, length, freq, length, &beta, out, channels));
    CHECK(hipStreamSynchronize(stream));
    CHECK(hipMemcpy(gram.data(), out, gram.size() * sizeof(hipComplex), hipMemcpyDeviceToHost));
    CHECK(hipblasDestroy(blas));
    CHECK(hipfftDestroy(plan));
    CHECK(hipStreamDestroy(stream));
    CHECK(hipFree(input));
    CHECK(hipFree(freq));
    CHECK(hipFree(out));

    auto wide = [](hipComplex z) { return std::complex<double>(z.x, z.y); };
    double worst = 0;
    for (int j = 0; j < channels; ++j) {
        for (int i = 0; i < channels; ++i) {
            std::complex<double> expected{};
            for (int t = 0; t < length; ++t)
                expected += std::conj(wide(signals[i * length + t])) * wide(signals[j * length + t]);
            double error = std::abs(expected / double(length) - wide(gram[i + channels * j]));
            if (!std::isfinite(error)) return 1;
            worst = std::max(worst, error);
        }
    }
    std::printf("Spectral Gram matrix %d x %d, max absolute error %.3g\n", channels, channels, worst);
    return worst < 5.e-6 ? 0 : 1;
}
