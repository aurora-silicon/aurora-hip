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

// Each image has a different impulse. Verify phase and batch boundaries
// directly before the inverse, since a round trip can mask two wrong strides.
void images() {
    constexpr int batch = 5, rows = 8, cols = 16, size = rows * cols;
    constexpr int bins = cols / 2 + 1, stored = rows * bins;
    std::vector<float> x(batch * size), result(x.size());
    std::vector<hipComplex> spectrum(batch * stored);
    for (int i = 0; i < batch; ++i)
        x[i * size + (i + 1) * cols + i * 3] = float(i + 1);
    float* real{};
    hipComplex* freq{};
    CHECK(hipMalloc(&real, x.size() * sizeof(float)));
    CHECK(hipMalloc(&freq, spectrum.size() * sizeof(hipComplex)));
    CHECK(hipMemcpy(real, x.data(), x.size() * sizeof(float), hipMemcpyHostToDevice));
    int dims[] = {rows, cols};
    hipfftHandle forward{}, inverse{};
    CHECK(hipfftPlanMany(&forward, 2, dims, nullptr, 1, size, nullptr, 1, stored, HIPFFT_R2C, batch));
    CHECK(hipfftPlanMany(&inverse, 2, dims, nullptr, 1, stored, nullptr, 1, size, HIPFFT_C2R, batch));
    CHECK(hipfftExecR2C(forward, real, freq));
    CHECK(hipMemcpy(spectrum.data(), freq, spectrum.size() * sizeof(hipComplex), hipMemcpyDeviceToHost));
    CHECK(hipfftExecC2R(inverse, freq, real));
    CHECK(hipMemcpy(result.data(), real, x.size() * sizeof(float), hipMemcpyDeviceToHost));
    CHECK(hipfftDestroy(inverse));
    CHECK(hipfftDestroy(forward));
    CHECK(hipFree(real));
    CHECK(hipFree(freq));
    double worst = 0;
    for (int i = 0; i < batch; ++i) {
        for (int u = 0; u < rows; ++u) {
            for (int v = 0; v < bins; ++v) {
                double phase = -6.283185307179586 * (double(u * (i + 1)) / rows + double(v * i * 3) / cols);
                auto z = spectrum[i * stored + u * bins + v];
                auto error = std::abs(std::complex<double>(z.x, z.y) - std::polar(double(i + 1), phase));
                if (!(error < 8.e-6)) std::exit(1);
                worst = std::max(worst, error);
            }
        }
    }
    for (size_t i = 0; i < x.size(); ++i)
        if (!(std::abs(result[i] / size - x[i]) < 3.e-6)) std::exit(1);
    std::printf("Spectral impulse batch %d, max bin error %.3g\n", batch, worst);
}

int main() {
    images();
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
