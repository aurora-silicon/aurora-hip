// Cross-check each direction separately. A round trip alone can hide matching
// forward and inverse errors in the sign convention or the batch stride.
#include <algorithm>
#include <cmath>
#include <complex>
#include <cstdio>
#include <cstdlib>
#include <cufft.h>
#include <hipfft/hipfft.h>
#include <vector>

#define CHECK(expr)                                                                                \
    do {                                                                                           \
        if (!(expr)) {                                                                             \
            std::fprintf(stderr, "line %d: %s failed\n", __LINE__, #expr);                         \
            std::exit(1);                                                                          \
        }                                                                                          \
    } while (0)

namespace {
constexpr double tau = 6.283185307179586;
constexpr float guard = -301.25f;

std::complex<double> forward(const float* x, int n, int k) {
    std::complex<double> sum{};
    for (int j = 0; j < n; ++j)
        sum += double(x[j]) * std::polar(1.0, -tau * j * k / n);
    return sum;
}

double backward(const hipfftComplex* x, int n, int j) {
    double sum = x[0].x;
    for (int k = 1; k < (n + 1) / 2; ++k)
        sum += 2.0 * (x[k].x * std::cos(tau * k * j / n) - x[k].y * std::sin(tau * k * j / n));
    if (n > 1)
        sum += (j % 2 ? -1.0 : 1.0) * x[n / 2].x;
    return sum;
}

void check(int n, int batch, bool inplace, hipStream_t stream) {
    const int bins = n / 2 + 1;
    const int stride = inplace ? 2 * bins : n;
    const size_t samples = batch * stride;
    const size_t complexCount = batch * bins;
    hipfftReal* storage{};
    hipfftComplex* freq{};
    CHECK(hipMallocManaged(&storage, (samples + 4) * sizeof(float)) == hipSuccess);
    std::fill_n(storage, samples + 4, guard);
    // A disjoint real buffer can start at any float-aligned location.
    auto* data = storage + (inplace ? 2 : 1);
    if (inplace) {
        freq = reinterpret_cast<hipfftComplex*>(data);
    } else {
        CHECK(hipMallocManaged(&freq, (complexCount + 2) * sizeof(hipfftComplex)) == hipSuccess);
        std::fill_n(freq, complexCount + 2, hipfftComplex{guard, guard});
        ++freq;
    }

    hipfftHandle r2c{};
    cufftHandle c2r{};
    CHECK(hipfftPlan1d(&r2c, n, HIPFFT_R2C, batch) == HIPFFT_SUCCESS);
    CHECK(cufftPlan1d(&c2r, n, CUFFT_C2R, batch) == CUFFT_SUCCESS);
    CHECK(hipfftSetStream(r2c, stream) == HIPFFT_SUCCESS);
    CHECK(cufftSetStream(c2r, stream) == CUFFT_SUCCESS);
    CHECK(hipfftExecR2C(c2r, data, freq) == HIPFFT_INVALID_PLAN);
    CHECK(hipfftExecC2R(r2c, freq, data) == HIPFFT_INVALID_PLAN);
    CHECK(hipfftExecC2C(r2c, freq, freq, HIPFFT_FORWARD) == HIPFFT_INVALID_PLAN);
    CHECK(hipfftExecR2C(r2c, data, freq + 2) == HIPFFT_INVALID_VALUE);
    if (inplace)
        CHECK(hipfftExecC2R(c2r, freq, data + 1) == HIPFFT_INVALID_VALUE);

    std::vector<float> input(samples, guard);
    for (int b = 0; b < batch; ++b)
        for (int j = 0; j < n; ++j)
            input[b * stride + j] = float(std::sin(0.71 * j + b) + 0.3 * b + (j % 2 ? 0.5 : -0.5));
    std::copy(input.begin(), input.end(), data);
    CHECK(cufftExecR2C(r2c, data, freq) == CUFFT_SUCCESS);
    CHECK(hipStreamSynchronize(stream) == hipSuccess);
    for (int b = 0; b < batch; ++b) {
        for (int k = 0; k < bins; ++k) {
            auto expected = forward(input.data() + b * stride, n, k);
            const auto f = freq[b * bins + k];
            if (k == 0 || k == n / 2)
                CHECK(f.y == 0);
            CHECK(std::abs(std::complex<double>(f.x, f.y) - expected) <=
                  2e-5 * (std::sqrt(n) + std::abs(expected)));
        }
    }
    if (!inplace)
        CHECK(std::equal(input.begin(), input.end(), data));

    // Start the inverse with an independently generated Hermitian spectrum.
    std::vector<cufftComplex> spectrum(complexCount);
    for (int b = 0; b < batch; ++b)
        for (int k = 0; k < bins; ++k)
            spectrum[b * bins + k] = {float(std::cos(0.11 * k + b)),
                                      k == 0 || k == n / 2 ? 0.0f : float(std::sin(0.23 * k + b))};
    std::copy(spectrum.begin(), spectrum.end(), freq);
    CHECK(cufftExecC2R(c2r, freq, data) == CUFFT_SUCCESS);
    CHECK(hipStreamSynchronize(stream) == hipSuccess);
    for (int b = 0; b < batch; ++b)
        for (int j = 0; j < n; ++j) {
            double expected = backward(spectrum.data() + b * bins, n, j);
            CHECK(std::abs(data[b * stride + j] - expected) <=
                  2e-5 * (std::sqrt(n) + std::abs(expected)));
        }

    // Queue both directions without an intervening host wait.
    std::copy(input.begin(), input.end(), data);
    CHECK(hipfftExecR2C(r2c, data, freq) == HIPFFT_SUCCESS);
    CHECK(hipfftExecC2R(c2r, freq, data) == HIPFFT_SUCCESS);
    CHECK(hipfftDestroy(r2c) == HIPFFT_SUCCESS);
    CHECK(cufftDestroy(c2r) == CUFFT_SUCCESS);
    CHECK(hipStreamSynchronize(stream) == hipSuccess);
    for (int b = 0; b < batch; ++b)
        for (int j = 0; j < n; ++j)
            CHECK(std::abs(data[b * stride + j] / n - input[b * stride + j]) < 2e-5);
    CHECK(data[-1] == guard && data[samples] == guard);
    if (!inplace) {
        CHECK(freq[-1].y == guard && freq[complexCount].x == guard);
        CHECK(hipFree(freq - 1) == hipSuccess);
    }
    CHECK(hipFree(storage) == hipSuccess);
}
} // namespace

int main() {
    hipfftHandle plan{};
    CHECK(hipfftPlan2d(&plan, 4, 0, HIPFFT_R2C) == HIPFFT_INVALID_SIZE);
    CHECK(hipfftPlan1d(&plan, 0, CUFFT_R2C, 2) == HIPFFT_INVALID_SIZE);
    hipStream_t stream{};
    CHECK(hipStreamCreate(&stream) == hipSuccess);
    for (int n : {1, 2, 4, 8, 32, 256, 512}) {
        check(n, 3, true, stream);
        check(n, 2, false, nullptr);
    }
    CHECK(hipStreamDestroy(stream) == hipSuccess);
    std::puts("Batched R2C and C2R matched independent CPU transforms");
}
