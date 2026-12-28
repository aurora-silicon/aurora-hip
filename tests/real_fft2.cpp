// Direct double-precision 2D sums check each direction independently,
// including Hermitian partners that reside in different frequency rows.
#include <algorithm>
#include <cmath>
#include <complex>
#include <cstdio>
#include <cstdlib>
#include <cufft.h>
#include <hipfft/hipfft.h>
#include <utility>
#include <vector>

#define CHECK(expr)                                                                                \
    do {                                                                                           \
        if (!(expr)) {                                                                             \
            std::fprintf(stderr, "line %d: %s failed\n", __LINE__, #expr);                         \
            std::exit(1);                                                                          \
        }                                                                                          \
    } while (0)

namespace {
using Complex = std::complex<double>;
constexpr double tau = 6.283185307179586;
constexpr float guard = -1234.25f;

Complex forward(const std::vector<float>& data, int rows, int cols, int u, int v) {
    Complex sum{};
    for (int r = 0; r < rows; ++r)
        for (int c = 0; c < cols; ++c)
            sum += double(data[r * cols + c]) *
                   std::polar(1.0, -tau * (double(r * u) / rows + double(c * v) / cols));
    return sum;
}

double inverse(const std::vector<hipfftComplex>& half, int rows, int cols, int r, int c) {
    Complex sum{};
    int bins = cols / 2 + 1;
    for (int u = 0; u < rows; ++u)
        for (int v = 0; v < cols; ++v) {
            const bool missing = v >= bins;
            const auto z =
                missing ? half[((rows - u) % rows) * bins + cols - v] : half[u * bins + v];
            const Complex full{z.x, missing ? -z.y : z.y};
            sum += full * std::polar(1.0, tau * (double(r * u) / rows + double(c * v) / cols));
        }
    CHECK(std::abs(sum.imag()) < 1e-8);
    return sum.real();
}

void check(int rows, int cols, bool inplace, hipStream_t stream) {
    const int bins = cols / 2 + 1;
    const int size = rows * cols;
    const int stride = inplace ? 2 * bins : cols;
    const int samples = stride * rows;
    const int stored = rows * bins;
    float* allocation{};
    CHECK(hipMallocManaged(&allocation, (samples + 4) * sizeof(float)) == hipSuccess);
    std::fill_n(allocation, samples + 4, guard);
    float* real = allocation + 2;
    hipfftComplex* freq = reinterpret_cast<hipfftComplex*>(real);
    if (!inplace) {
        CHECK(hipMallocManaged(&freq, (stored + 2) * sizeof(hipfftComplex)) == hipSuccess);
        std::fill_n(freq, stored + 2, hipfftComplex{guard, guard});
        ++freq;
    }
    hipfftHandle f{};
    cufftHandle b{};
    CHECK(hipfftPlan2d(&f, rows, cols, HIPFFT_R2C) == HIPFFT_SUCCESS);
    CHECK(cufftPlan2d(&b, rows, cols, CUFFT_C2R) == CUFFT_SUCCESS);
    CHECK(hipfftSetStream(f, stream) == HIPFFT_SUCCESS);
    CHECK(cufftSetStream(b, stream) == CUFFT_SUCCESS);
    CHECK(hipfftExecR2C(f, real, freq + 2) == HIPFFT_INVALID_VALUE);
    // With in-place padding a shifted one-element output can fit in
    // the suffix guard. Only compact output has exactly two spare floats.
    if (!inplace)
        CHECK(hipfftExecC2R(b, freq, real + 3) == HIPFFT_INVALID_VALUE);
    CHECK(hipfftExecR2C(b, real, freq) == HIPFFT_INVALID_PLAN);
    if (inplace)
        CHECK(hipfftExecC2R(b, freq, real + 1) == HIPFFT_INVALID_VALUE);
    std::vector<float> input(size);
    for (int i = 0; i < size; ++i)
        input[i] = float(std::sin(0.3 * i) + 0.35 * std::cos(0.11 * i * i) + 0.1 * (i % 7));
    auto load = [&](float scale) {
        for (int r = 0; r < rows; ++r)
            for (int c = 0; c < cols; ++c)
                real[r * stride + c] = scale * input[r * cols + c];
    };
    load(1);
    CHECK(hipfftExecR2C(f, real, freq) == HIPFFT_SUCCESS);
    CHECK(hipStreamSynchronize(stream) == hipSuccess);
    if (!inplace)
        CHECK(std::equal(input.begin(), input.end(), real));
    for (int u = 0; u < rows; ++u)
        for (int v = 0; v < bins; ++v) {
            const auto expected = forward(input, rows, cols, u, v);
            const auto z = freq[u * bins + v];
            CHECK(std::abs(expected - Complex(z.x, z.y)) <=
                  3e-5 * (std::sqrt(size) + std::abs(expected)));
        }

    // Build an unrelated valid half-spectrum. Only the boundary columns
    // have conjugate constraints within the stored half. Their imaginary
    // components generally do not vanish away from rows 0 and rows/2.
    std::vector<hipfftComplex> spectrum(stored);
    for (int u = 0; u < rows; ++u)
        for (int v = 0; v < bins; ++v) {
            const int opposite = (rows - u) % rows;
            const bool edge = v == 0 || v == cols / 2;
            if (edge && u > opposite) {
                const auto z = spectrum[opposite * bins + v];
                spectrum[u * bins + v] = {z.x, -z.y};
            } else {
                spectrum[u * bins + v] = {
                    float(std::cos(0.31 * u + 0.27 * v)),
                    edge && u == opposite ? 0.0f : float(std::sin(0.43 * u - 0.21 * v + 0.4))};
            }
        }
    std::copy(spectrum.begin(), spectrum.end(), freq);
    CHECK(cufftExecC2R(b, freq, real) == CUFFT_SUCCESS);
    CHECK(hipStreamSynchronize(stream) == hipSuccess);
    if (!inplace)
        for (int i = 0; i < stored; ++i)
            CHECK(freq[i].x == spectrum[i].x && freq[i].y == spectrum[i].y);
    for (int r = 0; r < rows; ++r)
        for (int c = 0; c < cols; ++c) {
            double expected = inverse(spectrum, rows, cols, r, c);
            CHECK(std::abs(expected - real[r * stride + c]) <=
                  4e-5 * (std::sqrt(size) + std::abs(expected)));
        }

    hipGraph_t graph{};
    hipGraphExec_t exec{};
    CHECK(hipStreamBeginCapture(stream, hipStreamCaptureModeGlobal) == hipSuccess);
    CHECK(hipfftExecR2C(f, real, freq) == HIPFFT_SUCCESS);
    CHECK(hipfftExecC2R(b, freq, real) == HIPFFT_SUCCESS);
    CHECK(hipStreamEndCapture(stream, &graph) == hipSuccess);
    CHECK(hipGraphInstantiate(&exec, graph, nullptr, nullptr, 0) == hipSuccess);
    CHECK(hipGraphDestroy(graph) == hipSuccess);
    CHECK(hipfftDestroy(f) == HIPFFT_SUCCESS);
    CHECK(cufftDestroy(b) == CUFFT_SUCCESS);
    for (float scale : {1.0f, -0.5f}) {
        load(scale);
        CHECK(hipGraphLaunch(exec, stream) == hipSuccess);
        CHECK(hipStreamSynchronize(stream) == hipSuccess);
        for (int r = 0; r < rows; ++r)
            for (int c = 0; c < cols; ++c)
                CHECK(std::abs(real[r * stride + c] / size - scale * input[r * cols + c]) < 4e-5f);
        CHECK(real[-2] == guard && real[-1] == guard && real[samples] == guard &&
              real[samples + 1] == guard);
        if (!inplace)
            CHECK(freq[-1].x == guard && freq[-1].y == guard && freq[stored].x == guard &&
                  freq[stored].y == guard);
    }
    CHECK(hipGraphExecDestroy(exec) == hipSuccess);
    if (!inplace)
        CHECK(hipFree(freq - 1) == hipSuccess);
    CHECK(hipFree(allocation) == hipSuccess);
}
} // namespace

int main() {
    hipfftHandle invalid{};
    CHECK(hipfftPlan2d(&invalid, 0, 8, HIPFFT_R2C) == HIPFFT_INVALID_SIZE);
    CHECK(hipfftPlan2d(&invalid, 8, 3, HIPFFT_C2R) == HIPFFT_INVALID_SIZE);
    CHECK(hipfftPlan2d(&invalid, 1 << 20, 1 << 12, HIPFFT_C2R) == HIPFFT_INVALID_SIZE);
    int dims[] = {8, 16};
    CHECK(hipfftPlanMany(&invalid, 4, dims, nullptr, 1, 0, nullptr, 1, 0, HIPFFT_R2C, 2)
          == HIPFFT_NOT_SUPPORTED);
    CHECK(hipfftPlanMany(&invalid, 2, dims, dims, 1, 0, nullptr, 1, 0, HIPFFT_R2C, 2)
          == HIPFFT_NOT_SUPPORTED);
    CHECK(hipfftPlanMany(&invalid, 2, dims, nullptr, 1, 128, nullptr, 1, 71, HIPFFT_R2C, 2)
          == HIPFFT_NOT_SUPPORTED);
    CHECK(hipfftPlanMany(&invalid, 2, dims, nullptr, 1, 0, nullptr, 1, 0, HIPFFT_C2R, 1 << 25)
          == HIPFFT_INVALID_SIZE);
    CHECK(cufftPlanMany(&invalid, 1, dims, nullptr, 1, 8, nullptr, 1, 8, CUFFT_C2C, 3)
          == CUFFT_SUCCESS);
    CHECK(cufftDestroy(invalid) == CUFFT_SUCCESS);
    hipStream_t stream{};
    CHECK(hipStreamCreate(&stream) == hipSuccess);
    for (const auto& [rows, cols] : std::vector<std::pair<int, int>>{
             {1, 1}, {1, 8}, {8, 1}, {2, 2}, {16, 2}, {4, 8}, {8, 4}, {8, 16}, {32, 16}})
        for (bool inplace : {false, true})
            check(rows, cols, inplace, stream);
    CHECK(hipStreamDestroy(stream) == hipSuccess);
    std::puts("2D real FFTs matched independent CPU DFTs and replayed captured round trips");
}
