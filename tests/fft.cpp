#include <hipfft/hipfft.h>

#include <cmath>
#include <complex>
#include <cstdio>
#include <cstdlib>
#include <vector>

#define EXPECT(call, expected)                                                                     \
    do {                                                                                           \
        auto error = (call);                                                                       \
        if (error != (expected)) {                                                                 \
            std::fprintf(stderr, "%s returned %d, expected %d\n", #call, int(error),               \
                         int(expected));                                                           \
            std::exit(1);                                                                          \
        }                                                                                          \
    } while (0)

// Double-precision direct summation is independent of the GPU's bit reversal,
// decomposition and angle generation.
std::complex<double> dft(const hipfftComplex* input, int n, int k, int direction) {
    std::complex<double> sum{};
    const double angle = direction * 2.0 * std::acos(-1.0) * k / n;
    for (int j = 0; j < n; ++j)
        sum += std::complex<double>(input[j].x, input[j].y) * std::polar(1.0, angle * j);
    return sum;
}

std::complex<double> dft2d(const hipfftComplex* input, int rows, int cols, int index,
                           int direction) {
    std::complex<double> sum{};
    const int u = index / cols;
    const int v = index % cols;
    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            const double cycles = double(u * r) / rows + double(v * c) / cols;
            const auto value = input[r * cols + c];
            sum += std::complex<double>(value.x, value.y) *
                   std::polar(1.0, direction * 2.0 * std::acos(-1.0) * cycles);
        }
    }
    return sum;
}

void check(int n, int batch, bool inplace, hipStream_t stream, bool matrix = false) {
    hipfftHandle plan{};
    if (matrix)
        EXPECT(hipfftPlan2d(&plan, batch, n, HIPFFT_C2C), HIPFFT_SUCCESS);
    else
        EXPECT(hipfftPlan1d(&plan, n, HIPFFT_C2C, batch), HIPFFT_SUCCESS);
    EXPECT(hipfftSetStream(plan, stream), HIPFFT_SUCCESS);
    const int count = n * batch;
    const hipfftComplex sentinel{-99.0f, 111.0f};
    std::vector<hipfftComplex> source(2 * count + 3, sentinel);
    for (int i = 0; i < count; ++i)
        source[i + 1] = {float(std::sin(i * 0.91) + 0.25), float(std::cos(i * 0.07) - 0.5)};
    const size_t bytes = source.size() * sizeof(hipfftComplex);
    hipfftComplex* storage{};
    EXPECT(hipMalloc(&storage, bytes), hipSuccess);
    auto* input = storage + 1;
    const int start = inplace ? 1 : count + 2;
    auto* output = storage + start;

    EXPECT(hipfftExecC2C(plan, input, output, 0), HIPFFT_INVALID_VALUE);
    EXPECT(hipfftExecC2C(plan, input, storage + count + 4, HIPFFT_FORWARD), HIPFFT_INVALID_VALUE);
    if (count > 1)
        EXPECT(hipfftExecC2C(plan, input, input + 1, HIPFFT_FORWARD), HIPFFT_INVALID_VALUE);
    for (int direction : {HIPFFT_FORWARD, HIPFFT_BACKWARD}) {
        EXPECT(hipMemcpy(storage, source.data(), bytes, hipMemcpyHostToDevice), hipSuccess);
        EXPECT(hipfftExecC2C(plan, input, output, direction), HIPFFT_SUCCESS);
        EXPECT(hipStreamSynchronize(stream), hipSuccess);
        auto actual = source;
        EXPECT(hipMemcpy(actual.data(), storage, bytes, hipMemcpyDeviceToHost), hipSuccess);
        for (int i = 0; i < int(actual.size()); ++i) {
            if (i < start || i >= start + count) {
                if (actual[i].x != source[i].x || actual[i].y != source[i].y) {
                    std::fprintf(stderr, "FFT changed guard or source at %d\n", i);
                    std::exit(1);
                }
                continue;
            }
            const int index = i - start;
            auto expected = matrix
                                ? dft2d(source.data() + 1, batch, n, index, direction)
                                : dft(source.data() + 1 + index / n * n, n, index % n, direction);
            std::complex<double> got{actual[i].x, actual[i].y};
            if (!(std::abs(got - expected) <=
                  2e-5 * (std::sqrt(matrix ? count : n) + std::abs(expected)))) {
                std::fprintf(stderr,
                             "FFT n=%d batch=%d direction=%d in-place=%d index=%d: "
                             "got (%g,%g), expected (%g,%g)\n",
                             n, batch, direction, inplace, index, got.real(), got.imag(),
                             expected.real(), expected.imag());
                std::exit(1);
            }
        }
    }
    EXPECT(hipfftDestroy(plan), HIPFFT_SUCCESS);
    EXPECT(hipFree(storage), hipSuccess);
}

// Two queued transforms on separate allocations also exercise plan lifetime.
// The inverse is intentionally unnormalized.
void round_trip(hipStream_t stream) {
    constexpr int n = 1024;
    constexpr size_t bytes = n * sizeof(hipfftComplex);
    hipfftHandle plan{};
    hipfftComplex *input{}, *spectrum{};
    std::vector<hipfftComplex> data(n);
    data[29] = {1.0f, -0.5f};
    EXPECT(hipMalloc(&input, bytes), hipSuccess);
    EXPECT(hipMalloc(&spectrum, bytes), hipSuccess);
    EXPECT(hipMemcpy(input, data.data(), bytes, hipMemcpyHostToDevice), hipSuccess);
    EXPECT(hipfftPlan1d(&plan, n, HIPFFT_C2C, 1), HIPFFT_SUCCESS);
    EXPECT(hipfftSetStream(plan, stream), HIPFFT_SUCCESS);
    EXPECT(hipfftExecC2C(plan, input, spectrum, HIPFFT_FORWARD), HIPFFT_SUCCESS);
    EXPECT(hipfftExecC2C(plan, spectrum, input, HIPFFT_BACKWARD), HIPFFT_SUCCESS);
    EXPECT(hipfftDestroy(plan), HIPFFT_SUCCESS);
    EXPECT(hipStreamSynchronize(stream), hipSuccess);
    EXPECT(hipMemcpy(data.data(), input, bytes, hipMemcpyDeviceToHost), hipSuccess);
    for (int i = 0; i < n; ++i) {
        const float scale = i == 29 ? float(n) : 0.0f;
        if (!(std::hypot(data[i].x - scale, data[i].y + 0.5f * scale) < 0.01f)) {
            std::fprintf(stderr, "FFT round trip failed at %d: (%g,%g)\n", i, data[i].x, data[i].y);
            std::exit(1);
        }
    }
    EXPECT(hipFree(input), hipSuccess);
    EXPECT(hipFree(spectrum), hipSuccess);
}

int main() {
    hipfftHandle plan{};
    EXPECT(hipfftPlan1d(nullptr, 2, HIPFFT_C2C, 1), HIPFFT_INVALID_VALUE);
    EXPECT(hipfftPlan1d(&plan, 0, HIPFFT_C2C, 1), HIPFFT_INVALID_SIZE);
    EXPECT(hipfftPlan1d(&plan, -3, HIPFFT_C2C, 1), HIPFFT_INVALID_SIZE);
    EXPECT(hipfftPlan1d(&plan, 4, HIPFFT_C2C, 0), HIPFFT_INVALID_SIZE);
    EXPECT(hipfftPlan1d(&plan, 1 << 30, HIPFFT_C2C, 2), HIPFFT_INVALID_SIZE);
    EXPECT(hipfftPlan2d(&plan, 0, 4, HIPFFT_C2C), HIPFFT_INVALID_SIZE);
    EXPECT(hipfftPlan2d(&plan, 4, 0, HIPFFT_C2C), HIPFFT_INVALID_SIZE);
    EXPECT(hipfftPlan2d(&plan, 1 << 20, 1 << 12, HIPFFT_C2C), HIPFFT_INVALID_SIZE);
    EXPECT(hipfftDestroy(nullptr), HIPFFT_INVALID_PLAN);

    hipStream_t stream{};
    EXPECT(hipStreamCreate(&stream), hipSuccess);
    for (int n : {1, 2, 8, 64, 512}) {
        check(n, 3, true, stream);
        check(n, 2, false, nullptr);
    }
    check(8, 4, true, stream, true);
    check(4, 8, false, nullptr, true);
    check(16, 32, false, stream, true);
    check(1, 8, true, stream, true);
    check(8, 1, false, stream, true);
    round_trip(stream);
    EXPECT(hipStreamDestroy(stream), hipSuccess);
    std::puts("hipFFT forward and inverse matched the CPU DFT");
}
