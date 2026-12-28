#include <hipfft/hipfft.h>
#include <rocfft/rocfft.h>

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <numeric>
#include <vector>

#define CHECK(expr)                                                                                \
    do {                                                                                           \
        if (!(expr)) {                                                                             \
            std::fprintf(stderr, "line %d: %s failed\n", __LINE__, #expr);                         \
            std::exit(1);                                                                          \
        }                                                                                          \
    } while (false)

namespace {
using Complex = std::complex<double>;
using Shape = std::vector<int>;
constexpr int batch = 3;

int volume(const Shape& dims) {
    return std::accumulate(dims.begin(), dims.end(), 1, std::multiplies<int>());
}

// Direct FP64 summation on each axis. Only the N distinct roots of unity
// are tabulated, so even the largest batched cases can check every bin.
std::vector<Complex> dft(std::vector<Complex> data, const Shape& dims, int direction) {
    int stride = 1;
    for (auto it = dims.rbegin(); it != dims.rend(); ++it) {
        int n = *it;
        std::vector<Complex> roots(n), line(n);
        for (int k = 0; k < n; ++k)
            roots[k] = std::polar(1.0, direction * 2.0 * std::acos(-1.0) * k / n);
        for (int start = 0; start < int(data.size()); start += n * stride) {
            for (int col = 0; col < stride; ++col) {
                for (int j = 0; j < n; ++j)
                    line[j] = data[start + col + j * stride];
                for (int k = 0; k < n; ++k) {
                    Complex sum{};
                    for (int j = 0; j < n; ++j)
                        sum += line[j] * roots[j * k % n];
                    data[start + col + k * stride] = sum;
                }
            }
        }
        stride *= n;
    }
    return data;
}

void near(Complex got, Complex expected, const Shape& dims, int i) {
    if (!(std::abs(got - expected) <= 2e-5 * (std::sqrt(volume(dims)) + std::abs(expected)))) {
        for (int n : dims)
            std::fprintf(stderr, "%d ", n);
        std::fprintf(stderr, "index %d got (%g,%g) expected (%g,%g)\n", i, got.real(), got.imag(),
                     expected.real(), expected.imag());
        std::exit(1);
    }
}

hipfftHandle makePlan(Shape dims, hipfftType type, hipStream_t stream) {
    hipfftHandle plan{};
    CHECK(hipfftPlanMany(&plan, int(dims.size()), dims.data(), nullptr, 1, 0, nullptr, 1, 0, type,
                         batch) == HIPFFT_SUCCESS);
    CHECK(hipfftSetStream(plan, stream) == HIPFFT_SUCCESS);
    return plan;
}

void complexCase(const Shape& dims, hipStream_t stream) {
    const int count = batch * volume(dims);
    hipfftComplex* storage{};
    CHECK(!hipMallocManaged(&storage, (2 * count + 3) * sizeof(*storage)));
    auto* input = storage + 1;
    auto plan = makePlan(dims, HIPFFT_C2C, stream);
    std::vector<Complex> source(count);
    for (int i = 0; i < count; ++i)
        source[i] = {float(std::sin(0.91 * i) + 0.25), float(std::cos(0.07 * i) - 0.5)};
    for (int direction : {HIPFFT_FORWARD, HIPFFT_BACKWARD}) {
        auto expected = dft(source, dims, direction);
        for (bool inplace : {false, true}) {
            auto* output = inplace ? input : input + count + 1;
            std::fill_n(storage, 2 * count + 3, hipfftComplex{31.f, -37.f});
            for (int i = 0; i < count; ++i)
                input[i] = {float(source[i].real()), float(source[i].imag())};
            CHECK(!hipfftExecC2C(plan, input, output, direction));
            CHECK(!hipStreamSynchronize(stream));
            for (int i = 0; i < count; ++i) {
                near({output[i].x, output[i].y}, expected[i], dims, i);
                if (!inplace)
                    CHECK(input[i].x == source[i].real() && input[i].y == source[i].imag());
            }
            CHECK(storage[0].y == -37 && input[count].x == 31 && output[count].x == 31);
        }
    }
    CHECK(!hipfftDestroy(plan));
    CHECK(!hipFree(storage));
}

void realCase(const Shape& dims, hipStream_t stream) {
    const int n = dims.back(), bins = n / 2 + 1;
    const int count = batch * volume(dims), lines = count / n;
    auto forward = makePlan(dims, HIPFFT_R2C, stream);
    auto inverse = makePlan(dims, HIPFFT_C2R, stream);
    std::vector<Complex> source(count);
    for (int i = 0; i < count; ++i)
        source[i] = float(std::sin(0.17 * i) + 0.25);
    auto expected = dft(source, dims, HIPFFT_FORWARD);
    for (bool inplace : {false, true}) {
        int pitch = inplace ? 2 * bins : n;
        float* data{};
        CHECK(!hipMallocManaged(&data, lines * pitch * sizeof(float)));
        auto* freq = reinterpret_cast<hipfftComplex*>(data);
        if (!inplace)
            CHECK(!hipMallocManaged(&freq, lines * bins * sizeof(*freq)));
        for (int i = 0; i < count; ++i)
            data[i / n * pitch + i % n] = float(source[i].real());
        CHECK(!hipfftExecR2C(forward, data, freq));
        CHECK(!hipStreamSynchronize(stream));
        for (int i = 0; i < lines * bins; ++i) {
            auto ref = expected[i / bins * n + i % bins];
            near({freq[i].x, freq[i].y}, ref, dims, i);
            // Feed the independent reference to the inverse.
            freq[i] = {float(ref.real()), float(ref.imag())};
        }
        CHECK(!hipfftExecC2R(inverse, freq, data));
        CHECK(!hipStreamSynchronize(stream));
        for (int i = 0; i < count; ++i) {
            double value = data[i / n * pitch + i % n] / double(volume(dims));
            CHECK(std::abs(value - source[i].real()) < 4e-5);
        }
        if (!inplace)
            CHECK(!hipFree(freq));
        CHECK(!hipFree(data));
    }
    CHECK(!hipfftDestroy(forward));
    CHECK(!hipfftDestroy(inverse));
}

// Exercise fastest-axis-first rocFFT ordering, two distinct workspaces in
// one graph, and odd in-place padding on an otherwise strided volume.
void captureRealVolume(hipStream_t stream) {
    constexpr int n = 11, pitch = 2 * (n / 2 + 1), rows = 9, depth = 7;
    constexpr int lines = rows * depth * batch;
    const size_t lengths[] = {n, rows, depth};
    float* samples{};
    CHECK(!hipMallocManaged(&samples, pitch * lines * sizeof(float)));
    void* buffers[] = {samples};
    rocfft_execution_info info{};
    CHECK(!rocfft_execution_info_create(&info));
    CHECK(!rocfft_execution_info_set_stream(info, stream));
    rocfft_plan forward{}, inverse{};
    CHECK(!rocfft_plan_create(&forward, rocfft_placement_inplace,
                              rocfft_transform_type_real_forward, rocfft_precision_single, 3,
                              lengths, batch, nullptr));
    CHECK(!rocfft_plan_create(&inverse, rocfft_placement_inplace,
                              rocfft_transform_type_real_inverse, rocfft_precision_single, 3,
                              lengths, batch, nullptr));
    hipGraph_t graph{};
    CHECK(!hipStreamBeginCapture(stream, hipStreamCaptureModeGlobal));
    CHECK(!rocfft_execute(forward, buffers, nullptr, info));
    CHECK(!rocfft_execute(inverse, buffers, nullptr, info));
    CHECK(!hipStreamEndCapture(stream, &graph));
    CHECK(!rocfft_plan_destroy(forward));
    CHECK(!rocfft_plan_destroy(inverse));
    CHECK(!rocfft_execution_info_destroy(info));
    hipGraphExec_t exec{};
    CHECK(!hipGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
    CHECK(!hipGraphDestroy(graph));
    for (int pass = 1; pass <= 2; ++pass) {
        for (int i = 0; i < lines * pitch; ++i)
            samples[i] = float(std::sin(0.07 * pass * i));
        CHECK(!hipGraphLaunch(exec, stream));
        CHECK(!hipStreamSynchronize(stream));
        for (int i = 0; i < lines * pitch; ++i) {
            if (i % pitch == n)
                continue;
            double result = samples[i] / double(n * rows * depth);
            CHECK(std::abs(result - std::sin(0.07 * pass * i)) < 4e-5);
        }
    }
    CHECK(!hipGraphExecDestroy(exec));
    CHECK(!hipFree(samples));
}

void capture(int n, bool roc, hipStream_t stream) {
    hipfftComplex *x{}, *y{};
    CHECK(!hipMallocManaged(&x, n * batch * sizeof(*x)));
    CHECK(!hipMallocManaged(&y, n * batch * sizeof(*y)));
    hipGraph_t graph{};
    if (roc) {
        rocfft_plan plan{};
        rocfft_execution_info info{};
        size_t length = n;
        CHECK(!rocfft_plan_create(&plan, rocfft_placement_notinplace,
                                  rocfft_transform_type_complex_forward, rocfft_precision_single, 1,
                                  &length, batch, nullptr));
        CHECK(!rocfft_execution_info_create(&info));
        CHECK(!rocfft_execution_info_set_stream(info, stream));
        void* input[] = {x};
        void* output[] = {y};
        CHECK(!hipStreamBeginCapture(stream, hipStreamCaptureModeGlobal));
        CHECK(!rocfft_execute(plan, input, output, info));
        CHECK(!hipStreamEndCapture(stream, &graph));
        CHECK(!rocfft_plan_destroy(plan));
        CHECK(!rocfft_execution_info_destroy(info));
    } else {
        auto plan = makePlan({n}, HIPFFT_C2C, stream);
        CHECK(!hipStreamBeginCapture(stream, hipStreamCaptureModeGlobal));
        CHECK(!hipfftExecC2C(plan, x, y, HIPFFT_FORWARD));
        CHECK(!hipStreamEndCapture(stream, &graph));
        CHECK(!hipfftDestroy(plan));
    }
    size_t nodes{};
    CHECK(!hipGraphGetNodes(graph, nullptr, &nodes));
    if (n == 384 || n == 768 || n == 1000)
        CHECK(nodes == 1);
    hipGraphExec_t exec{};
    CHECK(!hipGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
    CHECK(!hipGraphDestroy(graph));
    for (int pass = 1; pass <= 3; ++pass) {
        std::fill_n(x, n * batch, hipfftComplex{});
        for (int b = 0; b < batch; ++b)
            x[b * n + pass + b] = {float(pass), float(-b)};
        CHECK(!hipGraphLaunch(exec, stream));
        CHECK(!hipStreamSynchronize(stream));
        for (int i = 0; i < batch * n; ++i) {
            int b = i / n;
            auto expected =
                Complex(pass, -b) * std::polar(1., -2. * std::acos(-1.) * (i % n) * (pass + b) / n);
            near({y[i].x, y[i].y}, expected, {n}, i);
        }
    }
    CHECK(!hipGraphExecDestroy(exec));
    CHECK(!hipFree(x));
    CHECK(!hipFree(y));
}
} // namespace

int main() {
    hipfftHandle invalid{};
    CHECK(hipfftPlan1d(&invalid, 7, HIPFFT_C2C, 1 << 28) == HIPFFT_INVALID_SIZE);
    CHECK(hipfftPlan1d(&invalid, (1 << 30) + 1, HIPFFT_C2C, 1) == HIPFFT_INVALID_SIZE);
    hipStream_t stream{};
    CHECK(!hipStreamCreate(&stream));
    for (int n : {1,  3,  5,  6,   7,   9,   10,  11,  12,  15,   24,   30,  48,
                  63, 80, 96, 100, 127, 192, 384, 500, 768, 1000, 1009, 1080})
        complexCase({n}, stream);
    for (auto dims :
         {Shape{63, 80}, Shape{100, 75}, Shape{15, 24}, Shape{7, 9, 11}, Shape{7, 7, 7}})
        complexCase(dims, stream);
    for (int n : {3, 7, 12, 14, 60, 100, 1000})
        realCase({n}, stream);
    for (auto dims :
         {Shape{7, 12}, Shape{15, 14}, Shape{13, 7, 14}, Shape{7, 9, 11}, Shape{7, 3, 1}})
        realCase(dims, stream);
    CHECK(!rocfft_setup());
    for (int n : {384, 768, 1000, 127, 1009})
        for (bool roc : {false, true})
            capture(n, roc, stream);
    captureRealVolume(stream);
    CHECK(!rocfft_cleanup());
    CHECK(!hipStreamDestroy(stream));
    std::puts("General-size hipFFT and rocFFT DFT, placement, batching and graph checks passed");
}
