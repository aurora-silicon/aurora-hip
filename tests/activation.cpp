// Check activation gradients by numerically differentiating a CPU reference.
// Nonsmooth thresholds use the explicit subgradient conventions instead.
#include <hip/hip_runtime.h>
#include <miopen/miopen.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <vector>

#define CHECK(expr) do { if (!(expr)) { \
    std::fprintf(stderr, "line %d: %s failed\n", __LINE__, #expr); std::exit(1); \
} } while (false)
#define OK(call) CHECK((call) == miopenStatusSuccess)
#define HIP(call) CHECK((call) == hipSuccess)

namespace {
constexpr int count = 2 * 3 * 5 * 7;
using Values = std::vector<float>;

struct Buffer {
    float* base{};
    static constexpr size_t bytes = (count + 2) * sizeof(float);
    Buffer() { HIP(hipMalloc(&base, bytes)); }
    void write(const Values& values) { HIP(hipMemcpy(base, values.data(), bytes, hipMemcpyHostToDevice)); }
    float* ptr() { return base + 1; }
    void check(const Values& expected, miopenActivationMode_t mode) {
        Values actual(count + 2);
        HIP(hipMemcpy(actual.data(), base, bytes, hipMemcpyDeviceToHost));
        for (int i = 0; i <= count + 1; ++i) {
            float tolerance = i == 0 || i == count + 1 ? 0.f : 3e-6f * (1 + std::abs(expected[i]));
            if (!(std::abs(actual[i] - expected[i]) <= tolerance)) {
                std::fprintf(stderr, "mode %d, index %d expected %.9g got %.9g\n",
                             int(mode), i, expected[i], actual[i]);
                std::exit(1);
            }
        }
    }
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;
    ~Buffer() { HIP(hipFree(base)); }
};

struct Case {
    miopenActivationMode_t mode;
    double a = 0, b = 0;

    double forward(double x) const {
        switch (mode) {
        case miopenActivationPASTHRU: return x;
        case miopenActivationLOGISTIC: return 1 / (1 + std::exp(-x));
        case miopenActivationTANH: return b * std::tanh(a * x);
        case miopenActivationRELU: return std::max(x, 0.0);
        case miopenActivationSOFTRELU: return x > 40 ? x : std::log1p(std::exp(x));
        case miopenActivationABS: return std::abs(x);
        case miopenActivationCLIPPEDRELU: return std::clamp(x, 0.0, a);
        case miopenActivationLEAKYRELU: return x > 0 ? x : x * a;
        case miopenActivationELU: return x > 0 ? x : std::expm1(x) * a;
        case miopenActivationCLAMP: return std::clamp(x, a, b);
#ifdef AURORA_MIOPEN_GATED_ACTIVATIONS
        case auroraActivationSiLU: return x / (1 + std::exp(-x));
        case auroraActivationGELU: return .5 * x * std::erfc(-x / std::sqrt(2.));
        case auroraActivationGELUTanh:
            return .5 * x * (1 + std::tanh(.7978845608028654 * x * (1 + .044715 * x * x)));
#endif
        default: std::abort();
        }
    }
    double slope(double x) const {
        if (x == 0 && (mode == miopenActivationRELU || mode == miopenActivationABS)) return 0;
        if (x == 0 && (mode == miopenActivationLEAKYRELU || mode == miopenActivationELU)) return a;
        if (mode == miopenActivationCLIPPEDRELU && (x == 0 || x == a)) return 0;
        if (mode == miopenActivationCLAMP && (x == a || x == b)) return 0;
        constexpr double h = 1e-7;
        return (forward(x + h) - forward(x - h)) / (2 * h);
    }
};

void run(miopenHandle_t handle, hipStream_t stream, miopenTensorDescriptor_t d,
         miopenTensorDescriptor_t other, Case test) {
    miopenActivationDescriptor_t act{};
    OK(miopenCreateActivationDescriptor(&act));
    miopenActivationMode_t mode;
    double a, b, gamma;
    CHECK(miopenGetActivationDescriptor(act, &mode, &a, &b, &gamma) == miopenStatusNotInitialized);
    OK(miopenSetActivationDescriptor(act, test.mode, test.a, test.b, 3.125));
    CHECK(miopenSetActivationDescriptor(act, miopenActivationCLAMP, 2, -1, 0) == miopenStatusBadParm);
    CHECK(miopenSetActivationDescriptor(act, miopenActivationPOWER, 1, 2, 3) == miopenStatusNotImplemented);
    OK(miopenGetActivationDescriptor(act, &mode, &a, &b, &gamma));
    CHECK(mode == test.mode && a == test.a && b == test.b && gamma == 3.125);

    Values x(count + 2, 41), y(count + 2, 42), dy(count + 2, 43), dx(count + 2, 44);
    const float points[] = {-1000, -18, -8, -1.5f, -0.001f, -0.00001f, 0, 0.00001f, 0.001f,
                            0.25f, 1.5f, 2, 8, 18, 1000};
    for (int i = 1; i <= count; ++i) {
        x[i] = i <= int(sizeof(points) / sizeof(float)) ? points[i - 1] : (i % 121 - 60) / 8.f;
        dy[i] = (i * 13 % 29 - 14) / 8.f;
        y[i] = dx[i] = std::numeric_limits<float>::quiet_NaN();
    }
    Buffer input, output, upstream, grad;
    input.write(x);
    output.write(y);
    upstream.write(dy);
    grad.write(dx);

    const float one = 1, zero = 0;
    hipGraph_t graph{};
    hipGraphExec_t exec{};
    HIP(hipStreamBeginCapture(stream, hipStreamCaptureModeGlobal));
    OK(miopenActivationForward(handle, act, &one, d, input.ptr(), &zero, d, output.ptr()));
    OK(miopenActivationBackward(handle, act, &one, d, output.ptr(), d, upstream.ptr(), d, input.ptr(),
                                &zero, d, grad.ptr()));
    HIP(hipStreamEndCapture(stream, &graph));
    HIP(hipGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
    HIP(hipGraphDestroy(graph));
    // Captured arguments must be independent of descriptor state at replay.
    OK(miopenSetActivationDescriptor(act, miopenActivationLEAKYRELU, 0.625, 0, 0));
    HIP(hipGraphLaunch(exec, stream));
    HIP(hipGraphExecDestroy(exec));
    HIP(hipStreamSynchronize(stream));
    for (int i = 1; i <= count; ++i) {
        y[i] = float(test.forward(x[i]));
        dx[i] = float(test.slope(x[i]) * dy[i]);
    }
    output.check(y, mode);
    grad.check(dx, mode);
    input.check(x, mode);
    upstream.check(dy, mode);

    OK(miopenSetActivationDescriptor(act, mode, a, b, gamma));
    const float alpha = -1.25f, beta = 0.5f;
    OK(miopenActivationBackward(handle, act, &alpha, d, output.ptr(), d, upstream.ptr(), d, input.ptr(),
                                &beta, d, upstream.ptr()));
    OK(miopenActivationForward(handle, act, &alpha, d, input.ptr(), &beta, d, input.ptr()));
    HIP(hipStreamSynchronize(stream));
    for (int i = 1; i <= count; ++i) {
        x[i] = alpha * y[i] + beta * x[i];
        dy[i] = alpha * dx[i] + beta * dy[i];
    }
    input.check(x, mode);
    upstream.check(dy, mode);

    CHECK(miopenActivationForward(handle, act, &one, d, input.ptr(), &zero, d, input.ptr() + 1)
          == miopenStatusBadParm);
    CHECK(miopenActivationForward(handle, act, &one, d, input.ptr(), &zero, other, output.ptr())
          == miopenStatusBadParm);
    CHECK(miopenActivationBackward(handle, act, &one, d, output.ptr(), other, upstream.ptr(), d,
                                   input.ptr(), &zero, d, grad.ptr()) == miopenStatusBadParm);
    CHECK(miopenActivationBackward(handle, act, &one, d, output.ptr(), d, upstream.ptr(), d,
                                   input.ptr(), &zero, d, grad.ptr() + 2) == miopenStatusBadParm);
    OK(miopenDestroyActivationDescriptor(act));
}
} // namespace

int main() {
    hipStream_t stream{};
    miopenHandle_t handle{};
    miopenTensorDescriptor_t d{}, other{};
    HIP(hipStreamCreate(&stream));
    OK(miopenCreateWithStream(&handle, stream));
    OK(miopenCreateTensorDescriptor(&d));
    OK(miopenCreateTensorDescriptor(&other));
    OK(miopenSet4dTensorDescriptor(d, miopenFloat, 2, 3, 5, 7));
    OK(miopenSet4dTensorDescriptor(other, miopenFloat, 2, 3, 7, 5));
    const Case cases[] = {{miopenActivationPASTHRU}, {miopenActivationLOGISTIC},
        {miopenActivationTANH, 0.75, 1.25}, {miopenActivationTANH, 1, 0},
        {miopenActivationRELU}, {miopenActivationSOFTRELU}, {miopenActivationABS},
        {miopenActivationCLIPPEDRELU, 1.5}, {miopenActivationLEAKYRELU, 0.125},
#ifdef AURORA_MIOPEN_GATED_ACTIVATIONS
        {auroraActivationSiLU}, {auroraActivationGELU}, {auroraActivationGELUTanh},
#endif
        {miopenActivationELU, 1.5}, {miopenActivationCLAMP, -1.5, 2}};
    for (auto test : cases) run(handle, stream, d, other, test);
    OK(miopenDestroyTensorDescriptor(other));
    OK(miopenDestroyTensorDescriptor(d));
    OK(miopenDestroy(handle));
    HIP(hipStreamDestroy(stream));
    std::puts("MIOpen activations passed CPU forward, finite difference and graph checks");
}
