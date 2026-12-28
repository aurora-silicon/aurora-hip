// The CPU scatters each channel's derivative into the participating input
// channels. The GPU uses a gather so each gradient has one writer.
#include <hip/hip_runtime.h>
#include <miopen/miopen.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <vector>

#define CHECK(expr)                                                                                \
    do {                                                                                           \
        if (!(expr)) {                                                                             \
            std::fprintf(stderr, "line %d: %s failed\n", __LINE__, #expr);                         \
            std::exit(1);                                                                          \
        }                                                                                          \
    } while (false)
#define OK(call) CHECK((call) == miopenStatusSuccess)
#define HIP(call) CHECK((call) == hipSuccess)

namespace {
constexpr int batches = 2, channels = 5, plane = 3 * 7, count = batches * channels * plane;
constexpr double a = .375, b = .75, k = 1.25;
constexpr float one = 1, zero = 0;
constexpr auto bad = miopenStatusBadParm;
constexpr auto mode = miopenLRNCrossChannel;
constexpr float guard = -9876.5f;

struct Buffer {
    float* p{};
    Buffer() {
        float* base{};
        HIP(hipMallocManaged(&base, (count + 2) * sizeof(float)));
        p = base + 1;
        p[-1] = p[count] = guard;
    }
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;
    ~Buffer() {
        CHECK(p[-1] == guard && p[count] == guard);
        HIP(hipFree(p - 1));
    }
    void check(const std::vector<double>& ref) const {
        for (int i = 0; i < count; ++i) {
            if (!(std::abs(p[i] - ref[i]) <= 1.e-5 * (1 + std::abs(ref[i])))) {
                std::fprintf(stderr, "index %d expected %.10g got %.9g\n", i, ref[i], p[i]);
                std::exit(1);
            }
        }
    }
};

void run(miopenHandle_t h, hipStream_t stream, miopenTensorDescriptor_t d,
         miopenLRNDescriptor_t norm, unsigned window) {
    OK(miopenSetLRNDescriptor(norm, mode, window, a, b, k));
    miopenLRNMode_t type{};
    unsigned diameter{};
    double alpha{}, beta{}, bias{};
    OK(miopenGetLRNDescriptor(norm, &type, &diameter, &alpha, &beta, &bias));
    CHECK(type == mode && diameter == window && alpha == a && beta == b && bias == k);
    Buffer x, y, dy, dx, space, inference;
    const float fa = -.75f, fb = window == 1 ? 0.f : .25f, ba = 1.25f,
                bb = window == 1 ? 0.f : -.5f;
    hipGraph_t graph{};
    hipGraphExec_t exec{};
    HIP(hipStreamBeginCapture(stream, hipStreamCaptureModeGlobal));
    OK(miopenLRNForward(h, norm, &one, d, x.p, &zero, d, inference.p, false, nullptr));
    OK(miopenLRNForward(h, norm, &fa, d, x.p, &fb, d, y.p, true, space.p));
    OK(miopenLRNBackward(h, norm, &ba, d, y.p, d, dy.p, d, x.p, &bb, d, dx.p, space.p));
    HIP(hipStreamEndCapture(stream, &graph));
    HIP(hipGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
    HIP(hipGraphDestroy(graph));
    // Graph replay uses the original descriptor parameters.
    OK(miopenSetLRNDescriptor(norm, mode, 1, 0, 0, 2));
    const float poison = std::numeric_limits<float>::quiet_NaN();
    for (int pass = 1; pass <= 3; ++pass) {
        std::vector<double> output(count), gradient(count), raw(count);
        for (int i = 0; i < count; ++i) {
            x.p[i] = float((i * 13 + pass * 5) % 41 - 20) / 8;
            dy.p[i] = float((i * 3 + pass) % 17 - 8) / 4;
            y.p[i] = fb ? float(i % 7 - 3) / 4 : poison;
            dx.p[i] = bb ? float(i % 11 - 5) / 8 : poison;
            inference.p[i] = space.p[i] = poison;
            gradient[i] = bb ? bb * dx.p[i] : 0;
        }
        for (int n = 0; n < batches; ++n)
            for (int p = 0; p < plane; ++p) {
                auto pos = [=](int c) { return (n * channels + c) * plane + p; };
                for (int c = 0; c < channels; ++c) {
                    int i = pos(c);
                    double sum = 0;
                    for (int j = 0; j < channels; ++j)
                        if (std::abs(j - c) <= int(window / 2))
                            sum += double(x.p[pos(j)]) * x.p[pos(j)];
                    double denom = k + a * sum / window;
                    double inv = std::pow(denom, -b);
                    raw[i] = x.p[i] * inv;
                    output[i] = fa * raw[i] + (fb ? fb * y.p[i] : 0);
                    gradient[i] += ba * dy.p[i] * inv;
                    for (int j = 0; j < channels; ++j)
                        if (std::abs(j - c) <= int(window / 2))
                            gradient[pos(j)] -=
                                ba * dy.p[i] * raw[i] * 2 * b * a * x.p[pos(j)] / (window * denom);
                }
            }
        HIP(hipGraphLaunch(exec, stream));
        HIP(hipStreamSynchronize(stream));
        inference.check(raw);
        y.check(output);
        dx.check(gradient);
    }
    HIP(hipGraphExecDestroy(exec));
}
} // namespace

int main() {
    hipStream_t stream{};
    HIP(hipStreamCreate(&stream));
    miopenHandle_t h{};
    OK(miopenCreateWithStream(&h, stream));
    miopenTensorDescriptor_t d{}, wrong{};
    OK(miopenCreateTensorDescriptor(&d));
    OK(miopenCreateTensorDescriptor(&wrong));
    OK(miopenSet4dTensorDescriptor(d, miopenFloat, batches, channels, 3, 7));
    OK(miopenSet4dTensorDescriptor(wrong, miopenFloat, batches, channels, 7, 3));
    size_t bytes{};
    OK(miopenLRNGetWorkSpaceSize(d, &bytes));
    CHECK(bytes == count * sizeof(float));
    CHECK(miopenLRNGetWorkSpaceSize(d, nullptr) == bad);
    miopenLRNDescriptor_t norm{};
    OK(miopenCreateLRNDescriptor(&norm));
    Buffer x, y, dy, dx, space;
    CHECK(miopenLRNForward(h, norm, &one, d, x.p, &zero, d, y.p, false, nullptr) ==
          miopenStatusNotInitialized);
    CHECK(miopenSetLRNDescriptor(norm, miopenLRNWithinChannel, 3, a, b, k) ==
          miopenStatusNotImplemented);
    for (unsigned width : {0u, 2u, 4u})
        CHECK(miopenSetLRNDescriptor(norm, mode, width, a, b, k) == bad);
    CHECK(miopenSetLRNDescriptor(norm, mode, 3, -1, b, k) == bad);
    CHECK(miopenSetLRNDescriptor(norm, mode, 3, a, std::numeric_limits<double>::infinity(), k) ==
          bad);
    CHECK(miopenSetLRNDescriptor(norm, mode, 3, a, b, 0) == bad);
    OK(miopenSetLRNDescriptor(norm, mode, 3, a, b, k));
    CHECK(miopenLRNForward(h, norm, &one, d, x.p, &zero, wrong, y.p, false, nullptr) == bad);
    CHECK(miopenLRNForward(h, norm, &one, d, x.p, &zero, d, x.p, false, nullptr) == bad);
    for (auto scratch : {static_cast<float*>(nullptr), space.p + 2, x.p, y.p}) {
        CHECK(miopenLRNForward(h, norm, &one, d, x.p, &zero, d, y.p, true, scratch) == bad);
        CHECK(miopenLRNBackward(h, norm, &one, d, y.p, d, dy.p, d, x.p, &zero, d, dx.p, scratch) ==
              bad);
    }
    CHECK(miopenLRNBackward(h, norm, &one, d, y.p, d, dy.p, d, x.p, &zero, d, dy.p, space.p) ==
          bad);
    CHECK(miopenLRNBackward(h, norm, &one, d, y.p, wrong, dy.p, d, x.p, &zero, d, dx.p, space.p) ==
          bad);
    for (unsigned window : {1u, 3u, 9u})
        run(h, stream, d, norm, window);
    OK(miopenDestroyLRNDescriptor(norm));
    OK(miopenDestroyTensorDescriptor(d));
    OK(miopenDestroyTensorDescriptor(wrong));
    OK(miopenDestroy(h));
    HIP(hipStreamDestroy(stream));
}
