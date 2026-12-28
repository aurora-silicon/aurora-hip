// Compare the two reductions against a double-precision CPU implementation
// that forms the individual Jacobian entries for each normalization domain.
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
using Values = std::vector<float>;

struct Buffer {
    float* base{};
    size_t bytes;
    explicit Buffer(size_t count) : bytes(count * sizeof(float)) { HIP(hipMalloc(&base, bytes)); }
    void write(const Values& data) {
        CHECK(data.size() * sizeof(float) == bytes);
        HIP(hipMemcpy(base, data.data(), bytes, hipMemcpyHostToDevice));
    }
    float* ptr() { return base + 1; }
    void check(const Values& expected) {
        Values actual(expected.size());
        HIP(hipMemcpy(actual.data(), base, bytes, hipMemcpyDeviceToHost));
        for (size_t i = 0; i < actual.size(); ++i) {
            const float tolerance = (i == 0 || i + 1 == actual.size()) ? 0.f :
                                    4e-5f * (1.f + std::abs(expected[i]));
            if (!(std::abs(actual[i] - expected[i]) <= tolerance)) {
                std::fprintf(stderr, "index %zu expected %.9g got %.9g\n", i, expected[i], actual[i]);
                std::exit(1);
            }
        }
    }
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;
    ~Buffer() { HIP(hipFree(base)); }
};

void reference(const std::vector<int>& indices, bool log, const Values& x, const Values& dy,
               Values& y, Values& dx) {
    double largest = x[indices.front()];
    for (int i : indices) largest = std::max(largest, double(x[i]));
    double sum = 0;
    for (int i : indices) sum += std::exp(x[i] - largest);
    for (int i : indices) {
        const double p = std::exp(x[i] - largest) / sum;
        y[i] = float(log ? x[i] - largest - std::log(sum) : p);
        double grad = 0;
        for (int j : indices) {
            double jacobian = (i == j ? 1.0 : 0.0) - p;
            if (!log) jacobian *= std::exp(x[j] - largest) / sum;
            grad += dy[j] * jacobian;
        }
        dx[i] = float(grad);
    }
}

void run(miopenHandle_t handle, hipStream_t stream, int c, int h, int w,
         miopenSoftmaxAlgorithm_t algorithm, miopenSoftmaxMode_t mode) {
    constexpr int n = 2;
    const int count = n * c * h * w;
    miopenTensorDescriptor_t d{}, mismatch{};
    OK(miopenCreateTensorDescriptor(&d));
    OK(miopenCreateTensorDescriptor(&mismatch));
    OK(miopenSet4dTensorDescriptor(d, miopenFloat, n, c, h, w));
    OK(miopenSet4dTensorDescriptor(mismatch, miopenFloat, 1, c, h, w));

    Values x(count + 2, 45), dy(count + 2, 46), y(count + 2, 47), dx(count + 2, 48);
    Buffer input(x.size()), upstream(x.size()), output(x.size()), gradient(x.size());
    float one = 1, zero = 0;
    hipGraph_t graph{};
    hipGraphExec_t exec{};
    HIP(hipStreamBeginCapture(stream, hipStreamCaptureModeGlobal));
    OK(miopenSoftmaxForward_V2(handle, &one, d, input.ptr(), &zero, d, output.ptr(), algorithm, mode));
    OK(miopenSoftmaxBackward_V2(handle, &one, d, output.ptr(), d, upstream.ptr(), &zero, d,
                                gradient.ptr(), algorithm, mode));
    HIP(hipStreamEndCapture(stream, &graph));
    HIP(hipGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
    HIP(hipGraphDestroy(graph));
    one = 9;
    zero = -3;
    for (int pass = 0; pass < 2; ++pass) {
        for (int i = 1; i <= count; ++i) {
            x[i] = (pass ? -1000.f : 1000.f) + ((i * (pass ? 13 : 7)) % 31 - 15) / 4.f;
            if (pass && i % 11 == 0) x[i] -= 200.f;
            dy[i] = ((i * 19 + 3 * pass) % 23 - 11) / 8.f;
            y[i] = dx[i] = std::numeric_limits<float>::quiet_NaN();
        }
        input.write(x);
        output.write(y);
        upstream.write(dy);
        gradient.write(dx);
        HIP(hipGraphLaunch(exec, stream));
        HIP(hipStreamSynchronize(stream));
        const bool channel = mode == MIOPEN_SOFTMAX_MODE_CHANNEL;
        for (int batch = 0; batch < n; ++batch) {
            std::vector<std::vector<int>> groups(channel ? h * w : 1);
            for (int ch = 0; ch < c; ++ch)
                for (int row = 0; row < h; ++row)
                    for (int col = 0; col < w; ++col) {
                        const int pos = row * w + col;
                        groups[channel ? pos : 0].push_back(1 + (batch * c + ch) * h * w + pos);
                    }
            for (const auto& indices : groups)
                reference(indices, algorithm == MIOPEN_SOFTMAX_LOG, x, dy, y, dx);
        }
        output.check(y);
        gradient.check(dx);
        input.check(x);
        upstream.check(dy);
    }
    HIP(hipGraphExecDestroy(exec));

    // Exercise both coefficients with a nonzero initial destination. The
    // backward call still reads the unscaled forward result from above.
    const float a = -1.5f, b = 0.125f;
    OK(miopenSoftmaxForward_V2(handle, &a, d, input.ptr(), &b, d, input.ptr(), algorithm, mode));
    OK(miopenSoftmaxBackward_V2(handle, &a, d, output.ptr(), d, upstream.ptr(), &b, d,
                                upstream.ptr(), algorithm, mode));
    HIP(hipStreamSynchronize(stream));
    for (int i = 1; i <= count; ++i) {
        x[i] = a * y[i] + b * x[i];
        dy[i] = a * dx[i] + b * dy[i];
    }
    input.check(x);
    upstream.check(dy);
    CHECK(miopenSoftmaxForward_V2(handle, &a, d, input.ptr(), &b, mismatch, output.ptr(), algorithm,
                                  mode) == miopenStatusBadParm);
    CHECK(miopenSoftmaxForward_V2(handle, &a, d, input.ptr(), &b, d, input.ptr() + 1, algorithm,
                                  mode) == miopenStatusBadParm);
    CHECK(miopenSoftmaxBackward_V2(handle, &a, d, output.ptr(), mismatch, upstream.ptr(), &b, d,
                                   gradient.ptr(), algorithm, mode) == miopenStatusBadParm);
    CHECK(miopenSoftmaxBackward_V2(handle, &a, d, output.ptr(), d, upstream.ptr(), &b, d,
                                   gradient.ptr() + 2, algorithm, mode) == miopenStatusBadParm);
    OK(miopenDestroyTensorDescriptor(mismatch));
    OK(miopenDestroyTensorDescriptor(d));
}
} // namespace

int main() {
    hipStream_t stream{};
    miopenHandle_t handle{};
    HIP(hipStreamCreate(&stream));
    OK(miopenCreateWithStream(&handle, stream));
    for (auto mode : {MIOPEN_SOFTMAX_MODE_CHANNEL, MIOPEN_SOFTMAX_MODE_INSTANCE})
        for (auto algo : {MIOPEN_SOFTMAX_FAST, MIOPEN_SOFTMAX_ACCURATE, MIOPEN_SOFTMAX_LOG}) {
            run(handle, stream, 7, 3, 5, algo, mode);
            run(handle, stream, 131, 1, 2, algo, mode);
            run(handle, stream, 1, 1, 1, algo, mode);
        }
    OK(miopenDestroy(handle));
    HIP(hipStreamDestroy(stream));
    std::puts("MIOpen softmax forward, Jacobian and graph checks passed");
}
