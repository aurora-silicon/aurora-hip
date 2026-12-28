// Compare packed LayerNorm and all three gradients with a direct FP64 Jacobian.
#ifndef MIOPEN_BETA_API
#define MIOPEN_BETA_API 1
#endif
#include <hip/hip_runtime.h>
#include <miopen/miopen.h>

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
constexpr float guard = -217;
const float poison = std::numeric_limits<float>::quiet_NaN();

struct Buffer {
    float* base{};
    size_t size;
    explicit Buffer(size_t count) : size(count + 2) { HIP(hipMalloc(&base, size * sizeof(float))); }
    float* ptr() const { return base + 1; }
    void write(const Values& v) {
        CHECK(v.size() + 2 == size);
        Values padded(v);
        padded.insert(padded.begin(), guard);
        padded.push_back(guard);
        HIP(hipMemcpy(base, padded.data(), size * sizeof(float), hipMemcpyHostToDevice));
    }
    void check(const Values& expected, double tolerance = 3e-5) {
        Values actual(size);
        CHECK(expected.size() + 2 == size);
        HIP(hipMemcpy(actual.data(), base, size * sizeof(float), hipMemcpyDeviceToHost));
        CHECK(actual.front() == guard && actual.back() == guard);
        for (size_t i = 0; i < expected.size(); ++i) {
            if (!(std::abs(actual[i + 1] - expected[i]) <= tolerance * (1 + std::abs(expected[i])))) {
                std::fprintf(stderr, "index %zu expected %.9g, got %.9g\n", i, expected[i], actual[i + 1]);
                std::exit(1);
            }
        }
    }
    ~Buffer() { HIP(hipFree(base)); }
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;
};

void run(miopenHandle_t handle, hipStream_t stream, int axis, int w, miopenNormMode_t mode) {
    constexpr int n = 2, c = 3, h = 2;
    constexpr float eps = 0.0001f;
    const int count = n * c * h * w;
    const int width = (axis <= 0 ? n : 1) * (axis <= 1 ? c : 1) * (axis <= 2 ? h : 1) * w;
    const int rows = count / width;
    miopenTensorDescriptor_t d{}, p{}, s{};
    OK(miopenCreateTensorDescriptor(&d));
    OK(miopenCreateTensorDescriptor(&p));
    OK(miopenCreateTensorDescriptor(&s));
    OK(miopenSet4dTensorDescriptor(d, miopenFloat, n, c, h, w));
    OK(miopenSet4dTensorDescriptor(p, miopenFloat, axis <= 0 ? n : 1, axis <= 1 ? c : 1,
                                    axis <= 2 ? h : 1, w));
    OK(miopenSet4dTensorDescriptor(s, miopenFloat, axis > 0 ? n : 1, axis > 1 ? c : 1,
                                    axis > 2 ? h : 1, 1));
    Buffer x(count), y(count), dy(count), dx(count), gamma(width), bias(width);
    Buffer dw(width), db(width), mean(rows), inv(rows);
    size_t bytes = 123;
    const bool rms = mode == MIOPEN_WEIGHT_BIAS_T5 || mode == MIOPEN_ELEMENTWISE_AFFINE_T5;
    const bool learned = mode == MIOPEN_WEIGHT_BIAS || mode == MIOPEN_WEIGHT_BIAS_T5;
    if (rms) {
        OK(miopenGetT5LayerNormBackwardWorkspaceSize(handle, mode, d, d, p, s, d, p, &bytes));
        CHECK(bytes == 0);
        CHECK(miopenGetT5LayerNormBackwardWorkspaceSize(handle, mode, d, d, d, s, d, p, &bytes)
              == miopenStatusBadParm);
        CHECK(miopenT5LayerNormForward(handle, mode, d, x.ptr(), p, gamma.ptr(), eps, d,
            y.ptr(), s, y.ptr()) == miopenStatusBadParm);
        CHECK(miopenT5LayerNormBackward(handle, mode, nullptr, 0, d, dy.ptr(), d, x.ptr(), p,
            gamma.ptr(), s, inv.ptr(), d, dx.ptr(), p, gamma.ptr()) == miopenStatusBadParm);
    } else {
        OK(miopenGetLayerNormBackwardWorkspaceSize(handle, mode, d, d, p, s, s, axis, d, p, p, &bytes));
        CHECK(bytes == 0);
        CHECK(miopenGetLayerNormBackwardWorkspaceSize(handle, mode, d, d, p, s, s, 4, d, p, p, &bytes)
              == miopenStatusBadParm);
        CHECK(miopenGetLayerNormBackwardWorkspaceSize(handle, mode, d, d, p, d, s, axis, d, p, p, &bytes)
              == (width == 1 ? miopenStatusSuccess : miopenStatusBadParm));
        CHECK(miopenLayerNormForward(handle, mode, d, x.ptr(), p, gamma.ptr(), p, bias.ptr(), -eps,
            axis, d, y.ptr(), s, mean.ptr(), s, inv.ptr()) == miopenStatusBadParm);
        CHECK(miopenLayerNormForward(handle, mode, d, x.ptr(), p, gamma.ptr(), p, bias.ptr(), eps,
            axis, d, y.ptr(), s, mean.ptr(), s, mean.ptr()) == miopenStatusBadParm);
        CHECK(miopenLayerNormForward(handle, MIOPEN_WEIGHT_BIAS_T5, d, x.ptr(), p, gamma.ptr(), p,
            bias.ptr(), eps, axis, d, y.ptr(), s, mean.ptr(), s, inv.ptr()) == miopenStatusNotImplemented);
        CHECK(miopenLayerNormBackward(handle, mode, nullptr, 0, d, dy.ptr(), d, x.ptr(), p, gamma.ptr(),
            s, mean.ptr(), s, inv.ptr(), axis, d, dx.ptr(), p, dw.ptr(), p, dw.ptr()) == miopenStatusBadParm);
    }

    hipGraph_t graph{};
    hipGraphExec_t exec{};
    HIP(hipStreamBeginCapture(stream, hipStreamCaptureModeGlobal));
    if (rms) {
        OK(miopenT5LayerNormForward(handle, mode, d, x.ptr(), p, gamma.ptr(), eps, d,
            y.ptr(), s, inv.ptr()));
        OK(miopenT5LayerNormBackward(handle, mode, nullptr, bytes, d, dy.ptr(), d, x.ptr(), p,
            gamma.ptr(), s, inv.ptr(), d, dx.ptr(), p, dw.ptr()));
    } else {
        OK(miopenLayerNormForward(handle, mode, d, x.ptr(), p, gamma.ptr(), p, bias.ptr(), eps,
            axis, d, y.ptr(), s, mean.ptr(), s, inv.ptr()));
        OK(miopenLayerNormBackward(handle, mode, nullptr, bytes, d, dy.ptr(), d, x.ptr(), p, gamma.ptr(),
            s, mean.ptr(), s, inv.ptr(), axis, d, dx.ptr(), p, dw.ptr(), p, db.ptr()));
    }
    HIP(hipStreamEndCapture(stream, &graph));
    HIP(hipGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
    HIP(hipGraphDestroy(graph));
    for (int pass = 0; pass < 2; ++pass) {
        Values input(count), grad(count), weights(width), offset(width);
        for (int i = 0; i < count; ++i) {
            input[i] = i < width ? (rms && pass ? 0.f : 0.25f) : float((i * 13 + pass * 7) % 31 - 15) / 8;
            grad[i] = float((i * 17 + pass * 11) % 19 - 9) / 16;
        }
        for (int j = 0; j < width; ++j) {
            weights[j] = float((j * 7 + pass) % 11 - 5) / 4;
            offset[j] = float((j * 3 + pass) % 7 - 3) / 8;
        }
        x.write(input);
        dy.write(grad);
        gamma.write(weights);
        bias.write(offset);
        y.write(Values(count, poison));
        dx.write(Values(count, poison));
        dw.write(Values(width, poison));
        db.write(Values(width, poison));
        mean.write(Values(rows, poison));
        inv.write(Values(rows, poison));
        HIP(hipGraphLaunch(exec, stream));
        HIP(hipStreamSynchronize(stream));

        Values expected(count), expectedDx(count), means(rows), inverse(rows);
        std::vector<double> dgamma(width), dbias(width), z(width);
        for (int row = 0; row < rows; ++row) {
            int start = row * width;
            double mu = 0, var = 0;
            for (int i = 0; i < width; ++i) mu += input[start + i];
            mu = rms ? 0 : mu / width;
            for (int i = 0; i < width; ++i) {
                double centered = input[start + i] - mu;
                var += centered * centered;
            }
            double r = 1 / std::sqrt(var / width + eps);
            means[row] = float(mu);
            inverse[row] = float(r);
            for (int i = 0; i < width; ++i) {
                z[i] = (input[start + i] - mu) * r;
                expected[start + i] = float(learned ? z[i] * weights[i] : z[i]);
                if (mode == MIOPEN_WEIGHT_BIAS) expected[start + i] += offset[i];
                dgamma[i] += grad[start + i] * z[i];
                dbias[i] += grad[start + i];
            }
            // Explicit dY_i/dX_j avoids reproducing the kernel's two reductions.
            for (int j = 0; j < width; ++j) {
                double value = 0;
                for (int i = 0; i < width; ++i) {
                    double jac = r * ((i == j ? 1.0 : 0.0) - ((rms ? 0 : 1) + z[i] * z[j]) / width);
                    if (learned) jac *= weights[i];
                    value += grad[start + i] * jac;
                }
                expectedDx[start + j] = float(value);
            }
        }
        if (!rms) mean.check(means);
        inv.check(inverse);
        y.check(expected);
        dx.check(expectedDx);
        dw.check(Values(dgamma.begin(), dgamma.end()));
        if (!rms) db.check(Values(dbias.begin(), dbias.end()));
        x.check(input, 0);
        dy.check(grad, 0);
        gamma.check(weights, 0);
        bias.check(offset, 0);
    }
    HIP(hipGraphExecDestroy(exec));
    OK(miopenDestroyTensorDescriptor(d));
    OK(miopenDestroyTensorDescriptor(p));
    OK(miopenDestroyTensorDescriptor(s));
}
} // namespace

int main() {
    hipStream_t stream{};
    miopenHandle_t handle{};
    HIP(hipStreamCreate(&stream));
    OK(miopenCreateWithStream(&handle, stream));
    run(handle, stream, 3, 257, MIOPEN_WEIGHT_BIAS);
    run(handle, stream, 2, 11, MIOPEN_ELEMENTWISE_AFFINE);
    run(handle, stream, 1, 31, MIOPEN_WEIGHT_BIAS);
    run(handle, stream, 0, 7, MIOPEN_WEIGHT_BIAS);
    run(handle, stream, 3, 1, MIOPEN_WEIGHT_BIAS);
    run(handle, stream, 3, 193, MIOPEN_WEIGHT_BIAS_T5);
    run(handle, stream, 3, 5, MIOPEN_ELEMENTWISE_AFFINE_T5);
    OK(miopenDestroy(handle));
    HIP(hipStreamDestroy(stream));
    std::puts("MIOpen LayerNorm and T5 RMSNorm forward, saved statistics, gradients and graph replay passed");
}
