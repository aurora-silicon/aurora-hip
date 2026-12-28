// Cross-check the spatial BatchNorm kernels with double-precision statistics
// and a direct Jacobian-vector product for each normalized channel.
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

void run(miopenHandle_t h, hipStream_t stream, int n, int rows, int cols) {
    constexpr auto spatial = miopenBNSpatial;
    constexpr int channels = 4;
    const int plane = rows * cols, samples = n * plane, count = channels * samples;
    miopenTensorDescriptor_t d{}, bn{};
    OK(miopenCreateTensorDescriptor(&d));
    OK(miopenCreateTensorDescriptor(&bn));
    OK(miopenSet4dTensorDescriptor(d, miopenFloat, n, channels, rows, cols));
    CHECK(miopenDeriveBNTensorDescriptor(bn, d, miopenBNPerActivation) == miopenStatusNotImplemented);
    OK(miopenDeriveBNTensorDescriptor(bn, d, spatial));
    int dims[4], strides[4];
    miopenDataType_t type;
    OK(miopenGetTensorDescriptor(bn, &type, dims, strides));
    CHECK(type == miopenFloat && dims[0] == 1 && dims[1] == channels && dims[2] == 1 && dims[3] == 1);
    const Values gamma{1, -0.75f, 0.5f, 0}, offset{0.125f, 2, 0.5f, -1};
    Values runningMean{2, -1, 3, 0}, runningVar{1, 4, 0.5f, 2};
    Buffer x(count), y(count), dy(count), dx(count), inference(count);
    Buffer scale(channels), bias(channels), dScale(channels), dBias(channels);
    Buffer mean(channels), inv(channels), rm(channels), rv(channels);
    scale.write(gamma);
    bias.write(offset);
    rm.write(runningMean);
    rv.write(runningVar);
    float one = 1, zero = 0, a = -0.75f, b = 0.5f, ap = 1.5f, bp = -0.25f;
    const double eps = 1.0 / 64, momentum = 0.25;
    hipGraph_t graph{};
    hipGraphExec_t exec{};
    HIP(hipStreamBeginCapture(stream, hipStreamCaptureModeGlobal));
    OK(miopenBatchNormalizationForwardTraining(h, spatial, &one, &zero, d, x.ptr(), d, y.ptr(),
        bn, scale.ptr(), bias.ptr(), momentum, rm.ptr(), rv.ptr(), eps, mean.ptr(), inv.ptr()));
    OK(miopenBatchNormalizationBackward(h, spatial, &a, &b, &ap, &bp, d, x.ptr(), d, dy.ptr(),
        d, dx.ptr(), bn, scale.ptr(), dScale.ptr(), dBias.ptr(), eps, mean.ptr(), inv.ptr()));
    OK(miopenBatchNormalizationForwardInference(h, spatial, &one, &zero, d, x.ptr(), d, inference.ptr(),
        bn, scale.ptr(), bias.ptr(), rm.ptr(), rv.ptr(), eps));
    HIP(hipStreamEndCapture(stream, &graph));
    HIP(hipGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
    HIP(hipGraphDestroy(graph));
    for (int pass = 0; pass < 2; ++pass) {
        Values input(count), upstream(count), output(count), estimate(count), grad(count), old(count);
        Values means(channels), invStd(channels), dg(channels), db(channels);
        for (int c = 0; c < channels; ++c) {
            std::vector<int> ids;
            for (int batch = 0; batch < n; ++batch)
                for (int p = 0; p < plane; ++p)
                    ids.push_back((batch * channels + c) * plane + p);
            double mu = 0;
            for (int j = 0; j < samples; ++j) {
                int i = ids[j];
                input[i] = float((j * (pass ? 7 : 11) + c) % 19 - 9) / 4;
                if (c == 1) input[i] = 3.5f + pass;
                if (c == 2) input[i] = 4096.f + pass + (2 * j - samples + 1) / 64.f;
                upstream[i] = float((i * 7 + pass) % 23 - 11) / 8;
                old[i] = float(i % 11 - 5) / 4;
                mu += input[i];
            }
            mu /= samples;
            double squared = 0;
            for (int i : ids) squared += (input[i] - mu) * (input[i] - mu);
            double invValue = 1 / std::sqrt(squared / samples + eps);
            means[c] = float(mu);
            invStd[c] = float(invValue);
            runningMean[c] = float((1 - momentum) * runningMean[c] + momentum * mu);
            runningVar[c] = float((1 - momentum) * runningVar[c] +
                                  momentum * squared / (samples > 1 ? samples - 1 : 1));
            double gradGamma = 0, gradBeta = 0;
            for (int i : ids) {
                double normalized = (input[i] - mu) * invValue;
                output[i] = float(gamma[c] * normalized + offset[c]);
                estimate[i] = float(gamma[c] * (double(input[i]) - runningMean[c]) /
                                    std::sqrt(runningVar[c] + eps) + offset[c]);
                gradGamma += upstream[i] * normalized;
                gradBeta += upstream[i];
                double sum = 0;
                for (int j : ids) {
                    double deriv = ((i == j ? 1. : 0.) - 1. / samples) * invValue;
                    deriv -= (input[i] - mu) * (input[j] - mu) * std::pow(invValue, 3) / samples;
                    sum += gamma[c] * upstream[j] * deriv;
                }
                grad[i] = float(sum);
            }
            dg[c] = float(gradGamma);
            db[c] = float(gradBeta);
        }
        x.write(input);
        dy.write(upstream);
        y.write(Values(count, poison));
        inference.write(Values(count, poison));
        dx.write(old);
        dScale.write(gamma);
        dBias.write(offset);
        mean.write(Values(channels, poison));
        inv.write(Values(channels, poison));
        HIP(hipGraphLaunch(exec, stream));
        HIP(hipStreamSynchronize(stream));
        y.check(output);
        mean.check(means, 5e-7);
        inv.check(invStd);
        rm.check(runningMean, 5e-7);
        rv.check(runningVar);
        inference.check(estimate);
        Values scaledGrad(grad), scaledGamma(dg), scaledBeta(db);
        for (int i = 0; i < count; ++i) scaledGrad[i] = a * grad[i] + b * old[i];
        for (int c = 0; c < channels; ++c) {
            scaledGamma[c] = ap * dg[c] + bp * gamma[c];
            scaledBeta[c] = ap * db[c] + bp * offset[c];
        }
        dx.check(scaledGrad);
        dScale.check(scaledGamma);
        dBias.check(scaledBeta);
        // Recompute missing statistics. Passing only half a pair disables
        // that pair and must never overwrite the supplied running buffer.
        dx.write(Values(count, poison));
        dScale.write(Values(channels, poison));
        dBias.write(Values(channels, poison));
        y.write(old);
        OK(miopenBatchNormalizationForwardTraining(h, spatial, &a, &b, d, x.ptr(), d, y.ptr(),
            bn, scale.ptr(), bias.ptr(), 1, rm.ptr(), nullptr, eps, nullptr, nullptr));
        OK(miopenBatchNormalizationBackward(h, spatial, &one, &zero, &one, &zero, d, x.ptr(),
            d, dy.ptr(), d, dx.ptr(), bn, scale.ptr(), dScale.ptr(), dBias.ptr(), eps, nullptr, nullptr));
        OK(miopenBatchNormalizationForwardInference(h, spatial, &one, &zero, d, x.ptr(), d, inference.ptr(),
            bn, scale.ptr(), bias.ptr(), nullptr, rv.ptr(), eps));
        HIP(hipStreamSynchronize(stream));
        inference.check(output);
        for (int i = 0; i < count; ++i) output[i] = a * output[i] + b * old[i];
        y.check(output);
        dx.check(grad);
        dScale.check(dg);
        dBias.check(db);
        rm.check(runningMean, 5e-7);
        rv.check(runningVar);
        scale.check(gamma, 0);
        bias.check(offset, 0);
        x.check(input, 0);
        dy.check(upstream, 0);
    }
    CHECK(miopenBatchNormalizationForwardInference(h, spatial, &one, &zero, d, x.ptr(), d,
        inference.ptr(), bn, scale.ptr(), bias.ptr(), rm.ptr(), rv.ptr(), -1) == miopenStatusBadParm);
    CHECK(miopenBatchNormalizationForwardTraining(h, spatial, &one, &zero, d, x.ptr(), d, y.ptr(),
        bn, scale.ptr(), bias.ptr(), 1, rm.ptr(), rv.ptr(), eps, rm.ptr(), inv.ptr()) == miopenStatusBadParm);
    CHECK(miopenBatchNormalizationBackward(h, spatial, &one, &zero, &one, &zero, d, x.ptr(), d,
        dy.ptr(), d, dx.ptr(), bn, scale.ptr(), dScale.ptr(), dScale.ptr(), eps, nullptr, nullptr)
        == miopenStatusBadParm);
    HIP(hipGraphExecDestroy(exec));
    OK(miopenDestroyTensorDescriptor(bn));
    OK(miopenDestroyTensorDescriptor(d));
}
} // namespace

int main() {
    hipStream_t stream{};
    miopenHandle_t h{};
    HIP(hipStreamCreate(&stream));
    OK(miopenCreateWithStream(&h, stream));
    run(h, stream, 2, 9, 11);
    run(h, stream, 3, 2, 5);
    run(h, stream, 1, 1, 1);
    OK(miopenDestroy(h));
    HIP(hipStreamDestroy(stream));
    std::puts("MIOpen spatial BatchNorm training, inference, Jacobian and graph checks passed");
}
