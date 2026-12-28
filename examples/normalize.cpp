// Calibrate channel statistics on one batch and use them on a second batch.
// Compare training, running state and inference to a two-pass CPU reference.
#include "device_buffer.hpp"
#include <miopen/miopen.h>
#include <algorithm>
#include <cmath>

int main() {
    constexpr int n = 8, channels = 4, h = 7, w = 11, samples = n * h * w;
    constexpr double eps = .0001, momentum = .25;
    std::vector<float> train(samples * channels), test(train.size()), out(train.size());
    std::vector<float> scale{.75f, -.5f, 2, 1}, bias{.1f, .3f, 0, -1};
    std::vector<float> runningMean(channels, 0), runningVar(channels, 1);
    std::vector<double> mean(channels), variance(channels);
    auto channel = [](int i) { return i / (h * w) % channels; };
    for (int i = 0; i < int(train.size()); ++i) {
        int c = channel(i);
        train[i] = float(.25 * c + std::sin(.1 * i));
        test[i] = float(.15 * c + std::cos(.07 * i));
        mean[c] += double(train[i]) / samples;
    }
    for (int i = 0; i < int(train.size()); ++i) {
        int c = channel(i);
        double centered = train[i] - mean[c];
        variance[c] += centered * centered / samples;
    }

    miopenHandle_t handle;
    miopenTensorDescriptor_t data, params;
    CHECK(miopenCreate(&handle));
    CHECK(miopenCreateTensorDescriptor(&data));
    CHECK(miopenCreateTensorDescriptor(&params));
    CHECK(miopenSet4dTensorDescriptor(data, miopenFloat, n, channels, h, w));
    CHECK(miopenDeriveBNTensorDescriptor(params, data, miopenBNSpatial));
    Buffer<float> x(train), x2(test), y(out.size()), gamma(scale), beta(bias);
    Buffer<float> rm(runningMean), rv(runningVar), saved(channels), inv(channels);
    float one = 1, zero = 0;
    double worst = 0;
    auto check = [&](double got, double expected) {
        if (!std::isfinite(got)) std::exit(1);
        worst = std::max(worst, std::abs(got - expected));
    };
    CHECK(miopenBatchNormalizationForwardTraining(handle, miopenBNSpatial, &one, &zero,
        data, x.ptr, data, y.ptr, params, gamma.ptr, beta.ptr, momentum, rm.ptr, rv.ptr,
        eps, saved.ptr, inv.ptr));
    CHECK(hipMemcpy(out.data(), y.ptr, out.size() * sizeof(float), hipMemcpyDeviceToHost));
    for (int i = 0; i < int(train.size()); ++i) {
        int c = channel(i);
        check(out[i], scale[c] * (train[i] - mean[c]) / std::sqrt(variance[c] + eps) + bias[c]);
    }
    CHECK(hipMemcpy(runningMean.data(), rm.ptr, channels * sizeof(float), hipMemcpyDeviceToHost));
    CHECK(hipMemcpy(runningVar.data(), rv.ptr, channels * sizeof(float), hipMemcpyDeviceToHost));
    for (int c = 0; c < channels; ++c) {
        mean[c] *= momentum;
        variance[c] = (1 - momentum) + momentum * variance[c] * samples / (samples - 1);
        check(runningMean[c], mean[c]);
        check(runningVar[c], variance[c]);
    }
    CHECK(miopenBatchNormalizationForwardInference(handle, miopenBNSpatial, &one, &zero,
        data, x2.ptr, data, y.ptr, params, gamma.ptr, beta.ptr, rm.ptr, rv.ptr, eps));
    CHECK(hipMemcpy(out.data(), y.ptr, out.size() * sizeof(float), hipMemcpyDeviceToHost));
    for (int i = 0; i < int(test.size()); ++i) {
        int c = channel(i);
        check(out[i], scale[c] * (test[i] - mean[c]) / std::sqrt(variance[c] + eps) + bias[c]);
    }
    CHECK(miopenDestroyTensorDescriptor(params));
    CHECK(miopenDestroyTensorDescriptor(data));
    CHECK(miopenDestroy(handle));
    std::printf("BatchNorm calibration and inference, maximum error %.3g\n", worst);
    return worst > 2.e-5;
}
