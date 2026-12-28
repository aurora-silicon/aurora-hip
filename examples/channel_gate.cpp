// Per-channel gain and bias on a packed activation map, followed by a residual.
#include "device_buffer.hpp"
#include <miopen/miopen.h>
#include <algorithm>
#include <cmath>

int main() {
    constexpr int n = 3, c = 13, h = 7, w = 11, count = n * c * h * w;
    std::vector<float> x(count), gain(c), shift(c), residual(count), actual(count);
    for (int i = 0; i < count; ++i) {
        x[i] = std::sin(.071 * i);
        residual[i] = std::cos(.031 * i);
    }
    for (int k = 0; k < c; ++k) {
        gain[k] = (k - 4) * .25f;
        shift[k] = std::sin(.17 * k);
    }
    Buffer<float> X(x), G(gain), B(shift), R(residual), product(count), affine(count);
    miopenHandle_t handle{};
    miopenTensorDescriptor_t data{}, channel{};
    CHECK(miopenCreate(&handle));
    CHECK(miopenCreateTensorDescriptor(&data));
    CHECK(miopenCreateTensorDescriptor(&channel));
    CHECK(miopenSet4dTensorDescriptor(data, miopenFloat, n, c, h, w));
    CHECK(miopenSet4dTensorDescriptor(channel, miopenFloat, 1, c, 1, 1));
    const float one = 1, zero = 0, scale = .75f, skip = -.25f;
    CHECK(miopenOpTensor(handle, miopenTensorOpMul, &one, data, X.ptr, &one,
                         channel, G.ptr, &zero, data, product.ptr));
    CHECK(miopenOpTensor(handle, miopenTensorOpAdd, &one, data, product.ptr, &one,
                         channel, B.ptr, &zero, data, affine.ptr));
    CHECK(miopenTransformTensor(handle, &scale, data, affine.ptr, &skip, data, R.ptr));
    CHECK(hipMemcpy(actual.data(), R.ptr, count * sizeof(float), hipMemcpyDeviceToHost));
    double worst = 0;
    for (int i = 0; i < count; ++i) {
        int k = i / (h * w) % c;
        double ref = scale * (double(x[i]) * gain[k] + shift[k]) + skip * residual[i];
        if (!std::isfinite(actual[i])) return 1;
        worst = std::max(worst, std::abs(ref - actual[i]));
    }
    CHECK(miopenDestroyTensorDescriptor(data));
    CHECK(miopenDestroyTensorDescriptor(channel));
    CHECK(miopenDestroy(handle));
    std::printf("Channel gate on %d values, maximum error %.3g\n", count, worst);
    return worst > 1.e-6;
}
