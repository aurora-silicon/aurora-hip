// Verify token-wise normalization and all three gradients using double arithmetic.
#define MIOPEN_BETA_API
#include "device_buffer.hpp"
#include <miopen/miopen.h>
#include <algorithm>
#include <cmath>

int run(bool rms) {
    constexpr int rows = 35, width = 128, n = rows * width, dim = 3;
    constexpr float eps = .0001f;
    auto mode = rms ? MIOPEN_WEIGHT_BIAS_T5 : MIOPEN_WEIGHT_BIAS;
    std::vector<float> x(n), w(width), b(width), dy(n);
    for (int i = 0; i < n; ++i) {
        x[i] = std::sin(.031 * i) + .2 * std::cos(.7 * i);
        dy[i] = std::cos(.037 * i) - .1;
    }
    for (int k = 0; k < width; ++k) {
        w[k] = .75 + .5 * std::cos(.05 * k);
        b[k] = .3 * std::sin(.09 * k);
    }
    miopenHandle_t handle{};
    CHECK(miopenCreate(&handle));
    auto descriptor = [](int h, int w) {
        miopenTensorDescriptor_t desc{};
        CHECK(miopenCreateTensorDescriptor(&desc));
        CHECK(miopenSet4dTensorDescriptor(desc, miopenFloat, 1, 1, h, w));
        return desc;
    };
    auto data = descriptor(rows, width), stats = descriptor(rows, 1), scale = descriptor(1, width);
    Buffer<float> X(x), W(w), B(b), DY(dy), Y(n), M(rows), R(rows), DX(n), DW(width), DB(width);
    size_t bytes = 0;
    if (rms) {
        CHECK(miopenT5LayerNormForward(handle, mode, data, X.ptr, scale, W.ptr,
                                      eps, data, Y.ptr, stats, R.ptr));
        CHECK(miopenGetT5LayerNormBackwardWorkspaceSize(handle, mode, data, data, scale,
                                                        stats, data, scale, &bytes));
        Buffer<unsigned char> scratch(bytes);
        CHECK(miopenT5LayerNormBackward(handle, mode, scratch.ptr, bytes, data, DY.ptr,
                                        data, X.ptr, scale, W.ptr, stats, R.ptr,
                                        data, DX.ptr, scale, DW.ptr));
        CHECK(hipDeviceSynchronize());
    } else {
        CHECK(miopenLayerNormForward(handle, mode, data, X.ptr, scale, W.ptr, scale, B.ptr, eps,
                                     dim, data, Y.ptr, stats, M.ptr, stats, R.ptr));
        CHECK(miopenGetLayerNormBackwardWorkspaceSize(handle, mode, data, data, scale, stats, stats,
                                                       dim, data, scale, scale, &bytes));
        Buffer<unsigned char> scratch(bytes);
        CHECK(miopenLayerNormBackward(handle, mode, bytes ? scratch.ptr : nullptr, bytes,
                                      data, DY.ptr, data, X.ptr, scale, W.ptr, stats, M.ptr,
                                      stats, R.ptr, dim, data, DX.ptr, scale, DW.ptr, scale, DB.ptr));
        CHECK(hipDeviceSynchronize());
    }
    auto read = [](const Buffer<float>& src, int count) {
        std::vector<float> out(count);
        CHECK(hipMemcpy(out.data(), src.ptr, count * sizeof(float), hipMemcpyDeviceToHost));
        return out;
    };
    auto y = read(Y, n), dx = read(DX, n), dw = read(DW, width), db = rms ? std::vector<float>() : read(DB, width);
    auto mean = rms ? std::vector<float>() : read(M, rows), inv = read(R, rows);
    std::vector<double> dscale(width), dbias(width);
    double worst = 0;
    auto check = [&](double got, double ref) {
        if (!std::isfinite(got)) std::exit(1);
        worst = std::max(worst, std::abs(got - ref));
    };
    for (int r = 0; r < rows; ++r) {
        double mu = 0, var = 0, g = 0, gz = 0;
        if (!rms) for (int k = 0; k < width; ++k) mu += x[r * width + k] / double(width);
        for (int k = 0; k < width; ++k) {
            double diff = x[r * width + k] - mu;
            var += diff * diff / width;
        }
        double a = 1 / std::sqrt(var + eps);
        if (!rms) check(mean[r], mu);
        check(inv[r], a);
        for (int k = 0; k < width; ++k) {
            int i = r * width + k;
            double z = (x[i] - mu) * a;
            check(y[i], z * w[k] + (rms ? 0 : b[k]));
            if (!rms) g += double(dy[i]) * w[k];
            gz += double(dy[i]) * w[k] * z;
            dscale[k] += dy[i] * z;
            dbias[k] += dy[i];
        }
        for (int k = 0; k < width; ++k) {
            int i = r * width + k;
            check(dx[i], a * (double(dy[i]) * w[k] - (g + gz * (x[i] - mu) * a) / width));
        }
    }
    for (int k = 0; k < width; ++k) {
        check(dw[k], dscale[k]);
        if (!rms) check(db[k], dbias[k]);
    }
    for (auto desc : {data, scale, stats}) CHECK(miopenDestroyTensorDescriptor(desc));
    CHECK(miopenDestroy(handle));
    std::printf("%s of %d tokens, maximum error %.3g\n", rms ? "RMSNorm" : "LayerNorm", rows, worst);
    return worst > 5e-5;
}

int main() { return run(false) || run(true); }
