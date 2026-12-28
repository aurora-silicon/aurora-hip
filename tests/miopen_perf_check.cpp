// Standalone FP64 checks for both reduction paths and multi-tile convolutions.
// Run again with AURORA_HIP_DISABLE_SHUFFLE=1. Use --bench for GPU timings.
#include <miopen/miopen.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <random>
#include <vector>

#define CHECK(expr) do { if (!(expr)) { \
    std::fprintf(stderr, "line %d: %s failed\n", __LINE__, #expr); std::exit(1); \
} } while (false)
#define OK(call) CHECK((call) == miopenStatusSuccess)
#define HIP(call) CHECK((call) == hipSuccess)

namespace {
using Values = std::vector<float>;
using Reference = std::vector<double>;
constexpr float one = 1, zero = 0, eps = 1e-5f;
constexpr float poison = std::numeric_limits<float>::quiet_NaN();

Values random_values(int n, float scale = 1) {
    static std::mt19937 gen(12345);
    std::uniform_real_distribution<float> dist(-scale, scale);
    Values v(n);
    for (float& x : v) x = dist(gen);
    return v;
}

struct Tensor {
    miopenTensorDescriptor_t d{};
    Tensor(int n, int c, int h, int w) {
        OK(miopenCreateTensorDescriptor(&d));
        OK(miopenSet4dTensorDescriptor(d, miopenFloat, n, c, h, w));
    }
    Tensor(const Tensor&) = delete;
    Tensor& operator=(const Tensor&) = delete;
    ~Tensor() { OK(miopenDestroyTensorDescriptor(d)); }
};

struct Buffer {
    float* base{};
    size_t size;
    static constexpr float guard = -921.25f;
    explicit Buffer(const Values& v) : size(v.size()) {
        Values padded(size + 2, guard);
        std::copy(v.begin(), v.end(), padded.begin() + 1);
        HIP(hipMalloc(&base, padded.size() * sizeof(float)));
        HIP(hipMemcpy(base, padded.data(), padded.size() * sizeof(float), hipMemcpyHostToDevice));
    }
    explicit Buffer(int n) : Buffer(Values(n, poison)) {}
    float* ptr() const { return base + 1; }
    void check(const char* name, const Reference& ref, double atol = 1e-5, double rtol = 1e-5) const {
        CHECK(ref.size() == size);
        Values v(size + 2);
        HIP(hipMemcpy(v.data(), base, v.size() * sizeof(float), hipMemcpyDeviceToHost));
        CHECK(v.front() == guard && v.back() == guard);
        for (size_t i = 0; i < size; ++i) {
            if (std::isnan(ref[i]) && std::isnan(v[i + 1])) continue;
            if (!(std::abs(v[i + 1] - ref[i]) <= atol + rtol * std::abs(ref[i]))) {
                std::fprintf(stderr, "%s[%zu] got %.9g, expected %.12g\n", name, i, v[i + 1], ref[i]);
                std::exit(1);
            }
        }
    }
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;
    ~Buffer() { HIP(hipFree(base)); }
};

// Exclude allocation, first-use compilation, and transfers from each sample.
template<class F> void measure(const char* name, int iterations, F run) {
    hipEvent_t start{}, end{};
    HIP(hipEventCreate(&start));
    HIP(hipEventCreate(&end));
    for (int i = 0; i < 5; ++i) run();
    HIP(hipDeviceSynchronize());
    std::vector<float> samples;
    for (int trial = 0; trial < 9; ++trial) {
        HIP(hipEventRecord(start));
        for (int i = 0; i < iterations; ++i) run();
        HIP(hipEventRecord(end));
        HIP(hipEventSynchronize(end));
        float ms;
        HIP(hipEventElapsedTime(&ms, start, end));
        samples.push_back(ms * 1000 / iterations);
    }
    HIP(hipEventDestroy(start));
    HIP(hipEventDestroy(end));
    std::sort(samples.begin(), samples.end());
    std::printf("%s %.3f us (%.3f to %.3f)\n", name, samples[4], samples.front(), samples.back());
}

void convolution(miopenHandle_t h, int n, int c, int height, int width, int out, int k,
                 int stride, int groups, int dilation, float beta, bool bench = false, bool nonfinite = false) {
    int pad = k / 2 * dilation, local = c / groups;
    int oh = (height - 1) / stride + 1, ow = (width - 1) / stride + 1;
    Tensor X(n, c, height, width), W(out, local, k, k), Y(n, out, oh, ow);
    miopenConvolutionDescriptor_t conv{};
    OK(miopenCreateConvolutionDescriptor(&conv));
    OK(miopenInitConvolutionDescriptor(conv, miopenConvolution, pad, pad, stride, stride,
                                       dilation, dilation));
    OK(miopenSetConvolutionGroupCount(conv, groups));
    auto x = random_values(n * c * height * width);
    auto w = random_values(out * local * k * k, 0.125f);
    auto dy = random_values(n * out * oh * ow, 0.25f);
    // A NaN in the corner tap must not reach outputs where that tap is
    // outside the image. The same applies to dY when accumulating dW.
    if (nonfinite) w[0] = dy[0] = poison;
    float alpha = bench ? 1.f : -0.75f;
    float initial = beta ? 0.375f : poison;
    Buffer input(x), weights(w), upstream(dy), output(Values(dy.size(), initial)),
           dx(Values(x.size(), initial)), dw(Values(w.size(), initial));
    auto forward = [&] {
        OK(miopenConvolutionForward(h, &alpha, X.d, input.ptr(), W.d, weights.ptr(), conv,
            miopenConvolutionFwdAlgoDirect, &beta, Y.d, output.ptr(), nullptr, 0));
    };
    auto data = [&] {
        OK(miopenConvolutionBackwardData(h, &alpha, Y.d, upstream.ptr(), W.d, weights.ptr(), conv,
            miopenConvolutionBwdDataAlgoDirect, &beta, X.d, dx.ptr(), nullptr, 0));
    };
    auto filter = [&] {
        OK(miopenConvolutionBackwardWeights(h, &alpha, Y.d, upstream.ptr(), X.d, input.ptr(), conv,
            miopenConvolutionBwdWeightsAlgoDirect, &beta, W.d, dw.ptr(), nullptr, 0));
    };
    if (bench) {
        measure("Conv2D", 6, forward);
        measure("Conv2D-dX", 6, data);
        measure("Conv2D-dW", 6, filter);
    } else {
        forward();
        data();
        filter();
        Reference y(dy.size()), gx(x.size()), gw(w.size());
        // Every valid output/tap pair contributes to both derivatives.
        for (int b = 0; b < n; ++b)
            for (int o = 0; o < out; ++o)
                for (int ch = 0; ch < local; ++ch)
                    for (int r = 0; r < k; ++r)
                        for (int s = 0; s < k; ++s) {
                            int ic = o / (out / groups) * local + ch;
                            int f = ((o * local + ch) * k + r) * k + s;
                            for (int row = 0; row < oh; ++row) {
                                int iy = row * stride + r * dilation - pad;
                                if (iy < 0 || iy >= height) continue;
                                for (int col = 0; col < ow; ++col) {
                                    int ix = col * stride + s * dilation - pad;
                                    if (ix < 0 || ix >= width) continue;
                                    int i = ((b * c + ic) * height + iy) * width + ix;
                                    int j = ((b * out + o) * oh + row) * ow + col;
                                    y[j] += double(x[i]) * w[f];
                                    gx[i] += double(dy[j]) * w[f];
                                    gw[f] += double(dy[j]) * x[i];
                                }
                            }
                        }
        for (auto ref : {&y, &gx, &gw})
            for (auto& v : *ref) v = alpha * v + (beta ? beta * initial : 0);
        output.check("conv", y);
        dx.check("conv dx", gx);
        dw.check("conv dw", gw);
    }
    OK(miopenDestroyConvolutionDescriptor(conv));
}

void norm(miopenHandle_t h, int rows, int width, bool rms, bool bench = false) {
    int count = rows * width;
    Tensor D(rows, 1, 1, width), P(1, 1, 1, width), S(rows, 1, 1, 1);
    auto x = random_values(count), dy = random_values(count);
    auto g = random_values(width), b = random_values(width);
    Buffer input(x), upstream(dy), gamma(g), bias(b), y(count), dx(count), mean(rows), inv(rows),
           dw(width), db(width);
    auto forward = [&] {
        if (rms) {
            OK(miopenT5LayerNormForward(h, MIOPEN_WEIGHT_BIAS_T5, D.d, input.ptr(), P.d, gamma.ptr(),
                eps, D.d, y.ptr(), S.d, inv.ptr()));
        } else {
            OK(miopenLayerNormForward(h, MIOPEN_WEIGHT_BIAS, D.d, input.ptr(), P.d, gamma.ptr(),
                P.d, bias.ptr(), eps, 3, D.d, y.ptr(), S.d, mean.ptr(), S.d, inv.ptr()));
        }
    };
    if (bench) return measure("LayerNorm", 64, forward);
    forward();
    if (rms) {
        OK(miopenT5LayerNormBackward(h, MIOPEN_WEIGHT_BIAS_T5, nullptr, 0, D.d, upstream.ptr(),
            D.d, input.ptr(), P.d, gamma.ptr(), S.d, inv.ptr(), D.d, dx.ptr(), P.d, dw.ptr()));
    } else {
        OK(miopenLayerNormBackward(h, MIOPEN_WEIGHT_BIAS, nullptr, 0, D.d, upstream.ptr(),
            D.d, input.ptr(), P.d, gamma.ptr(), S.d, mean.ptr(), S.d, inv.ptr(), 3,
            D.d, dx.ptr(), P.d, dw.ptr(), P.d, db.ptr()));
    }
    Reference result(count), grad(count), mu(rows), scale(rows), wg(width), bg(width);
    for (int row = 0; row < rows; ++row) {
        int start = row * width;
        if (!rms)
            for (int j = 0; j < width; ++j) mu[row] += double(x[start + j]) / width;
        double ss = 0, sum = 0, dot = 0;
        for (int j = 0; j < width; ++j) {
            double v = x[start + j] - mu[row];
            ss += v * v;
        }
        scale[row] = 1 / std::sqrt(ss / width + eps);
        for (int j = 0; j < width; ++j) {
            int i = start + j;
            double z = (x[i] - mu[row]) * scale[row];
            result[i] = z * g[j] + (rms ? 0 : b[j]);
            wg[j] += z * dy[i];
            bg[j] += dy[i];
            sum += double(dy[i]) * g[j];
            dot += z * dy[i] * g[j];
        }
        for (int j = 0; j < width; ++j) {
            int i = start + j;
            double z = (x[i] - mu[row]) * scale[row];
            grad[i] = scale[row] * (double(dy[i]) * g[j] - ((rms ? 0 : sum) + z * dot) / width);
        }
    }
    y.check("norm", result);
    dx.check("norm dx", grad);
    inv.check("norm inv", scale);
    dw.check("norm dw", wg);
    if (!rms) {
        db.check("norm db", bg);
        mean.check("norm mean", mu);
    }
}

void softmax(miopenHandle_t h, int rows, int width, bool logarithmic, bool bench = false) {
    int count = rows * width;
    Tensor D(rows, 1, 1, width);
    auto x = random_values(count, 5), dy = random_values(count);
    for (int i = 0; i < count; ++i) x[i] += (i / width % 2 ? -1000 : 1000);
    Buffer input(x), upstream(dy), y(count), dx(count);
    auto algo = logarithmic ? MIOPEN_SOFTMAX_LOG : MIOPEN_SOFTMAX_ACCURATE;
    auto forward = [&] {
        OK(miopenSoftmaxForward_V2(h, &one, D.d, input.ptr(), &zero, D.d, y.ptr(), algo,
                                    MIOPEN_SOFTMAX_MODE_INSTANCE));
    };
    if (bench) return measure("Softmax", 32, forward);
    forward();
    OK(miopenSoftmaxBackward_V2(h, &one, D.d, y.ptr(), D.d, upstream.ptr(), &zero, D.d,
                                 dx.ptr(), algo, MIOPEN_SOFTMAX_MODE_INSTANCE));
    Reference result(count), grad(count);
    for (int start = 0; start < count; start += width) {
        double hi = *std::max_element(x.begin() + start, x.begin() + start + width);
        double sum = 0, dot = 0;
        for (int i = start; i < start + width; ++i) sum += std::exp(x[i] - hi);
        for (int i = start; i < start + width; ++i) {
            double p = std::exp(x[i] - hi) / sum;
            dot += logarithmic ? dy[i] : dy[i] * p;
            result[i] = logarithmic ? x[i] - hi - std::log(sum) : p;
        }
        for (int i = start; i < start + width; ++i) {
            double p = std::exp(x[i] - hi) / sum;
            grad[i] = logarithmic ? dy[i] - p * dot : p * (dy[i] - dot);
        }
    }
    double atol = width == 1 ? 0 : (logarithmic ? 3e-6 : 1e-7);
    double rtol = width == 1 ? 0 : 3e-6;
    y.check("softmax", result, atol, rtol);
    dx.check("softmax dx", grad, atol, rtol);
}
} // namespace

int main(int argc, char** argv) {
    bool bench = argc == 2 && !std::strcmp(argv[1], "--bench");
    CHECK(argc == 1 || bench);
    hipDeviceProp_t props{};
    HIP(hipGetDeviceProperties(&props, 0));
    std::printf("%s, warp %d, shuffle %d\n", props.name, props.warpSize, props.hasShuffle);
    miopenHandle_t h{};
    OK(miopenCreate(&h));
    if (bench) {
        convolution(h, 1, 64, 56, 56, 128, 3, 1, 1, 1, 0, true);
        norm(h, 256, 1024, false, true);
        softmax(h, 256, 4096, false, true);
    } else {
        convolution(h, 1, 64, 28, 28, 128, 3, 1, 1, 1, 0);
        convolution(h, 1, 128, 16, 16, 256, 1, 1, 1, 1, 0);
        convolution(h, 2, 37, 19, 23, 53, 3, 1, 1, 1, 0.5f);
        convolution(h, 2, 37, 19, 23, 53, 3, 2, 1, 1, 0);
        convolution(h, 2, 32, 17, 15, 48, 3, 1, 4, 1, 0.5f);
        convolution(h, 1, 32, 17, 15, 48, 3, 1, 1, 2, 0);
        convolution(h, 1, 16, 8, 8, 16, 3, 1, 1, 1, 0.5f, false, true);
        norm(h, 64, 1024, false);
        norm(h, 37, 193, false);
        norm(h, 64, 1024, true);
        for (bool log : {false, true}) {
            softmax(h, 64, 4096, log);
            softmax(h, 17, 131, log);
            // A second grid-stride iteration must safely reuse the partials.
            softmax(h, 65537, 1, log);
        }
        std::puts("MIOpen FP64 checks passed");
    }
    OK(miopenDestroy(h));
}
