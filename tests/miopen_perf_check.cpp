// Standalone FP64 checks for both reduction paths and multi-tile convolutions.
// Run again with AURORA_HIP_DISABLE_SHUFFLE=1. Use --bench for GPU timings.
#include <miopen/miopen.h>
#include <hip/hip_fp16.h>
#include <type_traits>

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
    Tensor(int n, int c, int h, int w, miopenDataType_t type = miopenFloat) {
        OK(miopenCreateTensorDescriptor(&d));
        OK(miopenSet4dTensorDescriptor(d, type, n, c, h, w));
        miopenDataType_t actual;
        size_t bytes;
        OK(miopenGet4dTensorDescriptor(d, &actual, nullptr, nullptr, nullptr, nullptr,
                                       nullptr, nullptr, nullptr, nullptr));
        OK(miopenGetTensorNumBytes(d, &bytes));
        CHECK(type == actual && bytes == size_t(n * c * h * w) * (type == miopenHalf ? 2 : 4));
    }
    Tensor(const Tensor&) = delete;
    Tensor& operator=(const Tensor&) = delete;
    ~Tensor() { OK(miopenDestroyTensorDescriptor(d)); }
};

template<class T>
constexpr auto dtype = std::is_same_v<T, __half> ? miopenHalf : miopenFloat;

template<class T> void quantize(Values& v) {
    for (auto& f : v) f = float(T(f));
}

template<class T = float>
struct Buffer {
    T* base{};
    size_t size, prefix;
    static constexpr float guard = -921.25f;
    explicit Buffer(const Values& v, bool aligned = false) : size(v.size()), prefix(aligned ? 16 : 1) {
        std::vector<T> padded(size + prefix + 1, T(guard));
        std::copy(v.begin(), v.end(), padded.begin() + prefix);
        HIP(hipMalloc(&base, padded.size() * sizeof(T)));
        HIP(hipMemcpy(base, padded.data(), padded.size() * sizeof(T), hipMemcpyHostToDevice));
    }
    explicit Buffer(int n) : Buffer(Values(n, poison)) {}
    T* ptr() const { return base + prefix; }
    void check(const char* name, const Reference& ref, double atol = 1e-5, double rtol = 1e-5) const {
        CHECK(ref.size() == size);
        if constexpr (std::is_same_v<T, __half>) {
            atol = 0.00001;
            rtol = 0.001;
        }
        std::vector<T> v(size + prefix + 1);
        HIP(hipMemcpy(v.data(), base, v.size() * sizeof(T), hipMemcpyDeviceToHost));
        CHECK(v[prefix - 1] == T(guard) && v.back() == T(guard));
        for (size_t i = 0; i < size; ++i) {
            if (std::isnan(ref[i]) && std::isnan(float(v[i + prefix]))) continue;
            if (!(std::abs(float(v[i + prefix]) - ref[i]) <= atol + rtol * std::abs(ref[i]))) {
                std::fprintf(stderr, "%s[%zu] got %.9g, expected %.12g\n", name, i, float(v[i + prefix]), ref[i]);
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

enum class Workspace { Cached, Provided, Short, Capture, CaptureFallback, Aligned, HalfOffset };

template<class T = float>
void convolution(miopenHandle_t h, int n, int c, int height, int width, int out, int k,
                 int stride, int groups, int dilation, float beta, bool bench = false, bool nonfinite = false,
                 Workspace work = Workspace::Cached, bool zero_alpha = false, bool padded = true) {
    int pad = padded ? k / 2 * dilation : 0, local = c / groups;
    int extent = (k - 1) * dilation + 1 - 2 * pad;
    int oh = (height - extent) / stride + 1, ow = (width - extent) / stride + 1;
    Tensor X(n, c, height, width, dtype<T>), W(out, local, k, k, dtype<T>), Y(n, out, oh, ow, dtype<T>);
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
    quantize<T>(x);
    quantize<T>(w);
    quantize<T>(dy);
    float alpha = zero_alpha ? 0.f : bench ? 1.f : -0.75f;
    float initial = beta ? 0.375f : poison;
    bool aligned = bench || work == Workspace::Aligned;
    Buffer<T> input(x, aligned), weights(w, aligned), output(Values(dy.size(), initial), aligned);
    Buffer<T> upstream(dy, aligned), dx(Values(x.size(), initial), aligned), dw(Values(w.size(), initial), aligned);
    size_t forwardBytes, dataBytes = 0, filterBytes = 0;
    OK(miopenConvolutionForwardGetWorkSpaceSize(h, W.d, X.d, conv, Y.d, &forwardBytes));
    bool gradients = dtype<T> == miopenFloat || (!bench && auroraHasHalf());
    if (gradients) {
        OK(miopenConvolutionBackwardDataGetWorkSpaceSize(h, Y.d, W.d, conv, X.d, &dataBytes));
        OK(miopenConvolutionBackwardWeightsGetWorkSpaceSize(h, Y.d, X.d, conv, W.d, &filterBytes));
    }
    size_t bytes = std::max({forwardBytes, dataBytes, filterBytes});
    if (k == 1 && stride == 1 && (n == 1 || dtype<T> == miopenFloat)) CHECK(bytes == 0);
    if (dtype<T> == miopenHalf && !(aurora::coopMatrixCaps().mask & aurora::CoopMatFP16_16x16x16_F32)) {
        CHECK(bytes == 0);
    } else if (work == Workspace::Aligned || work == Workspace::HalfOffset) {
        // Verify the workspace selected for the benchmark geometry.
        if (dtype<T> == miopenFloat && !(aurora::coopMatrixCaps().mask & aurora::CoopMatFP32_8x8x8_F32))
            CHECK(forwardBytes == 16 * sizeof(float) * (256 * (64 + 128) + 64 * 128 + 3 * 64));
        else if (dtype<T> == miopenHalf && !(aurora::coopMatrixCaps().mask & aurora::CoopMatFP32_8x8x8_F32))
            CHECK(forwardBytes == sizeof(T) * 832 * 576 + sizeof(float) * 832 * 3 * 128);
        else
            CHECK(forwardBytes == sizeof(T) * 832 * (576 + (dtype<T> == miopenFloat ? 3 : 1) * 128));
        if constexpr (dtype<T> == miopenFloat) {
            CHECK(dataBytes == sizeof(T) * 784 * 576);
            CHECK(filterBytes == sizeof(T) * 576 * (784 + 7 * 128));
        } else {
            CHECK(dataBytes == sizeof(float) * 784 * 576);
            CHECK(filterBytes == sizeof(T) * 784 * 576 + sizeof(float) * 576 * 128);
        }
    } else if (work != Workspace::Cached && k > 1) {
        size_t columns = size_t(local) * k * k * oh * ow * sizeof(T);
        CHECK(forwardBytes == columns + (pad ? sizeof(T) * (out / groups) * oh * ow : 0));
        if constexpr (dtype<T> == miopenFloat) {
            CHECK(dataBytes == columns);
            CHECK(filterBytes == columns + (pad ? sizeof(T) * (out / groups) * local * k * k : 0));
        } else {
            CHECK(dataBytes == 2 * columns);
            CHECK(filterBytes == ((n > 1 || pad) ? ((columns + 3) & ~size_t(3)) + w.size() * sizeof(float) : columns));
        }
    }
    void* allocation = nullptr;
    size_t offset = work == Workspace::HalfOffset ? sizeof(__half) : 0;
    if (bytes && (bench || work != Workspace::Cached) && work != Workspace::CaptureFallback)
        HIP(hipMalloc(&allocation, bytes + offset));
    void* scratch = allocation ? static_cast<char*>(allocation) + offset : nullptr;
    if (work == Workspace::Provided) {
        CHECK(miopenConvolutionForward(h, &alpha, X.d, input.ptr(), W.d, weights.ptr(), conv,
            miopenConvolutionFwdAlgoDirect, &beta, Y.d, output.ptr(), output.ptr(), bytes)
            == miopenStatusBadParm);
    }
    if (!scratch || work == Workspace::Short) bytes = 0;
    auto forward = [&] {
        OK(miopenConvolutionForward(h, &alpha, X.d, input.ptr(), W.d, weights.ptr(), conv,
            miopenConvolutionFwdAlgoDirect, &beta, Y.d, output.ptr(), scratch, bytes));
    };
    auto data = [&] {
        OK(miopenConvolutionBackwardData(h, &alpha, Y.d, upstream.ptr(), W.d, weights.ptr(), conv,
            miopenConvolutionBwdDataAlgoDirect, &beta, X.d, dx.ptr(), scratch, bytes));
    };
    auto filter = [&] {
        OK(miopenConvolutionBackwardWeights(h, &alpha, Y.d, upstream.ptr(), X.d, input.ptr(), conv,
            miopenConvolutionBwdWeightsAlgoDirect, &beta, W.d, dw.ptr(), scratch, bytes));
    };
    if (bench) {
        const char* name = height == 32 ? "Conv2D-32x32" : dtype<T> == miopenHalf ? "Conv2D-f16" :
                           k == 1 ? "Conv2D-1x1" : "Conv2D-3x3";
        measure(name, 32, forward);
        if (k == 3 && scratch && height == 28) {
            hipStream_t stream{};
            hipGraph_t graph{};
            hipGraphExec_t exec{};
            HIP(hipStreamCreate(&stream));
            OK(miopenSetStream(h, stream));
            Tensor B(1, out, 1, 1, dtype<T>);
            Buffer<T> bias(Values(out, 0.125f), true);
            HIP(hipStreamBeginCapture(stream, hipStreamCaptureModeGlobal));
            forward();
            OK(miopenConvolutionForwardBias(h, &one, B.d, bias.ptr(), &zero, Y.d, output.ptr()));
            HIP(hipStreamEndCapture(stream, &graph));
            OK(miopenSetStream(h, nullptr));
            size_t count = 0;
            HIP(hipGraphGetNodes(graph, nullptr, &count));
            std::vector<hipGraphNode_t> nodes(count);
            HIP(hipGraphGetNodes(graph, nodes.data(), &count));
            HIP(hipGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
            const char* stages[] = {"input transform", "GEMM", "output transform", "bias"};
            CHECK(count == 4);
            for (size_t j = 0; j < count; ++j) {
                for (size_t i = 0; i < count; ++i)
                    HIP(hipGraphNodeSetEnabled(exec, nodes[i], i == j));
                measure(stages[j], 64, [&] { HIP(hipGraphLaunch(exec, nullptr)); });
            }
            HIP(hipGraphExecDestroy(exec));
            HIP(hipGraphDestroy(graph));
            HIP(hipStreamDestroy(stream));
        }
        if (dtype<T> == miopenFloat && k == 3 && height == 28) {
            measure("Conv2D-dX", 32, data);
            measure("Conv2D-dW", 32, filter);
        }
    } else {
        bool capture = work == Workspace::Capture || work == Workspace::CaptureFallback;
        hipStream_t stream{};
        if (capture) {
            HIP(hipStreamCreate(&stream));
            OK(miopenSetStream(h, stream));
            HIP(hipStreamBeginCapture(stream, hipStreamCaptureModeGlobal));
        }
        forward();
        if (gradients) {
            data();
            filter();
        }
        if (capture) {
            hipGraph_t graph{};
            hipGraphExec_t exec{};
            HIP(hipStreamEndCapture(stream, &graph));
            size_t nodes = 0;
            HIP(hipGraphGetNodes(graph, nullptr, &nodes));
            size_t passes = gradients ? 3 : 1;
            if (work == Workspace::CaptureFallback) CHECK(nodes == passes);
            if (scratch) CHECK(nodes > passes * n * groups);
            HIP(hipGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
            HIP(hipGraphDestroy(graph));
            HIP(hipGraphLaunch(exec, stream));
            if (!beta) HIP(hipGraphLaunch(exec, stream));
            HIP(hipStreamSynchronize(stream));
            HIP(hipGraphExecDestroy(exec));
            OK(miopenSetStream(h, nullptr));
            HIP(hipStreamDestroy(stream));
        }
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
            for (auto& v : *ref) v = (alpha ? alpha * v : 0.) + (beta ? beta * initial : 0);
        output.check("conv", y);
        if (gradients) {
            dx.check("conv dx", gx, 2e-5);
            dw.check("conv dw", gw, 2e-5);
        }
        Tensor B(1, out, 1, 1, dtype<T>);
        auto b = random_values(out);
        quantize<T>(b);
        Buffer<T> bias(b);
        // Isolate broadcast rounding from the convolution reduction order.
        std::vector<T> prior(y.size());
        HIP(hipMemcpy(prior.data(), output.ptr(), prior.size() * sizeof(T), hipMemcpyDeviceToHost));
        OK(miopenConvolutionForwardBias(h, &one, B.d, bias.ptr(), &zero, Y.d, output.ptr()));
        for (size_t i = 0; i < y.size(); ++i)
            y[i] = double(prior[i]) + b[(i / (oh * ow)) % out];
        output.check("conv bias", y, 2e-5);
    }
    if (allocation) HIP(hipFree(allocation));
    OK(miopenDestroyConvolutionDescriptor(conv));
}

template<class T = float, class S = float, class Param = T>
void norm(miopenHandle_t h, int rows, int width, bool rms, bool bench = false) {
    int count = rows * width;
    Tensor D(rows, 1, 1, width, dtype<T>), P(1, 1, 1, width, dtype<Param>), Stats(rows, 1, 1, 1, dtype<S>);
    auto x = random_values(count), dy = random_values(count);
    auto g = random_values(width), b = random_values(width);
    quantize<T>(x);
    quantize<Param>(g);
    quantize<Param>(b);
    Buffer<T> input(x), y(count);
    Buffer<Param> gamma(g), bias(b);
    Buffer<S> mean(rows), inv(rows);
    Buffer<float> upstream(dy), dx(count), dw(width), db(width);
    auto forward = [&] {
        if (rms) {
            OK(miopenT5LayerNormForward(h, MIOPEN_WEIGHT_BIAS_T5, D.d, input.ptr(), P.d, gamma.ptr(),
                eps, D.d, y.ptr(), Stats.d, inv.ptr()));
        } else {
            OK(miopenLayerNormForward(h, MIOPEN_WEIGHT_BIAS, D.d, input.ptr(), P.d, gamma.ptr(),
                P.d, bias.ptr(), eps, 3, D.d, y.ptr(), Stats.d, mean.ptr(), Stats.d, inv.ptr()));
        }
    };
    if (bench) return measure("LayerNorm", 64, forward);
    forward();
    if constexpr (dtype<T> == miopenFloat) {
        if (rms) {
            OK(miopenT5LayerNormBackward(h, MIOPEN_WEIGHT_BIAS_T5, nullptr, 0, D.d, upstream.ptr(),
                D.d, input.ptr(), P.d, gamma.ptr(), Stats.d, inv.ptr(), D.d, dx.ptr(), P.d, dw.ptr()));
        } else {
            OK(miopenLayerNormBackward(h, MIOPEN_WEIGHT_BIAS, nullptr, 0, D.d, upstream.ptr(),
                D.d, input.ptr(), P.d, gamma.ptr(), Stats.d, mean.ptr(), Stats.d, inv.ptr(), 3,
                D.d, dx.ptr(), P.d, dw.ptr(), P.d, db.ptr()));
        }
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
    inv.check("norm inv", scale);
    if (!rms) mean.check("norm mean", mu);
    if constexpr (dtype<T> == miopenFloat) {
        dx.check("norm dx", grad);
        dw.check("norm dw", wg);
        if (!rms) db.check("norm db", bg);
    }
}

template<class T = float>
void softmax(miopenHandle_t h, int rows, int width, bool logarithmic, bool bench = false) {
    int count = rows * width;
    Tensor D(rows, 1, 1, width, dtype<T>);
    auto x = random_values(count, 5), dy = random_values(count);
    for (int i = 0; i < count; ++i) x[i] += (i / width % 2 ? -1000 : 1000);
    quantize<T>(x);
    Buffer<T> input(x), y(count);
    Buffer<float> upstream(dy), dx(count);
    auto algo = logarithmic ? MIOPEN_SOFTMAX_LOG : MIOPEN_SOFTMAX_ACCURATE;
    auto forward = [&] {
        OK(miopenSoftmaxForward_V2(h, &one, D.d, input.ptr(), &zero, D.d, y.ptr(), algo,
                                    MIOPEN_SOFTMAX_MODE_INSTANCE));
    };
    if (bench) return measure("Softmax", 32, forward);
    forward();
    if constexpr (dtype<T> == miopenFloat)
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
    if constexpr (dtype<T> == miopenFloat) dx.check("softmax dx", grad, atol, rtol);
}

void half_activations(miopenHandle_t h) {
    Tensor d(2, 3, 13, 17, miopenHalf);
    auto x = random_values(2 * 3 * 13 * 17, 6);
    x[0] = 0;
    x[1] = 0.00025f;
    quantize<__half>(x);
    Buffer<__half> input(x);
    miopenActivationDescriptor_t desc{};
    OK(miopenCreateActivationDescriptor(&desc));
    constexpr float a = 0.375f, b = 1.25f, alpha = -0.75f;
    for (auto mode : {miopenActivationRELU, miopenActivationCLIPPEDRELU, miopenActivationLEAKYRELU,
                      miopenActivationLOGISTIC, miopenActivationTANH, auroraActivationSiLU,
                      auroraActivationGELU, auroraActivationGELUTanh}) {
        OK(miopenSetActivationDescriptor(desc, mode, a, b, 0));
        for (float beta : {0.f, 0.25f}) {
            Buffer<__half> y(beta ? x : Values(x.size(), poison));
            OK(miopenActivationForward(h, desc, &alpha, d.d, beta ? y.ptr() : input.ptr(),
                                       &beta, d.d, y.ptr()));
            Reference result(x.size());
            for (size_t i = 0; i < x.size(); ++i) {
                double v = x[i], f;
                switch (mode) {
                case miopenActivationRELU: f = std::max(0., v); break;
                case miopenActivationCLIPPEDRELU: f = std::clamp(v, 0., double(a)); break;
                case miopenActivationLEAKYRELU: f = v < 0 ? a * v : v; break;
                case miopenActivationLOGISTIC: f = 1 / (1 + std::exp(-v)); break;
                case miopenActivationTANH: f = b * std::tanh(a * v); break;
                case auroraActivationSiLU: f = v / (1 + std::exp(-v)); break;
                case auroraActivationGELU: f = v * 0.5 * std::erfc(-v / std::sqrt(2.)); break;
                case auroraActivationGELUTanh:
                    f = v * 0.5 * (1 + std::tanh(0.7978845608028654 * v * (1 + 0.044715 * v * v)));
                    break;
                default: std::abort();
                }
                result[i] = alpha * f + beta * v;
            }
            y.check("half activation", result);
        }
    }
    OK(miopenDestroyActivationDescriptor(desc));
}

void half_batchnorm(miopenHandle_t h, miopenBatchNormMode_t mode) {
    constexpr int n = 5, c = 3, rows = 13, cols = 17, count = n * c * rows * cols;
    int plane = mode == miopenBNSpatial ? rows * cols : 1;
    int params = count / n / plane;
    Tensor d(n, c, rows, cols, miopenHalf), p(1, 1, 1, 1);
    OK(miopenDeriveBNTensorDescriptor(p.d, d.d, mode));
    size_t bytes;
    OK(miopenGetTensorNumBytes(p.d, &bytes));
    CHECK(bytes == params * sizeof(float));
    auto x = random_values(count, 3), g = random_values(params), b = random_values(params);
    auto mu = random_values(params), var = random_values(params);
    for (float& v : var) v = 0.125f + std::abs(v);
    quantize<__half>(x);
    Buffer<__half> input(x);
    Buffer<float> gamma(g), bias(b), mean(mu), variance(var);
    for (bool estimates : {true, false}) {
        Reference means(mu.begin(), mu.end()), variances(var.begin(), var.end());
        if (!estimates) {
            means.assign(params, 0);
            variances.assign(params, 0);
            for (int i = 0; i < count; ++i)
                means[i / plane % params] += double(x[i]) / (n * plane);
            for (int i = 0; i < count; ++i) {
                int j = i / plane % params;
                double delta = x[i] - means[j];
                variances[j] += delta * delta / (n * plane);
            }
        }
        for (float beta : {0.f, 0.5f}) {
            float alpha = -0.75f;
            Buffer<__half> y(Values(count, beta ? 0.25f : poison));
            OK(miopenBatchNormalizationForwardInference(h, mode, &alpha, &beta, d.d, input.ptr(),
                d.d, y.ptr(), p.d, gamma.ptr(), bias.ptr(), estimates ? mean.ptr() : nullptr,
                estimates ? variance.ptr() : nullptr, eps));
            Reference result(count);
            for (int i = 0; i < count; ++i) {
                int j = i / plane % params;
                double z = (x[i] - means[j]) / std::sqrt(variances[j] + eps);
                result[i] = alpha * (g[j] * z + b[j]) + beta * 0.25;
            }
            y.check("half batchnorm", result);
        }
    }
}

// Channel softmax interleaves spatial positions. Also exercise an
// in-place affine update of the result with a nonzero residual.
void half_channels(miopenHandle_t h) {
    constexpr int channels = 37, plane = 13;
    Tensor d(2, channels, 1, plane, miopenHalf);
    auto x = random_values(2 * channels * plane, 6);
    quantize<__half>(x);
    Buffer<__half> data(x);
    constexpr float alpha = 1.25f, beta = -0.25f;
    OK(miopenSoftmaxForward_V2(h, &alpha, d.d, data.ptr(), &beta, d.d, data.ptr(),
                               MIOPEN_SOFTMAX_ACCURATE, MIOPEN_SOFTMAX_MODE_CHANNEL));
    Reference y(x.size());
    for (int batch = 0; batch < 2; ++batch) {
        for (int p = 0; p < plane; ++p) {
            int base = batch * channels * plane + p;
            double sum = 0;
            for (int c = 0; c < channels; ++c) sum += std::exp(double(x[base + c * plane]));
            for (int c = 0; c < channels; ++c) {
                int i = base + c * plane;
                y[i] = alpha * std::exp(double(x[i])) / sum + beta * x[i];
            }
        }
    }
    data.check("half channel softmax", y);
}
} // namespace

int main(int argc, char** argv) {
    bool bench = argc == 2 && !std::strcmp(argv[1], "--bench");
    CHECK(argc == 1 || bench);
    hipDeviceProp_t props{};
    HIP(hipGetDeviceProperties(&props, 0));
    std::printf("%s, warp %d, shuffle %d, FP16 %d, coop mask %#x\n", props.name, props.warpSize,
                props.hasShuffle, props.hasHalf, aurora::coopMatrixCaps().mask);
    miopenHandle_t h{};
    OK(miopenCreate(&h));
    if (bench) {
        convolution(h, 1, 64, 28, 28, 128, 3, 1, 1, 1, 0, true);
        convolution(h, 1, 64, 28, 28, 128, 1, 1, 1, 1, 0, true);
        miopenTensorDescriptor_t probe{};
        OK(miopenCreateTensorDescriptor(&probe));
        if (miopenSet4dTensorDescriptor(probe, miopenHalf, 1, 1, 1, 1) == miopenStatusSuccess)
            convolution<__half>(h, 1, 64, 28, 28, 128, 3, 1, 1, 1, 0, true);
        OK(miopenDestroyTensorDescriptor(probe));
        convolution(h, 1, 64, 32, 32, 128, 3, 1, 1, 1, 0, true);
        norm(h, 256, 1024, false, true);
        softmax(h, 256, 4096, false, true);
    } else {
        convolution(h, 1, 64, 28, 28, 128, 3, 1, 1, 1, 0);
        convolution(h, 1, 64, 28, 28, 128, 3, 1, 1, 1, 0.5f, false, false, Workspace::Aligned);
        convolution(h, 1, 128, 16, 16, 256, 1, 1, 1, 1, 0);
        convolution(h, 2, 37, 19, 23, 53, 3, 1, 1, 1, 0.5f);
        convolution(h, 2, 37, 19, 23, 53, 3, 2, 1, 1, 0);
        convolution(h, 2, 32, 17, 15, 48, 3, 1, 4, 1, 0.5f);
        convolution(h, 1, 32, 17, 15, 48, 3, 1, 1, 2, 0);
        convolution(h, 1, 16, 8, 8, 16, 3, 1, 1, 1, 0.5f, false, true);
        convolution(h, 2, 16, 11, 13, 24, 1, 1, 2, 1, 0.5f, false, false, Workspace::Capture);
        convolution(h, 2, 18, 11, 13, 26, 3, 2, 2, 2, 0, false, false, Workspace::Capture);
        convolution(h, 2, 17, 11, 13, 23, 3, 1, 1, 1, 0, false, false, Workspace::CaptureFallback);
        convolution(h, 2, 17, 11, 13, 23, 3, 1, 1, 1, 0.5f, false, true, Workspace::Provided);
        convolution(h, 1, 16, 11, 13, 24, 3, 1, 1, 1, 0, false, true, Workspace::Short, true);
        convolution(h, 1, 16, 11, 13, 24, 3, 1, 1, 1, 0, false, false, Workspace::Short);
        convolution(h, 1, 7, 11, 13, 14, 3, 1, 7, 1, 0);
        convolution(h, 2, 12, 13, 15, 26, 3, 2, 2, 2, 0.5f, false, false, Workspace::Capture, false, false);
        convolution(h, 1, 3, 9, 8, 5, 3, 1, 1, 1, 0);
        convolution(h, 1, 64, 28, 28, 128, 3, 1, 1, 1, 0, false, true, Workspace::Aligned);
        convolution(h, 1, 64, 32, 32, 128, 3, 1, 1, 1, 0);
        convolution(h, 1, 16, 13, 17, 32, 3, 1, 1, 1, 0);
        convolution<__half>(h, 1, 64, 28, 28, 128, 3, 1, 1, 1, 0);
        convolution<__half>(h, 1, 64, 32, 32, 128, 3, 1, 1, 1, 0);
        convolution<__half>(h, 1, 64, 28, 28, 128, 3, 1, 1, 1, 0, false, false, Workspace::HalfOffset);
        convolution<__half>(h, 2, 18, 13, 17, 26, 3, 1, 2, 1, 0.5f, false, false, Workspace::Capture);
        convolution<__half>(h, 2, 18, 13, 17, 26, 1, 1, 2, 1, 0.5f, false, false, Workspace::Capture);
        convolution<__half>(h, 1, 16, 13, 17, 32, 3, 1, 1, 1, 0, false, true, Workspace::Short, true);
        convolution<__half>(h, 1, 64, 28, 28, 128, 3, 1, 1, 1, 0.5f, false, false, Workspace::Aligned);
        convolution<__half>(h, 2, 18, 11, 13, 26, 3, 2, 2, 2, 0, false, false, Workspace::Capture);
        convolution<__half>(h, 2, 17, 11, 13, 23, 3, 1, 1, 1, 0, false, false, Workspace::CaptureFallback);
        convolution<__half>(h, 1, 32, 16, 16, 64, 1, 1, 1, 1, 0.5f);
        convolution<__half>(h, 2, 17, 11, 13, 23, 3, 1, 1, 1, 0.5f, false, true, Workspace::Capture);
        convolution<__half>(h, 1, 3, 9, 8, 5, 3, 1, 1, 1, 0.5f);
        convolution<__half>(h, 1, 7, 11, 13, 14, 3, 1, 7, 1, 0);
        convolution<__half>(h, 2, 12, 13, 15, 26, 3, 2, 2, 2, 0.5f, false, false, Workspace::Capture, false, false);
        if (props.hasHalf) {
            half_activations(h);
            half_batchnorm(h, miopenBNSpatial);
            half_batchnorm(h, miopenBNPerActivation);
            half_channels(h);
            for (bool mode : {false, true}) {
                norm<__half>(h, 37, 193, mode);
                norm<__half, __half>(h, 17, 1024, mode);
                norm<__half, float, float>(h, 21, 139, mode);
                norm<__half, __half, float>(h, 21, 139, mode);
                softmax<__half>(h, 17, 131, mode);
                softmax<__half>(h, 19, 4096, mode);
            }
        }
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
