// Cross-check the output-centric Vulkan kernel with an input-centric CPU
// scatter, including asymmetric geometry and per-group channel boundaries.
#include <miopen/miopen.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <vector>

#define CHECK(expr) do { if (!(expr)) { \
    std::fprintf(stderr, "line %d: %s failed\n", __LINE__, #expr); std::exit(1); \
} } while (false)
#define OK(call) do { auto result = (call); if (result != miopenStatusSuccess) { \
    std::fprintf(stderr, "%s: %s\n", #call, miopenGetErrorString(result)); std::exit(1); \
} } while (false)

namespace {
using Values = std::vector<float>;

struct Buffer {
    float* ptr{};
    size_t count;
    explicit Buffer(const Values& data) : count(data.size()) {
        CHECK(hipMalloc(&ptr, count * sizeof(float)) == hipSuccess);
        write(data);
    }
    void write(const Values& data) {
        CHECK(data.size() == count);
        CHECK(hipMemcpy(ptr, data.data(), count * sizeof(float), hipMemcpyHostToDevice) == hipSuccess);
    }
    void check(const Values& expected) const {
        Values actual(count);
        CHECK(hipMemcpy(actual.data(), ptr, count * sizeof(float), hipMemcpyDeviceToHost) == hipSuccess);
        for (size_t i = 0; i < count; ++i)
            if (actual[i] != expected[i]) {
                std::fprintf(stderr, "index %zu expected %g got %g\n", i, expected[i], actual[i]);
                std::exit(1);
            }
    }
    ~Buffer() { CHECK(hipFree(ptr) == hipSuccess); }
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;
};

struct Config {
    int n, c, h, w, outputs, kh, kw, ph, pw, sh, sw, dh, dw, groups;
};

void run(miopenHandle_t handle, Config s, float alpha, float beta) {
    miopenTensorDescriptor_t x{}, weights{}, y{}, bias{};
    miopenConvolutionDescriptor_t conv{};
    OK(miopenCreateTensorDescriptor(&x));
    OK(miopenCreateTensorDescriptor(&weights));
    OK(miopenCreateTensorDescriptor(&y));
    OK(miopenCreateTensorDescriptor(&bias));
    OK(miopenCreateConvolutionDescriptor(&conv));
    const int local = s.c / s.groups, per = s.outputs / s.groups;
    OK(miopenSet4dTensorDescriptor(x, miopenFloat, s.n, s.c, s.h, s.w));
    const int dims[] = {s.outputs, local, s.kh, s.kw};
    const int strides[] = {local * s.kh * s.kw, s.kh * s.kw, s.kw, 1};
    OK(miopenSetTensorDescriptor(weights, miopenFloat, 4, dims, strides));
    OK(miopenSet4dTensorDescriptor(bias, miopenFloat, 1, s.outputs, 1, 1));
    int rank, d[4], st[4];
    miopenDataType_t type;
    OK(miopenGetTensorDescriptorSize(weights, &rank));
    CHECK(rank == 4);
    OK(miopenGetTensorDescriptor(weights, &type, d, st));
    CHECK(type == miopenFloat);
    for (int i = 0; i < 4; ++i) CHECK(d[i] == dims[i] && st[i] == strides[i]);

    OK(miopenInitConvolutionDescriptor(conv, miopenConvolution, s.ph, s.pw, s.sh, s.sw, s.dh, s.dw));
    OK(miopenSetConvolutionGroupCount(conv, s.groups));
    int n, outputs, oh, ow, groups;
    OK(miopenGetConvolutionGroupCount(conv, &groups));
    CHECK(groups == s.groups);
    OK(miopenGetConvolutionForwardOutputDim(conv, x, weights, &n, &outputs, &oh, &ow));
    CHECK(n == s.n && outputs == s.outputs);
    CHECK(oh == (s.h + 2 * s.ph - 1 - (s.kh - 1) * s.dh) / s.sh + 1);
    CHECK(ow == (s.w + 2 * s.pw - 1 - (s.kw - 1) * s.dw) / s.sw + 1);
    OK(miopenSet4dTensorDescriptor(y, miopenFloat, n, outputs, oh, ow));
    size_t bytes = 1;
    OK(miopenConvolutionForwardGetWorkSpaceSize(handle, weights, x, conv, y, &bytes));
    CHECK(bytes == 0);
    OK(miopenGetTensorNumBytes(y, &bytes));
    const int total = n * outputs * oh * ow;
    CHECK(bytes == total * sizeof(float));

    // Start each tensor at a nonzero offset and protect its far end too.
    Values input(s.n * s.c * s.h * s.w + 2, 30), filter(s.outputs * local * s.kh * s.kw + 4, 40);
    Values output(total + 3, 50), b(s.outputs + 2, 60);
    for (size_t i = 1; i < input.size() - 1; ++i) input[i] = (int(i * 7 % 23) - 11) / 8.0f;
    for (size_t i = 3; i < filter.size() - 1; ++i) filter[i] = (int(i * 5 % 17) - 8) / 4.0f;
    for (int i = 0; i < total; ++i)
        output[i + 2] = beta ? float(i % 9 - 4) : std::numeric_limits<float>::quiet_NaN();
    for (int i = 0; i < s.outputs; ++i) b[1 + i] = (i - 3) / 4.0f;

    Buffer dx(input), dw(filter), dy(output), db(b);
    if (s.groups == 1) {
        int found = 0;
        miopenConvAlgoPerf_t perf{};
        OK(miopenFindConvolutionForwardAlgorithm(handle, x, dx.ptr + 1, weights, dw.ptr + 3, conv,
                                                 y, dy.ptr + 2, 1, &found, &perf, nullptr, 0, false));
        CHECK(found == 1 && perf.fwd_algo == miopenConvolutionFwdAlgoDirect &&
              perf.memory == 0 && perf.time >= 0 && std::isfinite(perf.time));
        dy.write(output);
    }
    OK(miopenConvolutionForward(handle, &alpha, x, dx.ptr + 1, weights, dw.ptr + 3,
                                conv, miopenConvolutionFwdAlgoDirect, &beta, y, dy.ptr + 2, nullptr, 0));
    Values upstream(total + 2, 70);
    std::vector<double> reference(total), gx(input.size()), gw(filter.size()), gb(b.size());
    for (int i = 0; i < total; ++i) {
        upstream[i + 1] = float(i * 11 % 17 - 8) / 4;
        gb[1 + (i / (oh * ow)) % outputs] += upstream[i + 1];
    }
    for (int batch = 0; batch < s.n; ++batch)
        for (int ic = 0; ic < s.c; ++ic)
            for (int iy = 0; iy < s.h; ++iy)
                for (int ix = 0; ix < s.w; ++ix) {
                    const int src = 1 + ((batch * s.c + ic) * s.h + iy) * s.w + ix;
                    const auto v = input[src];
                    for (int r = 0; r < s.kh; ++r)
                        for (int k = 0; k < s.kw; ++k) {
                            int row = iy + s.ph - r * s.dh;
                            int col = ix + s.pw - k * s.dw;
                            if (row < 0 || col < 0 || row % s.sh || col % s.sw) continue;
                            row /= s.sh;
                            col /= s.sw;
                            if (row >= oh || col >= ow) continue;
                            for (int ch = 0; ch < per; ++ch) {
                                const int oc = (ic / local) * per + ch;
                                const int wi = ((oc * local + ic % local) * s.kh + r) * s.kw + k;
                                const int dst = ((batch * outputs + oc) * oh + row) * ow + col;
                                reference[dst] += double(v) * filter[3 + wi];
                                gx[src] += double(upstream[dst + 1]) * filter[3 + wi];
                                gw[3 + wi] += double(upstream[dst + 1]) * v;
                            }
                        }
                }
    // Dyadic values and short dot products have exact FP32 results.
    for (int i = 0; i < total; ++i)
        output[2 + i] = float(alpha * reference[i] + beta * (i % 9 - 4));
    dy.check(output);

    const float one = 1, zero = 0;
    OK(miopenConvolutionForwardBias(handle, &one, bias, db.ptr + 1, &zero, y, dy.ptr + 2));
    for (int i = 0; i < total; ++i) output[2 + i] += b[1 + (i / (oh * ow)) % outputs];
    dy.check(output);

    // Each contribution to the CPU scatter also contributes to its two
    // partial derivatives. Test scaling and preserve the guard intervals.
    auto destination = [beta](size_t count, size_t prefix) {
        Values v(count, 80);
        for (size_t i = prefix; i + 1 < count; ++i)
            v[i] = beta ? 2.f : std::numeric_limits<float>::quiet_NaN();
        return v;
    };
    auto expected = [alpha, beta](const std::vector<double>& ref, size_t prefix) {
        Values v(ref.size(), 80);
        for (size_t i = prefix; i + 1 < ref.size(); ++i) v[i] = float(alpha * ref[i] + beta * 2);
        return v;
    };
    Buffer gradY(upstream), gradX(destination(input.size(), 1)), gradW(destination(filter.size(), 3)),
           gradB(destination(b.size(), 1));
    OK(miopenConvolutionBackwardDataGetWorkSpaceSize(handle, y, weights, conv, x, &bytes));
    CHECK(bytes == 0);
    bytes = 1;
    OK(miopenConvolutionBackwardWeightsGetWorkSpaceSize(handle, y, x, conv, weights, &bytes));
    CHECK(bytes == 0);
    OK(miopenConvolutionBackwardData(handle, &alpha, y, gradY.ptr + 1, weights, dw.ptr + 3, conv,
        miopenConvolutionBwdDataAlgoDirect, &beta, x, gradX.ptr + 1, nullptr, 0));
    OK(miopenConvolutionBackwardWeights(handle, &alpha, y, gradY.ptr + 1, x, dx.ptr + 1, conv,
        miopenConvolutionBwdWeightsAlgoDirect, &beta, weights, gradW.ptr + 3, nullptr, 0));
    OK(miopenConvolutionBackwardBias(handle, &alpha, y, gradY.ptr + 1, &beta, bias, gradB.ptr + 1));
    CHECK(miopenConvolutionBackwardData(handle, &alpha, y, gradY.ptr + 1, weights, dw.ptr + 3, conv,
        miopenConvolutionBwdDataAlgoFFT, &beta, x, gradX.ptr + 1, nullptr, 0) == miopenStatusNotImplemented);
    CHECK(miopenConvolutionBackwardWeights(handle, &alpha, y, gradY.ptr + 1, x, dx.ptr + 1, conv,
        miopenConvolutionBwdWeightsAlgoGEMM, &beta, weights, gradW.ptr + 3, nullptr, 0)
        == miopenStatusNotImplemented);
    CHECK(miopenConvolutionBackwardBias(handle, &alpha, y, gradY.ptr + 1, &beta, bias, gradY.ptr + 1)
        == miopenStatusBadParm);
    gradX.check(expected(gx, 1));
    gradW.check(expected(gw, 3));
    gradB.check(expected(gb, 1));
    gradY.check(upstream);
    dx.check(input);
    dw.check(filter);
    db.check(b);

    CHECK(miopenConvolutionForward(handle, &one, x, dx.ptr + 1, weights, dw.ptr + 3, conv,
                                   miopenConvolutionFwdAlgoFFT, &zero, y, dy.ptr + 2, nullptr, 0)
          == miopenStatusNotImplemented);
    CHECK(miopenConvolutionForward(handle, &one, x, dx.ptr + 1, weights, dw.ptr + 3, conv,
                                   miopenConvolutionFwdAlgoDirect, &zero, y, dy.ptr + 4, nullptr, 0)
          == miopenStatusBadParm);
    CHECK(miopenConvolutionForwardBias(handle, &one, bias, dy.ptr + 2, &zero, y, dy.ptr + 2)
          == miopenStatusBadParm);
    dy.check(output);
    OK(miopenDestroyConvolutionDescriptor(conv));
    for (auto desc : {x, weights, y, bias}) OK(miopenDestroyTensorDescriptor(desc));
}

void invalid() {
    miopenTensorDescriptor_t x{}, w{};
    miopenConvolutionDescriptor_t conv{};
    OK(miopenCreateTensorDescriptor(&x));
    OK(miopenCreateTensorDescriptor(&w));
    OK(miopenCreateConvolutionDescriptor(&conv));
    int n, c, h, width;
    auto dim = [&] { return miopenGetConvolutionForwardOutputDim(conv, x, w, &n, &c, &h, &width); };
    CHECK(dim() == miopenStatusNotInitialized);
    CHECK(miopenSet4dTensorDescriptor(x, miopenBFloat16, 1, 1, 1, 1) == miopenStatusNotImplemented);
    CHECK(miopenSet4dTensorDescriptor(x, miopenFloat, INT32_MAX, INT32_MAX, 3, 3) == miopenStatusBadParm);
    CHECK(miopenSet4dTensorDescriptorEx(x, miopenFloat, 1, 2, 3, 4, 25, 12, 4, 1)
          == miopenStatusNotImplemented);
    CHECK(miopenInitConvolutionDescriptor(conv, miopenTranspose, 0, 0, 1, 1, 1, 1) == miopenStatusNotImplemented);
    CHECK(miopenInitConvolutionDescriptor(conv, miopenConvolution, 0, 0, 0, 1, 1, 1) == miopenStatusBadParm);
    OK(miopenSet4dTensorDescriptor(x, miopenFloat, 1, 4, 4, 5));
    OK(miopenSet4dTensorDescriptor(w, miopenFloat, 6, 2, 3, 3));
    OK(miopenInitConvolutionDescriptor(conv, miopenConvolution, 0, 0, 1, 1, 1, 1));
    CHECK(dim() == miopenStatusBadParm);
    CHECK(miopenSetConvolutionGroupCount(conv, 0) == miopenStatusBadParm);
    OK(miopenSetConvolutionGroupCount(conv, 3));
    CHECK(dim() == miopenStatusBadParm);
    OK(miopenSetConvolutionGroupCount(conv, 2));
    OK(dim());
    OK(miopenInitConvolutionDescriptor(conv, miopenConvolution, 0, 0, 1, 1, INT32_MAX, 1));
    OK(miopenSetConvolutionGroupCount(conv, 2));
    CHECK(dim() == miopenStatusBadParm);
    OK(miopenDestroyTensorDescriptor(x));
    OK(miopenDestroyTensorDescriptor(w));
    OK(miopenDestroyConvolutionDescriptor(conv));
}
} // namespace

int main() {
    miopenHandle_t handle{};
    hipStream_t stream{}, selected{};
    CHECK(hipStreamCreate(&stream) == hipSuccess);
    OK(miopenCreateWithStream(&handle, stream));
    OK(miopenGetStream(handle, &selected));
    CHECK(selected == stream);
    run(handle, {2, 3, 9, 8, 5, 3, 3, 1, 1, 1, 1, 1, 1, 1}, 1, 0);
    run(handle, {2, 4, 7, 9, 6, 3, 2, 1, 2, 1, 2, 2, 1, 2}, -0.75f, 0.5f);
    run(handle, {1, 5, 8, 11, 10, 2, 3, 0, 1, 2, 1, 1, 2, 5}, 1, 0);
    run(handle, {3, 4, 5, 7, 2, 1, 1, 0, 0, 1, 1, 1, 1, 1}, 1, 0);
    invalid();
    OK(miopenDestroy(handle));
    CHECK(hipStreamDestroy(stream) == hipSuccess);
    std::puts("MIOpen NCHW direct, grouped, depthwise and bias forward and gradient CPU checks passed");
}
