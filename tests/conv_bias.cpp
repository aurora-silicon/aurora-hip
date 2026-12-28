// Find both direct gradient algorithms, then capture them alongside bias
// broadcast and reduction. A 1x1 filter gives a compact independent reference.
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

int main() {
    constexpr int n = 2, c = 3, k = 5, plane = 17, nx = n * c * plane, ny = n * k * plane,
                  nw = k * c;
    constexpr float one = 1, zero = 0, alpha = -.5f, beta = .25f;
    constexpr auto bad = miopenStatusBadParm;
    hipStream_t stream{};
    HIP(hipStreamCreate(&stream));
    miopenHandle_t h{};
    OK(miopenCreateWithStream(&h, stream));
    auto tensor = [](int batches, int channels, int width) {
        miopenTensorDescriptor_t d{};
        OK(miopenCreateTensorDescriptor(&d));
        OK(miopenSet4dTensorDescriptor(d, miopenFloat, batches, channels, 1, width));
        return d;
    };
    auto xd = tensor(n, c, plane), yd = tensor(n, k, plane), wd = tensor(k, c, 1),
         bd = tensor(1, k, 1);
    miopenConvolutionDescriptor_t conv{};
    OK(miopenCreateConvolutionDescriptor(&conv));
    OK(miopenInitConvolutionDescriptor(conv, miopenConvolution, 0, 0, 1, 1, 1, 1));
    float* base{};
    constexpr int total = 2 * (nx + ny + nw + k);
    HIP(hipMallocManaged(&base, (total + 2) * sizeof(float)));
    float *x = base + 1, *w = x + nx, *dy = w + nw, *b = dy + ny;
    float *dx = b + k, *dw = dx + nx, *y = dw + nw, *db = y + ny;
    base[0] = base[total + 1] = -123;
    std::vector<float> refX(nx), refW(nw), refB(k), refY(ny);
    auto prepare = [&](int pass) {
        for (int i = 0; i < total / 2; ++i)
            x[i] = float((i * 11 + pass * 7) % 23 - 11) / 8;
        std::fill_n(dx, nx + nw, std::numeric_limits<float>::quiet_NaN());
        std::fill(refX.begin(), refX.end(), 0);
        std::fill(refW.begin(), refW.end(), 0);
        for (int o = 0; o < k; ++o) {
            db[o] = float(o - pass);
            refB[o] = beta * db[o];
            for (int batch = 0; batch < n; ++batch)
                for (int p = 0; p < plane; ++p) {
                    int oi = (batch * k + o) * plane + p;
                    y[oi] = float((oi + pass) % 9);
                    refY[oi] = y[oi] + b[o];
                    refB[o] += alpha * dy[oi];
                    for (int i = 0; i < c; ++i) {
                        int xi = (batch * c + i) * plane + p;
                        refX[xi] += dy[oi] * w[o * c + i];
                        refW[o * c + i] += dy[oi] * x[xi];
                    }
                }
        }
    };

    prepare(0);
    int found = 7;
    miopenConvAlgoPerf_t data[2]{}, weights[2]{};
    data[1].memory = weights[1].memory = 1234;
    CHECK(miopenFindConvolutionBackwardDataAlgorithm(h, yd, dy, wd, w, conv, xd, dx, 0, &found,
                                                     data, nullptr, 0, false) == bad);
    CHECK(miopenFindConvolutionBackwardWeightsAlgorithm(h, yd, dy, xd, x, conv, wd, dw, 1, nullptr,
                                                        weights, nullptr, 0, false) == bad);
    CHECK(miopenFindConvolutionBackwardDataAlgorithm(h, yd, dy, wd, w, conv, xd, dy, 1, &found,
                                                     data, nullptr, 0, false) == bad);
    CHECK(found == 0);
    CHECK(miopenFindConvolutionBackwardWeightsAlgorithm(h, yd, dy, xd, x, conv, bd, dw, 1, &found,
                                                        weights, nullptr, 0, false) == bad);
    CHECK(found == 0);
    CHECK(miopenConvolutionForwardBias(h, &one, bd, y, &zero, yd, y) == bad);
    CHECK(miopenConvolutionBackwardBias(h, &one, yd, dy, &zero, xd, dx) == bad);
    OK(miopenFindConvolutionBackwardDataAlgorithm(h, yd, dy, wd, w, conv, xd, dx, 2, &found, data,
                                                  nullptr, 0, false));
    CHECK(found == 1 && data[0].bwd_data_algo == miopenConvolutionBwdDataAlgoDirect);
    CHECK(std::equal(refX.begin(), refX.end(), dx));
    OK(miopenFindConvolutionBackwardWeightsAlgorithm(h, yd, dy, xd, x, conv, wd, dw, 2, &found,
                                                     weights, nullptr, 0, true));
    CHECK(found == 1 && weights[0].bwd_weights_algo == miopenConvolutionBwdWeightsAlgoDirect);
    CHECK(std::equal(refW.begin(), refW.end(), dw));
    for (auto perf : {data, weights}) {
        CHECK(perf[0].memory == 0 && perf[0].time >= 0 && std::isfinite(perf[0].time));
        CHECK(perf[1].memory == 1234);
    }

    hipGraph_t graph{};
    hipGraphExec_t exec{};
    HIP(hipStreamBeginCapture(stream, hipStreamCaptureModeGlobal));
    OK(miopenConvolutionForwardBias(h, &one, bd, b, &zero, yd, y));
    OK(miopenConvolutionBackwardData(h, &one, yd, dy, wd, w, conv, data[0].bwd_data_algo, &zero, xd,
                                     dx, nullptr, 0));
    OK(miopenConvolutionBackwardWeights(h, &one, yd, dy, xd, x, conv, weights[0].bwd_weights_algo,
                                        &zero, wd, dw, nullptr, 0));
    OK(miopenConvolutionBackwardBias(h, &alpha, yd, dy, &beta, bd, db));
    HIP(hipStreamEndCapture(stream, &graph));
    HIP(hipGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
    HIP(hipGraphDestroy(graph));
    for (int pass = 1; pass <= 3; ++pass) {
        prepare(pass);
        HIP(hipGraphLaunch(exec, stream));
        HIP(hipStreamSynchronize(stream));
        CHECK(std::equal(refX.begin(), refX.end(), dx));
        CHECK(std::equal(refW.begin(), refW.end(), dw));
        CHECK(std::equal(refY.begin(), refY.end(), y));
        CHECK(std::equal(refB.begin(), refB.end(), db));
        CHECK(base[0] == -123 && base[total + 1] == -123);
    }
    HIP(hipGraphExecDestroy(exec));
    HIP(hipFree(base));
    for (auto d : {xd, yd, wd, bd})
        OK(miopenDestroyTensorDescriptor(d));
    OK(miopenDestroyConvolutionDescriptor(conv));
    OK(miopenDestroy(h));
    HIP(hipStreamDestroy(stream));
}
