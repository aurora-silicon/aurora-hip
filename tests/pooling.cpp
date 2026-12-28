// Pooling backward gathers on the device. The CPU reference enumerates
// complete padded windows and scatters gradients to their contributors.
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
template<class T>
struct Buffer {
    T* base{};
    size_t size;
    explicit Buffer(size_t count) : size(count + 2) { HIP(hipMalloc(&base, size * sizeof(T))); }
    T* ptr() { return base + 1; }
    void write(const std::vector<T>& v) {
        CHECK(v.size() == size);
        HIP(hipMemcpy(base, v.data(), size * sizeof(T), hipMemcpyHostToDevice));
    }
    void check(const std::vector<T>& expected, double tol = 0) {
        CHECK(expected.size() == size);
        std::vector<T> actual(size);
        HIP(hipMemcpy(actual.data(), base, size * sizeof(T), hipMemcpyDeviceToHost));
        for (size_t i = 0; i < size; ++i) {
            double bound = (i == 0 || i + 1 == size) ? 0 : tol * (1 + std::abs(double(expected[i])));
            if (!(std::abs(double(actual[i]) - double(expected[i])) <= bound)) {
                std::fprintf(stderr, "index %zu expected %.9g got %.9g\n",
                             i, double(expected[i]), double(actual[i]));
                std::exit(1);
            }
        }
    }
    ~Buffer() { HIP(hipFree(base)); }
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;
};

struct Geometry {
    int h, w, kh, kw, ph, pw, sh, sw;
};

using Values = std::vector<float>;
void run(miopenHandle_t handle, hipStream_t stream, Geometry g, miopenPoolingMode_t mode,
         miopenPoolingWorkspaceIndexMode_t index) {
    miopenPoolingDescriptor_t pool{};
    miopenTensorDescriptor_t x{}, y{};
    OK(miopenCreatePoolingDescriptor(&pool));
    OK(miopenCreateTensorDescriptor(&x));
    OK(miopenCreateTensorDescriptor(&y));
    OK(miopenSet4dTensorDescriptor(x, miopenFloat, 2, 3, g.h, g.w));
    int n, c, oh, ow;
    CHECK(miopenGetPoolingForwardOutputDim(pool, x, &n, &c, &oh, &ow) == miopenStatusNotInitialized);
    CHECK(miopenSet2dPoolingDescriptor(pool, mode, 3, 2, 0, 0, 0, 1) == miopenStatusBadParm);
    CHECK(miopenSet2dPoolingDescriptor(pool, mode, 2, 3, 2, 0, 1, 1) == miopenStatusBadParm);
    CHECK(miopenSetPoolingIndexType(pool, miopenIndexUint8) == miopenStatusNotImplemented);
    OK(miopenSetPoolingIndexType(pool, miopenIndexUint32));
    OK(miopenSetPoolingWorkSpaceIndexMode(pool, index));
    OK(miopenSet2dPoolingDescriptor(pool, mode, g.kh, g.kw, g.ph, g.pw, g.sh, g.sw));
    miopenIndexType_t actualType;
    miopenPoolingWorkspaceIndexMode_t actualIndex;
    miopenPoolingMode_t actualMode;
    int kh, kw, ph, pw, sh, sw;
    OK(miopenGetPoolingIndexType(pool, &actualType));
    OK(miopenGetPoolingWorkSpaceIndexMode(pool, &actualIndex));
    OK(miopenGet2dPoolingDescriptor(pool, &actualMode, &kh, &kw, &ph, &pw, &sh, &sw));
    CHECK(actualType == miopenIndexUint32 && index == actualIndex && mode == actualMode);
    CHECK(kh == g.kh && kw == g.kw && ph == g.ph && pw == g.pw && sh == g.sh && sw == g.sw);
    OK(miopenGetPoolingForwardOutputDim(pool, x, &n, &c, &oh, &ow));
    CHECK(n == 2 && c == 3);
    CHECK(oh == (g.h + 2 * ph - kh) / sh + 1 && ow == (g.w + 2 * pw - kw) / sw + 1);
    OK(miopenSet4dTensorDescriptor(y, miopenFloat, n, c, oh, ow));
    const int inputs = n * c * g.h * g.w, outputs = n * c * oh * ow;
    const bool maxPool = mode == miopenPoolingMax;
    size_t bytes = 111;
    OK(miopenPoolingGetWorkSpaceSizeV2(pool, y, &bytes));
    CHECK(bytes == (maxPool ? outputs * sizeof(unsigned) : 0));
    Buffer<float> input(inputs), output(outputs), upstream(outputs), gradient(inputs);
    Buffer<unsigned> mask(outputs);
    void* workspace = maxPool ? mask.ptr() : nullptr;
    const float one = 1, zero = 0;
    if (maxPool) {
        CHECK(miopenPoolingForward(handle, pool, &one, x, input.ptr(), &zero, y, output.ptr(),
                                    true, workspace, bytes - 1) == miopenStatusBadParm);
        CHECK(miopenPoolingForward(handle, pool, &one, x, input.ptr(), &zero, y, output.ptr(),
                                    true, output.ptr(), bytes) == miopenStatusBadParm);
        CHECK(miopenPoolingBackward(handle, pool, &one, y, output.ptr(), y, upstream.ptr(),
            x, input.ptr(), &zero, x, gradient.ptr(), nullptr) == miopenStatusBadParm);
    }
    // A padded stride-one pool can preserve the input shape. Deliberately
    // vary the batch dimension to guarantee an incompatible descriptor.
    OK(miopenSet4dTensorDescriptor(y, miopenFloat, n + 1, c, oh, ow));
    CHECK(miopenPoolingForward(handle, pool, &one, x, input.ptr(), &zero, y, output.ptr(),
                                false, nullptr, 0) == miopenStatusBadParm);
    OK(miopenSet4dTensorDescriptor(y, miopenFloat, n, c, oh, ow));
    CHECK(miopenPoolingBackward(handle, pool, &one, y, output.ptr(), y, upstream.ptr(),
            x, input.ptr(), &zero, x, gradient.ptr() + 2, workspace) == miopenStatusBadParm);

    // Replay with a different maximum in each window. Forward must replace
    // all saved indices before backward consumes them.
    const float a = -0.75f, b = 0.5f;
    hipGraph_t graph{};
    hipGraphExec_t exec{};
    HIP(hipStreamBeginCapture(stream, hipStreamCaptureModeGlobal));
    OK(miopenPoolingForward(handle, pool, &a, x, input.ptr(), &b, y, output.ptr(), true, workspace, bytes));
    OK(miopenPoolingBackward(handle, pool, &a, y, output.ptr(), y, upstream.ptr(), x, input.ptr(),
                             &b, x, gradient.ptr(), workspace));
    HIP(hipStreamEndCapture(stream, &graph));
    HIP(hipGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
    HIP(hipGraphDestroy(graph));
    for (int pass = 0; pass < 2; ++pass) {
        Values vx(inputs + 2, 71), vy(outputs + 2, 72), dy(outputs + 2, 73), dx(inputs + 2, 74);
        std::vector<unsigned> indices(outputs + 2, 0xdeadbeefu);
        std::vector<double> grads(inputs + 2);
        for (int i = 1; i <= inputs; ++i) {
            // Include negative-only windows, ties and multiple batch items.
            vx[i] = pass ? float((i * 17) % 29 - 14) / 4 : -float(1 + i % 3);
            dx[i] = float(i % 9 - 4) / 4;
        }
        for (int j = 1; j <= outputs; ++j) {
            vy[j] = float(j % 13 - 6) / 4;
            dy[j] = float(j * 7 % 17 - 8) / 8;
        }
        input.write(vx);
        upstream.write(dy);
        mask.write(indices);
        output.write(vy);
        gradient.write(dx);
        HIP(hipGraphLaunch(exec, stream));
        HIP(hipStreamSynchronize(stream));

        Values unscaled(outputs + 2, 72);
        for (int plane = 0; plane < n * c; ++plane)
            for (int oy = 0; oy < oh; ++oy)
                for (int ox = 0; ox < ow; ++ox) {
                    int j = 1 + (plane * oh + oy) * ow + ox;
                    std::vector<int> members;
                    int best = -1;
                    double sum = 0;
                    for (int r = 0; r < kh; ++r)
                        for (int s = 0; s < kw; ++s) {
                            int iy = oy * sh + r - ph, ix = ox * sw + s - pw;
                            if (iy < 0 || iy >= g.h || ix < 0 || ix >= g.w) continue;
                            int i = 1 + (plane * g.h + iy) * g.w + ix;
                            members.push_back(i);
                            sum += vx[i];
                            if (maxPool && (best < 0 || vx[i] > vx[best])) {
                                best = i;
                                indices[j] = unsigned(index == miopenPoolingWorkspaceIndexImage
                                                      ? iy * g.w + ix : r * kw + s);
                            }
                        }
                    CHECK(!members.empty());
                    if (maxPool) {
                        unscaled[j] = vx[best];
                        grads[best] += dy[j];
                    } else {
                        double count = mode == miopenPoolingAverage ? int(members.size()) : kh * kw;
                        unscaled[j] = float(sum / count);
                        for (int i : members) grads[i] += dy[j] / count;
                    }
                    vy[j] = a * unscaled[j] + b * vy[j];
                }
        for (int i = 1; i <= inputs; ++i) dx[i] = float(a * grads[i] + b * dx[i]);
        output.check(vy, 2e-6);
        gradient.check(dx, 2e-6);
        mask.check(indices);
        input.check(vx);
        upstream.check(dy);

        // Zero beta must skip poisoned destinations. Inference with no
        // workspace leaves the training mask intact for the same input.
        std::fill(vy.begin() + 1, vy.end() - 1, std::numeric_limits<float>::quiet_NaN());
        std::fill(dx.begin() + 1, dx.end() - 1, std::numeric_limits<float>::quiet_NaN());
        gradient.write(dx);
        output.write(vy);
        OK(miopenPoolingForward(handle, pool, &one, x, input.ptr(), &zero, y, output.ptr(), false, nullptr, 0));
        OK(miopenPoolingBackward(handle, pool, &one, y, output.ptr(), y, upstream.ptr(), x, input.ptr(),
                                 &zero, x, gradient.ptr(), workspace));
        HIP(hipStreamSynchronize(stream));
        for (int i = 1; i <= inputs; ++i) dx[i] = float(grads[i]);
        output.check(unscaled, 2e-6);
        gradient.check(dx, 2e-6);
    }
    HIP(hipGraphExecDestroy(exec));
    OK(miopenDestroyPoolingDescriptor(pool));
    OK(miopenDestroyTensorDescriptor(x));
    OK(miopenDestroyTensorDescriptor(y));
}
} // namespace

int main() {
    hipStream_t stream{};
    miopenHandle_t handle{};
    HIP(hipStreamCreate(&stream));
    OK(miopenCreateWithStream(&handle, stream));
    for (auto g : {Geometry{7, 9, 3, 2, 1, 1, 1, 2}, Geometry{6, 8, 2, 3, 0, 1, 3, 4},
                   Geometry{5, 7, 3, 3, 1, 1, 1, 1}}) {
        run(handle, stream, g, miopenPoolingMax, miopenPoolingWorkspaceIndexMask);
        run(handle, stream, g, miopenPoolingMax, miopenPoolingWorkspaceIndexImage);
        run(handle, stream, g, miopenPoolingAverage, miopenPoolingWorkspaceIndexMask);
        run(handle, stream, g, miopenPoolingAverageInclusive, miopenPoolingWorkspaceIndexMask);
    }
    OK(miopenDestroy(handle));
    HIP(hipStreamDestroy(stream));
    std::puts("MIOpen max, average, indices, backward scatter and graph checks passed");
}
