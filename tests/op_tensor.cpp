// Compare all singleton-axis patterns against a nested-loop NCHW reference.
#include <algorithm>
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

constexpr int N = 2, C = 3, H = 5, W = 7, count = N * C * H * W;

Values samples(int size, int seed) {
    Values result(size);
    for (int i = 0; i < size; ++i) result[i] = float((i * 11 + seed * 13) % 37 - 18) / 8;
    return result;
}

void broadcasts(miopenHandle_t handle, hipStream_t stream, miopenTensorDescriptor_t full,
                miopenTensorDescriptor_t rhs, int mask) {
    const int n = mask & 8 ? N : 1, c = mask & 4 ? C : 1;
    const int h = mask & 2 ? H : 1, w = mask & 1 ? W : 1;
    OK(miopenSet4dTensorDescriptor(rhs, miopenFloat, n, c, h, w));
    const auto left = samples(count, 1), right = samples(n * c * h * w, 2);
    const auto initial = samples(count, 3);
    Buffer a(count), b(right.size()), out(count);
    a.write(left);
    b.write(right);
    for (auto op : {miopenTensorOpAdd, miopenTensorOpMul, miopenTensorOpMin, miopenTensorOpMax}) {
        const float x = -0.75f, y = 1.5f, beta = op == miopenTensorOpMul ? 0.f : -0.25f;
        out.write(beta == 0 ? Values(count, poison) : initial);
        OK(miopenOpTensor(handle, op, &x, full, a.ptr(), &y, rhs, b.ptr(), &beta, full, out.ptr()));
        Values expected(count);
        int i = 0;
        for (int ni = 0; ni < N; ++ni)
            for (int ci = 0; ci < C; ++ci)
                for (int hi = 0; hi < H; ++hi)
                    for (int wi = 0; wi < W; ++wi, ++i) {
                        int j = (((ni % n) * c + ci % c) * h + hi % h) * w + wi % w;
                        float l = x * left[i], r = y * right[j];
                        if (op == miopenTensorOpAdd) expected[i] = l + r;
                        if (op == miopenTensorOpMul) expected[i] = l * r;
                        if (op == miopenTensorOpMin) expected[i] = std::min(l, r);
                        if (op == miopenTensorOpMax) expected[i] = std::max(l, r);
                        expected[i] += beta * initial[i];
                    }
        HIP(hipStreamSynchronize(stream));
        out.check(expected, 0);
    }
    a.check(left, 0);
    b.check(right, 0);
}

void replay(miopenHandle_t handle, hipStream_t stream, miopenTensorDescriptor_t full,
            miopenTensorDescriptor_t rhs) {
    OK(miopenSet4dTensorDescriptor(rhs, miopenFloat, 1, 1, 1, W));
    Buffer a(count), b(W), out(count);
    float one = 1, half = 0.5f, minus = -1, zero = 0;
    hipGraph_t graph{};
    hipGraphExec_t exec{};
    HIP(hipStreamBeginCapture(stream, hipStreamCaptureModeGlobal));
    OK(miopenTransformTensor(handle, &half, full, a.ptr(), &zero, full, out.ptr()));
    OK(miopenOpTensor(handle, miopenTensorOpMul, &one, full, out.ptr(), &one, rhs, b.ptr(),
                      &zero, full, out.ptr()));
    OK(miopenOpTensor(handle, miopenTensorOpAdd, &one, full, a.ptr(), &minus, full, out.ptr(),
                      &half, full, out.ptr()));
    OK(miopenTransformTensor(handle, &minus, full, out.ptr(), &half, full, out.ptr()));
    HIP(hipStreamEndCapture(stream, &graph));
    HIP(hipGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
    HIP(hipGraphDestroy(graph));
    one = half = minus = zero = poison;
    for (int k = 0; k < 2; ++k) {
        const auto left = samples(count, k), right = samples(W, k + 3);
        a.write(left);
        b.write(right);
        out.write(Values(count, poison));
        HIP(hipGraphLaunch(exec, stream));
        HIP(hipStreamSynchronize(stream));
        Values expected(count);
        for (int i = 0; i < count; ++i)
            expected[i] = -0.5f * (left[i] - 0.25f * left[i] * right[i % W]);
        out.check(expected, 0);
        a.check(left, 0);
        b.check(right, 0);
    }
    HIP(hipGraphExecDestroy(exec));
}

void errors(miopenHandle_t handle, miopenTensorDescriptor_t full, miopenTensorDescriptor_t rhs) {
    Buffer a(count), b(count);
    const float one = 1, zero = 0;
    OK(miopenSet4dTensorDescriptor(rhs, miopenFloat, 1, C, 1, 1));
    // Overlapping full-size views, undersized storage and a broadcast
    // input sharing an output would all cause unsafe reads during launch.
    CHECK(miopenTransformTensor(handle, &one, full, a.ptr(), &zero, full, a.ptr() + 1)
          == miopenStatusBadParm);
    CHECK(miopenTransformTensor(handle, &one, full, a.ptr(), &zero, full, b.ptr() + 2)
          == miopenStatusBadParm);
    CHECK(miopenTransformTensor(handle, &one, rhs, a.ptr(), &zero, full, b.ptr())
          == miopenStatusBadParm);
    CHECK(miopenOpTensor(handle, miopenTensorOpAdd, &one, full, a.ptr(), &one, rhs, b.ptr(),
                          &zero, full, b.ptr()) == miopenStatusBadParm);
    CHECK(miopenOpTensor(handle, miopenTensorOpMul, &one, full, a.ptr(), &one, full, b.ptr() + 1,
                          &zero, full, b.ptr()) == miopenStatusBadParm);
    CHECK(miopenOpTensor(handle, miopenTensorOpMul, &one, rhs, a.ptr(), &one, full, b.ptr(),
                          &zero, full, b.ptr()) == miopenStatusBadParm);
    OK(miopenSet4dTensorDescriptor(rhs, miopenFloat, 1, 2, 1, W));
    CHECK(miopenOpTensor(handle, miopenTensorOpAdd, &one, full, a.ptr(), &one, rhs, b.ptr(),
                          &zero, full, a.ptr()) == miopenStatusBadParm);
    CHECK(miopenOpTensor(handle, miopenTensorOpAdd, nullptr, full, a.ptr(), &one, full, b.ptr(),
                          &zero, full, a.ptr()) == miopenStatusBadParm);
}
} // namespace

int main() {
    hipStream_t stream{};
    miopenHandle_t handle{};
    miopenTensorDescriptor_t full{}, rhs{};
    HIP(hipStreamCreate(&stream));
    OK(miopenCreateWithStream(&handle, stream));
    OK(miopenCreateTensorDescriptor(&full));
    OK(miopenCreateTensorDescriptor(&rhs));
    OK(miopenSet4dTensorDescriptor(full, miopenFloat, N, C, H, W));
    for (int mask = 0; mask < 16; ++mask) broadcasts(handle, stream, full, rhs, mask);
    replay(handle, stream, full, rhs);
    errors(handle, full, rhs);
    OK(miopenDestroyTensorDescriptor(rhs));
    OK(miopenDestroyTensorDescriptor(full));
    OK(miopenDestroy(handle));
    HIP(hipStreamDestroy(stream));
    std::puts("MIOpen OpTensor broadcasting, TransformTensor, alias and replay checks passed");
}
