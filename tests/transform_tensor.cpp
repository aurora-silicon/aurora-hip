// Exercise the size_t descriptor API and a transfer followed by a compute
// dispatch. All tensors are disjoint subviews of one managed allocation.
#ifndef MIOPEN_BETA_API
#define MIOPEN_BETA_API
#endif
#include <hip/hip_runtime.h>
#include <miopen/miopen.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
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
    constexpr size_t dims[] = {2, 3, 5, 17};
    constexpr size_t strides[] = {255, 85, 17, 1};
    constexpr size_t count = 510;
    constexpr auto bad = miopenStatusBadParm;
    constexpr auto unsupported = miopenStatusNotImplemented;
    miopenHandle_t h{};
    hipStream_t stream{};
    HIP(hipStreamCreate(&stream));
    OK(miopenCreateWithStream(&h, stream));
    miopenTensorDescriptor_t a{}, b{};
    OK(miopenCreateTensorDescriptor(&a));
    OK(miopenCreateTensorDescriptor(&b));
    OK(miopenSetTensorDescriptorV2(a, miopenFloat, 4, dims, nullptr));
    OK(miopenSetTensorDescriptorV2(b, miopenFloat, 4, dims, strides));

    constexpr size_t huge = std::numeric_limits<size_t>::max();
    const size_t oversized[] = {huge, 1, 1, 1};
    const size_t overflow[] = {1, 65536, 65536, 1};
    const size_t padded[] = {270, 90, 18, 1};
    CHECK(miopenSetTensorDescriptorV2(nullptr, miopenFloat, 4, dims, strides) == bad);
    CHECK(miopenSetTensorDescriptorV2(b, miopenFloat, 4, nullptr, strides) == bad);
    CHECK(miopenSetTensorDescriptorV2(b, miopenFloat, 4, oversized, nullptr) == bad);
    CHECK(miopenSetTensorDescriptorV2(b, miopenFloat, 4, overflow, nullptr) == bad);
    CHECK(miopenSetTensorDescriptorV2(b, miopenFloat, 4, dims, oversized) == bad);
    CHECK(miopenSetTensorDescriptorV2(b, miopenFloat, 4, dims, padded) == unsupported);
    CHECK(miopenSetTensorDescriptorV2(b, miopenFloat, 3, dims, nullptr) == unsupported);
    CHECK(miopenSetTensorDescriptorV2(b, miopenBFloat16, 4, dims, nullptr) == unsupported);
    // Invalid updates must leave the last successfully configured shape intact.
    int lengths[4], steps[4];
    miopenDataType_t type{};
    OK(miopenGetTensorDescriptor(b, &type, lengths, steps));
    CHECK(type == miopenFloat);
    for (int i = 0; i < 4; ++i) {
        CHECK(lengths[i] == int(dims[i]));
        CHECK(steps[i] == int(strides[i]));
    }
    size_t bytes{};
    OK(miopenGetTensorNumBytes(b, &bytes));
    CHECK(bytes == count * sizeof(float));

    float* base{};
    HIP(hipMallocManaged(&base, (3 * count + 4) * sizeof(float)));
    float *x = base + 1, *tmp = x + count + 1, *y = tmp + count + 1;
    constexpr float guard = -9876.25f;
    base[0] = x[count] = tmp[count] = y[count] = guard;
    float one = 1, zero = 0;
    CHECK(miopenTransformTensor(h, nullptr, a, x, &zero, b, tmp) == bad);
    CHECK(miopenTransformTensor(h, &one, a, x, nullptr, b, tmp) == bad);
    CHECK(miopenTransformTensor(h, &one, a, x, &zero, b, x + 1) == bad);
    CHECK(miopenTransformTensor(h, &one, a, x, &zero, b, y + 2) == bad);
    CHECK(miopenTransformTensor(h, &one, a, y + 2, &zero, b, x) == bad);
    OK(miopenSet4dTensorDescriptor(b, miopenFloat, 2, 3, 17, 5));
    CHECK(miopenTransformTensor(h, &one, a, x, &zero, b, tmp) == bad);
    OK(miopenSetTensorDescriptorV2(b, miopenFloat, 4, dims, strides));

    const uint32_t patterns[] = {0u, 0x80000000u, 1u, 0x7f800000u, 0xff800000u, 0x7fc12345u};
    for (size_t i = 0; i < count; ++i)
        std::memcpy(x + i, &patterns[i % 6], sizeof(float));
    OK(miopenTransformTensor(h, &one, a, x, &zero, b, tmp));
    HIP(hipStreamSynchronize(stream));
    CHECK(std::memcmp(x, tmp, bytes) == 0);

    float alpha = -1.25f, beta = .375f;
    hipGraph_t graph{};
    hipGraphExec_t exec{};
    HIP(hipStreamBeginCapture(stream, hipStreamCaptureModeGlobal));
    OK(miopenTransformTensor(h, &one, a, x, &zero, b, tmp));
    OK(miopenTransformTensor(h, &alpha, b, tmp, &beta, a, y));
    HIP(hipStreamEndCapture(stream, &graph));
    HIP(hipGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
    HIP(hipGraphDestroy(graph));
    OK(miopenDestroyTensorDescriptor(a));
    OK(miopenDestroyTensorDescriptor(b));
    OK(miopenDestroy(h));
    one = zero = alpha = beta = -11;
    std::vector<float> ref(count);
    for (int pass = 1; pass <= 3; ++pass) {
        for (int i = 0; i < int(count); ++i) {
            x[i] = float((i * 7 + pass) % 23 - 11) / 8;
            tmp[i] = std::numeric_limits<float>::quiet_NaN();
            y[i] = float((i * 13 + pass) % 31 - 15) / 4;
            ref[i] = -1.25f * x[i] + .375f * y[i];
        }
        HIP(hipGraphLaunch(exec, stream));
        HIP(hipStreamSynchronize(stream));
        CHECK(std::memcmp(x, tmp, bytes) == 0);
        CHECK(std::equal(ref.begin(), ref.end(), y));
        CHECK(base[0] == guard && x[count] == guard && tmp[count] == guard && y[count] == guard);
    }
    HIP(hipGraphExecDestroy(exec));
    HIP(hipFree(base));
    HIP(hipStreamDestroy(stream));
}
