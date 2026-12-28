// Capture host scalars by value while reading updated scale inputs at replay.
#include <hip/hip_runtime.h>
#include <miopen/miopen.h>

#include <algorithm>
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
    constexpr int count = 2 * 3 * 5 * 17;
    constexpr float guard = 87.5f;
    const float poison = std::numeric_limits<float>::quiet_NaN();
    hipStream_t stream{};
    miopenHandle_t handle{};
    miopenTensorDescriptor_t desc{};
    HIP(hipStreamCreate(&stream));
    OK(miopenCreateWithStream(&handle, stream));
    OK(miopenCreateTensorDescriptor(&desc));

    // Use 4-byte-aligned subviews to exercise descriptor offset handling.
    float* base{};
    HIP(hipMallocManaged(&base, (2 * count + 3) * sizeof(float)));
    float* filled = base + 1;
    float* scaled = filled + count + 1;
    float value = -1.375f, factor = 0.75f;
    for (auto operation : {miopenSetTensor, miopenScaleTensor})
        CHECK(operation(handle, desc, filled, &value) == miopenStatusNotInitialized);
    OK(miopenSet4dTensorDescriptor(desc, miopenFloat, 2, 3, 5, 17));
    for (auto operation : {miopenSetTensor, miopenScaleTensor}) {
        CHECK(operation(nullptr, desc, filled, &value) == miopenStatusNotInitialized);
        CHECK(operation(handle, nullptr, filled, &value) == miopenStatusBadParm);
        CHECK(operation(handle, desc, nullptr, &value) == miopenStatusBadParm);
        CHECK(operation(handle, desc, filled, nullptr) == miopenStatusBadParm);
        CHECK(operation(handle, desc, scaled + 2, &value) == miopenStatusBadParm);
        CHECK(operation(handle, desc, reinterpret_cast<char*>(filled) + 1, &value) ==
              miopenStatusBadParm);
        CHECK(operation(handle, desc, &factor, &value) == miopenStatusBadParm);
    }

    auto guards = [&] {
        CHECK(base[0] == guard && filled[count] == guard && scaled[count] == guard);
    };
    std::fill_n(base, 2 * count + 3, guard);
    std::fill_n(filled, count, poison);
    OK(miopenSetTensor(handle, desc, filled, &value));
    HIP(hipStreamSynchronize(stream));
    for (int i = 0; i < count; ++i)
        CHECK(filled[i] == value);
    guards();

    hipGraph_t graph{};
    hipGraphExec_t exec{};
    HIP(hipStreamBeginCapture(stream, hipStreamCaptureModeGlobal));
    OK(miopenSetTensor(handle, desc, filled, &value));
    OK(miopenScaleTensor(handle, desc, filled, &factor));
    OK(miopenScaleTensor(handle, desc, scaled, &factor));
    HIP(hipStreamEndCapture(stream, &graph));
    HIP(hipGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
    HIP(hipGraphDestroy(graph));

    const float capturedValue = value, capturedFactor = factor;
    value = 100;
    factor = -17;
    OK(miopenDestroyTensorDescriptor(desc));
    OK(miopenDestroy(handle));
    std::vector<float> expected(count);
    for (int pass = 1; pass <= 3; ++pass) {
        std::fill_n(filled, count, poison);
        for (int i = 0; i < count; ++i) {
            const float x = float((i * 13 + pass * 7) % 85 - 42) / 8.0f;
            scaled[i] = x;
            expected[i] = x * capturedFactor;
        }
        HIP(hipGraphLaunch(exec, stream));
        HIP(hipStreamSynchronize(stream));
        for (int i = 0; i < count; ++i) {
            CHECK(filled[i] == capturedValue * capturedFactor);
            CHECK(scaled[i] == expected[i]);
        }
        guards();
    }
    HIP(hipGraphExecDestroy(exec));
    HIP(hipFree(base));
    HIP(hipStreamDestroy(stream));
}
