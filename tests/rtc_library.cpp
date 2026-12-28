// Discover the packed parameter layout of a runtime-compiled kernel and
// use it to launch without a host declaration of the argument structure.
#include <hip/hip_runtime.h>
#include <hip/hip_ext.h>
#include <hip/hiprtc.h>
#include <cstdio>
#include <cstring>
#include <vector>

#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "line %d failed %s\n", __LINE__, #x); return 1; } } while (false)
#define OK(x) CHECK((x) == hipSuccess)

int main() {
    const char* source = R"(
extern "C" __global__ void blend(float gain, const float* x, float offset, float* y) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    y[i] = gain * x[i] + offset;
}
extern "C" __global__ void reset(float* y) { y[threadIdx.x] = 0.f; }
)";
    hiprtcProgram program{};
    CHECK(!hiprtcCreateProgram(&program, source, "library.hip", 0, nullptr, nullptr));
    CHECK(!hiprtcCompileProgram(program, 0, nullptr));
    size_t bytes{};
    CHECK(!hiprtcGetCodeSize(program, &bytes));
    std::vector<char> image(bytes);
    CHECK(!hiprtcGetCode(program, image.data()));
    CHECK(!hiprtcDestroyProgram(&program));
    hipLibrary_t library{};
    OK(hipLibraryLoadData(&library, image.data(), nullptr, nullptr, 0, nullptr, nullptr, 0));
    unsigned count{};
    OK(hipLibraryGetKernelCount(&count, library));
    CHECK(count == 2);
    hipKernel_t kernels[2]{}, blend{};
    OK(hipLibraryEnumerateKernels(kernels, count, library));
    OK(hipLibraryGetKernel(&blend, library, "blend"));
    bool seenBlend = false, seenReset = false;
    for (auto k : kernels) {
        const char* name{};
        OK(hipKernelGetName(&name, k));
        if (!std::strcmp(name, "blend")) seenBlend = true;
        if (!std::strcmp(name, "reset")) seenReset = true;
        hipLibrary_t owner{};
        OK(hipKernelGetLibrary(&owner, k));
        CHECK(owner == library);
    }
    CHECK(seenBlend && seenReset);
    hipFunction_t fn{};
    OK(hipKernelGetFunction(&fn, blend));
    int maxThreads{};
    OK(hipKernelGetAttribute(&maxThreads, HIP_FUNC_ATTRIBUTE_MAX_THREADS_PER_BLOCK, blend, 0));
    CHECK(maxThreads >= 32);
    hipModule_t module{};
    OK(hipLibraryGetModule(&module, library));
    hipFunction_t other{};
    OK(hipModuleGetFunction(&other, module, "blend"));
    CHECK(!std::strcmp(hipKernelNameRef(other), "blend"));
    unsigned total{};
    OK(hipModuleGetFunctionCount(&total, module));
    CHECK(total == 2);
    hipFunction_t entries[2]{};
    OK(hipModuleEnumerateFunctions(entries, total, module));
    hipFunction_t enumerated{};
    for (auto entry : entries) {
        CHECK(entry && hipKernelNameRef(entry));
        if (!std::strcmp(hipKernelNameRef(entry), "blend")) enumerated = entry;
    }
    CHECK(enumerated && entries[0] != entries[1]);
    float *x, *y;
    OK(hipMallocManaged(&x, 128 * sizeof(float)));
    OK(hipMallocManaged(&y, 128 * sizeof(float)));
    for (int i = 0; i < 128; ++i) x[i] = float(i) * .25f;
    float gain = -2.f, bias = 5.f;
    void* args[] = {&gain, &x, &bias, &y};
    size_t expected[] = {sizeof(float), sizeof(x), sizeof(float), sizeof(y)};
    std::vector<unsigned char> packed;
    for (size_t i = 0; i < 4; ++i) {
        size_t offset{}, width{};
        OK(hipKernelGetParamInfo(blend, i, &offset, &width));
        CHECK(width == expected[i] && offset >= packed.size() && offset < 256);
        packed.resize(offset + width);
        std::memcpy(packed.data() + offset, args[i], width);
    }
    size_t size = packed.size();
    void* extra[] = {HIP_LAUNCH_PARAM_BUFFER_POINTER, packed.data(),
                     HIP_LAUNCH_PARAM_BUFFER_SIZE, &size, HIP_LAUNCH_PARAM_END};
    OK(hipModuleLaunchKernel(enumerated, 4,1,1, 32,1,1, 0, nullptr, nullptr, extra));
    OK(hipDeviceSynchronize());
    for (int i = 0; i < 128; ++i) CHECK(y[i] == 5.f - .5f * i);
#ifndef __HIP_PLATFORM_AMD__
    CHECK(fn == other);
    hipKernel_t partial[] = {nullptr, nullptr};
    OK(hipLibraryEnumerateKernels(partial, 1, library));
    CHECK(partial[0] && !partial[1]);
    CHECK(hipLibraryEnumerateKernels(nullptr, 1, library) == hipErrorInvalidValue);
    hipLibrary_t rejected{};
    hipLibraryOption option = hipLibraryBinaryIsPreserved;
    CHECK(hipLibraryLoadData(&rejected, image.data(), nullptr, nullptr, 0, &option, nullptr, 1)
          == hipErrorNotSupported);
    CHECK(!rejected);
    CHECK(hipModuleUnload(module) == hipErrorNotPermitted);
    CHECK(hipKernelGetParamInfo(blend, 4, &size, nullptr) == hipErrorInvalidValue);
    CHECK(hipLibraryGetKernel(&blend, library, "absent") == hipErrorNotFound);
    CHECK(hipKernelGetAttribute(&maxThreads, HIP_FUNC_ATTRIBUTE_MAX_THREADS_PER_BLOCK,
                                blend, 1) == hipErrorInvalidDevice);
    OK(hipKernelGetParamInfo(blend, 1, &size, nullptr));
    CHECK(size == sizeof(void*));
#endif
    hipEvent_t begin{}, end{};
    OK(hipEventCreate(&begin));
    OK(hipEventCreate(&end));
    bias = -3.f;
    OK(hipExtModuleLaunchKernel(fn, 128,1,1, 32,1,1, 0, nullptr, args, nullptr, begin, end, 0));
    OK(hipEventSynchronize(end));
    for (int i = 0; i < 128; ++i) CHECK(y[i] == -3.f - .5f * i);
    OK(hipEventDestroy(begin));
    OK(hipEventDestroy(end));
    bias = 7.f;
    OK(hipLaunchKernel(blend, dim3(4), dim3(32), args, 0, nullptr));
    OK(hipDeviceSynchronize());
    for (int i = 0; i < 128; ++i) CHECK(y[i] == 7.f - .5f * i);
#ifndef __HIP_PLATFORM_AMD__
    // Capture owns the dispatch and must not consult an unloaded library.
    hipGraph_t graph{};
    hipGraphExec_t exec{};
    hipStream_t stream{};
    OK(hipStreamCreate(&stream));
    OK(hipStreamBeginCapture(stream, hipStreamCaptureModeGlobal));
    bias = 19.f;
    OK(hipLaunchKernel(blend, dim3(4), dim3(32), args, 0, stream));
    OK(hipStreamEndCapture(stream, &graph));
    OK(hipGraphInstantiateWithFlags(&exec, graph, 0));
    OK(hipGraphDestroy(graph));
#endif
    OK(hipLibraryUnload(library));
#ifndef __HIP_PLATFORM_AMD__
    // A second load can reuse the original storage. Every borrowed
    // handle from the first load must remain invalid.
    hipLibrary_t fresh{};
    hipKernel_t current{};
    OK(hipLibraryLoadData(&fresh, image.data(), nullptr, nullptr, 0, nullptr, nullptr, 0));
    OK(hipLibraryGetKernel(&current, fresh, "blend"));
    CHECK(fresh != library && current != blend);
    CHECK(hipLibraryUnload(library) == hipErrorInvalidResourceHandle);
    CHECK(hipKernelGetFunction(&other, blend) == hipErrorInvalidResourceHandle);
    CHECK(hipModuleGetFunction(&other, module, "blend") == hipErrorInvalidResourceHandle);
    CHECK(hipModuleLaunchKernel(fn, 4,1,1, 32,1,1, 0, nullptr, args, nullptr) == hipErrorInvalidResourceHandle);
    CHECK(!hipKernelNameRef(fn));
    CHECK(hipLaunchKernel(blend, 4, 32, args) == hipErrorInvalidDeviceFunction);
    bias = 23.f;
    OK(hipLaunchKernel(current, 4, 32, args, 0, stream));
    OK(hipStreamSynchronize(stream));
    for (int i = 0; i < 128; ++i) CHECK(y[i] == 23.f - .5f * i);
    OK(hipLibraryUnload(fresh));
    OK(hipGraphLaunch(exec, stream));
    OK(hipStreamSynchronize(stream));
    for (int i = 0; i < 128; ++i) CHECK(y[i] == 19.f - .5f * i);
    OK(hipGraphExecDestroy(exec));
    OK(hipStreamDestroy(stream));
#endif
    OK(hipFree(x));
    OK(hipFree(y));
    std::puts("HIPRTC library enumeration, parameter offsets and packed launch passed");
}
