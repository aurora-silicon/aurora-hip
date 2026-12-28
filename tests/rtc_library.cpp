// Discover the packed parameter layout of a runtime-compiled kernel and
// use it to launch without a host declaration of the argument structure.
#include <hip/hip_runtime.h>
#include <hip/hip_ext.h>
#include <hip/hiprtc.h>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "line %d failed %s\n", __LINE__, #x); return 1; } } while (false)
#define OK(x) CHECK((x) == hipSuccess)

#ifndef __HIP_PLATFORM_AMD__
// Device variables live as long as their module. Initializers, host access,
// unreferenced variables and linking must all agree on the same storage.
static int build(const char* source, std::vector<char>& image) {
    hiprtcProgram program{};
    CHECK(!hiprtcCreateProgram(&program, source, "globals.hip", 0, nullptr, nullptr));
    if (hiprtcCompileProgram(program, 0, nullptr)) {
        size_t size{};
        hiprtcGetProgramLogSize(program, &size);
        std::string log(size, '\0');
        if (size) hiprtcGetProgramLog(program, log.data());
        std::fprintf(stderr, "%s\n", log.c_str());
        return 1;
    }
    size_t size{};
    CHECK(!hiprtcGetCodeSize(program, &size));
    image.resize(size);
    CHECK(!hiprtcGetCode(program, image.data()));
    CHECK(!hiprtcDestroyProgram(&program));
    return 0;
}

static int globalsTest() {
    std::vector<char> first, second;
    CHECK(!build(R"(
__device__ int offset = 40;
__device__ double spare[3] = {1, 2, 3};
__device__ int zeros[4];
extern "C" __global__ void bump(int* out) { out[0] = ++offset; zeros[1] = offset; }
)", first));
    CHECK(!build("extern \"C\" __global__ void two(int* out) { out[0] = 2; }", second));
    // Link through the driver API so that the merged image is covered too.
    hipLinkState_t link{};
    OK(hipLinkCreate(0, nullptr, nullptr, &link));
    OK(hipLinkAddData(link, hipJitInputSpirv, first.data(), first.size(), "first", 0, nullptr, nullptr));
    CHECK(hipLinkAddData(link, hipJitInputSpirv, nullptr, 0, "none", 0, nullptr, nullptr) ==
          hipErrorInvalidValue);
    OK(hipLinkAddData(link, hipJitInputSpirv, second.data(), second.size(), "second", 0, nullptr, nullptr));
    void* linked{};
    size_t linkedSize{};
    OK(hipLinkComplete(link, &linked, &linkedSize));
    CHECK(linked && linkedSize > first.size());
    int* out{};
    OK(hipMallocManaged(&out, sizeof(int)));
    void* args[] = {&out};
    for (const void* image : {static_cast<const void*>(first.data()), static_cast<const void*>(linked)}) {
        hipModule_t module{}, other{};
        OK(hipModuleLoadFatBinary(&module, image));
        OK(hipModuleLoadData(&other, image));
        hipDeviceptr_t offset{}, spare{}, zeros{}, separate{};
        size_t bytes{};
        OK(hipModuleGetGlobal(&offset, &bytes, module, "offset"));
        CHECK(offset && bytes == sizeof(int));
        OK(hipModuleGetGlobal(&spare, &bytes, module, "spare"));
        CHECK(bytes == 3 * sizeof(double));
        OK(hipModuleGetGlobal(&zeros, &bytes, module, "zeros"));
        CHECK(bytes == 4 * sizeof(int));
        OK(hipModuleGetGlobal(&separate, nullptr, other, "offset"));
        CHECK(separate != offset);
        CHECK(hipModuleGetGlobal(&separate, nullptr, module, "absent") == hipErrorNotFound);
        double values[3]{};
        OK(hipMemcpy(values, reinterpret_cast<void*>(spare), sizeof(values), hipMemcpyDeviceToHost));
        CHECK(values[0] == 1 && values[1] == 2 && values[2] == 3);
        hipFunction_t bump{};
        OK(hipModuleGetFunction(&bump, module, "bump"));
        OK(hipModuleLaunchKernel(bump, 1,1,1, 1,1,1, 0, nullptr, args, nullptr));
        OK(hipDeviceSynchronize());
        CHECK(*out == 41);
        int host = 70, seen[4]{};
        OK(hipMemcpy(reinterpret_cast<void*>(offset), &host, sizeof(host), hipMemcpyHostToDevice));
        OK(hipModuleLaunchKernel(bump, 1,1,1, 1,1,1, 0, nullptr, args, nullptr));
        OK(hipMemcpy(seen, reinterpret_cast<void*>(zeros), sizeof(seen), hipMemcpyDeviceToHost));
        CHECK(*out == 71 && !seen[0] && seen[1] == 71 && !seen[2] && !seen[3]);
        OK(hipModuleGetFunction(&bump, other, "bump"));
        OK(hipModuleLaunchKernel(bump, 1,1,1, 1,1,1, 0, nullptr, args, nullptr));
        OK(hipDeviceSynchronize());
        CHECK(*out == 41);
        OK(hipModuleUnload(other));
        OK(hipModuleUnload(module));
        // Unloading releases the storage with the module.
        hipPointerAttribute_t attributes{};
        OK(hipPointerGetAttributes(&attributes, reinterpret_cast<void*>(offset)));
        CHECK(attributes.type == hipMemoryTypeUnregistered);
    }
    OK(hipLinkDestroy(link));
    CHECK(hipLinkDestroy(link) == hipErrorInvalidHandle);
    // One partial group per dimension runs only the requested threads.
    std::vector<char> image;
    CHECK(!build("extern \"C\" __global__ void count(int* out) { atomicAdd(out, blockDim.x); }", image));
    hipModule_t module{};
    hipFunction_t count{};
    OK(hipModuleLoadData(&module, image.data()));
    OK(hipModuleGetFunction(&count, module, "count"));
    *out = 0;
    OK(hipExtModuleLaunchKernel(count, 3,1,1, 64,1,1, 0, nullptr, args, nullptr));
    OK(hipDeviceSynchronize());
    CHECK(*out == 9);
    CHECK(hipExtModuleLaunchKernel(count, 65,1,1, 64,1,1, 0, nullptr, args, nullptr) ==
          hipErrorInvalidValue);
    OK(hipModuleUnload(module));
    OK(hipFree(out));
    // The lookup must work without dlsym, which cannot see a static runtime.
    void* entry{};
    int version{};
    OK(hipRuntimeGetVersion(&version));
    OK(hipGetProcAddress("hipModuleUnload", &entry, version, 0, nullptr));
    CHECK(entry == reinterpret_cast<void*>(&hipModuleUnload));
    hipDriverProcAddressQueryResult status{};
    CHECK(hipGetProcAddress("hipNoSuchFunction", &entry, version, 0, &status) == hipErrorNotFound || !entry);
    CHECK(status == HIP_GET_PROC_ADDRESS_SYMBOL_NOT_FOUND);
    return 0;
}

// Compile without a host launch. The high half of q must survive both
// argument APIs and the narrow arguments must not consume adjacent bytes.
static int packedTest() {
    const char* source = R"(
#include <hip/hip_runtime.h>
struct Acc { unsigned value; __device__ void add(unsigned n) { value += n; } };
template<class T>
__global__ void collect(T* out, unsigned char b, unsigned short w, unsigned long long q) {
    Acc a{0};
    if constexpr (sizeof(T) == 4) {
        for (unsigned i = 0; i < b; ++i) a.add(w);
        out[0] = a.value + (q >> 32);
    }
}
extern "C" __global__ void idle() {}
)";
    hiprtcProgram program{};
    CHECK(!hiprtcCreateProgram(&program, source, "collect.hip", 0, nullptr, nullptr));
    CHECK(!hiprtcAddNameExpression(program, "&collect<unsigned>"));
    const char* options[] = {"-std=c++17", "-O2", "-fno-gpu-rdc", "-munsafe-fp-atomics",
                             "-Wno-unused-parameter", "--offload-arch=gfx1151"};
    CHECK(!hiprtcCompileProgram(program, int(std::size(options)), options));
    const char* name{};
    CHECK(!hiprtcGetLoweredName(program, "collect<unsigned>", &name));
    size_t size{};
    CHECK(!hiprtcGetCodeSize(program, &size));
    std::vector<char> image(size);
    CHECK(!hiprtcGetCode(program, image.data()));
    hipLibrary_t lib{};
    OK(hipLibraryLoadData(&lib, image.data(), nullptr, nullptr, 0, nullptr, nullptr, 0));
    hipKernel_t kernel{};
    OK(hipLibraryGetKernel(&kernel, lib, name));
    CHECK(!hiprtcDestroyProgram(&program));
    struct Params {
        unsigned* out;
        unsigned char b;
        unsigned short w;
        unsigned long long q;
    } p{nullptr, 3, 257, 7ull << 32};
    OK(hipMallocManaged(&p.out, sizeof(unsigned)));
    void* args[] = {&p.out, &p.b, &p.w, &p.q};
    size_t widths[] = {sizeof(p.out), sizeof(p.b), sizeof(p.w), sizeof(p.q)};
    for (unsigned i = 0; i < 4; ++i) {
        size_t offset{}, width{};
        OK(hipKernelGetParamInfo(kernel, i, &offset, &width));
        CHECK(width == widths[i] && reinterpret_cast<char*>(&p) + offset == args[i]);
    }
    hipFunction_t fn{};
    OK(hipKernelGetFunction(&fn, kernel));
    OK(hipModuleLaunchKernel(fn, 1,1,1, 1,1,1, 0, nullptr, args, nullptr));
    OK(hipDeviceSynchronize());
    CHECK(*p.out == 778);
    p.q = 12ull << 32;
    size = sizeof(p);
    void* extra[] = {HIP_LAUNCH_PARAM_BUFFER_POINTER, &p, HIP_LAUNCH_PARAM_BUFFER_SIZE, &size,
                     HIP_LAUNCH_PARAM_END};
    OK(hipModuleLaunchKernel(fn, 1,1,1, 1,1,1, 0, nullptr, nullptr, extra));
    OK(hipLibraryGetKernel(&kernel, lib, "idle"));
    OK(hipKernelGetFunction(&fn, kernel));
    OK(hipModuleLaunchKernel(fn, 1,1,1, 1,1,1, 0, nullptr, nullptr, nullptr));
    OK(hipDeviceSynchronize());
    CHECK(*p.out == 783);
    OK(hipFree(p.out));
    OK(hipLibraryUnload(lib));

    OK(hipLibraryLoadData(&lib, "invalid image", nullptr, nullptr, 0, nullptr, nullptr, 0));
    CHECK(hipLibraryGetKernel(&kernel, lib, "idle") == hipErrorInvalidImage);
    OK(hipLibraryUnload(lib));
    return 0;
}

static int linkTest(std::vector<char>& image) {
    static_assert(HIPRTC_JIT_INPUT_LLVM_BITCODE == 100 && HIPRTC_JIT_IR_TO_ISA_OPT_EXT == 10000);
    constexpr auto bitcode = HIPRTC_JIT_INPUT_LLVM_BITCODE;
    hiprtcLinkState link{};
    hiprtcJIT_option hints[] = {HIPRTC_JIT_IR_TO_ISA_OPT_EXT, HIPRTC_JIT_IR_TO_ISA_OPT_COUNT_EXT};
    const char* flags[] = {"-mllvm", "-inline-threshold=1"};
    void* values[] = {flags, reinterpret_cast<void*>(2)};
    CHECK(hiprtcLinkCreate(0, nullptr, nullptr, nullptr) == HIPRTC_ERROR_INVALID_INPUT);
    CHECK(hiprtcLinkCreate(2, hints, nullptr, &link) == HIPRTC_ERROR_INVALID_INPUT);
    CHECK(!hiprtcLinkCreate(2, hints, values, &link));
    void* result{};
    size_t bytes{};
    CHECK(hiprtcLinkComplete(link, nullptr, nullptr) == HIPRTC_ERROR_INVALID_INPUT);
    CHECK(hiprtcLinkComplete(link, &result, &bytes) == HIPRTC_ERROR_LINKING);
    CHECK(hiprtcLinkAddData(link, bitcode, nullptr, 0, nullptr, 0, nullptr, nullptr) ==
          HIPRTC_ERROR_INVALID_INPUT);
    CHECK(hiprtcLinkAddData(link, HIPRTC_JIT_INPUT_CUBIN, image.data(), image.size(), nullptr,
                            0, nullptr, nullptr) == HIPRTC_ERROR_INVALID_INPUT);
    CHECK(hiprtcLinkAddFile(link, bitcode, "/dev/null/missing", 0, nullptr, nullptr) ==
          HIPRTC_ERROR_PROGRAM_CREATION_FAILURE);
    CHECK(!hiprtcLinkAddData(link, bitcode, image.data(), image.size(), nullptr, 0, nullptr, nullptr));
    CHECK(!hiprtcLinkComplete(link, &result, &bytes));
    CHECK(bytes == image.size() && !std::memcmp(result, image.data(), bytes));
    CHECK(!hiprtcLinkDestroy(link));
    CHECK(hiprtcLinkDestroy(link) == HIPRTC_ERROR_INVALID_INPUT);
    CHECK(hiprtcLinkComplete(link, &result, nullptr) == HIPRTC_ERROR_INVALID_INPUT);

    // Merge an unbounded v6 object and a v7 object with launch bounds. Both
    // inputs can go away before completion, and the link before execution.
    const char* source = R"(
extern "C" __global__ void __launch_bounds__(32) increment(float* y) {
    y[threadIdx.x] += 1.f;
}
)";
    hiprtcProgram program{};
    const char* rdc = "-fgpu-rdc";
    CHECK(!hiprtcCreateProgram(&program, source, nullptr, 0, nullptr, nullptr));
    CHECK(!hiprtcCompileProgram(program, 1, &rdc));
    CHECK(!hiprtcGetBitcodeSize(program, &bytes));
    std::vector<char> object(bytes);
    CHECK(!hiprtcGetBitcode(program, object.data()));
    CHECK(!hiprtcDestroyProgram(&program));
    auto* file = std::tmpfile();
    CHECK(file && std::fwrite(image.data(), 1, image.size(), file) == image.size());
    CHECK(!std::fflush(file));
    auto path = "/proc/self/fd/" + std::to_string(fileno(file));
    CHECK(!hiprtcLinkCreate(0, nullptr, nullptr, &link));
    CHECK(!hiprtcLinkAddFile(link, bitcode, path.c_str(), 0, nullptr, nullptr));
    CHECK(!std::fclose(file));
    CHECK(!hiprtcLinkAddData(link, bitcode, object.data(), bytes - 1, "increment", 0, nullptr, nullptr));
    object[0] = 'X';
    CHECK(!hiprtcLinkComplete(link, &result, &bytes));
    CHECK(bytes > image.size() && !static_cast<char*>(result)[bytes - 1]);
    hipModule_t module{};
    OK(hipModuleLoadDataEx(&module, result, 0, nullptr, nullptr));
    CHECK(!hiprtcLinkDestroy(link));
    unsigned count{};
    OK(hipModuleGetFunctionCount(&count, module));
    CHECK(count == 3);
    hipFunction_t reset{}, increment{};
    OK(hipModuleGetFunction(&reset, module, "reset"));
    OK(hipModuleGetFunction(&increment, module, "increment"));
    int grid{}, block{}, active{};
    OK(hipModuleOccupancyMaxPotentialBlockSizeWithFlags(&grid, &block, increment, 0, 16,
                                                        hipOccupancyDefault));
    CHECK(grid > 0 && block == 16);
    OK(hipModuleOccupancyMaxActiveBlocksPerMultiprocessorWithFlags(
        &active, increment, 32, 0, hipOccupancyDisableCachingOverride));
    CHECK(active > 0);
    int bound{};
    OK(hipFuncGetAttribute(&bound, HIP_FUNC_ATTRIBUTE_MAX_THREADS_PER_BLOCK, increment));
    CHECK(bound == 32);
    float* y;
    OK(hipMallocManaged(&y, 32 * sizeof(float)));
    for (int i = 0; i < 32; ++i) y[i] = -1.f;
    void* args[] = {&y};
    CHECK(hipExtModuleLaunchKernel(nullptr, 1,1,1, 1,1,1, 0, nullptr, args, nullptr) ==
          hipErrorInvalidResourceHandle);
    CHECK(hipExtModuleLaunchKernel(reset, 0,1,1, 1,1,1, 0, nullptr, args, nullptr) ==
          hipErrorInvalidValue);
    CHECK(hipExtModuleLaunchKernel(reset, 1,1,1, 0,1,1, 0, nullptr, args, nullptr) ==
          hipErrorInvalidConfiguration);
    CHECK(hipExtModuleLaunchKernel(reset, 1,1,1, UINT32_MAX,1,1, 0, nullptr, args, nullptr) ==
          hipErrorInvalidConfiguration);
    OK(hipModuleLaunchKernel(reset, 1,1,1, 32,1,1, 0, nullptr, args, nullptr));
    CHECK(hipModuleLaunchCooperativeKernel(nullptr, 1,1,1, 32,1,1, 0, nullptr, args) ==
          hipErrorInvalidResourceHandle);
    CHECK(hipModuleLaunchCooperativeKernel(increment, 0,1,1, 32,1,1, 0, nullptr, args) ==
          hipErrorInvalidValue);
    CHECK(hipModuleLaunchCooperativeKernel(increment, 1,1,1, 33,1,1, 0, nullptr, args) ==
          hipErrorInvalidValue);
    CHECK(hipModuleLaunchCooperativeKernel(increment, 65535,65535,1, 32,1,1, 0, nullptr, args) ==
          hipErrorCooperativeLaunchTooLarge);
    OK(hipModuleLaunchCooperativeKernel(increment, 1,1,1, 32,1,1, 0, nullptr, args));
    OK(hipDeviceSynchronize());
    for (int i = 0; i < 32; ++i) CHECK(y[i] == 1.f);
    OK(hipFree(y));
    OK(hipModuleUnload(module));
    CHECK(hipModuleOccupancyMaxPotentialBlockSize(&grid, &block, increment, 0, 0) ==
          hipErrorInvalidResourceHandle);

    CHECK(!hiprtcLinkCreate(0, nullptr, nullptr, &link));
    for (int i = 0; i < 2; ++i)
        CHECK(!hiprtcLinkAddData(link, bitcode, image.data(), image.size(), nullptr, 0, nullptr, nullptr));
    CHECK(hiprtcLinkComplete(link, &result, &bytes) == HIPRTC_ERROR_LINKING);
    CHECK(!hiprtcLinkDestroy(link));
    return 0;
}
#endif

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
#ifndef __HIP_PLATFORM_AMD__
    CHECK(!linkTest(image));
    CHECK(!packedTest());
    CHECK(!globalsTest());
#endif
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
