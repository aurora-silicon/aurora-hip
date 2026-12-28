#include <cstdio>
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#include <hip/hiprtc.h>
#include <string>
#include <vector>
#define CHECK(x)                                                                                   \
    do {                                                                                           \
        if (!(x)) {                                                                                \
            std::fprintf(stderr, "line %d: %s\n", __LINE__, #x);                                   \
            return 1;                                                                              \
        }                                                                                          \
    } while (0)

int main(int argc, char** argv) {
    hipModule_t module;
    std::vector<char> code;
    std::string bucketName;
    CHECK(hipModuleLoadData(&module, "bad image") == hipErrorInvalidValue);
    CHECK(hipModuleLoadData(&module, "AURORA_HIP_1\ninvalid p deadbeef\n") == hipErrorInvalidValue);
    // Reject overlapping width masks and bits beyond the final pointer.
    CHECK(hipModuleLoadData(
              &module,
              "AURORA_HIP_6\nk p 0 0 0 0 0 0 1 1 0723020300000000000000000000000000000000\n") ==
          hipErrorInvalidValue);
    CHECK(hipModuleLoadData(
              &module,
              "AURORA_HIP_6\nk p 0 0 0 0 0 0 0 2 0723020300000000000000000000000000000000\n") ==
          hipErrorInvalidValue);
    if (argc == 3) {
        bucketName = argv[2];
        CHECK(hipModuleLoad(&module, argv[1]) == hipSuccess);
    } else {
        hiprtcProgram prog;
        size_t size;
        CHECK(!hiprtcCreateProgram(&prog, "__global__ void bad(double* x) {}", "bad.hip", 0,
                                   nullptr, nullptr));
        CHECK(hiprtcCompileProgram(prog, 0, nullptr) == HIPRTC_ERROR_COMPILATION);
        CHECK(!hiprtcGetProgramLogSize(prog, &size));
        std::vector<char> log(size);
        CHECK(!hiprtcGetProgramLog(prog, log.data()));
        CHECK(std::string(log.data()).find("bad.hip") != std::string::npos);
        CHECK(!hiprtcDestroyProgram(&prog) && !prog);
        const char* bounded = "__global__ void __launch_bounds__(32) bound(unsigned* out) {"
                              "out[threadIdx.x] = threadIdx.x + 1u; }";
        CHECK(!hiprtcCreateProgram(&prog, bounded, "bound.hip", 0, nullptr, nullptr));
        CHECK(!hiprtcCompileProgram(prog, 0, nullptr));
        CHECK(!hiprtcGetCodeSize(prog, &size));
        code.resize(size);
        CHECK(!hiprtcGetCode(prog, code.data()));
        CHECK(!hiprtcDestroyProgram(&prog));
        CHECK(!hipModuleLoadData(&module, code.data()));
        hipFunction_t bound;
        CHECK(!hipModuleGetFunction(&bound, module, "bound"));
        int maximum;
        CHECK(!hipFuncGetAttribute(&maximum, HIP_FUNC_ATTRIBUTE_MAX_THREADS_PER_BLOCK, bound));
        CHECK(maximum == 32);
        unsigned* output;
        CHECK(!hipMallocManaged(&output, 32 * sizeof(unsigned)));
        void* params[] = {&output};
        CHECK(hipModuleLaunchKernel(bound, 1, 1, 1, 4, 3, 3, 0, nullptr, params, nullptr) ==
              hipErrorInvalidConfiguration);
        CHECK(!hipModuleLaunchKernel(bound, 1, 1, 1, 32, 1, 1, 0, nullptr, params, nullptr));
        CHECK(!hipDeviceSynchronize());
        CHECK(output[31] == 32);
        CHECK(!hipFree(output));
        CHECK(!hipModuleUnload(module));

        const char* source =
#include "rtc_source.inc"
            ;
        CHECK(!hiprtcCreateProgram(&prog, source, "affine.hip", 0, nullptr, nullptr));
        CHECK(!hiprtcAddNameExpression(prog, "bucket<7>"));
        const char* option = "--unsupported";
        CHECK(hiprtcCompileProgram(prog, 1, &option) == HIPRTC_ERROR_INVALID_OPTION);
        CHECK(!hiprtcCompileProgram(prog, 0, nullptr));
        const char* lowered;
        CHECK(!hiprtcGetLoweredName(prog, "bucket<7>", &lowered));
        bucketName = lowered;
        CHECK(!hiprtcGetCodeSize(prog, &size));
        code.resize(size);
        CHECK(!hiprtcGetCode(prog, code.data()));
        CHECK(!hiprtcDestroyProgram(&prog));
        // Persist every byte reported by the RTC API, including the terminator.
        auto* file = std::tmpfile();
        CHECK(file && code.back() == '\0');
        const auto path = "/proc/self/fd/" + std::to_string(fileno(file));
        CHECK(std::fwrite(code.data(), 1, size, file) == size && !std::fflush(file));
        CHECK(hipModuleLoad(&module, path.c_str()) == hipSuccess);
        hipLibrary_t library{};
        CHECK(!hipLibraryLoadFromFile(&library, path.c_str(), nullptr, nullptr, 0, nullptr, nullptr, 0));
        unsigned entries{};
        CHECK(!hipLibraryGetKernelCount(&entries, library) && entries == 6);
        hipKernel_t kernel{};
        CHECK(!hipLibraryGetKernel(&kernel, library, "twice"));
        int dynamic{};
        CHECK(!hipKernelGetAttribute(&dynamic, HIP_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, kernel, 0));
        CHECK(dynamic >= 256);
        CHECK(!hipLibraryUnload(library));
        hipModule_t bad;
        CHECK(std::fputc('x', file) != EOF && !std::fflush(file));
        CHECK(hipModuleLoad(&bad, path.c_str()) == hipErrorInvalidValue);
        CHECK(hipLibraryLoadFromFile(&library, path.c_str(), nullptr, nullptr, 0, nullptr, nullptr, 0)
              == hipErrorInvalidValue);
        CHECK(hipModuleLoadDataEx(&bad, code.data(), 1, nullptr, nullptr) == hipErrorNotSupported);
        CHECK(!hipModuleLoadDataEx(&bad, code.data(), 0, nullptr, nullptr));
        CHECK(!hipModuleUnload(bad));
        CHECK(!std::fclose(file));
    }
    hipFunction_t fn;
    CHECK(hipModuleGetFunction(&fn, module, "absent") == hipErrorNotFound);
    CHECK(!hipModuleGetFunction(&fn, module, "affine"));
    unsigned count = 0;
    CHECK(!hipModuleGetFunctionCount(&count, module) && count == 6);
    hipFunction_t listed[7]{};
    CHECK(!hipModuleEnumerateFunctions(nullptr, 0, module));
    CHECK(hipModuleEnumerateFunctions(nullptr, 1, module) == hipErrorInvalidValue);
    CHECK(!hipModuleEnumerateFunctions(listed, 2, module));
    CHECK(listed[0] && listed[1] && !listed[2]);
    CHECK(!hipModuleEnumerateFunctions(listed, 7, module));
    CHECK(!listed[6]);
    for (unsigned i = 0; i < count; ++i) {
        const char* name = hipKernelNameRef(listed[i]);
        hipFunction_t named{};
        CHECK(name && !hipModuleGetFunction(&named, module, name) && named == listed[i]);
        if (i) CHECK(std::string(hipKernelNameRef(listed[i - 1])) < name);
    }
    int limit = -1;
    CHECK(!hipFuncGetAttribute(&limit, HIP_FUNC_ATTRIBUTE_MAX_THREADS_PER_BLOCK, fn) &&
          limit == 64);
    CHECK(!hipFuncGetAttribute(&limit, HIP_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, fn) &&
          limit == 0);
    CHECK(hipFuncGetAttribute(&limit, HIP_FUNC_ATTRIBUTE_NUM_REGS, fn) == hipErrorNotSupported);
    float *x, *y, scale = 0.5f, bias = 7.25f;
    CHECK(!hipMallocManaged(&x, 65 * sizeof(float)));
    CHECK(!hipMallocManaged(&y, 67 * sizeof(float)));
    x[0] = y[2] = -76.0f;
    ++x;
    y += 3;
    for (int i = 0; i < 64; ++i)
        x[i] = float(i);
    void* args[] = {&scale, &x, &bias, &y};
    CHECK(hipModuleLaunchKernel(fn, 1, 1, 1, 5, 13, 1, 0, nullptr, args, nullptr) ==
          hipErrorInvalidConfiguration);
    struct Packed {
        float factor;
        float* input;
        float offset;
        float* output;
    } packed{-2.f, x, 5.f, y};
    // Layout is relative to the buffer start. The storage itself need not
    // be pointer aligned and can be discarded immediately after launch.
    unsigned char raw[sizeof(Packed) + 1];
    std::memcpy(raw + 1, &packed, sizeof(packed));
    size_t bytes = sizeof(packed);
    void* extra[] = {HIP_LAUNCH_PARAM_BUFFER_SIZE, &bytes, HIP_LAUNCH_PARAM_BUFFER_POINTER, raw + 1,
                     HIP_LAUNCH_PARAM_END};
    auto launch = [&](void** params, void** config) {
        return hipModuleLaunchKernel(fn, 2, 1, 1, 32, 1, 1, 0, nullptr, params, config);
    };
    CHECK(launch(args, extra) == hipErrorInvalidValue);
    CHECK(launch(nullptr, nullptr) == hipErrorInvalidValue);
    --bytes;
    CHECK(launch(nullptr, extra) == hipErrorInvalidValue);
    ++bytes;
    void* shortList[] = {HIP_LAUNCH_PARAM_END};
    CHECK(launch(nullptr, shortList) == hipErrorInvalidValue);
    extra[2] = HIP_LAUNCH_PARAM_BUFFER_SIZE;
    CHECK(launch(nullptr, extra) == hipErrorInvalidValue);
    extra[2] = HIP_LAUNCH_PARAM_BUFFER_POINTER;
    CHECK(!launch(nullptr, extra));
    std::memset(raw, 0, sizeof(raw));
    CHECK(!hipDeviceSynchronize());
    for (int i = 0; i < 64; ++i)
        CHECK(y[i] == 5.f - 2.f * x[i]);
    CHECK(!hipModuleLaunchKernel(fn, 2, 1, 1, 32, 1, 1, 0, nullptr, args, nullptr));
    CHECK(!hipModuleGetFunction(&fn, module, "twice"));
    CHECK(!hipFuncGetAttribute(&limit, HIP_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, fn) &&
          limit >= 256);
    void* args2[] = {&y};
    CHECK(hipModuleLaunchKernel(fn, 1, 1, 1, 64, 1, 1, 0, nullptr, args2, nullptr) ==
          hipErrorInvalidConfiguration);
    CHECK(!hipModuleLaunchKernel(fn, 1, 1, 1, 64, 1, 1, 256, nullptr, args2, nullptr));
    hipFunction_t expand;
    CHECK(!hipModuleGetFunction(&expand, module, "expand"));
    __half *a, *b;
    float* c;
    CHECK(!hipMallocManaged(&a, 9 * sizeof(__half)));
    CHECK(!hipMallocManaged(&b, 11 * sizeof(__half)));
    CHECK(!hipMallocManaged(&c, 9 * sizeof(float)));
    for (int i = 0; i < 9; ++i)
        a[i] = __float2half(i * 0.25f);
    auto* in = a + 1;
    auto* out = b + 3;
    auto* wide = c + 1;
    b[2] = __float2half(-1.0f);
    c[0] = -1.0f;
    void* mixed[] = {&in, &wide, &out};
    auto result = hipModuleLaunchKernel(expand, 1, 1, 1, 8, 1, 1, 0, nullptr, mixed, nullptr);
    if (auroraHasHalf()) {
        CHECK(!result);
        CHECK(!hipDeviceSynchronize());
        for (int i = 0; i < 8; ++i) {
            CHECK(wide[i] == (i + 1) * 0.25f);
            CHECK(__half2float(out[i]) == wide[i] + 0.5f);
        }
        CHECK(b[2] == -1 && c[0] == -1);
        std::puts("Mixed FP16/FP32 module subviews passed");
    } else {
        CHECK(result == hipErrorNotSupported);
        std::puts("Unsupported FP16 module rejected, FP32 remains available");
    }
    CHECK(!hipFree(a) && !hipFree(b) && !hipFree(c));
    hipFunction_t pack;
    CHECK(!hipModuleGetFunction(&pack, module, "pack"));
    float2* pairs;
    float4* vectors;
    CHECK(!hipMallocManaged(&pairs, 9 * sizeof(float2)));
    CHECK(!hipMallocManaged(&vectors, 9 * sizeof(float4)));
    for (int i = 0; i < 9; ++i)
        pairs[i] = make_float2(float(i), float(2 * i));
    vectors[0] = make_float4(-1, -2, -3, -4);
    auto* first = pairs + 1;
    auto* dest = vectors + 1;
    unsigned n = 8;
    void* vArgs[] = {&first, &n, &dest};
    auto runPack = [&] {
        return hipModuleLaunchKernel(pack, 1, 1, 1, 8, 1, 1, 0, nullptr, vArgs, nullptr);
    };
    CHECK(!runPack() && !hipDeviceSynchronize());
    CHECK(vectors[0].w == -4);
    for (int i = 1; i < 9; ++i)
        CHECK(vectors[i].x == i && vectors[i].y == 2 * i && vectors[i].z == 3 * i &&
              vectors[i].w == -i);
    dest = reinterpret_cast<float4*>(reinterpret_cast<char*>(vectors) + 8);
    CHECK(runPack() == hipErrorInvalidValue);
    dest = vectors;
    first = reinterpret_cast<float2*>(reinterpret_cast<char*>(pairs) + 4);
    CHECK(runPack() == hipErrorInvalidValue);
    CHECK(!hipFree(pairs) && !hipFree(vectors));
    hipFunction_t broadcast;
    CHECK(!hipModuleGetFunction(&broadcast, module, "broadcast"));
    hipDeviceProp_t props{};
    CHECK(!hipGetDeviceProperties(&props, 0));
    unsigned* lanes;
    CHECK(!hipMallocManaged(&lanes, props.warpSize * sizeof(unsigned)));
    void* shuffleArgs[] = {&lanes};
    const auto shuffled = hipModuleLaunchKernel(broadcast, 1, 1, 1, props.warpSize, 1, 1, 0,
                                                nullptr, shuffleArgs, nullptr);
    if (props.hasShuffle) {
        CHECK(!shuffled);
        CHECK(!hipDeviceSynchronize());
        CHECK(lanes[0] < unsigned(props.warpSize));
        for (int i = 1; i < props.warpSize; ++i)
            CHECK(lanes[i] == lanes[0]);
    } else {
        CHECK(shuffled == hipErrorNotSupported);
    }
    CHECK(!hipFree(lanes));

    // Workgroup votes are independent of subgroup support. Validate
    // specialization for several widths using the same module function.
    hipFunction_t bucket;
    CHECK(!hipModuleGetFunction(&bucket, module, bucketName.c_str()));
    CHECK(!hipFuncGetAttribute(&limit, HIP_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES, bucket));
    CHECK(limit == 4);
    unsigned seed = 0xcafef00du;
    int* histogram;
    CHECK(!hipMallocManaged(&histogram, 21 * sizeof(int)));
    void* bucketArgs[] = {&seed, &histogram};
    for (unsigned width : {1u, 37u, 128u}) {
        CHECK(!hipModuleLaunchKernel(bucket, 3, 1, 1, width, 1, 1, 0, nullptr, bucketArgs, nullptr));
        CHECK(!hipDeviceSynchronize());
        int expected[21]{};
        for (unsigned i = 0; i < 3 * width; ++i) {
            unsigned random = seed + 2654435769u * i;
            unsigned bin = unsigned((uint64_t(random) * 7) >> 32);
            ++expected[i / width * 7 + bin];
        }
        for (int i = 0; i < 21; ++i) CHECK(histogram[i] == expected[i]);
        ++seed;
    }
    CHECK(!hipFree(histogram));
    CHECK(!hipModuleUnload(module));
    CHECK(hipModuleGetFunctionCount(&count, module) == hipErrorInvalidResourceHandle);
    CHECK(hipModuleEnumerateFunctions(listed, 6, module) == hipErrorInvalidResourceHandle);
    for (unsigned i = 0; i < 6; ++i) CHECK(!hipKernelNameRef(listed[i]));
    CHECK(hipFuncGetAttribute(&limit, HIP_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES, fn) ==
          hipErrorInvalidResourceHandle);
    CHECK(hipModuleLaunchKernel(fn, 1, 1, 1, 64, 1, 1, 0, nullptr, args2, nullptr) ==
          hipErrorInvalidResourceHandle);
    // A newly loaded image can reuse every underlying allocation. It must
    // never make an old module or kernel handle valid again.
    hipModule_t fresh;
    CHECK((argc == 3 ? hipModuleLoad(&fresh, argv[1]) : hipModuleLoadData(&fresh, code.data())) ==
          hipSuccess);
    hipFunction_t current;
    CHECK(!hipModuleGetFunction(&current, fresh, "twice"));
    CHECK(fresh != module && current != fn);
    CHECK(hipModuleGetFunction(&current, module, "twice") == hipErrorInvalidResourceHandle);
    CHECK(hipModuleLaunchKernel(fn, 1, 1, 1, 64, 1, 1, 256, nullptr, args2, nullptr) ==
          hipErrorInvalidResourceHandle);
    CHECK(hipModuleUnload(module) == hipErrorInvalidResourceHandle);
    CHECK(!hipModuleUnload(fresh));
    CHECK(!hipDeviceSynchronize());
    for (int i = 0; i < 64; ++i)
        CHECK(y[i] == 2 * (scale * x[63 - i] + bias));
    CHECK(x[-1] == -76.0f && y[-1] == -76.0f);
    CHECK(!hipFree(x - 1) && !hipFree(y - 3));
    std::puts("module kernels and mixed argument layout passed");
}
