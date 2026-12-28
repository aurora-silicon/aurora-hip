#include <cstdio>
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
    CHECK(hipModuleLoadData(&module, "bad image") == hipErrorInvalidValue);
    CHECK(hipModuleLoadData(&module, "AURORA_HIP_1\ninvalid p deadbeef\n") == hipErrorInvalidValue);
    if (argc == 2) {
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
        const char* source =
#include "rtc_source.inc"
            ;
        CHECK(!hiprtcCreateProgram(&prog, source, "affine.hip", 0, nullptr, nullptr));
        const char* option = "--unsupported";
        CHECK(hiprtcCompileProgram(prog, 1, &option) == HIPRTC_ERROR_INVALID_OPTION);
        CHECK(!hiprtcCompileProgram(prog, 0, nullptr));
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
        hipModule_t bad;
        CHECK(std::fputc('x', file) != EOF && !std::fflush(file));
        CHECK(hipModuleLoad(&bad, path.c_str()) == hipErrorInvalidValue);
        CHECK(!std::fclose(file));
    }
    hipFunction_t fn;
    CHECK(hipModuleGetFunction(&fn, module, "absent") == hipErrorNotFound);
    CHECK(!hipModuleGetFunction(&fn, module, "affine"));
    float *x, *y, scale = 0.5f, bias = 7.25f;
    CHECK(!hipMallocManaged(&x, 65 * sizeof(float)));
    CHECK(!hipMallocManaged(&y, 67 * sizeof(float)));
    x[0] = y[2] = -76.0f;
    ++x;
    y += 3;
    for (int i = 0; i < 64; ++i)
        x[i] = float(i);
    void* args[] = {&scale, &x, &bias, &y};
    CHECK(!hipModuleLaunchKernel(fn, 2, 1, 1, 32, 1, 1, 0, nullptr, args, nullptr));
    CHECK(!hipModuleGetFunction(&fn, module, "twice"));
    void* args2[] = {&y};
    CHECK(hipModuleLaunchKernel(fn, 1, 1, 1, 64, 1, 1, 0, nullptr, args2, nullptr) ==
          hipErrorInvalidConfiguration);
    CHECK(!hipModuleLaunchKernel(fn, 1, 1, 1, 64, 1, 1, 256, nullptr, args2, nullptr));
    CHECK(!hipModuleUnload(module));
    CHECK(hipModuleLaunchKernel(fn, 1, 1, 1, 64, 1, 1, 0, nullptr, args2, nullptr) ==
          hipErrorInvalidResourceHandle);
    // A newly loaded image can reuse every underlying allocation. It must
    // never make an old module or kernel handle valid again.
    hipModule_t fresh;
    CHECK((argc == 2 ? hipModuleLoad(&fresh, argv[1]) : hipModuleLoadData(&fresh, code.data())) ==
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
    std::puts("two module kernels and mixed argument layout passed");
}
