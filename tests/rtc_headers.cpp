#include <cstdio>
#include <hip/hip_runtime.h>
#include <hip/hiprtc.h>
#include <string>
#include <vector>
#include <unistd.h>

#define CHECK(x)                                                                                   \
    do {                                                                                           \
        if (!(x)) {                                                                                \
            std::fprintf(stderr, "line %d: %s\n", __LINE__, #x);                                   \
            return 1;                                                                              \
        }                                                                                          \
    } while (0)

int main() {
    hiprtcProgram program{};
    const char* source = R"(
#include "ops/apply.h"
__global__ void apply(int* out) { out[0] = APPLY(7); }
)";
    const char* names[] = {"ops/apply.h", "ops/config.h"};
    char formula[] = "#include \"config.h\"\n#define APPLY(x) ((x) * FACTOR + OFFSET)\n";
    const char* headers[] = {formula, R"(
#if !defined(FACTOR) || defined(BAD) || !defined(__HIPCC_RTC__)
#error missing compile options
#endif
#define OFFSET 2
)"};
    const char* bad[] = {"../outside.h", "/abs.h", "a//b", "", nullptr};
    for (const char* name : bad)
        CHECK(hiprtcCreateProgram(&program, source, nullptr, 1, headers, &name) ==
              HIPRTC_ERROR_INVALID_INPUT);
    const char* duplicate[] = {"x", "x"};
    CHECK(hiprtcCreateProgram(&program, source, nullptr, 2, headers, duplicate) ==
          HIPRTC_ERROR_INVALID_INPUT);
    CHECK(!hiprtcCreateProgram(&program, source, "apply.hip", 2, headers, names));
    formula[0] = 0; // Creation owns a snapshot of every header.
    size_t size;
    for (int factor : {3, -8}) {
        auto define = "-DFACTOR=" + std::to_string(factor);
        const char* options[] = {"-std=c++17", "-DBAD", "-UBAD", define.c_str()};
        CHECK(!hiprtcCompileProgram(program, 4, options));
        CHECK(!hiprtcGetCodeSize(program, &size));
        std::vector<char> code(size);
        CHECK(!hiprtcGetCode(program, code.data()));
        hipModule_t module;
        hipFunction_t apply;
        CHECK(!hipModuleLoadData(&module, code.data()));
        CHECK(!hipModuleGetFunction(&apply, module, "apply"));
        int* out;
        CHECK(!hipMallocManaged(&out, sizeof(int)));
        void* args[] = {&out};
        CHECK(!hipModuleLaunchKernel(apply, 1, 1, 1, 1, 1, 1, 0, nullptr, args, nullptr));
        CHECK(!hipDeviceSynchronize());
        CHECK(*out == 7 * factor + 2);
        CHECK(!hipFree(out));
        CHECK(!hipModuleUnload(module));
    }
    CHECK(hiprtcCompileProgram(program, 0, nullptr) == HIPRTC_ERROR_COMPILATION);
    CHECK(hiprtcGetCodeSize(program, &size) == HIPRTC_ERROR_INVALID_PROGRAM);
    CHECK(!hiprtcGetProgramLogSize(program, &size));
    std::vector<char> log(size);
    CHECK(!hiprtcGetProgramLog(program, log.data()));
    CHECK(std::string(log.data()).find("missing compile options") != std::string::npos);
    CHECK(!hiprtcDestroyProgram(&program));
    // Even with zero options or headers, conditionals must observe RTC mode.
    const char* standalone = R"(
#ifdef __HIPCC_RTC__
#define CONST_VALUE 28
#else
#error expected HIPRTC mode
#endif
__global__ void specialized(int* out) { out[0] = CONST_VALUE; }
)";
    CHECK(!hiprtcCreateProgram(&program, standalone, nullptr, 0, nullptr, nullptr));
    CHECK(!hiprtcCompileProgram(program, 0, nullptr));
    CHECK(!hiprtcGetCodeSize(program, &size));
    CHECK(!hiprtcDestroyProgram(&program));
    // Name an anonymous header via procfs so concurrent runs cannot collide.
    auto* file = std::tmpfile();
    CHECK(file && std::fputs("#define EXTERNAL 19\n", file) >= 0 && !std::fflush(file));
    auto include = "-I   /proc/" + std::to_string(getpid()) + "/fd";
    auto text = "#include <" + std::to_string(fileno(file)) + ">\n" + R"(
#if __cplusplus < 202002L || !defined(__OPTIMIZE__) || defined(BAD) || FACTOR != 9 || EXTERNAL != 19
#error missing compiler options
#endif
__global__ void options(int* out) { out[0] = EXTERNAL + FACTOR; }
)";
    CHECK(!hiprtcCreateProgram(&program, text.c_str(), nullptr, 0, nullptr, nullptr));
    const char* const options[] = {
        include.c_str(), "--std=c++20", "-O2", "-D", "FACTOR=9", "-DBAD", "-U", "BAD",
        "--offload-arch=gfx1151", "--gpu-architecture=compute_80", "-fgpu-rdc", "-ffast-math",
        "-w", "-Wall", "-Werror", "-fPIC", "-mcumode", "-mwavefrontsize64",
        "--hip-device-lib-path=/nonexistent"};
    CHECK(!hiprtcCompileProgram(program, int(std::size(options)), options));
    CHECK(!std::fclose(file));
    for (const char* badOption : {"-I", "-D", "-U", "-Owrong", "--gpu-architecture="})
        CHECK(hiprtcCompileProgram(program, 1, &badOption) == HIPRTC_ERROR_INVALID_OPTION);
    CHECK(!hiprtcDestroyProgram(&program));
    std::puts("HIPRTC nested headers, macro specialization and diagnostics passed");
}
