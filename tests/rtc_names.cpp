// Resolve template specializations through public HIPRTC entry points.
// The concrete symbol spellings are deliberately opaque to the client.
#include <hip/hip_runtime.h>
#include <hip/hiprtc.h>
#include <cstdio>
#include <cstring>
#include <vector>

#define CHECK(expr) do { if (!(expr)) { \
    std::fprintf(stderr, "line %d failed %s\n", __LINE__, #expr); return 1; \
} } while (false)

int main() {
    const char* source = R"(
template<class T, int N>
__global__ void plus_n(T* x) { x[threadIdx.x] += T(N); }
template<class Input, int Scale, class Output>
__global__ void convert(const Input* src, Output* dst) {
    unsigned i = threadIdx.x;
    dst[i] = static_cast<Output>(__ldg(src + i) * static_cast<Input>(Scale));
}
template<class T>
__global__ void unused(T* x) { x[0] = T(0); }
extern "C" __global__ void negate(float* x) { x[threadIdx.x] = -x[threadIdx.x]; }
)";
    hiprtcProgram p;
    CHECK(!hiprtcCreateProgram(&p, source, "names.hip", 0, nullptr, nullptr));
    const char* names[] = {"plus_n<float, 7>", "plus_n<float, 3>", "negate"};
    const char* conversion = "convert<float, 3, int>";
    CHECK(!hiprtcAddNameExpression(p, conversion));
    const char* symbol = nullptr;
    for (auto name : names) CHECK(!hiprtcAddNameExpression(p, name));
#ifndef __HIP_PLATFORM_AMD__
    CHECK(hiprtcAddNameExpression(p, nullptr) == HIPRTC_ERROR_INVALID_INPUT);
    CHECK(hiprtcAddNameExpression(p, "  \t") == HIPRTC_ERROR_NAME_EXPRESSION_NOT_VALID);
    CHECK(hiprtcGetLoweredName(p, names[0], nullptr) == HIPRTC_ERROR_INVALID_INPUT);
    const char* fixed = "convert<float, 3, std::int32_t>";
    CHECK(!hiprtcAddNameExpression(p, fixed));
    CHECK(!hiprtcAddNameExpression(p, names[0]));
    CHECK(!hiprtcAddNameExpression(p, "&::plus_n<float,7>"));
    CHECK(hiprtcGetLoweredName(p, names[0], &symbol) ==
          HIPRTC_ERROR_NO_LOWERED_NAMES_BEFORE_COMPILATION);
#endif
    size_t size;
    if (hiprtcCompileProgram(p, 0, nullptr)) {
        CHECK(!hiprtcGetProgramLogSize(p, &size));
        std::vector<char> log(size);
        CHECK(!hiprtcGetProgramLog(p, log.data()));
        std::fprintf(stderr, "%s\n", log.data());
        return 1;
    }
    CHECK(!hiprtcGetCodeSize(p, &size));
    std::vector<char> code(size);
    CHECK(!hiprtcGetCode(p, code.data()));
    hipModule_t module;
    CHECK(!hipModuleLoadData(&module, code.data()));
    float* x;
    CHECK(!hipMallocManaged(&x, 32 * sizeof(float)));
    for (int i = 0; i < 32; ++i) x[i] = float(i);
    void* args[] = {&x};
    for (auto name : names) {
        CHECK(!hiprtcGetLoweredName(p, name, &symbol));
        hipFunction_t fn;
        CHECK(!hipModuleGetFunction(&fn, module, symbol));
        CHECK(!hipModuleLaunchKernel(fn, 1, 1, 1, 32, 1, 1, 0, nullptr, args, nullptr));
    }
    int* y;
    CHECK(!hipMallocManaged(&y, 32 * sizeof(int)));
    void* converted[] = {&x, &y};
    CHECK(!hiprtcGetLoweredName(p, conversion, &symbol));
    hipFunction_t convert;
    CHECK(!hipModuleGetFunction(&convert, module, symbol));
    CHECK(!hipModuleLaunchKernel(convert, 1, 1, 1, 32, 1, 1, 0, nullptr, converted, nullptr));
    CHECK(!hipDeviceSynchronize());
    for (int i = 0; i < 32; ++i) CHECK(y[i] == -3 * (i + 10));
    CHECK(!hipFree(y));
    for (int i = 0; i < 32; ++i) CHECK(x[i] == -(i + 10.f));
    CHECK(!hipFree(x));
    CHECK(!hipModuleUnload(module));
#ifndef __HIP_PLATFORM_AMD__
    const char* alias;
    CHECK(!hiprtcGetLoweredName(p, conversion, &symbol));
    CHECK(!hiprtcGetLoweredName(p, fixed, &alias));
    CHECK(!std::strcmp(symbol, alias));
    CHECK(!hiprtcGetLoweredName(p, names[0], &symbol));
    CHECK(!hiprtcGetLoweredName(p, "&::plus_n<float,7>", &alias));
    CHECK(!std::strcmp(symbol, alias));
    CHECK(!hiprtcGetLoweredName(p, "  & ::plus_n  < float , (int) 7 > \n", &alias));
    CHECK(!std::strcmp(symbol, alias));
    CHECK(!hiprtcGetLoweredName(p, " :: negate ", &alias));
    CHECK(!std::strcmp(alias, "negate"));
    CHECK(hiprtcGetLoweredName(p, "plus_n<float, 42>", &alias) ==
          HIPRTC_ERROR_NAME_EXPRESSION_NOT_VALID);
    CHECK(hiprtcGetLoweredName(p, "unknown", &symbol) == HIPRTC_ERROR_NAME_EXPRESSION_NOT_VALID);
    CHECK(hiprtcAddNameExpression(p, "unknown") == HIPRTC_ERROR_NO_NAME_EXPRESSIONS_AFTER_COMPILATION);
    CHECK(!hiprtcDestroyProgram(&p));
    CHECK(!hiprtcCreateProgram(&p, source, "missing.hip", 0, nullptr, nullptr));
    CHECK(!hiprtcAddNameExpression(p, "missing"));
    CHECK(hiprtcCompileProgram(p, 0, nullptr) == HIPRTC_ERROR_COMPILATION);
    CHECK(hiprtcGetCodeSize(p, &size) == HIPRTC_ERROR_INVALID_PROGRAM);
#endif
    CHECK(!hiprtcDestroyProgram(&p));
    std::puts("HIPRTC resolved three template instances and one plain kernel");
}
