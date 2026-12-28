// Exercise half input, FP32 block reduction and masked stores with a
// single compiled Triton image over several dynamic row lengths.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#define CHECK(call)                                                                                \
    do {                                                                                           \
        if (auto status = (call)) {                                                                \
            std::fprintf(stderr, "%s failed: %s\n", #call, hipGetErrorString(status));             \
            return 1;                                                                              \
        }                                                                                          \
    } while (0)
int main(int argc, char** argv) {
    if (argc != 2)
        return 2;
    if (!auroraHasHalf())
        return 77;
    hipModule_t module;
    hipFunction_t fn;
    CHECK(hipModuleLoad(&module, argv[1]));
    CHECK(hipModuleGetFunction(&fn, module, "aurora_triton_kernel"));
    constexpr int rows = 23;
    double worst = 0;
    for (int cols : {1, 17, 97, 128}) {
        int n = rows * cols;
        __half* base;
        float* output;
        CHECK(hipMallocManaged(&base, (n + 1) * sizeof(__half)));
        CHECK(hipMallocManaged(&output, (n + 1) * sizeof(float)));
        auto* input = base + 1;
        for (int i = 0; i < n; ++i) {
            float factor = i < cols ? 0.f : (i < 2 * cols ? 1.e-6f : 0.03125f);
            input[i] = __float2half((i * 47 % 89 - 44) * factor);
            output[i] = NAN;
        }
        output[n] = -7;
        void* args[] = {&input, &output, &cols};
        CHECK(hipModuleLaunchKernel(fn, rows, 1, 1, 128, 1, 1, 0, nullptr, args, nullptr));
        CHECK(hipDeviceSynchronize());
        if (output[n] != -7)
            return 1;
        for (int row = 0; row < rows; ++row) {
            double squares = 0;
            for (int c = 0; c < cols; ++c) {
                double x = __half2float(input[row * cols + c]);
                squares += x * x;
            }
            double scale = 1 / std::sqrt(squares / cols + 1.e-5);
            for (int c = 0; c < cols; ++c) {
                int i = row * cols + c;
                double ref = std::max(0., __half2float(input[i]) * scale);
                double error = std::abs(output[i] - ref);
                if (!(error < 2.e-6) || (ref == 0 && output[i] != 0)) {
                    std::fprintf(stderr, "width=%d index=%d error=%.8g\n", cols, i, error);
                    return 1;
                }
                worst = std::max(worst, error);
            }
        }
        CHECK(hipFree(output));
        CHECK(hipFree(base));
    }
    CHECK(hipModuleUnload(module));
    std::printf("Triton FP16 RMSNorm and ReLU, max absolute error %.3g\n", worst);
}
