// Execute the exported Triton kernel with the HIP packed-argument interface.
#include <algorithm>
#include <cmath>
#include <cstdio>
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
    constexpr int rows = 71, width = 128, elements = rows * width;
    hipModule_t module;
    hipFunction_t kernel;
    CHECK(hipModuleLoad(&module, argv[1]));
    CHECK(hipModuleGetFunction(&kernel, module, "aurora_triton_kernel"));
    int shared;
    CHECK(hipFuncGetAttribute(&shared, HIP_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES, kernel));
    if (shared != 2 * width * int(sizeof(float)))
        return 1;
    struct {
        float *x, *y;
    } args;
    CHECK(hipMallocManaged(&args.x, elements * sizeof(float)));
    CHECK(hipMallocManaged(&args.y, (elements + 1) * sizeof(float)));
    for (int r = 0; r < rows; ++r)
        for (int c = 0; c < width; ++c) {
            int i = r * width + c;
            args.x[i] = float(1000 * (r % 3 - 1)) + (r == 0 ? 0.f : ((i * 37) % 211) * 0.125f);
            args.y[i] = NAN;
        }
    args.y[elements] = -71;
    size_t bytes = sizeof(args);
    void* extra[] = {HIP_LAUNCH_PARAM_BUFFER_POINTER, &args, HIP_LAUNCH_PARAM_BUFFER_SIZE, &bytes,
                     HIP_LAUNCH_PARAM_END};
    CHECK(hipModuleLaunchKernel(kernel, rows, 1, 1, width, 1, 1, 0, nullptr, nullptr, extra));
    CHECK(hipModuleUnload(module));
    CHECK(hipDeviceSynchronize());
    if (args.y[elements] != -71)
        return 1;
    double worst = 0;
    for (int r = 0; r < rows; ++r) {
        const auto* x = args.x + r * width;
        const auto* y = args.y + r * width;
        const double peak = *std::max_element(x, x + width);
        double sum = 0, observed = 0;
        for (int c = 0; c < width; ++c)
            sum += std::exp(x[c] - peak);
        for (int c = 0; c < width; ++c) {
            const double reference = std::exp(x[c] - peak) / sum;
            double error = std::abs(y[c] - reference);
            if (!(error <= 1.e-6 * reference + 1.e-9) || y[c] < 0) {
                std::fprintf(stderr, "row %d col %d got %.9g expected %.9g\n", r, c, y[c],
                             reference);
                return 1;
            }
            worst = std::max(worst, error);
            observed += y[c];
        }
        if (std::abs(observed - 1) > 2.e-6)
            return 1;
    }
    CHECK(hipFree(args.x));
    CHECK(hipFree(args.y));
    std::printf("Triton softmax %d x %d, max absolute error %.3g\n", rows, width, worst);
}
