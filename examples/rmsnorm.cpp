// Build with hipcc -x hip -DROW_THREADS=64. The device implementation
// lives in a header so the preprocessor selects the shared array size.
#include "rmsnorm_kernel.h"
#include <cmath>
#include <cstdio>
#include <hip/hip_runtime.h>

#define CHECK(expr)                                                                                \
    do {                                                                                           \
        if (auto e = (expr)) {                                                                     \
            std::fprintf(stderr, "%s failed: %s\n", #expr, hipGetErrorString(e));                  \
            return 1;                                                                              \
        }                                                                                          \
    } while (0)

int main() {
    constexpr unsigned rows = 23;
    constexpr float epsilon = 1.0e-5f;
    double largest = 0;
    for (unsigned cols : {1u, 29u, 1025u, 4096u}) {
        float *input, *weight, *output;
        CHECK(hipMallocManaged(&input, rows * cols * sizeof(float)));
        CHECK(hipMallocManaged(&output, rows * cols * sizeof(float)));
        CHECK(hipMallocManaged(&weight, cols * sizeof(float)));
        for (unsigned c = 0; c < cols; ++c)
            weight[c] = (int(c % 17) - 8) * 0.125f;
        for (unsigned i = 0; i < rows * cols; ++i) {
            const float magnitude = i < cols ? 0.f : (i < 2 * cols ? 1.e-7f : 0.03125f);
            input[i] = (int((i * 31) % 137) - 68) * magnitude;
            output[i] = NAN;
        }
        rmsnorm<<<rows, ROW_THREADS>>>(input, weight, output, cols, epsilon);
        CHECK(hipGetLastError());
        CHECK(hipDeviceSynchronize());
        for (unsigned r = 0; r < rows; ++r) {
            double sum = 0;
            for (unsigned c = 0; c < cols; ++c) {
                double x = input[r * cols + c];
                sum += x * x;
            }
            double scale = 1 / std::sqrt(sum / cols + epsilon);
            for (unsigned c = 0; c < cols; ++c) {
                unsigned i = r * cols + c;
                double error = std::abs(input[i] * scale * weight[c] - output[i]);
                if (!(error < 1.e-5)) {
                    std::fprintf(stderr, "cols=%u row=%u col=%u error=%g\n", cols, r, c, error);
                    return 1;
                }
                largest = std::fmax(largest, error);
            }
        }
        CHECK(hipFree(input));
        CHECK(hipFree(output));
        CHECK(hipFree(weight));
    }
    std::printf("RMSNorm with %u threads passed, max absolute error %.3g\n", unsigned(ROW_THREADS),
                largest);
}
