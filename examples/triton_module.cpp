// Run the module emitted by triton_add.py on a machine without Python or Triton.
#include <cstdio>
#include <hip/hip_runtime.h>

#define CHECK(call)                                                                                \
    do {                                                                                           \
        auto e = (call);                                                                           \
        if (e) {                                                                                   \
            std::fprintf(stderr, "%s: %s\n", #call, hipGetErrorName(e));                           \
            return 1;                                                                              \
        }                                                                                          \
    } while (0)

int main(int argc, char** argv) {
    if (argc != 2) {
        std::fprintf(stderr, "Usage: %s triton-add.bundle\n", argv[0]);
        return 2;
    }
    hipModule_t module;
    hipFunction_t fn;
    CHECK(hipModuleLoad(&module, argv[1]));
    CHECK(hipModuleGetFunction(&fn, module, "aurora_triton_kernel"));
    int n = 4099;
    constexpr unsigned block = 128;
    float *x, *y, *z;
    CHECK(hipMallocManaged(&x, n * sizeof(float)));
    CHECK(hipMallocManaged(&y, n * sizeof(float)));
    CHECK(hipMallocManaged(&z, (n + 1) * sizeof(float)));
    for (int i = 0; i < n; ++i) {
        x[i] = float(i);
        y[i] = float(i % 37) * 0.25f;
    }
    z[n] = -1;
    void* args[] = {&x, &y, &z, &n};
    CHECK(hipModuleLaunchKernel(fn, (n + block - 1) / block, 1, 1, block, 1, 1, 0, nullptr, args,
                                nullptr));
    CHECK(hipModuleUnload(module));
    CHECK(hipDeviceSynchronize());
    if (z[n] != -1)
        return 1;
    for (int i = 0; i < n; ++i) {
        if (z[i] != x[i] + y[i]) {
            std::fprintf(stderr, "Triton mismatch at %d\n", i);
            return 1;
        }
    }
    CHECK(hipFree(x));
    CHECK(hipFree(y));
    CHECK(hipFree(z));
    std::puts("Triton module verified 4099 sums and a masked output guard");
}
