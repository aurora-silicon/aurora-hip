#include <cstdio>
#include <hip/hip_runtime.h>

__global__ void increment(unsigned* p) {
    unsigned i = threadIdx.x;
    p[i] += 1u;
}

#define EXPECT(x)                                                                                  \
    do {                                                                                           \
        if (!(x)) {                                                                                \
            std::fprintf(stderr, "line %d: %s\n", __LINE__, #x);                                   \
            return 1;                                                                              \
        }                                                                                          \
    } while (0)
int main() {
    unsigned *host, *alias, *dev;
    constexpr unsigned n = 32, bytes = n * sizeof(unsigned);
    EXPECT(!hipHostMalloc(&host, bytes, hipHostMallocMapped));
    EXPECT(!hipHostGetDevicePointer(&alias, host + 1, 0) && alias == host + 1);
    unsigned flags;
    EXPECT(!hipHostGetFlags(&flags, host) && flags == hipHostMallocMapped);
    hipPointerAttribute_t attr;
    EXPECT(!hipPointerGetAttributes(&attr, alias));
    EXPECT(attr.type == hipMemoryTypeHost && attr.hostPointer == host + 1 &&
           attr.devicePointer == alias);
    EXPECT(!hipPointerGetAttributes(&attr, &flags) && attr.type == hipMemoryTypeUnregistered);
    EXPECT(!hipMalloc(&dev, bytes));
    EXPECT(!hipPointerGetAttributes(&attr, dev) && attr.type == hipMemoryTypeDevice &&
           !attr.hostPointer);
    EXPECT(hipHostFree(dev) == hipErrorInvalidDevicePointer);
    EXPECT(hipFree(host) == hipErrorInvalidDevicePointer);
    for (unsigned i = 0; i < n; ++i)
        host[i] = 11 * i;
    EXPECT(!hipLaunchKernelGGL(increment, 1, n - 1, 0, nullptr, alias));
    EXPECT(!hipMemcpyAsync(dev, host, bytes, hipMemcpyHostToDevice));
    EXPECT(!hipLaunchKernelGGL(increment, 1, n, 0, nullptr, dev));
    EXPECT(!hipMemcpyAsync(host, dev, bytes, hipMemcpyDeviceToHost));
    EXPECT(!hipDeviceSynchronize());
    EXPECT(host[0] == 1);
    for (unsigned i = 1; i < n; ++i)
        EXPECT(host[i] == 11 * i + 2);
    EXPECT(!hipHostFree(host) && !hipFree(dev));
    std::puts("mapped host views and queued copies passed");
}
