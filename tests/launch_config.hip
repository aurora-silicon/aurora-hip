// Check typed argument conversion, packed driver launches, event markers
// and the distinction between thread counts and workgroup counts.
#include <hip/hip_runtime.h>
#include <hip/hip_ext.h>
#include <cmath>
#include <cstdio>

#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "line %d failed %s\n", __LINE__, #x); return 1; } } while (false)
#define OK(x) do { auto rc = (x); if (rc) { std::fprintf(stderr, "line %d %s: %s\n", __LINE__, #x, hipGetErrorName(rc)); return 1; } } while (false)

extern "C" __global__ void __launch_bounds__(64) add_scaled(float* out, float gain, unsigned n) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] += gain * float(i + 1u);
}

extern "C" __global__ void reverse_block(unsigned* out, unsigned base) {
    extern __shared__ unsigned tile[];
    unsigned thread = threadIdx.x + blockDim.x * (threadIdx.y + blockDim.y * threadIdx.z);
    unsigned block = blockIdx.x + gridDim.x * (blockIdx.y + gridDim.y * blockIdx.z);
    unsigned size = blockDim.x * blockDim.y * blockDim.z;
    tile[thread] = base + block * size + thread;
    __syncthreads();
    out[block * size + thread] = tile[size - 1u - thread];
}

static int multidimensional() {
    constexpr unsigned threads = 4 * 4 * 2, blocks = 3 * 2 * 2;
    constexpr unsigned bytes = threads * sizeof(unsigned);
    unsigned* data;
    OK(hipMallocManaged(&data, blocks * bytes));
    hipLaunchConfig_t cfg{};
    cfg.gridDim = dim3(3, 2, 2);
    cfg.blockDim = dim3(4, 4, 2);
    cfg.dynamicSmemBytes = bytes;
    auto verify = [&](unsigned base) {
        OK(hipDeviceSynchronize());
        for (unsigned b = 0; b < blocks; ++b)
            for (unsigned i = 0; i < threads; ++i)
                CHECK(data[b*threads+i] == base + (b+1)*threads - 1 - i);
        return 0;
    };
    OK(hipLaunchKernelEx(&cfg, reverse_block, data, 17));
    CHECK(!verify(17));
    hipFunction_t fn{};
    OK(hipGetFuncBySymbol(&fn, reinterpret_cast<const void*>(reverse_block)));
    struct Buffer { unsigned* ptr; unsigned base; } buffer{data, 137};
    size_t size = sizeof(buffer);
    void* packed[] = {HIP_LAUNCH_PARAM_BUFFER_POINTER, &buffer, HIP_LAUNCH_PARAM_BUFFER_SIZE,
                      &size, HIP_LAUNCH_PARAM_END};
    HIP_LAUNCH_CONFIG launch{};
    launch.gridDimX = 3;
    launch.gridDimY = launch.gridDimZ = 2;
    launch.blockDimX = launch.blockDimY = 4;
    launch.blockDimZ = 2;
    launch.sharedMemBytes = bytes;
    OK(hipDrvLaunchKernelEx(&launch, fn, nullptr, packed));
    CHECK(!verify(137));
    buffer.base = 401;
    OK(hipExtModuleLaunchKernel(fn, 12,8,4, 4,4,2, bytes, nullptr, nullptr, packed));
    CHECK(!verify(401));
    OK(hipFree(data));
    return 0;
}

int main() {
    CHECK(!multidimensional());
    constexpr unsigned count = 192;
    float* out;
    OK(hipMallocManaged(&out, count * sizeof(float)));
    OK(hipMemset(out, 0, count * sizeof(float)));
    int least{}, greatest{}, priority{};
    OK(hipDeviceGetStreamPriorityRange(&least, &greatest));
    CHECK(least >= greatest);
    hipStream_t stream{};
    OK(hipStreamCreateWithPriority(&stream, hipStreamNonBlocking, greatest));
    OK(hipStreamGetPriority(stream, &priority));
    CHECK(priority == greatest);
    hipDevice_t device{};
    OK(hipStreamGetDevice(stream, &device));
    CHECK(device == 0);
    unsigned long long id{}, repeat{};
    OK(hipStreamGetId(stream, &id));
    OK(hipStreamGetId(stream, &repeat));
    CHECK(id == repeat);

    hipLaunchConfig_t cfg{};
    cfg.gridDim = dim3(3);
    cfg.blockDim = dim3(64);
    cfg.stream = stream;
    OK(hipLaunchKernelEx(&cfg, add_scaled, out, 1.5, int(count)));
    float gain = 2.f;
    unsigned n = count;
    void* args[] = {&out, &gain, &n};
    const void* fn = reinterpret_cast<const void*>(add_scaled);
    OK(hipLaunchKernelExC(&cfg, fn, args));
    hipFunction_t handle{};
    OK(hipGetFuncBySymbol(&handle, fn));
    HIP_LAUNCH_CONFIG driver{};
    driver.gridDimX = 3;
    driver.gridDimY = driver.gridDimZ = driver.blockDimY = driver.blockDimZ = 1;
    driver.blockDimX = 64;
    driver.hStream = stream;
    OK(hipDrvLaunchKernelEx(&driver, handle, args, nullptr));

    hipEvent_t start{}, stop{};
    OK(hipEventCreate(&start));
    OK(hipEventCreate(&stop));
    OK(hipExtLaunchKernel(fn, 3, 64, args, 0, stream, start, stop, 0));
    OK(hipEventSynchronize(stop));
    float elapsed{};
    auto timing = hipEventElapsedTime(&elapsed, start, stop);
    CHECK(timing == hipErrorNotSupported || (timing == hipSuccess && std::isfinite(elapsed) && elapsed >= 0));
    hipExtLaunchKernelGGL(add_scaled, 3, 64, 0, stream, nullptr, nullptr, 0, out, -1.25, n);
    OK(hipGetLastError());
    OK(hipExtModuleLaunchKernel(handle, count,1,1, 64,1,1, 0, stream, args, nullptr, start, stop, 0));
    OK(hipEventSynchronize(stop));
    OK(hipStreamSynchronize(stream));
    for (unsigned i = 0; i < count; ++i) CHECK(out[i] == 8.25f * (i + 1));
#ifndef __HIP_PLATFORM_AMD__
    hipLaunchAttribute attrs[2]{};
    cfg.attrs = attrs;
    cfg.numAttrs = 2;
    attrs[0].id = hipLaunchAttributeIgnore;
    attrs[1].id = hipLaunchAttributePriority;
    attrs[1].val.priority = -5;
    hipGraph_t graph{};
    hipGraphExec_t exec{};
    OK(hipStreamBeginCapture(stream, hipStreamCaptureModeGlobal));
    OK(hipLaunchKernelEx(&cfg, add_scaled, out, .75, n));
    OK(hipStreamEndCapture(stream, &graph));
    OK(hipGraphInstantiateWithFlags(&exec, graph, 0));
    OK(hipGraphDestroy(graph));
    OK(hipGraphLaunch(exec, stream));
    OK(hipGraphExecDestroy(exec));
    attrs[1].id = hipLaunchAttributeCooperative;
    attrs[1].val.cooperative = 1;
    CHECK(hipLaunchKernelExC(&cfg, fn, args) == hipErrorNotSupported);
    cfg.attrs = nullptr;
    CHECK(hipLaunchKernelExC(&cfg, fn, args) == hipErrorInvalidValue);
    CHECK(hipExtModuleLaunchKernel(handle, 191,1,1, 64,1,1, 0, stream, args, nullptr) == hipErrorNotSupported);
    CHECK(hipExtLaunchKernel(fn, 3, 64, args, 0, stream, start, stop, 2) == hipErrorInvalidValue);
    hipStreamAttrValue attr{};
    attr.priority = -10;
    OK(hipStreamSetAttribute(stream, hipStreamAttributePriority, &attr));
    OK(hipStreamGetAttribute(stream, hipStreamAttributePriority, &attr));
    CHECK(attr.priority == 0);
    OK(hipStreamCopyAttributes(stream, nullptr));
    OK(hipStreamSynchronize(stream));
    for (unsigned i = 0; i < count; ++i) CHECK(out[i] == 9.f * (i + 1));
#endif
    OK(hipEventDestroy(start));
    OK(hipEventDestroy(stop));
#ifndef __HIP_PLATFORM_AMD__
    CHECK(hipExtLaunchKernel(fn, 3, 64, args, 0, stream, nullptr, stop, 0) == hipErrorInvalidResourceHandle);
    OK(hipStreamSynchronize(stream));
    CHECK(out[0] == 9.f);
#endif
    OK(hipStreamDestroy(stream));
    OK(hipFree(out));
    std::puts("Configured host and driver launches, stream queries and event markers passed");
}
