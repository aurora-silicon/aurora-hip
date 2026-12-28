// Query a host kernel, then launch its driver handle with both argument ABIs.
#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstring>

#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "line %d failed %s\n", __LINE__, #x); return 1; } } while (false)
#define OK(x) CHECK((x) == hipSuccess)

extern "C" __global__ void __launch_bounds__(64) reverse_tile(
        int bias, const int* src, unsigned stride, int* dst) {
    __shared__ int temp[64];
    unsigned i = threadIdx.x;
    temp[i] = src[i * stride];
    __syncthreads();
    dst[i] = temp[63u - i] + bias;
}

extern "C" __global__ void dynamic_tile(int* data) {
    extern __shared__ int tile[];
    tile[threadIdx.x] = data[threadIdx.x];
    __syncthreads();
    data[threadIdx.x] = tile[63u - threadIdx.x];
}

int main() {
    const void* address = reinterpret_cast<const void*>(reverse_tile);
    hipFunction_t fn{};
    OK(hipGetFuncBySymbol(&fn, address));
    hipFuncAttributes attr{};
    OK(hipFuncGetAttributes(&attr, address));
    int limit{};
    OK(hipFuncGetAttribute(&limit, HIP_FUNC_ATTRIBUTE_MAX_THREADS_PER_BLOCK, fn));
    CHECK(limit == attr.maxThreadsPerBlock && limit >= 64);
    const char* name = hipKernelNameRef(fn);
    CHECK(name && std::strstr(name, "reverse_tile"));
    hipStream_t stream{};
    OK(hipStreamCreate(&stream));
    name = hipKernelNameRefByPtr(address, stream);
    CHECK(name && std::strstr(name, "reverse_tile"));
#ifndef __HIP_PLATFORM_AMD__
    CHECK(limit == 64 && attr.sharedSizeBytes == 256 && attr.maxDynamicSharedSizeBytes == 0);
    hipDeviceProp_t props{};
    OK(hipGetDeviceProperties(&props, 0));
    OK(hipFuncGetAttributes(&attr, reinterpret_cast<const void*>(dynamic_tile)));
    CHECK(size_t(attr.maxDynamicSharedSizeBytes) == props.sharedMemPerBlock);
    CHECK(hipFuncGetAttributes(&attr, &limit) == hipErrorInvalidDeviceFunction);
    CHECK(hipGetFuncBySymbol(&fn, &limit) == hipErrorInvalidDeviceFunction);
    CHECK(!hipKernelNameRefByPtr(&limit, nullptr));
    (void)hipGetLastError();
#endif
    int *x, *y;
    OK(hipMallocManaged(&x, 128*sizeof(int)));
    OK(hipMallocManaged(&y, 64*sizeof(int)));
    for (int i = 0; i < 128; ++i) x[i] = 3*i;
    struct Params { int bias; int* src; unsigned stride; int* dst; };
    Params p{17, x, 2, y};
    void* args[] = {&p.bias, &p.src, &p.stride, &p.dst};
    OK(hipModuleLaunchKernel(fn, 1,1,1, 64,1,1, 0, stream, args, nullptr));
    OK(hipStreamSynchronize(stream));
    for (int i = 0; i < 64; ++i) CHECK(y[i] == 17 + 6*(63-i));
    p = {-11, x+1, 2, y};
    size_t bytes = sizeof(p);
    void* config[] = {HIP_LAUNCH_PARAM_BUFFER_POINTER, &p, HIP_LAUNCH_PARAM_BUFFER_SIZE,
                      &bytes, HIP_LAUNCH_PARAM_END};
    hipGraph_t graph{};
    hipGraphExec_t exec{};
    OK(hipStreamBeginCapture(stream, hipStreamCaptureModeGlobal));
    OK(hipModuleLaunchKernel(fn, 1,1,1, 64,1,1, 0, stream, nullptr, config));
    OK(hipStreamEndCapture(stream, &graph));
    p = {};
    OK(hipGraphInstantiateWithFlags(&exec, graph, 0));
    OK(hipGraphDestroy(graph));
    OK(hipGraphLaunch(exec, stream));
    OK(hipStreamSynchronize(stream));
    for (int i = 0; i < 64; ++i) CHECK(y[i] == -8 + 6*(63-i));
#ifndef __HIP_PLATFORM_AMD__
    --bytes;
    CHECK(hipModuleLaunchKernel(fn, 1,1,1, 64,1,1, 0, stream, nullptr, config) == hipErrorInvalidValue);
    CHECK(hipModuleLaunchKernel(fn, 1,1,1, 65,1,1, 0, stream, args, nullptr) == hipErrorInvalidConfiguration);
#endif
    OK(hipGraphExecDestroy(exec));
    OK(hipStreamDestroy(stream));
    OK(hipFree(x));
    OK(hipFree(y));
    std::puts("Host kernel attributes, symbol lookup and packed graph launch passed");
}
