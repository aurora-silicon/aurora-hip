// Device variables shared between kernels, the host symbol API and untyped
// launches. Every path must see the same storage.
#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstring>

#define CHECK(x) do { if (!(x)) { std::printf("line %d: %s\n", __LINE__, #x); return 1; } } while (0)
#define OK(x) CHECK((x) == hipSuccess)

__device__ int counts[4] = {1, 2, 3, 4};
__constant__ float scale = 2.5f;
__device__ const int fixed[2] = {40, 2};
static __device__ int zeroed[3];
namespace outer { namespace { __device__ long long wide = 0x123456789abcdefLL; } }
extern "C" { __device__ unsigned char bytes[5] = {1, 2, 3, 4, 5}; }
// Several declarators and macro-generated names share source locations.
__device__ int first = 7, second = 8;
#define VARIABLES(T) __device__ T T##_var = 9; __constant__ __device__ T T##_const = 10;
VARIABLES(short)
VARIABLES(double)
__managed__ int managed = 5;
__device__ __managed__ int managedArray[8];
static __managed__ float managedStatic = 1.5f;

__global__ void read(int* out, float* f, long long* w) {
    for (int i = 0; i < 4; ++i) out[i] = counts[i];
    out[4] = fixed[0] + fixed[1];
    out[5] = zeroed[1];
    out[6] = bytes[4];
    out[7] = first * 10 + second;
    out[8] = short_var * 100 + short_const;
    *f = scale + float(double_var + double_const);
    *w = outer::wide;
}
__device__ __noinline__ void bump(int i) { atomicAdd(&counts[i & 3], 1); }
__global__ void write() {
    bump(threadIdx.x);
    if (threadIdx.x == 0) { zeroed[1] = 11; bytes[4] = 77; }
}
__global__ void local(int* out) {
    static __device__ int calls = 100;
    *out = ++calls;
}
template<class T> __global__ void scaled(T* out, T x) { *out = x * T(scale); }
__global__ void useManaged(int n) {
    managed += n;
    managedStatic *= 2;
    managedArray[threadIdx.x] = managed;
}

int main() {
    int* out;
    float* f;
    long long* w;
    OK(hipMallocManaged(&out, 64));
    OK(hipMallocManaged(&f, 4));
    OK(hipMallocManaged(&w, 8));
    read<<<1, 1>>>(out, f, w);
    OK(hipDeviceSynchronize());
    const int initial[] = {1, 2, 3, 4, 42, 0, 5, 78, 910};
    CHECK(!std::memcmp(out, initial, sizeof(initial)));
    CHECK(*f == 21.5f && *w == 0x123456789abcdefLL);

    // Host copies must reach the storage used by kernels, and back.
    int next[4] = {10, 20, 30, 40}, seen[4];
    float half = 0.5f;
    OK(hipMemcpyToSymbol(HIP_SYMBOL(counts), next, sizeof(next)));
    OK(hipMemcpyToSymbol(HIP_SYMBOL(scale), &half, sizeof(half)));
    write<<<2, 4>>>();
    OK(hipMemcpyFromSymbol(seen, HIP_SYMBOL(counts), sizeof(seen)));
    for (int i = 0; i < 4; ++i) CHECK(seen[i] == next[i] + 2);
    OK(hipMemcpyFromSymbol(seen, HIP_SYMBOL(zeroed), 4, 4));
    CHECK(seen[0] == 11);
    void* args[] = {&out, &f, &w};
    OK(hipLaunchKernel(reinterpret_cast<const void*>(read), dim3(1), dim3(1), args, 0, nullptr));
    OK(hipDeviceSynchronize());
    CHECK(out[0] == 12 && out[5] == 11 && out[6] == 77 && *f == 19.5f);

    int* address;
    size_t size;
    OK(hipGetSymbolAddress(reinterpret_cast<void**>(&address), HIP_SYMBOL(counts)));
    OK(hipGetSymbolSize(&size, HIP_SYMBOL(counts)));
    CHECK(size == sizeof(counts));
    OK(hipMemset(address, 0, size));
    read<<<1, 1>>>(out, f, w);
    OK(hipDeviceSynchronize());
    CHECK(out[0] == 0 && out[3] == 0);

    local<<<1, 1>>>(out);
    local<<<1, 1>>>(out + 1);
    scaled<<<1, 1>>>(f, 6.f);
    OK(hipDeviceSynchronize());
    CHECK(out[0] == 101 && out[1] == 102 && *f == 3.f);

    // The host variable and device variable are the same memory.
    CHECK(managed == 5 && managedStatic == 1.5f && managedArray[0] == 0);
    managed = 20;
    useManaged<<<1, 1>>>(3);
    OK(hipDeviceSynchronize());
    CHECK(managed == 23 && managedArray[0] == 23 && managedStatic == 3.f);
    int n = 4;
    void* managedArgs[] = {&n};
    OK(hipLaunchKernel(reinterpret_cast<const void*>(useManaged), dim3(1), dim3(1), managedArgs, 0, nullptr));
    OK(hipDeviceSynchronize());
    CHECK(managed == 27 && managedArray[0] == 27);

    // Graph capture keeps the hidden buffers of a kernel node.
    hipStream_t stream;
    hipGraph_t graph;
    hipGraphExec_t exec;
    OK(hipStreamCreate(&stream));
    OK(hipStreamBeginCapture(stream, hipStreamCaptureModeGlobal));
    write<<<1, 4, 0, stream>>>();
    OK(hipGetLastError());
    OK(hipStreamEndCapture(stream, &graph));
    OK(hipGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
    for (int i = 0; i < 3; ++i) OK(hipGraphLaunch(exec, stream));
    OK(hipStreamSynchronize(stream));
    OK(hipMemcpyFromSymbol(seen, HIP_SYMBOL(counts), sizeof(seen)));
    for (int x : seen) CHECK(x == 3);
    OK(hipGraphExecDestroy(exec));
    OK(hipGraphDestroy(graph));
    OK(hipStreamDestroy(stream));
    std::puts("device globals: ok");
    return hipFree(out) || hipFree(f) || hipFree(w);
}
