// Exercise the CUDA source subset without referencing HIP names.
#include <cstdio>
#include <cuda_runtime.h>
#include <cuComplex.h>

__global__ void correlate(cuFloatComplex* samples) {
    unsigned i = threadIdx.x;
    cuComplex z = samples[i];
    cuComplex w = make_cuComplex(2.f, -1.f);
    samples[i] = cuCfmaf(z, cuConjf(w), cuCdivf(z, make_cuFloatComplex(0.f, 1.f)));
}

__global__ void affine(float* data, unsigned n, float scale, float offset) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n)
        data[i] = scale * data[i] + offset;
}

#define CHECK(call)                                                                                \
    do {                                                                                           \
        cudaError_t error = (call);                                                                \
        if (error != cudaSuccess) {                                                                \
            std::fprintf(stderr, "%s failed with %s\n", #call, cudaGetErrorString(error));         \
            return 1;                                                                              \
        }                                                                                          \
    } while (0)

int main() {
    constexpr unsigned n = 257;
    float host[n], *device = nullptr;
    for (unsigned i = 0; i < n; ++i)
        host[i] = float(i);

    cudaDeviceProp props{};
    CHECK(cudaGetDeviceProperties(&props, 0));
    size_t available{}, total{};
    CHECK(cudaMemGetInfo(&available, &total));
    if (available > total || !total) return 1;
    cudaStream_t stream;
    cudaEvent_t ready;
    CHECK(cudaStreamCreate(&stream));
    CHECK(cudaEventCreateWithFlags(&ready, cudaEventDisableTiming));
    cudaMemPool_t pool;
    cudaMemPoolProps desc{};
    desc.allocType = cudaMemAllocationTypePinned;
    desc.location = {cudaMemLocationTypeDevice, 0};
    desc.handleTypes = cudaMemHandleTypeNone;
    CHECK(cudaMemPoolCreate(&pool, &desc));
    CHECK(cudaDeviceSetMemPool(0, pool));
    CHECK(cudaMallocAsync(&device, sizeof(host), stream));
    CHECK(cudaStreamSynchronize(stream));
    CHECK(cudaMemcpy(device, host, sizeof(host), cudaMemcpyHostToDevice));
    CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
    affine<<<dim3((n + 63) / 64), 64, 0, stream>>>(device, n, 2.0f, -3.0f);
    CHECK(cudaGetLastError());
    cudaGraph_t graph{}, live{};
    cudaStreamCaptureStatus state{};
    const cudaGraphNode_t* deps{};
    size_t count{};
    CHECK(cudaStreamGetCaptureInfo_v2(stream, &state, nullptr, &live, &deps, &count));
    if (state != cudaStreamCaptureStatusActive || !live || count != 1) return 3;
    auto node = deps[0];
    CHECK(cudaStreamUpdateCaptureDependencies(stream, &node, 1, cudaStreamSetCaptureDependencies));
    CHECK(cudaStreamEndCapture(stream, &graph));
    if (graph != live) return 4;
    cudaGraphExec_t exec{};
    cudaGraph_t parent{}, embedded{};
    cudaGraphNode_t child{};
    CHECK(cudaGraphCreate(&parent, 0));
    CHECK(cudaGraphAddChildGraphNode(&child, parent, nullptr, 0, graph));
    CHECK(cudaGraphDestroy(graph));
    CHECK(cudaGraphChildGraphNodeGetGraph(child, &embedded));
    CHECK(cudaGraphGetNodes(embedded, nullptr, &count));
    if (count != 1) return 5;
    CHECK(cudaGraphInstantiate(&exec, parent));
    CHECK(cudaGraphDestroy(parent));
    CHECK(cudaGraphLaunch(exec, stream));
    CHECK(cudaEventRecord(ready, stream));
    CHECK(cudaEventSynchronize(ready));
    CHECK(cudaMemcpy(host, device, sizeof(host), cudaMemcpyDeviceToHost));
    CHECK(cudaEventDestroy(ready));
    CHECK(cudaGraphExecDestroy(exec));
    cuComplex pairs[32];
    for (unsigned i = 0; i < 32; ++i)
        pairs[i] = make_cuComplex(float(i), 3.f - float(i));
    auto* samples = reinterpret_cast<cuComplex*>(device);
    CHECK(cudaMemcpy(samples, pairs, sizeof(pairs), cudaMemcpyHostToDevice));
    correlate<<<1, 32, 0, stream>>>(samples);
    CHECK(cudaGetLastError());
    CHECK(cudaStreamSynchronize(stream));
    CHECK(cudaMemcpy(pairs, samples, sizeof(pairs), cudaMemcpyDeviceToHost));
    for (unsigned i = 0; i < 32; ++i) {
        // z * (2+i) + z/i = 2z.
        if (cuCrealf(pairs[i]) != 2.f * i || cuCimagf(pairs[i]) != 6.f - 2.f * i)
            return 6;
    }
    CHECK(cudaFreeAsync(device, stream));
    CHECK(cudaStreamSynchronize(stream));
    CHECK(cudaMemPoolTrimTo(pool, 0));
    CHECK(cudaMemPoolDestroy(pool));
    float* managed{};
    CHECK(cudaMallocManaged(&managed, sizeof(float)));
    CHECK(cudaMemAdvise(managed, sizeof(float), cudaMemAdviseSetPreferredLocation, 0));
    CHECK(cudaMemPrefetchAsync(managed, sizeof(float), cudaCpuDeviceId, stream));
    CHECK(cudaStreamSynchronize(stream));
    int last = cudaInvalidDeviceId;
    CHECK(cudaMemRangeGetAttribute(&last, sizeof(last), cudaMemRangeAttributeLastPrefetchLocation,
                                   managed, sizeof(float)));
    if (last != cudaCpuDeviceId) return 7;
    CHECK(cudaFree(managed));
    CHECK(cudaStreamDestroy(stream));
    for (unsigned i = 0; i < n; ++i)
        if (host[i] != 2.0f * float(i) - 3.0f)
            return 2;
    std::printf("%s verified %u CUDA-source elements\n", props.name, n);
}
