// Evolve a heat pulse inside a volume with zero-temperature walls. The
// one-cell halo stays zero while two alternating interiors are overwritten.
#include <hip/hip_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <vector>

#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "line %d failed %s\n", __LINE__, #x); return 1; } } while (false)
#define OK(x) CHECK((x) == hipSuccess)

__global__ void diffuse(const float* __restrict__ src, float* __restrict__ dst,
                        unsigned nx, unsigned ny, unsigned nz, unsigned pitch) {
    unsigned x = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned y = blockIdx.y * blockDim.y + threadIdx.y;
    unsigned z = blockIdx.z * blockDim.z + threadIdx.z;
    if (x < nx && y < ny && z < nz) {
        unsigned plane = pitch * (ny + 2u);
        unsigned i = (z + 1u) * plane + (y + 1u) * pitch + x + 1u;
        float neighbors = __ldg(&src[i-1u]) + __ldg(&src[i+1u])
                        + __ldg(&src[i-pitch]) + __ldg(&src[i+pitch])
                        + __ldg(&src[i-plane]) + __ldg(&src[i+plane]);
        dst[i] = 0.25f * src[i] + 0.125f * neighbors;
    }
}

int main() {
    constexpr unsigned nx = 35, ny = 19, nz = 11, iterations = 24;
    constexpr size_t width = nx * sizeof(float);
    auto padded = make_hipExtent(width + 2*sizeof(float), ny + 2, nz + 2);
    hipPitchedPtr a{}, b{};
    OK(hipMalloc3D(&a, padded));
    OK(hipMalloc3D(&b, padded));
    CHECK(a.pitch == b.pitch && a.pitch % sizeof(float) == 0);
    OK(hipMemset3D(a, 0, padded));
    OK(hipMemset3D(b, 0, padded));
    float* first = static_cast<float*>(a.ptr);
    float* second = static_cast<float*>(b.ptr);
    unsigned pitch = unsigned(a.pitch / sizeof(float));
    std::vector<float> host(nx * ny * nz);
    std::vector<double> cpu(host.size()), scratch(host.size());
    for (size_t i = 0; i < host.size(); ++i)
        cpu[i] = host[i] = float((i * 197 + 37) % 101) / 100.f;
    cpu[nx * ny * 5 + nx * 9 + 17] = host[nx * ny * 5 + nx * 9 + 17] = 50;
    hipMemcpy3DParms upload{};
    upload.srcPtr = make_hipPitchedPtr(host.data(), width, width, ny);
    upload.dstPtr = a;
    upload.dstPos = make_hipPos(sizeof(float), 1, 1);
    upload.extent = make_hipExtent(width, ny, nz);
    upload.kind = hipMemcpyHostToDevice;
    OK(hipMemcpy3D(&upload));

    hipStream_t stream{};
    hipGraph_t graph{};
    hipGraphExec_t exec{};
    OK(hipStreamCreate(&stream));
    dim3 grid((nx+7)/8, (ny+3)/4, (nz+1)/2), block(8, 4, 2);
    OK(hipStreamBeginCapture(stream, hipStreamCaptureModeGlobal));
    diffuse<<<grid, block, 0, stream>>>(first, second, nx, ny, nz, pitch);
    OK(hipGetLastError());
    diffuse<<<grid, block, 0, stream>>>(second, first, nx, ny, nz, pitch);
    OK(hipGetLastError());
    OK(hipStreamEndCapture(stream, &graph));
    OK(hipGraphInstantiateWithFlags(&exec, graph, 0));
    OK(hipGraphDestroy(graph));
    for (unsigned i = 0; i < iterations; i += 2) OK(hipGraphLaunch(exec, stream));

    // The host reference stores only the interior. Out-of-domain samples
    // contribute zero, independently of the device pitch and halo.
    for (unsigned t = 0; t < iterations; ++t) {
        for (unsigned z = 0; z < nz; ++z)
            for (unsigned y = 0; y < ny; ++y)
                for (unsigned x = 0; x < nx; ++x) {
                    size_t i = (z * ny + y) * nx + x;
                    double sum = 2 * cpu[i];
                    if (x) sum += cpu[i-1];
                    if (x+1 < nx) sum += cpu[i+1];
                    if (y) sum += cpu[i-nx];
                    if (y+1 < ny) sum += cpu[i+nx];
                    if (z) sum += cpu[i-nx*ny];
                    if (z+1 < nz) sum += cpu[i+nx*ny];
                    scratch[i] = sum / 8;
                }
        cpu.swap(scratch);
    }

    hipMemcpy3DParms download{};
    download.srcPtr = a;
    download.srcPos = upload.dstPos;
    download.dstPtr = upload.srcPtr;
    download.extent = upload.extent;
    download.kind = hipMemcpyDeviceToHost;
    OK(hipMemcpy3DAsync(&download, stream));
    OK(hipStreamSynchronize(stream));
    double worst = 0;
    for (size_t i = 0; i < host.size(); ++i) {
        CHECK(std::isfinite(host[i]));
        worst = std::max(worst, std::abs(host[i] - cpu[i]));
    }
    std::printf("Heat diffusion %zu cells, %u steps, max error %.3g\n", host.size(), iterations, worst);
    CHECK(worst < 2.e-6);
    OK(hipGraphExecDestroy(exec));
    OK(hipStreamDestroy(stream));
    OK(hipFree(a.ptr));
    OK(hipFree(b.ptr));
}
