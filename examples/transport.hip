// Advect a signal around a periodic grid with a time-varying velocity.
// Preserve every step so we can compare the whole queued trajectory.
#include <hip/hip_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <vector>

#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "line %d failed %s\n", __LINE__, #x); return 1; } } while (false)
#define OK(x) CHECK((x) == hipSuccess)

__global__ void advect(const float* current, float* next, float courant, unsigned n) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        unsigned left = i == 0u ? n - 1u : i - 1u;
        unsigned right = i + 1u == n ? 0u : i + 1u;
        float u = current[i];
        float upstream = courant > 0.f ? current[left] : current[right];
        next[i] = u + fabsf(courant) * (upstream - u);
    }
}

int main() {
    unsigned n = 2053;
    constexpr unsigned steps = 73;
    size_t bytes = n * sizeof(float);
    std::vector<float> data(n * (steps + 1)), velocity(steps);
    for (unsigned i = 0; i < n; ++i)
        data[i] = float(.4 * std::sin(i * .12) + (i < 17 || i > n - 6 ? 1.0 : 0.0));
    for (unsigned t = 0; t < steps; ++t)
        velocity[t] = float(.92 * std::cos(.19 * t));
    std::vector<double> reference(data.begin(), data.begin() + n), temp(n);
    float* field{};
    OK(hipMalloc(&field, (steps + 1) * bytes));
    OK(hipMemcpy(field, data.data(), bytes, hipMemcpyHostToDevice));

    hipStream_t stream{};
    hipGraph_t graph{};
    hipGraphExec_t exec{};
    OK(hipStreamCreate(&stream));
    OK(hipStreamBeginCapture(stream, hipStreamCaptureModeGlobal));
    advect<<<(n+63)/64,64,0,stream>>>(field, field+n, velocity[0], n);
    OK(hipGetLastError());
    OK(hipStreamEndCapture(stream, &graph));
    hipGraphNode_t node{};
    size_t count = 1;
    OK(hipGraphGetNodes(graph, &node, &count));
    CHECK(count == 1);
    hipKernelNodeParams params{};
    OK(hipGraphKernelNodeGetParams(node, &params));
    OK(hipGraphInstantiateWithFlags(&exec, graph, 0));
    for (unsigned t = 0; t < steps; ++t) {
        float* src = field + t * n;
        float* dst = src + n;
        float c = velocity[t];
        void* args[] = {&src, &dst, &c, &n};
        params.kernelParams = args;
        OK(hipGraphExecKernelNodeSetParams(exec, node, &params));
        OK(hipGraphLaunch(exec, stream));
    }
    OK(hipStreamSynchronize(stream));
    OK(hipMemcpy(data.data(), field, (steps + 1) * bytes, hipMemcpyDeviceToHost));
    OK(hipGraphExecDestroy(exec));
    OK(hipGraphDestroy(graph));
    OK(hipStreamDestroy(stream));
    OK(hipFree(field));

    double peak = 0;
    for (unsigned t = 0; t < steps; ++t) {
        double c = velocity[t];
        for (unsigned i = 0; i < n; ++i) {
            unsigned neighbor = (i + (c > 0 ? n - 1 : 1)) % n;
            temp[i] = (1 - std::abs(c)) * reference[i] + std::abs(c) * reference[neighbor];
            double error = std::abs(data[(t+1)*n+i] - temp[i]);
            CHECK(error < 2.e-6);
            peak = std::max(peak, error);
        }
        reference.swap(temp);
    }
    std::printf("Periodic transport passed %u queued graph updates, %u samples, max error %.3g\n",
                steps, steps * n, peak);
}
