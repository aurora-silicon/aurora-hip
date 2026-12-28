// Normalize a complex baseband stream using the median block peak. Bursts
// in a few blocks should not suppress the signal in the rest of a frame.
#include <hip/hip_runtime.h>
#include <hip/hip_complex.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <vector>

#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "line %d failed %s\n", __LINE__, #x); return 1; } } while (false)
#define OK(x) CHECK((x) == hipSuccess)

__global__ void block_power(const hipComplex* signal, float* levels, unsigned count) {
    __shared__ float peaks[64];
    unsigned lane = threadIdx.x;
    unsigned i = blockIdx.x * 64u + lane;
    float power = 0.f;
    if (i < count) power = hipCsqabsf(signal[i]);
    peaks[lane] = power;
    __syncthreads();
    for (unsigned step = 32u; step > 0u; step >>= 1u) {
        if (lane < step) peaks[lane] = fmaxf(peaks[lane], peaks[lane + step]);
        __syncthreads();
    }
    if (lane == 0u) levels[blockIdx.x] = peaks[0];
}

__global__ void apply_gain(hipComplex* signal, const float* gain, unsigned count) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) signal[i] = hipCmulf(signal[i], make_hipComplex(gain[0], 0.f));
}

struct Control {
    float* levels;
    unsigned blocks;
    unsigned frames;
};
static void choose_gain(void* ptr) {
    auto& control = *static_cast<Control*>(ptr);
    auto first = control.levels;
    auto median = first + control.blocks / 2;
    std::nth_element(first, median, first + control.blocks);
    first[control.blocks] = *median > 0.f ? .75f / std::sqrt(*median) : 1.f;
    ++control.frames;
}

int main() {
    constexpr unsigned count = 4099, blocks = (count + 63) / 64;
    hipComplex* signal{};
    Control control{nullptr, blocks, 0};
    hipStream_t stream{};
    hipGraph_t graph{};
    hipGraphExec_t exec{};
    OK(hipMallocManaged(&signal, count * sizeof(*signal)));
    OK(hipMallocManaged(&control.levels, (blocks + 1) * sizeof(float)));
    OK(hipStreamCreate(&stream));
    OK(hipStreamBeginCapture(stream, hipStreamCaptureModeGlobal));
    block_power<<<blocks, 64, 0, stream>>>(signal, control.levels, count);
    OK(hipLaunchHostFunc(stream, choose_gain, &control));
    apply_gain<<<blocks, 64, 0, stream>>>(signal, control.levels + blocks, count);
    OK(hipStreamEndCapture(stream, &graph));
    OK(hipGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
    OK(hipGraphDestroy(graph));

    std::vector<hipComplex> reference(count);
    double worst = 0;
    for (unsigned frame = 0; frame < 12; ++frame) {
        std::vector<double> peaks(blocks);
        for (unsigned i = 0; i < count; ++i) {
            double amplitude = .02 * frame * (1 + ((i / 64 + frame) % 17));
            if ((i + frame) % 997 == 0) amplitude *= 19;
            double phase = .09 * i + .31 * frame;
            auto z = make_hipComplex(float(amplitude * std::cos(phase)), float(amplitude * std::sin(phase)));
            signal[i] = reference[i] = z;
            peaks[i / 64] = std::max(peaks[i / 64], std::hypot(double(z.x), double(z.y)));
        }
        std::sort(peaks.begin(), peaks.end());
        double gain = frame ? .75 / peaks[blocks / 2] : 1.;
        OK(hipGraphLaunch(exec, stream));
        OK(hipStreamSynchronize(stream));
        CHECK(control.frames == frame + 1);
        CHECK(std::abs(control.levels[blocks] - gain) < 2.e-6);
        for (unsigned i = 0; i < count; ++i) {
            double error = std::hypot(signal[i].x - gain * reference[i].x,
                                      signal[i].y - gain * reference[i].y);
            CHECK(error < 1.e-5);
            worst = std::max(worst, error);
        }
    }
    OK(hipGraphExecDestroy(exec));
    OK(hipStreamDestroy(stream));
    OK(hipFree(control.levels));
    OK(hipFree(signal));
    std::printf("Receiver gain, %u frames of %u samples, max error %.3g\n", control.frames, count, worst);
}
