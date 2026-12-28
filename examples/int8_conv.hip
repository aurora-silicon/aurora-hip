// An NHWC image and a bank of 3x3 filters share one batched upload.
// Each group of four signed channels is one packed 32-bit word.
#include <hip/hip_runtime.h>
#include <algorithm>
#include <cstdio>
#include <cstdint>
#include <vector>

#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "line %d failed %s\n", __LINE__, #x); return 1; } } while (false)
#define OK(x) CHECK((x) == hipSuccess)

__global__ void correlate_bytes(const unsigned* image, const unsigned* filters, int* out,
                                unsigned width, unsigned height, unsigned groups, unsigned count) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= width * height * count) return;
    unsigned f = i % count;
    unsigned x = (i / count) % width;
    unsigned y = i / (count * width);
    int acc = 0;
    for (unsigned ky = 0; ky < 3u; ++ky) {
        unsigned iy = y + ky - 1u;
        if (iy >= height) continue;
        for (unsigned kx = 0; kx < 3u; ++kx) {
            unsigned ix = x + kx - 1u;
            if (ix >= width) continue;
            for (unsigned g = 0; g < groups; ++g) {
                unsigned a = image[(iy * width + ix) * groups + g];
                unsigned b = filters[((f * 3u + ky) * 3u + kx) * groups + g];
                char4 v = make_char4(int(a), int(a >> 8u), int(a >> 16u), int(a >> 24u));
                char4 w = make_char4(int(b), int(b >> 8u), int(b >> 16u), int(b >> 24u));
                acc = amd_mixed_dot(v, w, acc, false);
            }
        }
    }
    out[i] = acc;
}

constexpr int width = 23, height = 17, channels = 13, count = 19;
constexpr int groups = (channels + 3) / 4, pixels = width * height;
static void pack(const std::vector<signed char>& src, unsigned* dst) {
    std::fill_n(dst, src.size() / channels * groups, 0u);
    for (size_t i = 0; i < src.size(); ++i) {
        unsigned c = i % channels;
        dst[i / channels * groups + c / 4] |= (unsigned(src[i]) & 255u) << (8 * (c % 4));
    }
}

int main() {
    std::vector<signed char> image(pixels * channels), filters(count * 9 * channels);
    size_t sizes[] = {pixels * groups * sizeof(unsigned), count * 9 * groups * sizeof(unsigned)};
    void *src[2]{}, *dst[2]{};
    for (int i = 0; i < 2; ++i) {
        OK(hipMallocManaged(&src[i], sizes[i]));
        OK(hipMalloc(&dst[i], sizes[i]));
    }
    int* output{};
    OK(hipMallocManaged(&output, pixels * count * sizeof(int)));
    hipStream_t stream{};
    hipGraph_t graph{};
    hipGraphExec_t exec{};
    OK(hipStreamCreate(&stream));
    auto input = static_cast<unsigned*>(dst[0]);
    auto weights = static_cast<unsigned*>(dst[1]);
    OK(hipStreamBeginCapture(stream, hipStreamCaptureModeGlobal));
    correlate_bytes<<<(pixels * count + 63) / 64, 64, 0, stream>>>(input, weights, output,
                                                                  width, height, groups, count);
    OK(hipStreamEndCapture(stream, &graph));
    OK(hipGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
    OK(hipGraphDestroy(graph));
    unsigned seed = 221;
    auto sample = [&] {
        seed = seed * 1664525u + 1013904223u;
        return int(seed >> 24) - 128;
    };
    constexpr int frames = 5;
    for (int frame = 0; frame < frames; ++frame) {
        std::generate(image.begin(), image.end(), sample);
        std::generate(filters.begin(), filters.end(), sample);
        pack(image, static_cast<unsigned*>(src[0]));
        pack(filters, static_cast<unsigned*>(src[1]));
        size_t failed = SIZE_MAX;
        OK(hipMemcpyBatchAsync(dst, src, sizes, 2, nullptr, nullptr, 0, &failed, stream));
        OK(hipGraphLaunch(exec, stream));
        OK(hipStreamSynchronize(stream));
        for (int y = 0; y < height; ++y)
            for (int x = 0; x < width; ++x)
                for (int f = 0; f < count; ++f) {
                    int ref = 0;
                    for (int yy = std::max(0, y - 1); yy <= std::min(height - 1, y + 1); ++yy)
                        for (int xx = std::max(0, x - 1); xx <= std::min(width - 1, x + 1); ++xx)
                            for (int c = 0; c < channels; ++c) {
                                int tap = (yy - y + 1) * 3 + xx - x + 1;
                                ref += image[(yy * width + xx) * channels + c] *
                                       filters[(f * 9 + tap) * channels + c];
                            }
                    CHECK(output[(y * width + x) * count + f] == ref);
                }
    }
    OK(hipGraphExecDestroy(exec));
    OK(hipStreamDestroy(stream));
    OK(hipFree(output));
    for (int i = 0; i < 2; ++i) {
        OK(hipFree(dst[i]));
        OK(hipFree(src[i]));
    }
    std::printf("INT8 convolution, %d exact outputs over %d frames and %d input channels\n",
                frames * pixels * count, frames, channels);
}
