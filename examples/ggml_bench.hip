// GGML projection accuracy and effective bandwidth. Layouts follow
// ggml-org/llama.cpp (MIT), ggml-common.h and ggml-quants.c.
#include "device_buffer.hpp"
#include <aurora/decode.h>
#include <algorithm>
#include <array>
#include <chrono>
#include <cstring>
#include <random>

// Rotate through independent copies to avoid benchmarking a single cached
// matrix. Seed copy zero from the CPU and replicate it outside the timing.
__global__ void replicate(unsigned* packed, unsigned words, unsigned count) {
    for (unsigned i = blockIdx.x * blockDim.x + threadIdx.x + words;
         i < count; i += blockDim.x * gridDim.x)
        packed[i] = packed[i % words];
}

namespace {
constexpr int inner = 4096;
struct Format {
    const char* name;
    int bytes, block;
    decltype(&auroraLinearQ4_0) project;
};

float fp16(const unsigned char* p) {
    _Float16 h;
    std::memcpy(&h, p, 2);
    return float(h);
}

// Unpack a complete column in CPU byte order, independent of the shader's
// word extraction. All shapes here contain whole GGML blocks.
void unpack(const Format& fmt, const unsigned char* p, float* w) {
    for (int k = 0; k < inner; k += fmt.block, p += fmt.bytes) {
        float d = fp16(p);
        if (fmt.bytes == 18) {
            for (int i = 0; i < 32; ++i)
                w[k+i] = d * (((p[2 + i%16] >> (4 * (i/16))) & 15) - 8);
        } else if (fmt.bytes == 34) {
            for (int i = 0; i < 32; ++i)
                w[k+i] = d * int(static_cast<signed char>(p[2+i]));
        } else {
            const auto* s = p + 4;
            float dmin = fp16(p + 2);
            for (int g = 0; g < 8; ++g) {
                int scale = g < 4 ? s[g] & 63 : (s[g+4] & 15) + 16 * (s[g-4] >> 6);
                int min = g < 4 ? s[g+4] & 63 : (s[g+4] >> 4) + 16 * (s[g] >> 6);
                for (int i = 0; i < 32; ++i) {
                    int q = (p[16 + 32 * (g/2) + i] >> (4 * (g%2))) & 15;
                    w[k + g*32 + i] = d * scale * q - dmin * min;
                }
            }
        }
    }
}

void run(Format fmt, int rows, int cols) {
    unsigned stride = inner / fmt.block * fmt.bytes;
    unsigned bytes = cols * stride;
    unsigned words = bytes / 4;
    unsigned copies = (96u * 1024 * 1024 + bytes - 1) / bytes;
    std::vector<unsigned> weights(words);
    std::vector<float> x(rows * inner), y(rows * cols);
    std::mt19937 rng(2026);
    for (auto& word : weights) word = rng();
    // Bounded binary fractions make every sum exactly representable in
    // FP32, so even a single incorrect output fails without a tolerance.
    for (float& xi : x) xi = float(int(rng() % 5) - 2) / 2;
    auto* raw = reinterpret_cast<unsigned char*>(weights.data());
    for (unsigned off = 0; off < bytes; off += fmt.bytes) {
        _Float16 d = _Float16((1 + rng() % 2) / 128.f);
        if (fmt.bytes == 18 && (rng() & 1)) d = -d;
        std::memcpy(raw + off, &d, 2);
        if (fmt.bytes == 144) {
            _Float16 dmin = _Float16((1 + rng() % 4) / 32.f);
            std::memcpy(raw + off + 2, &dmin, 2);
        }
    }
    Buffer<float> dx(x), dy(y.size());
    Buffer<unsigned> dw(words * copies);
    CHECK(hipMemcpy(dw.ptr, weights.data(), bytes, hipMemcpyHostToDevice));
    hipLaunchKernelGGL(replicate, 4096, 256, 0, nullptr, dw.ptr, words, words * copies);
    CHECK(hipGetLastError());
    auto sweep = [&] {
        for (unsigned i = 0; i < copies; ++i)
            CHECK(fmt.project(dx.ptr, dw.ptr + words*i, dy.ptr, rows, inner, cols, 0.f, nullptr));
        CHECK(hipDeviceSynchronize());
    };
    using Clock = std::chrono::steady_clock;
    auto warm = Clock::now();
    do {
        sweep();
    } while (Clock::now() - warm < std::chrono::milliseconds(50));
    std::array<double, 9> times{};
    for (double& us : times) {
        auto start = Clock::now();
        sweep();
        us = std::chrono::duration<double, std::micro>(Clock::now() - start).count() / copies;
    }
    std::sort(times.begin(), times.end());
    CHECK(hipMemcpy(y.data(), dy.ptr, y.size() * sizeof(float), hipMemcpyDeviceToHost));
    float w[inner];
    for (int col = 0; col < cols; ++col) {
        unpack(fmt, raw + col * stride, w);
        for (int row = 0; row < rows; ++row) {
            double expected = 0;
            for (int i = 0; i < inner; ++i)
                expected += double(x[row*inner+i]) * w[i];
            if (y[row*cols+col] != expected) {
                std::fprintf(stderr, "%s [%d,%d] got %g expected %.12g\n",
                             fmt.name, row, col, y[row*cols+col], expected);
                std::exit(1);
            }
        }
    }
    double traffic = bytes + (x.size() + y.size()) * sizeof(float);
    std::printf("%s %2dx%dx%-5d  %8.2f us  %7.2f GB/s  exact\n",
                fmt.name, rows, inner, cols, times[4], traffic / (times[4] * 1000));
}
} // namespace

int main() {
    std::puts("Median per launch over 9 synchronized sweeps, effective GB/s counts W, X and Y once");
    for (Format fmt : {Format{"Q4_0", 18, 32, auroraLinearQ4_0},
                       Format{"Q8_0", 34, 32, auroraLinearQ8_0},
                       Format{"Q4_K", 144, 256, auroraLinearQ4_K}}) {
        run(fmt, 1, 4096);
        run(fmt, 1, 14336);
        run(fmt, 8, 4096);
        run(fmt, 16, 4096);
    }
}
