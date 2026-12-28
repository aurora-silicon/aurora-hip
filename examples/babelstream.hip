// Independent implementation of the five UoB-HPC BabelStream operations.
// https://github.com/UoB-HPC/BabelStream (Tom Deakin and Simon McIntosh-Smith, Bristol HPC)
// Report logical array traffic, excluding reduction scratch and validation.
#include "device_buffer.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <limits>

__global__ void stream_copy(const float* a, float* c, unsigned n) {
    for (unsigned i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x)
        c[i] = a[i];
}

__global__ void stream_mul(const float* c, float* b, unsigned n, float scalar) {
    for (unsigned i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x)
        b[i] = scalar * c[i];
}

__global__ void stream_add(const float* a, const float* b, float* c, unsigned n) {
    for (unsigned i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x)
        c[i] = a[i] + b[i];
}

__global__ void stream_triad(const float* b, const float* c, float* a, unsigned n, float scalar) {
    for (unsigned i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x)
        a[i] = b[i] + scalar * c[i];
}

// The second pass uses the same reduction tree on just the partial sums.
__global__ void stream_dot(const float* a, const float* b, float* result, unsigned n,
                           unsigned sumOnly) {
    __shared__ float sums[256];
    unsigned lane = threadIdx.x;
    float acc = 0.0f;
    for (unsigned i = blockIdx.x * 256u + lane; i < n; i += gridDim.x * 256u)
        acc += sumOnly != 0u ? a[i] : a[i] * b[i];
    sums[lane] = acc;
    __syncthreads();
    for (unsigned step = 128u; step > 0u; step >>= 1u) {
        if (lane < step)
            sums[lane] += sums[lane + step];
        __syncthreads();
    }
    if (lane == 0u)
        result[blockIdx.x] = sums[0];
}

namespace {
template <class Launch> void measure(const char* name, size_t bytes, Launch launch) {
    using Clock = std::chrono::steady_clock;
    std::array<double, 7> times{};
    auto run = [&] {
        launch();
        CHECK(hipGetLastError());
        CHECK(hipDeviceSynchronize());
    };
    run();
    // Warm the device after host verification and any first-use compilation.
    const auto warm = Clock::now();
    do {
        run();
    } while (Clock::now() - warm < std::chrono::milliseconds(50));
    for (double& us : times) {
        const auto start = Clock::now();
        run();
        us = std::chrono::duration<double, std::micro>(Clock::now() - start).count();
    }
    std::sort(times.begin(), times.end());
    std::printf("%-5s %10.2f us  %8.2f GB/s\n", name, times[3], bytes / (times[3] * 1000.0));
}

// Signed multiples of 1/4 make all four pointwise checks exact.
// Mix upper bits too so a misplaced block changes the expected output.
float inputValue(unsigned i) {
    unsigned x = (i + 1u) * 2654435761u;
    return (x & 0x80000000u ? -1.0f : 1.0f) * float(1u + ((x >> 24) & 3u)) / 4.0f;
}

void verify(const char* name, const Buffer<float>& output, std::vector<float>& host, float factor) {
    CHECK(hipMemcpy(host.data(), output.ptr, host.size() * sizeof(float), hipMemcpyDeviceToHost));
    for (unsigned i = 0; i < host.size(); ++i) {
        const float expected = factor * inputValue(i);
        if (host[i] != expected) {
            std::fprintf(stderr, "%s[%u] got %g, expected %g\n", name, i, host[i], expected);
            std::exit(1);
        }
    }
}
} // namespace

int main(int argc, char** argv) {
    char* end = nullptr;
    const auto count = argc > 1 ? std::strtoull(argv[1], &end, 10) : 16777216ull;
    if (argc > 2 || (end && *end) || !count || count >= (1u << 29)) {
        std::fprintf(stderr, "Usage: %s [floats per array, 1..536870911]\n", argv[0]);
        return 2;
    }
    const unsigned n = unsigned(count);
    const size_t bytes = n * sizeof(float);
    const unsigned blocks = std::min(4096u, (n + 255u) / 256u);
    constexpr float scalar = 0.5f;
    std::vector<float> host(n);
    for (unsigned i = 0; i < n; ++i)
        host[i] = inputValue(i);
    Buffer<float> a(host), b(n), c(n), partial(blocks), result(1);
    CHECK(hipMemset(b.ptr, 0, bytes));
    CHECK(hipMemset(c.ptr, 0, bytes));
    CHECK(hipDeviceSynchronize());
    std::printf("BabelStream variant, FP32, %u floats/array, median of 7 synchronized samples\n",
                n);
    measure("Copy", 2 * bytes,
            [&] { hipLaunchKernelGGL(stream_copy, blocks, 256, 0, nullptr, a.ptr, c.ptr, n); });
    verify("Copy", c, host, 1.0f);
    measure("Mul", 2 * bytes, [&] {
        hipLaunchKernelGGL(stream_mul, blocks, 256, 0, nullptr, c.ptr, b.ptr, n, scalar);
    });
    verify("Mul", b, host, scalar);
    measure("Add", 3 * bytes, [&] {
        hipLaunchKernelGGL(stream_add, blocks, 256, 0, nullptr, a.ptr, b.ptr, c.ptr, n);
    });
    verify("Add", c, host, 1.0f + scalar);
    measure("Triad", 3 * bytes, [&] {
        hipLaunchKernelGGL(stream_triad, blocks, 256, 0, nullptr, b.ptr, c.ptr, a.ptr, n, scalar);
    });
    verify("Triad", a, host, scalar + scalar * (1.0f + scalar));
    measure("Dot", 2 * bytes, [&] {
        hipLaunchKernelGGL(stream_dot, blocks, 256, 0, nullptr, a.ptr, b.ptr, partial.ptr, n, 0u);
        CHECK(hipGetLastError());
        hipLaunchKernelGGL(stream_dot, 1, 256, 0, nullptr, partial.ptr, partial.ptr, result.ptr,
                           blocks, 1u);
    });

    // Every first-pass sum is exact: at most 2^17 terms of at most 80/128.
    // Compare each block independently before checking the rounded final sum.
    std::vector<double> expected(blocks);
    for (unsigned i = 0; i < n; ++i)
        expected[(i / 256) % blocks] += double(host[i]) * scalar * inputValue(i);
    CHECK(hipMemcpy(host.data(), partial.ptr, blocks * sizeof(float), hipMemcpyDeviceToHost));
    double total = 0;
    for (unsigned j = 0; j < blocks; ++j) {
        if (host[j] != expected[j]) {
            std::fprintf(stderr, "Dot block %u got %g, expected %g\n", j, host[j], expected[j]);
            return 1;
        }
        total += expected[j];
    }
    float dot;
    CHECK(hipMemcpy(&dot, result.ptr, sizeof(float), hipMemcpyDeviceToHost));
    if (!std::isfinite(dot) ||
        std::abs(dot - total) > 16 * std::numeric_limits<float>::epsilon() * total) {
        std::fprintf(stderr, "Dot got %.9g, expected %.12g\n", dot, total);
        return 1;
    }
    std::printf("All kernels verified, dot %.9g (FP64 %.12g)\n", dot, total);
}
