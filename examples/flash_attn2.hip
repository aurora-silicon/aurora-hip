// FP32 forward prefill, following Tri Dao's FlashAttention-2 algorithm 1
// (https://arxiv.org/abs/2307.08691). Independent HIP implementation.
// Layout is [batch, head, sequence, 64], with grouped query heads per KV head.
#include "device_buffer.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <limits>
#include <random>

__device__ float row_max(float x) {
    x = fmaxf(x, __shfl_xor(x, 1, 8));
    x = fmaxf(x, __shfl_xor(x, 2, 8));
    return fmaxf(x, __shfl_xor(x, 4, 8));
}

__device__ float row_sum(float x) {
    x += __shfl_xor(x, 1, 8);
    x += __shfl_xor(x, 2, 8);
    return x + __shfl_xor(x, 4, 8);
}

// A block owns 32 queries. Each group of eight consecutive lanes owns a row,
// four scores per lane and eight independent columns of the unnormalized O.
// Pad Q and K to spread same-column reads from different rows over banks.
__global__ void flash_prefill(const float* q, const float* k, const float* v, float* out,
                              unsigned n, unsigned groupSize, unsigned causal) {
    __shared__ float qt[32][65];
    __shared__ float kt[32][65];
    __shared__ float vt[32][64];
    __shared__ float prob[32][33];
    unsigned tid = threadIdx.x;
    unsigned lane = tid % 8u;
    unsigned r = tid / 8u;
    unsigned first = blockIdx.x * 32u;
    unsigned row = first + r;
    unsigned qbase = blockIdx.y * n * 64u;
    unsigned kvbase = (blockIdx.y / groupSize) * n * 64u;
    unsigned col = tid % 64u;
    for (unsigned i = tid / 64u; i < 32u; i += 4u)
        qt[i][col] = first + i < n ? q[qbase + (first + i) * 64u + col] : 0.0f;

    float acc[8] = {0.0f};
    float maximum = -3.40282346e38f;
    float mass = 0.0f;
    unsigned end = causal != 0u ? first + 32u : n;
    unsigned limit = causal != 0u && row < n ? row + 1u : n;
    for (unsigned tile = 0u; tile < end; tile += 32u) {
        for (unsigned i = tid / 64u; i < 32u; i += 4u) {
            unsigned idx = kvbase + (tile + i) * 64u + col;
            kt[i][col] = tile + i < n ? k[idx] : 0.0f;
            vt[i][col] = tile + i < n ? v[idx] : 0.0f;
        }
        __syncthreads();

        // Keep four independent dot products in flight and reuse each Q load.
        float s[4] = {0.0f};
        for (unsigned d = 0u; d < 64u; d += 4u) {
            for (unsigned j = 0u; j < 4u; ++j) {
                unsigned key = lane + j * 8u;
                s[j] = fmaf(qt[r][d], kt[key][d], s[j]);
                s[j] = fmaf(qt[r][d + 1u], kt[key][d + 1u], s[j]);
                s[j] = fmaf(qt[r][d + 2u], kt[key][d + 2u], s[j]);
                s[j] = fmaf(qt[r][d + 3u], kt[key][d + 3u], s[j]);
            }
        }
        float peak = maximum;
        for (unsigned j = 0u; j < 4u; ++j) {
            s[j] = tile + lane + j * 8u < limit ? s[j] * 0.125f : -3.40282346e38f;
            peak = fmaxf(peak, s[j]);
        }
        // Rebase the old numerator and denominator only once per KV tile.
        float next = row_max(peak);
        float correction = expf(maximum - next);
        float subtotal = 0.0f;
        for (unsigned j = 0u; j < 4u; ++j) {
            float weight = expf(s[j] - next);
            prob[r][lane + j * 8u] = weight;
            subtotal += weight;
        }
        mass = mass * correction + row_sum(subtotal);
        maximum = next;
        __syncthreads();

        for (unsigned d = 0u; d < 8u; ++d)
            acc[d] *= correction;
        for (unsigned j = 0u; j < 32u; j += 2u) {
            for (unsigned d = 0u; d < 8u; ++d) {
                acc[d] = fmaf(prob[r][j], vt[j][lane + d * 8u], acc[d]);
                acc[d] = fmaf(prob[r][j + 1u], vt[j + 1u][lane + d * 8u], acc[d]);
            }
        }
        // All rows, including padding, must finish reading V before it is reused.
        __syncthreads();
    }
    if (row < n) {
        for (unsigned d = 0u; d < 8u; ++d)
            out[qbase + row * 64u + lane + d * 8u] = acc[d] / mass;
    }
}

namespace {
struct Shape {
    unsigned heads, kvHeads, n;
    bool causal;
};

// Independent dense FP64 reference. Normalize the full row in a separate pass.
double verify(Shape shape, const std::vector<float>& q, const std::vector<float>& k,
              const std::vector<float>& v, const std::vector<float>& out) {
    const auto [heads, kvHeads, n, causal] = shape;
    std::vector<double> scores(n);
    double error = 0;
    for (unsigned h = 0; h < heads; ++h) {
        unsigned base = (h * kvHeads / heads) * n * 64;
        for (unsigned i = 0; i < n; ++i) {
            unsigned count = causal ? i + 1 : n;
            unsigned offset = (h * n + i) * 64;
            for (unsigned j = 0; j < count; ++j) {
                double dot = 0;
                for (unsigned d = 0; d < 64; ++d)
                    dot += double(q[offset + d]) * k[base + j * 64 + d];
                scores[j] = dot / std::sqrt(64.0);
            }
            double peak = *std::max_element(scores.begin(), scores.begin() + count);
            double mass = 0;
            for (unsigned j = 0; j < count; ++j) {
                scores[j] = std::exp(scores[j] - peak);
                mass += scores[j];
            }
            double expected[64]{};
            for (unsigned j = 0; j < count; ++j)
                for (unsigned d = 0; d < 64; ++d)
                    expected[d] += scores[j] * v[base + j * 64 + d];
            for (unsigned d = 0; d < 64; ++d) {
                const float actual = out[offset + d];
                double delta = std::abs(expected[d] / mass - actual);
                if (!(delta < 1e-4)) {
                    std::fprintf(stderr, "head %u row %u d %u got %g, expected %.12g\n", h, i, d,
                                 actual, expected[d] / mass);
                    std::exit(1);
                }
                error = std::max(error, delta);
            }
        }
    }
    return error;
}

void run(Shape shape, bool benchmark) {
    const auto [heads, kvHeads, n, causal] = shape;
    std::vector<float> q(heads * n * 64), k(kvHeads * n * 64), v(k.size());
    std::vector<float> out(q.size(), std::numeric_limits<float>::quiet_NaN());
    std::mt19937 rng(1234);
    std::uniform_real_distribution<float> sample(-1.75f, 1.75f);
    for (auto* data : {&q, &k, &v})
        for (float& x : *data)
            x = sample(rng);
    Buffer<float> dq(q), dk(k), dv(v), dout(out);
    dim3 grid((n + 31) / 32, heads);
    auto launch = [&] {
        hipLaunchKernelGGL(flash_prefill, grid, 256, 0, nullptr, dq.ptr, dk.ptr, dv.ptr, dout.ptr,
                           shape.n, shape.heads / shape.kvHeads, unsigned(shape.causal));
        CHECK(hipGetLastError());
        CHECK(hipDeviceSynchronize());
    };
    launch();
    std::array<double, 7> times{};
    if (benchmark) {
        using Clock = std::chrono::steady_clock;
        // Warm the device after host verification and any first-use compilation.
        const auto warm = Clock::now();
        do {
            launch();
        } while (Clock::now() - warm < std::chrono::milliseconds(50));
        for (double& us : times) {
            auto start = Clock::now();
            launch();
            us = std::chrono::duration<double, std::micro>(Clock::now() - start).count();
        }
        std::sort(times.begin(), times.end());
    }
    CHECK(hipMemcpy(out.data(), dout.ptr, out.size() * sizeof(float), hipMemcpyDeviceToHost));
    double error = verify(shape, q, k, v, out);
    std::printf("B=1 H=%u KV=%u S=%u D=64 %s  max abs error %.6g", heads, kvHeads, n,
                causal ? "causal" : "non-causal", error);
    if (benchmark) {
        // Count both matrix products on valid pairs, excluding masked work and softmax.
        double pairs = causal ? double(n) * (n + 1) / 2 : double(n) * n;
        std::printf("  %.2f us  %.4f TFLOP/s", times[3], 4 * 64 * heads * pairs / (times[3] * 1e6));
    }
    std::puts("");
}
} // namespace

int main() {
    run({8, 2, 137, true}, false);
    run({8, 2, 137, false}, false);
    std::puts("FlashAttention-2 FP32 prefill, median of 7 synchronized launches");
    for (unsigned n : {512u, 1024u, 2048u})
        run({16, 4, n, true}, true);
}
