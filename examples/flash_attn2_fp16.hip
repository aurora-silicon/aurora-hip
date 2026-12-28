// FP16 forward prefill with FP32 accumulation, following Tri Dao's FlashAttention-2 algorithm 1
// (https://arxiv.org/abs/2307.08691). Independent HIP implementation.
// Layout is [batch, head, sequence, D], with grouped query heads per KV head.
#include "device_buffer.hpp"
#include <hip/hip_fp16.h>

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

// A block owns B queries (32 for D=64, 16 for D=128) so shared memory stays
// under 32 KiB for Apple Silicon and Vulkan 1.1 devices. Each group of eight
// consecutive lanes owns a row, B/8 scores per lane and D/8 columns of O.
// Pad Q and K to spread same-column reads from different rows over banks.
template<unsigned D>
__global__ void flash_prefill(const __half* q, const __half* k, const __half* v, __half* out,
                              unsigned n, unsigned groupSize, unsigned causal) {
    constexpr unsigned B = 2048u / D;
    __shared__ float qt[B][D + 1];
    __shared__ float kt[B][D + 1];
    __shared__ float vt[B][D];
    __shared__ float prob[B][B + 1];
    unsigned tid = threadIdx.x;
    unsigned lane = tid % 8u;
    unsigned r = tid / 8u;
    unsigned first = blockIdx.x * B;
    unsigned row = first + r;
    unsigned qbase = blockIdx.y * n * D;
    unsigned kvbase = (blockIdx.y / groupSize) * n * D;
    unsigned col = tid % D;
    for (unsigned i = tid / D; i < B; i += (B * 8u) / D)
        qt[i][col] = first + i < n ? __half2float(q[qbase + (first + i) * D + col]) : 0.0f;

    float acc[D / 8] = {0.0f};
    float scale = D == 64u ? 0.125f : 0.08838834764831845f;
    float maximum = -3.40282346e38f;
    float mass = 0.0f;
    unsigned end = causal != 0u ? first + B : n;
    unsigned limit = causal != 0u && row < n ? row + 1u : n;
    for (unsigned tile = 0u; tile < end; tile += B) {
        for (unsigned i = tid / D; i < B; i += (B * 8u) / D) {
            unsigned idx = kvbase + (tile + i) * D + col;
            kt[i][col] = tile + i < n ? __half2float(k[idx]) : 0.0f;
            vt[i][col] = tile + i < n ? __half2float(v[idx]) : 0.0f;
        }
        __syncthreads();

        // Keep B/8 independent dot products in flight and reuse each Q load.
        float s[B / 8] = {0.0f};
        for (unsigned d = 0u; d < D; d += 4u) {
            for (unsigned j = 0u; j < B / 8u; ++j) {
                unsigned key = lane + j * 8u;
                s[j] = fmaf(qt[r][d], kt[key][d], s[j]);
                s[j] = fmaf(qt[r][d + 1u], kt[key][d + 1u], s[j]);
                s[j] = fmaf(qt[r][d + 2u], kt[key][d + 2u], s[j]);
                s[j] = fmaf(qt[r][d + 3u], kt[key][d + 3u], s[j]);
            }
        }
        float peak = maximum;
        for (unsigned j = 0u; j < B / 8u; ++j) {
            s[j] = tile + lane + j * 8u < limit ? s[j] * scale : -3.40282346e38f;
            peak = fmaxf(peak, s[j]);
        }
        // Rebase the old numerator and denominator only once per KV tile.
        float next = row_max(peak);
        float correction = expf(maximum - next);
        float subtotal = 0.0f;
        for (unsigned j = 0u; j < B / 8u; ++j) {
            float weight = expf(s[j] - next);
            prob[r][lane + j * 8u] = weight;
            subtotal += weight;
        }
        mass = mass * correction + row_sum(subtotal);
        maximum = next;
        __syncthreads();

        for (unsigned d = 0u; d < D / 8u; ++d)
            acc[d] *= correction;
        for (unsigned j = 0u; j < B; j += 2u) {
            for (unsigned d = 0u; d < D / 8u; ++d) {
                acc[d] = fmaf(prob[r][j], vt[j][lane + d * 8u], acc[d]);
                acc[d] = fmaf(prob[r][j + 1u], vt[j + 1u][lane + d * 8u], acc[d]);
            }
        }
        // All rows, including padding, must finish reading V before it is reused.
        __syncthreads();
    }
    if (row < n) {
        for (unsigned d = 0u; d < D / 8u; ++d)
            out[qbase + row * D + lane + d * 8u] = __float2half_rn(acc[d] / mass);
    }
}

namespace {
// Normalize a whole row in FP64 independently of the tiling. Check every
// short row and sample boundaries and late rows in each long benchmark.
double verify(unsigned heads, unsigned kvHeads, unsigned n, unsigned width, bool causal,
              const std::vector<__half>& q, const std::vector<__half>& k,
              const std::vector<__half>& v, const std::vector<__half>& out) {
    std::vector<double> scores(n);
    double error = 0;
    for (unsigned h = 0; h < heads; ++h) {
        unsigned base = (h * kvHeads / heads) * n * width;
        for (unsigned i = 0; i < n; ++i) {
            if (n > 137 && i != 0 && i != 31 && i != 32 && i != n/2 && i != n-1) continue;
            unsigned count = causal ? i + 1 : n;
            unsigned offset = (h * n + i) * width;
            for (unsigned j = 0; j < count; ++j) {
                double dot = 0;
                for (unsigned d = 0; d < width; ++d)
                    dot += double(__half2float(q[offset + d])) * __half2float(k[base + j*width + d]);
                scores[j] = dot / std::sqrt(double(width));
            }
            double peak = *std::max_element(scores.begin(), scores.begin() + count);
            double mass = 0;
            double expected[128]{};
            for (unsigned j = 0; j < count; ++j) {
                double weight = std::exp(scores[j] - peak);
                mass += weight;
                for (unsigned d = 0; d < width; ++d)
                    expected[d] += weight * __half2float(v[base + j*width + d]);
            }
            for (unsigned d = 0; d < width; ++d) {
                double actual = __half2float(out[offset + d]);
                double ref = expected[d] / mass;
                double delta = std::abs(ref - actual);
                // Allow binary16 rounding plus FP32 reduction error.
                if (!(delta <= 5e-4 * std::abs(ref) + 5e-6)) {
                    std::fprintf(stderr, "head %u row %u d %u got %g, expected %.12g\n",
                                 h, i, d, actual, ref);
                    std::exit(1);
                }
                error = std::max(error, delta);
            }
        }
    }
    return error;
}

void run(unsigned n, unsigned width, bool causal) {
    constexpr unsigned heads = 16, kvHeads = 4;
    std::vector<__half> q(heads * n * width), k(kvHeads * n * width), v(k.size());
    std::vector<__half> out(q.size(), __float2half(std::numeric_limits<float>::quiet_NaN()));
    std::mt19937 rng(1234);
    std::uniform_real_distribution<float> sample(-1.75f, 1.75f);
    for (auto* data : {&q, &k, &v})
        for (auto& x : *data)
            x = __float2half_rn(sample(rng));
    Buffer<__half> dq(q), dk(k), dv(v), dout(out);
    unsigned rows = width == 64 ? 32 : 16;
    dim3 grid((n + rows - 1) / rows, heads);
    auto launch = [&] {
        if (width == 64) {
            hipLaunchKernelGGL(flash_prefill<64>, grid, 256, 0, nullptr,
                               dq.ptr, dk.ptr, dv.ptr, dout.ptr, n, heads/kvHeads, unsigned(causal));
        } else {
            hipLaunchKernelGGL(flash_prefill<128>, grid, 128, 0, nullptr,
                               dq.ptr, dk.ptr, dv.ptr, dout.ptr, n, heads/kvHeads, unsigned(causal));
        }
        CHECK(hipGetLastError());
        CHECK(hipDeviceSynchronize());
    };
    launch();
    std::array<double, 7> times{};
    if (n > 137) {
        using Clock = std::chrono::steady_clock;
        auto warm = Clock::now();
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
    CHECK(hipMemcpy(out.data(), dout.ptr, out.size() * sizeof(__half), hipMemcpyDeviceToHost));
    double error = verify(heads, kvHeads, n, width, causal, q, k, v, out);
    std::printf("B=1 H=%u KV=%u S=%u D=%u %s  %s max abs error %.6g", heads, kvHeads, n, width,
                causal ? "causal" : "non-causal", n > 137 ? "sampled" : "full", error);
    if (n > 137) {
        double pairs = causal ? double(n) * (n + 1) / 2 : double(n) * n;
        std::printf("  %.2f us  %.4f TFLOP/s", times[3], 4 * width * heads * pairs / (times[3] * 1e6));
    }
    std::puts("");
}
} // namespace

int main() {
    std::puts("FlashAttention-2 FP16 prefill, median of 7 synchronized launches");
    for (unsigned n : {137u, 512u, 1024u, 2048u})
        for (unsigned width : {64u, 128u})
            for (bool causal : {true, false})
                run(n, width, causal);
}
