// Scaled dot-product attention with online softmax. Each workgroup owns one
// query row and up to 64 output features. It only needs a tile of scores.
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <vector>

__global__ void attention(const float* q, const float* k, const float* v, float* out,
                          unsigned queries, unsigned keys, unsigned width, float scale,
                          unsigned causal) {
    __shared__ float maxima[64];
    __shared__ float weights[64];
    unsigned lane = threadIdx.x;
    unsigned row = blockIdx.x;
    unsigned feature = blockIdx.y * 64u + lane;
    unsigned query = (blockIdx.z * queries + row) * width;
    unsigned base = blockIdx.z * keys * width;

    // The queries correspond to the final rows of a possibly longer KV cache.
    unsigned end = causal != 0u ? keys - queries + row + 1u : keys;
    float maximum = 0.0f;
    float mass = 0.0f;
    float numerator = 0.0f;
    for (unsigned tile = 0u; tile < end; tile += 64u) {
        unsigned count = end - tile < 64u ? end - tile : 64u;
        float score = 0.0f;
        if (lane < count) {
            unsigned key = base + (tile + lane) * width;
            for (unsigned d = 0u; d < width; ++d)
                score += q[query + d] * k[key + d];
            score *= scale;
        }
        maxima[lane] = lane < count ? score : -3.40282346e38f;
        __syncthreads();
        for (unsigned step = 32u; step > 0u; step >>= 1u) {
            if (lane < step)
                maxima[lane] = fmaxf(maxima[lane], maxima[lane + step]);
            __syncthreads();
        }

        // Rebase the existing numerator and denominator onto the new
        // maximum before adding this tile. All exp arguments are nonpositive.
        float next = tile == 0u ? maxima[0] : fmaxf(maximum, maxima[0]);
        float correction = tile == 0u ? 0.0f : expf(maximum - next);
        weights[lane] = lane < count ? expf(score - next) : 0.0f;
        __syncthreads();
        if (feature < width) {
            numerator *= correction;
            mass *= correction;
            for (unsigned j = 0u; j < count; ++j) {
                float w = weights[j];
                numerator += w * v[base + (tile + j) * width + feature];
                mass += w;
            }
        }
        maximum = next;
        // Lanes without an output feature must still help with every tile.
        __syncthreads();
    }
    if (feature < width)
        out[query + feature] = numerator / mass;
}

namespace {
#define CHECK(call)                                                                                \
    do {                                                                                           \
        auto status = (call);                                                                      \
        if (status != hipSuccess) {                                                                \
            std::fprintf(stderr, "%s failed: %s\n", #call, hipGetErrorString(status));             \
            std::exit(1);                                                                          \
        }                                                                                          \
    } while (false)

struct Buffer {
    float* data{};
    explicit Buffer(size_t count) { CHECK(hipMallocManaged(&data, count * sizeof(float))); }
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;
    ~Buffer() { CHECK(hipFree(data)); }
};

struct Shape {
    unsigned batch, heads, queries, keys, width;
    bool causal;
    int shift;
};

// Keep the large common logit shift in the last component. Adding it only
// once avoids burying small products during FP32 dot accumulation.
void initialize(const Shape& s, float* q, float* k, float* v) {
    for (unsigned h = 0; h < s.batch * s.heads; ++h) {
        for (unsigned r = 0; r < s.queries; ++r)
            for (unsigned d = 0; d < s.width; ++d) {
                unsigned i = (h * s.queries + r) * s.width + d;
                q[i] = s.shift && d + 1 == s.width ? float(s.shift) : float(std::sin(0.31 * i + h));
            }
        for (unsigned r = 0; r < s.keys; ++r)
            for (unsigned d = 0; d < s.width; ++d) {
                unsigned i = (h * s.keys + r) * s.width + d;
                k[i] = s.shift && d + 1 == s.width ? 32.0f + float(r / 64)
                                                   : float(std::cos(0.17 * i + r));
                v[i] = float(std::sin(0.13 * i - h) + 0.01 * r);
            }
    }
}

// Compute a complete row of scores in double precision before normalizing.
// This reference is independent of the kernel's online reduction and tiling.
bool check(const Shape& s, const float* q, const float* k, const float* v, const float* out) {
    std::vector<double> scores(s.keys);
    double maxError = 0;
    for (unsigned h = 0; h < s.batch * s.heads; ++h) {
        const unsigned base = h * s.keys * s.width;
        for (unsigned r = 0; r < s.queries; ++r) {
            const unsigned query = (h * s.queries + r) * s.width;
            const unsigned count = s.causal ? s.keys - (s.queries - 1 - r) : s.keys;
            for (unsigned j = 0; j < count; ++j) {
                double dot = 0;
                for (unsigned d = 0; d < s.width; ++d)
                    dot += double(q[query + d]) * k[base + j * s.width + d];
                scores[j] = dot / std::sqrt(double(s.width));
            }
            const double maximum = *std::max_element(scores.begin(), scores.begin() + count);
            double mass = 0;
            for (unsigned j = 0; j < count; ++j) {
                scores[j] = std::exp(scores[j] - maximum);
                mass += scores[j];
            }
            for (unsigned d = 0; d < s.width; ++d) {
                double expected = 0;
                for (unsigned j = 0; j < count; ++j)
                    expected += scores[j] * v[base + j * s.width + d];
                expected /= mass;
                const float actual = out[query + d];
                const double error = std::abs(expected - actual);
                if (!std::isfinite(actual) || error > 2e-4) {
                    std::fprintf(stderr,
                                 "attention head %u row %u feature %u: got %g, expected %g\n", h, r,
                                 d, actual, expected);
                    return false;
                }
                maxError = std::max(maxError, error);
            }
        }
    }
    std::printf("attention B=%u H=%u Q=%u K=%u D=%u %s, max absolute error %.3g\n", s.batch,
                s.heads, s.queries, s.keys, s.width, s.causal ? "causal" : "unmasked", maxError);
    return true;
}

bool run(const Shape& s) {
    const unsigned heads = s.batch * s.heads;
    const unsigned nq = heads * s.queries * s.width;
    const unsigned nk = heads * s.keys * s.width;
    Buffer q(nq), k(nk), v(nk), out(nq);
    initialize(s, q.data, k.data, v.data);
    std::fill_n(out.data, nq, std::numeric_limits<float>::quiet_NaN());
    dim3 grid(s.queries, (s.width + 63) / 64, heads);
    hipLaunchKernelGGL(attention, grid, 64, 0, nullptr, q.data, k.data, v.data, out.data, s.queries,
                       s.keys, s.width, 1.0f / std::sqrt(float(s.width)), unsigned(s.causal));
    CHECK(hipGetLastError());
    CHECK(hipDeviceSynchronize());
    return check(s, q.data, k.data, v.data, out.data);
}
} // namespace

int main() {
    const Shape cases[] = {
        {1, 1, 1, 1, 1, true, 0},      {2, 3, 67, 67, 31, true, 0}, {1, 2, 17, 137, 97, false, 32},
        {2, 2, 5, 131, 65, true, -32}, {1, 2, 13, 7, 64, false, 0},
    };
    for (const auto& shape : cases)
        if (!run(shape))
            return 1;
    return 0;
}
