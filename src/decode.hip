// Sliding-window grouped attention. Only the new key is rotated and stored.
// The query workgroup folds each score tile into an online softmax.
#include <aurora/decode.h>
#include <algorithm>
#include <cmath>
#include <cstdint>

namespace {
__global__ void append_kv(const float* k, const float* v, const int* positions,
    const float* frequencies, float* keys, float* values, unsigned kvHeads,
    unsigned capacity, unsigned width, unsigned pairs) {
    unsigned head = blockIdx.x;
    int pos = positions[head / kvHeads];
    if (pos >= 0 && pos < 2147483647) {
        unsigned src = head * width;
        unsigned dst = (head * capacity + unsigned(pos) % capacity) * width;
        for (unsigned j = threadIdx.x; j < width; j += blockDim.x) {
            values[dst + j] = v[src + j];
            if (j >= pairs * 2u) {
                keys[dst + j] = k[src + j];
            } else if ((j & 1u) == 0u) {
                float s, c;
                sincosf(float(pos) * frequencies[j / 2u], &s, &c);
                float a = k[src + j], b = k[src + j + 1u];
                keys[dst + j] = a * c - b * s;
                keys[dst + j + 1u] = a * s + b * c;
            }
        }
    }
}

__global__ void cached_attention(const float* q, const float* keys, const float* values,
    const int* positions, const float* frequencies, float* out, unsigned heads,
    unsigned groups, unsigned capacity, unsigned width, unsigned pairs, float scale) {
    __shared__ float query[256];
    __shared__ float maxima[64];
    __shared__ float weights[64];
    unsigned head = blockIdx.x;
    unsigned lane = threadIdx.x;
    unsigned base = head * width;
    unsigned cache = (head / groups) * capacity * width;
    int pos = positions[head / heads];
    if (pos < 0 || pos == 2147483647) {
        for (unsigned j = lane; j < width; j += 64u)
            out[base + j] = 0.0f;
        return;
    }
    for (unsigned j = lane; j < width; j += 64u) {
        if (j >= pairs * 2u) {
            query[j] = q[base + j];
        } else if ((j & 1u) == 0u) {
            float s, c;
            sincosf(float(pos) * frequencies[j / 2u], &s, &c);
            float a = q[base + j], b = q[base + j + 1u];
            query[j] = a * c - b * s;
            query[j + 1u] = a * s + b * c;
        }
    }
    __syncthreads();
    // Once full, all physical slots are visible. Their permutation does
    // not affect the weighted sum. No uninitialized tail is ever read.
    unsigned end = unsigned(pos) < capacity ? unsigned(pos) + 1u : capacity;
    float numerator[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float mass = 0.0f;
    float peak = 0.0f;
    for (unsigned tile = 0u; tile < end; tile += 64u) {
        unsigned count = end - tile < 64u ? end - tile : 64u;
        float score = 0.0f;
        if (lane < count) {
            unsigned start = cache + (tile + lane) * width;
            for (unsigned j = 0u; j < width; ++j)
                score += query[j] * keys[start + j];
            score *= scale;
        }
        maxima[lane] = lane < count ? score : -3.40282346e38f;
        __syncthreads();
        for (unsigned step = 32u; step > 0u; step >>= 1u) {
            if (lane < step) maxima[lane] = fmaxf(maxima[lane], maxima[lane + step]);
            __syncthreads();
        }
        float next = tile == 0u ? maxima[0] : fmaxf(peak, maxima[0]);
        float correction = tile == 0u ? 0.0f : expf(peak - next);
        weights[lane] = lane < count ? expf(__fsub_rn(score, next)) : 0.0f;
        __syncthreads();
        mass *= correction;
        for (unsigned f = 0u; f < 4u; ++f) numerator[f] *= correction;
        for (unsigned j = 0u; j < count; ++j) {
            float w = weights[j];
            mass += w;
            for (unsigned d = lane; d < width; d += 64u)
                numerator[d / 64u] += w * values[cache + (tile + j) * width + d];
        }
        peak = next;
        __syncthreads();
    }
    for (unsigned d = lane; d < width; d += 64u)
        out[base + d] = numerator[d / 64u] / mass;
}

// A separate dispatch makes position changes visible only after every
// query head has finished reading the previous position.
__global__ void advance_positions(int* positions, unsigned batch) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < batch && positions[i] >= 0 && positions[i] < 2147483647)
        positions[i] += 1;
}

struct Range {
    const void* ptr;
    size_t length;
    bool valid() const {
        void* base{};
        size_t bytes{};
        if (!ptr || uintptr_t(ptr) % 4 ||
            hipMemGetAddressRange(&base, &bytes, const_cast<void*>(ptr)) != hipSuccess)
            return false;
        return length <= bytes && uintptr_t(ptr) - uintptr_t(base) <= bytes - length;
    }
    bool overlaps(Range b) const {
        auto x = uintptr_t(ptr), y = uintptr_t(b.ptr);
        return x < y ? y - x < length : x - y < b.length;
    }
};
} // namespace

extern "C" hipError_t auroraDecode(const float* q, const float* k, const float* v,
    float* keys, float* values, int* positions, const float* frequencies, float* out,
    int batch, int heads, int kvHeads, int capacity, int width, int pairs,
    float scale, hipStream_t stream) {
    if (batch < 1 || heads < 1 || kvHeads < 1 || heads % kvHeads || capacity < 1 ||
        width < 1 || width > 256 || pairs < 0 || pairs > width / 2 || !std::isfinite(scale) ||
        batch > 65535 / heads || batch > INT32_MAX / kvHeads / capacity / width)
        return hipErrorInvalidValue;
    size_t query = size_t(batch) * heads * width * sizeof(float);
    size_t kv = size_t(batch) * kvHeads * width * sizeof(float);
    const Range spans[] = {{q, query}, {k, kv}, {v, kv}, {frequencies, size_t(pairs) * sizeof(float)},
                           {keys, kv * capacity}, {values, kv * capacity},
                           {positions, size_t(batch) * sizeof(int)}, {out, query}};
    for (int i = 0; i < 8; ++i) {
        if (!spans[i].length) continue;
        if (!spans[i].valid()) return hipErrorInvalidDevicePointer;
        if (i >= 4)
            for (int j = 0; j < i; ++j)
                if (spans[j].length && spans[i].overlaps(spans[j])) return hipErrorInvalidValue;
    }
    const float* freq = pairs ? frequencies : q;
    // Aurora returns the launch status directly. Reading its sticky last error
    // here would attribute unrelated caller failures to a successful enqueue.
#if defined(__HIP_PLATFORM_AMD__)
#define DECODE_LAUNCH(...) ([&]() { hipLaunchKernelGGL(__VA_ARGS__); return hipGetLastError(); }())
#else
#define DECODE_LAUNCH(...) hipLaunchKernelGGL(__VA_ARGS__)
#endif
    auto rc = DECODE_LAUNCH(append_kv, batch * kvHeads, 64, 0, stream, k, v, positions,
                            freq, keys, values, kvHeads, capacity, width, pairs);
    if (rc != hipSuccess) return rc;
    rc = DECODE_LAUNCH(cached_attention, batch * heads, 64, 0, stream, q, keys, values,
                       positions, freq, out, heads, heads / kvHeads, capacity, width, pairs, scale);
    if (rc != hipSuccess) return rc;
    return DECODE_LAUNCH(advance_positions, (batch + 63) / 64, 64, 0, stream, positions, batch);
#undef DECODE_LAUNCH
}
