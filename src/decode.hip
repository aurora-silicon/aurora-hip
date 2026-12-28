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

// Each lane scans a stripe of the vocabulary. Resolve ties by index even
// when the first maximum belongs to a later lane in the reduction tree.
__global__ void greedy_kernel(const float* logits, const float* embeddings,
    const int* positions, int* history, float* next, unsigned vocab,
    unsigned width, unsigned steps) {
    unsigned b = blockIdx.x;
    int pos = positions[b];
    if (pos <= 0 || unsigned(pos) > steps) return;
    unsigned lane = threadIdx.x;
    __shared__ float scores[128];
    __shared__ unsigned indices[128];
    float best = 0.0f;
    unsigned index = vocab;
    for (unsigned j = lane; j < vocab; j += 128u) {
        float x = logits[b * vocab + j];
        if (x == x && (index == vocab || x > best)) {
            index = j;
            best = x;
        }
    }
    scores[lane] = best;
    indices[lane] = index;
    __syncthreads();
    for (unsigned stride = 64u; stride > 0u; stride >>= 1u) {
        if (lane < stride) {
            unsigned other = indices[lane + stride];
            float score = scores[lane + stride];
            if (other < vocab && (indices[lane] == vocab || score > scores[lane] ||
                    (score == scores[lane] && other < indices[lane]))) {
                indices[lane] = other;
                scores[lane] = score;
            }
        }
        __syncthreads();
    }
    unsigned token = indices[0] == vocab ? 0u : indices[0];
    if (lane == 0u) history[b * steps + unsigned(pos) - 1u] = int(token);
    for (unsigned j = lane; j < width; j += 128u)
        next[b * width + j] = embeddings[token * width + j];
}

// Adjacent lanes read adjacent packed words for distinct output columns.
// A partial last word contributes only the remaining input channels.
__global__ void linear_q4(const float* x, const unsigned* packed, const float* scales,
    float* out, unsigned inner, unsigned cols, float beta) {
    unsigned col = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned row = blockIdx.y;
    if (col >= cols) return;
    float sum = 0.0f;
    for (unsigned start = 0u; start < inner; start += 32u) {
        float partial = 0.0f;
        for (unsigned off = start; off < start + 32u && off < inner; off += 8u) {
            unsigned word = packed[(off / 8u) * cols + col];
            for (unsigned j = 0u; j < 8u && off + j < inner; ++j) {
                int q = int((word & 15u) ^ 8u) - 8;
                partial += x[row * inner + off + j] * float(q);
                word >>= 4u;
            }
        }
        sum += partial * scales[(start / 32u) * cols + col];
    }
    unsigned i = row * cols + col;
    if (beta != 0.0f) sum += beta * out[i];
    out[i] = sum;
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

// Aurora returns the launch status directly. Reading its sticky last error
// here would attribute unrelated caller failures to a successful enqueue.
#if defined(__HIP_PLATFORM_AMD__)
#define DECODE_LAUNCH(...) ([&]() { hipLaunchKernelGGL(__VA_ARGS__); return hipGetLastError(); }())
#else
#define DECODE_LAUNCH(...) hipLaunchKernelGGL(__VA_ARGS__)
#endif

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
    auto rc = DECODE_LAUNCH(append_kv, batch * kvHeads, 64, 0, stream, k, v, positions,
                            freq, keys, values, kvHeads, capacity, width, pairs);
    if (rc != hipSuccess) return rc;
    rc = DECODE_LAUNCH(cached_attention, batch * heads, 64, 0, stream, q, keys, values,
                       positions, freq, out, heads, heads / kvHeads, capacity, width, pairs, scale);
    if (rc != hipSuccess) return rc;
    return DECODE_LAUNCH(advance_positions, (batch + 63) / 64, 64, 0, stream, positions, batch);
}

extern "C" hipError_t auroraGreedy(const float* logits, const float* embeddings,
    const int* positions, int* history, float* next, int batch, int vocab,
    int width, int steps, hipStream_t stream) {
    if (batch < 1 || batch > 65535 || vocab < 1 || width < 1 || steps < 1 ||
        batch > INT32_MAX / vocab || batch > INT32_MAX / width ||
        batch > INT32_MAX / steps || vocab > INT32_MAX / width)
        return hipErrorInvalidValue;
    const Range spans[] = {{logits, size_t(batch) * vocab * sizeof(float)},
                           {embeddings, size_t(vocab) * width * sizeof(float)},
                           {positions, size_t(batch) * sizeof(int)},
                           {history, size_t(batch) * steps * sizeof(int)},
                           {next, size_t(batch) * width * sizeof(float)}};
    for (int i = 0; i < 5; ++i) {
        if (!spans[i].valid()) return hipErrorInvalidDevicePointer;
        if (i >= 3)
            for (int j = 0; j < i; ++j)
                if (spans[i].overlaps(spans[j])) return hipErrorInvalidValue;
    }
    return DECODE_LAUNCH(greedy_kernel, batch, 128, 0, stream, logits, embeddings,
                         positions, history, next, vocab, width, steps);
}

extern "C" hipError_t auroraLinearQ4(const float* x, const unsigned* packed,
    const float* scales, float* out, int rows, int inner, int cols,
    float beta, hipStream_t stream) {
    if (rows < 1 || rows > 65535 || inner < 1 || cols < 1 || cols > 64 * 65535 ||
        rows > INT32_MAX / inner || rows > INT32_MAX / cols || !std::isfinite(beta))
        return hipErrorInvalidValue;
    size_t words = (size_t(inner) + 7) / 8;
    if (words * cols > INT32_MAX) return hipErrorInvalidValue;
    Range dst{out, size_t(rows) * cols * sizeof(float)};
    if (!dst.valid()) return hipErrorInvalidDevicePointer;
    const Range inputs[] = {{x, size_t(rows) * inner * sizeof(float)},
                            {packed, words * cols * sizeof(unsigned)},
                            {scales, ((words + 3) / 4) * cols * sizeof(float)}};
    for (auto input : inputs) {
        if (!input.valid()) return hipErrorInvalidDevicePointer;
        if (dst.overlaps(input)) return hipErrorInvalidValue;
    }
    return DECODE_LAUNCH(linear_q4, dim3((cols + 63) / 64, rows), 64, 0, stream,
                         x, packed, scales, out, inner, cols, beta);
}
#undef DECODE_LAUNCH
