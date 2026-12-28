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

// Fused KV append and zero-barrier subgroup-reduced online softmax attention.
// Each 32-lane team owns a stripe of KV positions in registers with coalesced
// 32-wide loads and combines the 8 teams once at the end. For the newly
// appended slot every head reads rotated k/v from local shared memory while
// head % groups == 0 writes keys[slot] and values[slot], avoiding a separate
// append_kv launch and global barrier.
__global__ void cached_attention(const float* q, const float* k, const float* v,
    float* keys, float* values, const int* positions, const float* frequencies,
    float* out, unsigned heads, unsigned groups, unsigned capacity, unsigned width,
    unsigned pairs, float scale) {
    __shared__ float query[256];
    __shared__ float cur_k[256];
    __shared__ float cur_v[256];
    __shared__ float red[256];
    __shared__ float team_peak[8];
    __shared__ float team_mass[8];
    unsigned head = blockIdx.x;
    unsigned lane = threadIdx.x;
    unsigned base = head * width;
    unsigned kvHead = head / groups;
    unsigned kvSrc = kvHead * width;
    unsigned cache = kvHead * capacity * width;
    int pos = positions[head / heads];
    if (pos < 0 || pos == 2147483647) {
        for (unsigned j = lane; j < width; j += 256u)
            out[base + j] = 0.0f;
        return;
    }
    unsigned slot = unsigned(pos) % capacity;
    unsigned dst = (kvHead * capacity + slot) * width;
    bool writer = (head % groups) == 0u;
    for (unsigned j = lane; j < width; j += 256u) {
        float vv = v[kvSrc + j];
        cur_v[j] = vv;
        if (writer) values[dst + j] = vv;
        if (j >= pairs * 2u) {
            query[j] = q[base + j];
            float kk = k[kvSrc + j];
            cur_k[j] = kk;
            if (writer) keys[dst + j] = kk;
        } else if ((j & 1u) == 0u) {
            float s, c;
            sincosf(float(pos) * frequencies[j / 2u], &s, &c);
            float qa = q[base + j], qb = q[base + j + 1u];
            query[j] = qa * c - qb * s;
            query[j + 1u] = qa * s + qb * c;
            float ka = k[kvSrc + j], kb = k[kvSrc + j + 1u];
            float rk0 = ka * c - kb * s;
            float rk1 = ka * s + kb * c;
            cur_k[j] = rk0;
            cur_k[j + 1u] = rk1;
            if (writer) {
                keys[dst + j] = rk0;
                keys[dst + j + 1u] = rk1;
            }
        }
    }
    __syncthreads();

    // Once full, all physical slots are visible. Their permutation does
    // not affect the weighted sum. No uninitialized tail is ever read.
    unsigned end = unsigned(pos) < capacity ? unsigned(pos) + 1u : capacity;
    unsigned team = lane >> 5u;
    unsigned sub = lane & 31u;
    float peak = -3.40282346e38f;
    float mass = 0.0f;
    bool first = true;

    if (width == 64u) {
        float q0 = query[sub];
        float q1 = query[sub + 32u];
        float a0 = 0.0f;
        float a1 = 0.0f;
        for (unsigned pos_i = team; pos_i < end; pos_i += 8u) {
            float k0, k1, v0, v1;
            if (pos_i == slot) {
                k0 = cur_k[sub];
                k1 = cur_k[sub + 32u];
                v0 = cur_v[sub];
                v1 = cur_v[sub + 32u];
            } else {
                unsigned off = cache + pos_i * 64u + sub;
                k0 = keys[off];
                k1 = keys[off + 32u];
                v0 = values[off];
                v1 = values[off + 32u];
            }
            float dot = q0 * k0 + q1 * k1;
            dot += __shfl_xor(dot, 16u);
            dot += __shfl_xor(dot, 8u);
            dot += __shfl_xor(dot, 4u);
            dot += __shfl_xor(dot, 2u);
            dot += __shfl_xor(dot, 1u);
            float score = dot * scale;
            float next = first ? score : fmaxf(peak, score);
            float corr = first ? 0.0f : expf(peak - next);
            float w = expf(__fsub_rn(score, next));
            mass = mass * corr + w;
            a0 = a0 * corr + w * v0;
            a1 = a1 * corr + w * v1;
            peak = next;
            first = false;
        }
        if (sub == 0u) {
            team_peak[team] = peak;
            team_mass[team] = mass;
        }
        __syncthreads();
        float gpeak = team_peak[0];
        for (unsigned t = 1u; t < 8u; ++t) gpeak = fmaxf(gpeak, team_peak[t]);
        float total_mass = 0.0f;
        for (unsigned t = 0u; t < 8u; ++t)
            if (team_mass[t] > 0.0f) total_mass += team_mass[t] * expf(team_peak[t] - gpeak);
        float factor = first ? 0.0f : expf(peak - gpeak);
        red[team * 32u + sub] = a0 * factor;
        __syncthreads();
        if (team == 0u) {
            float sum = red[sub] + red[32u + sub] + red[64u + sub] + red[96u + sub] +
                        red[128u + sub] + red[160u + sub] + red[192u + sub] + red[224u + sub];
            out[base + sub] = sum / total_mass;
        }
        __syncthreads();
        red[team * 32u + sub] = a1 * factor;
        __syncthreads();
        if (team == 0u) {
            float sum = red[sub] + red[32u + sub] + red[64u + sub] + red[96u + sub] +
                        red[128u + sub] + red[160u + sub] + red[192u + sub] + red[224u + sub];
            out[base + sub + 32u] = sum / total_mass;
        }
    } else {
        float qreg[8];
        float acc[8];
        for (unsigned f = 0u; f < 8u; ++f) {
            unsigned d = f * 32u + sub;
            qreg[f] = d < width ? query[d] : 0.0f;
            acc[f] = 0.0f;
        }
        for (unsigned pos_i = team; pos_i < end; pos_i += 8u) {
            float dot = 0.0f;
            if (pos_i == slot) {
                for (unsigned f = 0u; f < 8u; ++f) {
                    unsigned d = f * 32u + sub;
                    if (d < width) dot += qreg[f] * cur_k[d];
                }
            } else {
                unsigned off = cache + pos_i * width;
                for (unsigned f = 0u; f < 8u; ++f) {
                    unsigned d = f * 32u + sub;
                    if (d < width) dot += qreg[f] * keys[off + d];
                }
            }
            dot += __shfl_xor(dot, 16u);
            dot += __shfl_xor(dot, 8u);
            dot += __shfl_xor(dot, 4u);
            dot += __shfl_xor(dot, 2u);
            dot += __shfl_xor(dot, 1u);
            float score = dot * scale;
            float next = first ? score : fmaxf(peak, score);
            float corr = first ? 0.0f : expf(peak - next);
            float w = expf(__fsub_rn(score, next));
            mass = mass * corr + w;
            if (pos_i == slot) {
                for (unsigned f = 0u; f < 8u; ++f) {
                    unsigned d = f * 32u + sub;
                    if (d < width) acc[f] = acc[f] * corr + w * cur_v[d];
                }
            } else {
                unsigned off = cache + pos_i * width;
                for (unsigned f = 0u; f < 8u; ++f) {
                    unsigned d = f * 32u + sub;
                    if (d < width) acc[f] = acc[f] * corr + w * values[off + d];
                }
            }
            peak = next;
            first = false;
        }
        if (sub == 0u) {
            team_peak[team] = peak;
            team_mass[team] = mass;
        }
        __syncthreads();
        float gpeak = team_peak[0];
        for (unsigned t = 1u; t < 8u; ++t) gpeak = fmaxf(gpeak, team_peak[t]);
        float total_mass = 0.0f;
        for (unsigned t = 0u; t < 8u; ++t)
            if (team_mass[t] > 0.0f) total_mass += team_mass[t] * expf(team_peak[t] - gpeak);
        float factor = first ? 0.0f : expf(peak - gpeak);
        for (unsigned f = 0u; f < 8u; ++f) {
            unsigned d = f * 32u + sub;
            red[team * 32u + sub] = d < width ? acc[f] * factor : 0.0f;
            __syncthreads();
            if (team == 0u && d < width) {
                float sum = red[sub] + red[32u + sub] + red[64u + sub] + red[96u + sub] +
                            red[128u + sub] + red[160u + sub] + red[192u + sub] + red[224u + sub];
                out[base + d] = sum / total_mass;
            }
            __syncthreads();
        }
    }
}

// Fallback when subgroup shuffle is unavailable.
__global__ void cached_attention_noshfl(const float* q, const float* keys, const float* values,
    const int* positions, const float* frequencies, float* out, unsigned heads,
    unsigned groups, unsigned capacity, unsigned width, unsigned pairs, float scale) {
    __shared__ float query[256];
    __shared__ float red[256];
    __shared__ float scores[32];
    __shared__ float weights[32];
    __shared__ float tile_peak[1];
    unsigned head = blockIdx.x;
    unsigned lane = threadIdx.x;
    unsigned base = head * width;
    unsigned cache = (head / groups) * capacity * width;
    int pos = positions[head / heads];
    if (pos < 0 || pos == 2147483647) {
        for (unsigned j = lane; j < width; j += 256u)
            out[base + j] = 0.0f;
        return;
    }
    for (unsigned j = lane; j < width; j += 256u) {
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
    unsigned end = unsigned(pos) < capacity ? unsigned(pos) + 1u : capacity;
    unsigned grp = lane >> 3u;
    unsigned sub = lane & 7u;
    unsigned vgrp = lane >> 6u;
    unsigned vlane = lane & 63u;
    float numerator[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float mass = 0.0f;
    float peak = 0.0f;
    for (unsigned tile = 0u; tile < end; tile += 32u) {
        unsigned count = end - tile < 32u ? end - tile : 32u;
        float dot = 0.0f;
        if (grp < count) {
            unsigned start = cache + (tile + grp) * width;
            for (unsigned d = sub; d < width; d += 8u)
                dot += query[d] * keys[start + d];
        }
        red[lane] = dot;
        __syncthreads();
        if (sub < 4u) red[lane] += red[lane + 4u];
        __syncthreads();
        if (sub < 2u) red[lane] += red[lane + 2u];
        __syncthreads();
        if (sub == 0u) scores[grp] = (red[lane] + red[lane + 1u]) * scale;
        __syncthreads();
        if (lane == 0u) {
            float m = scores[0];
            for (unsigned j = 1u; j < count; ++j) m = fmaxf(m, scores[j]);
            tile_peak[0] = m;
        }
        __syncthreads();
        float next = tile == 0u ? tile_peak[0] : fmaxf(peak, tile_peak[0]);
        float correction = tile == 0u ? 0.0f : expf(peak - next);
        if (lane < 32u)
            weights[lane] = lane < count ? expf(__fsub_rn(scores[lane], next)) : 0.0f;
        __syncthreads();
        mass *= correction;
        for (unsigned f = 0u; f < 4u; ++f) numerator[f] *= correction;
        for (unsigned j = vgrp; j < count; j += 4u) {
            float w = weights[j];
            mass += w;
            unsigned voff = cache + (tile + j) * width;
            for (unsigned d = vlane; d < width; d += 64u)
                numerator[d / 64u] += w * values[voff + d];
        }
        peak = next;
        __syncthreads();
    }
    if (vlane == 0u) scores[vgrp] = mass;
    __syncthreads();
    float total_mass = scores[0] + scores[1] + scores[2] + scores[3];
    for (unsigned f = 0u; f < 4u; ++f) {
        unsigned d = f * 64u + vlane;
        red[vgrp * 64u + vlane] = d < width ? numerator[f] : 0.0f;
        __syncthreads();
        if (vgrp == 0u && d < width) {
            float sum = red[vlane] + red[64u + vlane] + red[128u + vlane] + red[192u + vlane];
            out[base + d] = sum / total_mass;
        }
        __syncthreads();
    }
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

// Adjacent lanes read adjacent packed words for distinct output columns while
// threadIdx.y splits the inner reduction across 8 stripes per workgroup.
__global__ void linear_q4(const float* x, const unsigned* packed, const float* scales,
    float* out, unsigned inner, unsigned cols, float beta) {
    __shared__ float partials[256];
    unsigned tx = threadIdx.x;
    unsigned ty = threadIdx.y;
    unsigned col = blockIdx.x * 32u + tx;
    unsigned row = blockIdx.y;
    for (; col < cols + 32u - 1u && blockIdx.x * 32u < cols; ) {
        float sum = 0.0f;
        if (col < cols) {
            unsigned xrow = row * inner;
            for (unsigned start = ty * 32u; start < inner; start += 256u) {
                float partial = 0.0f;
                if (start + 32u <= inner) {
                    for (unsigned g = 0u; g < 4u; ++g) {
                        unsigned off = start + g * 8u;
                        unsigned word = packed[(off >> 3u) * cols + col];
                        for (unsigned j = 0u; j < 8u; ++j) {
                            int q = int((word & 15u) ^ 8u) - 8;
                            partial += x[xrow + off + j] * float(q);
                            word >>= 4u;
                        }
                    }
                } else {
                    for (unsigned off = start; off < start + 32u && off < inner; off += 8u) {
                        unsigned word = packed[(off >> 3u) * cols + col];
                        for (unsigned j = 0u; j < 8u && off + j < inner; ++j) {
                            int q = int((word & 15u) ^ 8u) - 8;
                            partial += x[xrow + off + j] * float(q);
                            word >>= 4u;
                        }
                    }
                }
                sum += partial * scales[(start >> 5u) * cols + col];
            }
        }
        partials[ty * 32u + tx] = sum;
        __syncthreads();
        if (ty == 0u && col < cols) {
            float total = partials[tx] + partials[32u + tx] + partials[64u + tx] + partials[96u + tx] +
                          partials[128u + tx] + partials[160u + tx] + partials[192u + tx] + partials[224u + tx];
            unsigned i = row * cols + col;
            if (beta != 0.0f) total += beta * out[i];
            out[i] = total;
        }
        __syncthreads();
        if (gridDim.x * 32u >= cols) break;
        col += gridDim.x * 32u;
        if (col - tx >= cols) break;
    }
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
    bool useShuffle = true;
#if !defined(__HIP_PLATFORM_AMD__)
    hipDeviceProp_t props{};
    useShuffle = hipGetDeviceProperties(&props, 0) == hipSuccess &&
                 props.hasShuffle && props.warpSize >= 32;
#endif
    hipError_t rc = hipSuccess;
    if (useShuffle) {
        rc = DECODE_LAUNCH(cached_attention, batch * heads, 256, 0, stream, q, k, v, keys, values,
                           positions, freq, out, heads, heads / kvHeads, capacity, width, pairs, scale);
    } else {
        rc = DECODE_LAUNCH(append_kv, batch * kvHeads, 64, 0, stream, k, v, positions,
                           freq, keys, values, kvHeads, capacity, width, pairs);
        if (rc != hipSuccess) return rc;
        rc = DECODE_LAUNCH(cached_attention_noshfl, batch * heads, 256, 0, stream, q, keys, values,
                           positions, freq, out, heads, heads / kvHeads, capacity, width, pairs, scale);
    }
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
    unsigned gx = std::min(65535u, unsigned((cols + 31) / 32));
    return DECODE_LAUNCH(linear_q4, dim3(gx, rows), dim3(32, 8), 0, stream,
                         x, packed, scales, out, inner, cols, beta);
}
#undef DECODE_LAUNCH

namespace {
// GGML layouts and scale packing from ggml-org/llama.cpp (MIT), ggml-common.h
// and ggml-quants.c. Decode binary16 without requiring shaderFloat16 support.
__device__ float ggml_half(unsigned bits) {
    unsigned mag = bits & 32767u;
    unsigned sign = (bits & 32768u) << 16u;
    unsigned base = mag >= 31744u ? 0x70000000u : 0x38000000u;
    if (mag < 1024u)
        return float(mag) * (sign != 0u ? -5.9604644775390625e-8f : 5.9604644775390625e-8f);
    return __uint_as_float(sign | (base + (mag << 13u)));
}

// The 18- and 34-byte blocks alternate alignment, even across column
// boundaries. A four-byte payload can straddle two storage-buffer words.
__device__ unsigned ggml_word(const unsigned* w, unsigned offset) {
    unsigned i = offset >> 2u;
    unsigned lo = w[i];
    if ((offset & 2u) == 0u) return lo;
    return (lo >> 16u) | (w[i + 1u] << 16u);
}

// Each lane reconstructs four consecutive weights, sharing the metadata
// loads across the lane's four FMAs and across all rows in a prefill tile.
__device__ void ggml_four(const unsigned* w, unsigned bytes, unsigned base,
    unsigned k, float& a, float& b, float& c, float& d) {
    unsigned codes, mask = 15u;
    int zero = 0;
    float scale, bias = 0.0f;
    if (bytes == 144u) {
        unsigned i = (base >> 2u) + (k >> 8u) * 36u;
        unsigned group = (k >> 5u) & 7u;
        unsigned shift = (group & 3u) * 8u;
        unsigned sc = w[i + 1u] >> shift;
        unsigned mn = w[i + 2u] >> shift;
        // High two bits of groups 4..7 live above groups 0..3.
        unsigned extra = w[i + 3u] >> shift;
        unsigned s = group < 4u ? sc & 63u : (extra & 15u) | ((sc >> 2u) & 48u);
        unsigned m = group < 4u ? mn & 63u : ((extra >> 4u) & 15u) | ((mn >> 2u) & 48u);
        unsigned header = w[i];
        scale = ggml_half(header) * float(s);
        bias = ggml_half(header >> 16u) * float(m);
        codes = w[i + 4u + (group >> 1u) * 8u + ((k & 31u) >> 2u)] >> ((group & 1u) * 4u);
    } else {
        unsigned offset = base + (k >> 5u) * bytes;
        scale = ggml_half(w[offset >> 2u] >> ((offset & 2u) * 8u));
        if (bytes == 34u) {
            // Flip each sign bit so the four bytes can be widened unsigned.
            codes = ggml_word(w, offset + 2u + (k & 31u)) ^ 0x80808080u;
            mask = 255u;
            zero = 128;
        } else {
            codes = ggml_word(w, offset + 2u + (k & 15u)) >> ((k & 16u) >> 2u);
            zero = 8;
        }
    }
    a = scale * float(int(codes & mask) - zero) - bias;
    b = scale * float(int((codes >> 8u) & mask) - zero) - bias;
    c = scale * float(int((codes >> 16u) & mask) - zero) - bias;
    d = scale * float(int((codes >> 24u) & mask) - zero) - bias;
}

__device__ float ggml_accumulate(const float* x, unsigned i, float sum,
    float a, float b, float c, float d) {
    sum = fmaf(x[i], a, sum);
    sum = fmaf(x[i + 1u], b, sum);
    sum = fmaf(x[i + 2u], c, sum);
    return fmaf(x[i + 3u], d, sum);
}

// Each 32-lane team streams one packed row of W. Separate specializations
// keep decode to one accumulator and amortize unpacking over eight prompts.
template<unsigned Bytes, unsigned Tile>
__global__ void ggml_linear(const float* x, const unsigned* w, float* out,
    unsigned rows, unsigned inner, unsigned cols, unsigned stride, float beta) {
    unsigned lane = threadIdx.x & 31u;
    unsigned col = (blockIdx.z * gridDim.x + blockIdx.x) * 4u + (threadIdx.x >> 5u);
    unsigned row = blockIdx.y * Tile;
    if (col >= cols) return;
    float sums[Tile] = {0.0f};
    for (unsigned k = lane * 4u; k < inner; k += 128u) {
        float a, b, c, d;
        ggml_four(w, Bytes, col * stride, k, a, b, c, d);
        for (unsigned r = 0u; r < Tile; ++r) {
            if (Tile == 1u || row + r < rows)
                sums[r] = ggml_accumulate(x, (row + r) * inner + k, sums[r], a, b, c, d);
        }
    }
    for (unsigned r = 0u; r < Tile; ++r) {
        if (Tile == 1u || row + r < rows) {
            float sum = sums[r];
            sum += __shfl_xor(sum, 16u, 32);
            sum += __shfl_xor(sum, 8u, 32);
            sum += __shfl_xor(sum, 4u, 32);
            sum += __shfl_xor(sum, 2u, 32);
            sum += __shfl_xor(sum, 1u, 32);
            if (lane == 0u) {
                unsigned i = (row + r) * cols + col;
                if (beta != 0.0f) sum += beta * out[i];
                out[i] = sum;
            }
        }
    }
}

// A distinct shader keeps subgroup features out of the fallback entirely.
__global__ void ggml_shared(const float* x, const unsigned* w, float* out,
    unsigned inner, unsigned cols, unsigned stride, float beta, unsigned bytes) {
    __shared__ float sums[128];
    unsigned tid = threadIdx.x;
    unsigned lane = tid & 31u;
    unsigned col = (blockIdx.z * gridDim.x + blockIdx.x) * 4u + (tid >> 5u);
    unsigned row = blockIdx.y;
    float sum = 0.0f;
    if (col < cols) {
        for (unsigned k = lane * 4u; k < inner; k += 128u) {
            float a, b, c, d;
            ggml_four(w, bytes, col * stride, k, a, b, c, d);
            sum = ggml_accumulate(x, row * inner + k, sum, a, b, c, d);
        }
    }
    sums[tid] = sum;
    for (unsigned delta = 16u; delta > 0u; delta >>= 1u) {
        __syncthreads();
        if (lane < delta) sums[tid] += sums[tid + delta];
    }
    if (lane == 0u && col < cols) {
        unsigned i = row * cols + col;
        float total = sums[tid];
        if (beta != 0.0f) total += beta * out[i];
        out[i] = total;
    }
}

hipError_t ggml_project(const float* x, const unsigned* packed, float* out,
    int rows, int inner, int cols, float beta, hipStream_t stream, unsigned bytes) {
    int block = bytes == 144 ? 256 : 32;
    if (rows < 1 || rows > 65535 || inner < 1 || inner % block ||
        cols < 1 || rows > INT32_MAX / inner ||
        rows > INT32_MAX / cols || !std::isfinite(beta))
        return hipErrorInvalidValue;
    size_t stride = size_t(inner / block) * bytes;
    if (stride > UINT32_MAX / unsigned(cols)) return hipErrorInvalidValue;
    Range src{x, size_t(rows) * inner * sizeof(float)};
    Range weights{packed, (stride * cols + 3) / 4 * 4};
    Range dst{out, size_t(rows) * cols * sizeof(float)};
    if (!src.valid() || !weights.valid() || !dst.valid()) return hipErrorInvalidDevicePointer;
    if (dst.overlaps(src) || dst.overlaps(weights)) return hipErrorInvalidValue;

    // A 262144-token vocabulary already exceeds Vulkan's minimum X limit
    // by one workgroup. Balance the excess over Z without any extra launches.
    unsigned groups = (unsigned(cols) + 3) / 4;
    unsigned gz = (groups + 65534) / 65535;
    unsigned gx = (groups + gz - 1) / gz;
    dim3 grid(gx, (rows + 7) / 8, gz);
#if !defined(__HIP_PLATFORM_AMD__)
    hipDeviceProp_t props{};
    if (hipGetDeviceProperties(&props, 0) != hipSuccess || !props.hasShuffle || props.warpSize < 32)
        return hipLaunchKernelGGL(ggml_shared, dim3(gx, rows, gz), 128, 0, stream,
                                  x, packed, out, inner, cols, unsigned(stride), beta, bytes);
#define GGML_STATUS(call) return (call)
#else
#define GGML_STATUS(call) do { call; return hipGetLastError(); } while (false)
#endif
#define GGML_ARGS grid, 128, 0, stream, x, packed, out, rows, inner, cols, unsigned(stride), beta
    if (rows == 1) {
        if (bytes == 18) GGML_STATUS(hipLaunchKernelGGL(HIP_KERNEL_NAME(ggml_linear<18, 1>), GGML_ARGS));
        if (bytes == 34) GGML_STATUS(hipLaunchKernelGGL(HIP_KERNEL_NAME(ggml_linear<34, 1>), GGML_ARGS));
        GGML_STATUS(hipLaunchKernelGGL(HIP_KERNEL_NAME(ggml_linear<144, 1>), GGML_ARGS));
    }
    if (bytes == 18) GGML_STATUS(hipLaunchKernelGGL(HIP_KERNEL_NAME(ggml_linear<18, 8>), GGML_ARGS));
    if (bytes == 34) GGML_STATUS(hipLaunchKernelGGL(HIP_KERNEL_NAME(ggml_linear<34, 8>), GGML_ARGS));
    GGML_STATUS(hipLaunchKernelGGL(HIP_KERNEL_NAME(ggml_linear<144, 8>), GGML_ARGS));
#undef GGML_ARGS
#undef GGML_STATUS
}
} // namespace

extern "C" hipError_t auroraLinearQ4_0(const float* x, const unsigned* packed,
    float* out, int rows, int inner, int cols, float beta, hipStream_t stream) {
    return ggml_project(x, packed, out, rows, inner, cols, beta, stream, 18);
}

extern "C" hipError_t auroraLinearQ8_0(const float* x, const unsigned* packed,
    float* out, int rows, int inner, int cols, float beta, hipStream_t stream) {
    return ggml_project(x, packed, out, rows, inner, cols, beta, stream, 34);
}

extern "C" hipError_t auroraLinearQ4_K(const float* x, const unsigned* packed,
    float* out, int rows, int inner, int cols, float beta, hipStream_t stream) {
    return ggml_project(x, packed, out, rows, inner, cols, beta, stream, 144);
}
