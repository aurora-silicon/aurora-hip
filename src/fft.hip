#include <hipfft/hipfft.h>

#include <algorithm>
#include <cmath>
#include <iterator>
#include <memory>
#include <mutex>
#include <new>

struct Chirp {
    unsigned n{}, m{};
    float* table{}; // n chirps followed by the m-point spectrum.
};

struct FftWorkspace {
    Chirp axes[3]{};
    float* scratch{};
    float* full{};
    hipUserObject_t owner{};
    std::mutex submit;

    ~FftWorkspace() {
        for (auto& axis : axes)
            if (axis.table) hipFree(axis.table);
        if (scratch) hipFree(scratch);
        if (full) hipFree(full);
    }
};

struct AuroraFftPlan {
    unsigned length, count;
    hipfftType type;
    unsigned rows = 1, depth = 1;
    hipStream_t stream = nullptr;
    FftWorkspace* work = nullptr;
};

namespace {
static_assert(sizeof(hipfftComplex) == 2 * sizeof(float));

// Each block owns one or more complete lines of the selected axis. The same lane
// loads and stores each global element, even when the views alias. Only
// the shared-memory index is bit reversed.
__global__ void local_fft(const float* input, unsigned src, float* output, unsigned dst,
                          unsigned n, unsigned lines, unsigned stride, unsigned inplace,
                          unsigned padded, float angle, unsigned logLines) {
    __shared__ float sr[1024];
    __shared__ float si[1024];
    unsigned shift = unsigned(__clz(int(n))) + 1u;
    // Interleave lines in shared memory so adjacent lanes can load
    // adjacent columns. The low logLines bits always select the line,
    // even during bit reversal and the butterfly stages.
    unsigned batch = 1u << logLines;
    unsigned lane = threadIdx.x & (batch - 1u);
    unsigned size = n * batch;
    for (unsigned first = blockIdx.x * batch; first < lines; first += gridDim.x * batch) {
        unsigned line = first + lane;
        // Only the innermost axis of a packed real
        // transform reserves an extra bin after each line.
        unsigned start = (line / stride) * n * stride + line % stride;
        unsigned gap = padded != 0u ? line : 0u;
        for (unsigned k = threadIdx.x; k < size && line < lines; k += blockDim.x) {
            unsigned i = src + 2u * (start + (k >> logLines) * stride + (inplace != 0u ? gap : 0u));
            unsigned rev = ((__brev(k >> logLines) >> shift) << logLines) + lane;
            sr[rev] = inplace != 0u ? output[i] : input[i];
            si[rev] = inplace != 0u ? output[i + 1u] : input[i + 1u];
        }
        __syncthreads();
        for (unsigned span = batch; span < size; span <<= 1u) {
            for (unsigned p = threadIdx.x; p < size / 2u && line < lines; p += blockDim.x) {
                unsigned j = p & (span - 1u);
                unsigned a = 2u * p - j;
                unsigned b = a + span;
                float t = angle * float(j - lane) / float(span);
                float c = cosf(t);
                float s = sinf(t);
                float x = sr[a];
                float y = si[a];
                float re = c * sr[b] - s * si[b];
                float im = c * si[b] + s * sr[b];
                sr[a] = x + re;
                si[a] = y + im;
                sr[b] = x - re;
                si[b] = y - im;
            }
            __syncthreads();
        }
        for (unsigned k = threadIdx.x; k < size && line < lines; k += blockDim.x) {
            unsigned i = dst + 2u * (start + (k >> logLines) * stride + gap);
            output[i] = sr[k];
            output[i + 1u] = si[k];
        }
        // The grid may be capped. Finish reading before reusing the tile.
        if (first + gridDim.x * batch < lines) __syncthreads();
    }
}

// Stockham autosort. Each stage reads radix equally spaced subsequences,
// rotates them by powers of a single twiddle and writes contiguous groups
// of radix spans to the other tile. Low bits always identify a packed line.
__global__ void mixed_fft(const float* input, unsigned src, float* output, unsigned dst, unsigned n,
                          unsigned lines, unsigned stride, unsigned inplace, unsigned padded,
                          float sign, unsigned logLines, unsigned factors) {
    __shared__ float sr[2048];
    __shared__ float si[2048];
    unsigned batch = 1u << logLines;
    unsigned lane = threadIdx.x & (batch - 1u);
    unsigned size = n * batch;
    for (unsigned first = blockIdx.x * batch; first < lines; first += gridDim.x * batch) {
        unsigned line = first + lane;
        unsigned start = (line / stride) * n * stride + line % stride;
        unsigned gap = padded != 0u ? line : 0u;
        for (unsigned k = threadIdx.x; k < size && line < lines; k += blockDim.x) {
            unsigned i = src + 2u * (start + (k >> logLines) * stride + (inplace != 0u ? gap : 0u));
            sr[k] = inplace != 0u ? output[i] : input[i];
            si[k] = inplace != 0u ? output[i + 1u] : input[i + 1u];
        }
        __syncthreads();
        unsigned tile = 0u;
        unsigned span = batch;
        for (unsigned f = factors; f != 0u; f >>= 3u) {
            unsigned radix = f & 7u;
            unsigned step = size / radix;
            unsigned next = tile ^ 1024u;
            float angle = sign * 6.283185307179586f / float(span * radix);
            for (unsigned p = threadIdx.x; p < step && line < lines; p += blockDim.x) {
                unsigned j = p % span;
                unsigned a = tile + p;
                unsigned b = next + (p - j) * radix + j;
                float t = angle * float(j - lane);
                hipComplex w = make_hipComplex(cosf(t), sinf(t));
                hipComplex x = make_hipComplex(sr[a], si[a]);
                hipComplex y = hipCmulf(w, make_hipComplex(sr[a + step], si[a + step]));
                hipComplex u;
                hipComplex v;
                if (radix == 2u) {
                    u = hipCaddf(x, y);
                    v = hipCsubf(x, y);
                } else {
                    hipComplex w2 = hipCmulf(w, w);
                    hipComplex z =
                        hipCmulf(w2, make_hipComplex(sr[a + 2u * step], si[a + 2u * step]));
                    hipComplex h;
                    if (radix == 3u) {
                        hipComplex sum = hipCaddf(y, z);
                        hipComplex dif = hipCsubf(y, z);
                        hipComplex even = hipCsubf(x, make_hipComplex(0.5f * sum.x, 0.5f * sum.y));
                        float c = sign * 0.866025404f;
                        hipComplex odd = make_hipComplex(-c * dif.y, c * dif.x);
                        u = hipCaddf(x, sum);
                        v = hipCaddf(even, odd);
                        h = hipCsubf(even, odd);
                    } else {
                        // Pair 1 with 4 and 2 with 3. The two conjugate
                        // root pairs share their cosine and sine terms.
                        hipComplex d = hipCmulf(
                            hipCmulf(w2, w), make_hipComplex(sr[a + 3u * step], si[a + 3u * step]));
                        hipComplex e =
                            hipCmulf(hipCmulf(w2, w2),
                                     make_hipComplex(sr[a + 4u * step], si[a + 4u * step]));
                        hipComplex p1 = hipCaddf(y, e);
                        hipComplex p2 = hipCaddf(z, d);
                        hipComplex q1 = hipCsubf(y, e);
                        hipComplex q2 = hipCsubf(z, d);
                        float c1 = 0.309016994f;
                        float c2 = -0.809016994f;
                        float s1 = sign * 0.951056516f;
                        float s2 = sign * 0.587785252f;
                        hipComplex e1 = make_hipComplex(x.x + c1 * p1.x + c2 * p2.x,
                                                        x.y + c1 * p1.y + c2 * p2.y);
                        hipComplex e2 = make_hipComplex(x.x + c2 * p1.x + c1 * p2.x,
                                                        x.y + c2 * p1.y + c1 * p2.y);
                        hipComplex o1 =
                            make_hipComplex(-s1 * q1.y - s2 * q2.y, s1 * q1.x + s2 * q2.x);
                        hipComplex o2 =
                            make_hipComplex(-s2 * q1.y + s1 * q2.y, s2 * q1.x - s1 * q2.x);
                        u = hipCaddf(x, hipCaddf(p1, p2));
                        v = hipCaddf(e1, o1);
                        h = hipCaddf(e2, o2);
                        sr[b + 3u * span] = e2.x - o2.x;
                        si[b + 3u * span] = e2.y - o2.y;
                        sr[b + 4u * span] = e1.x - o1.x;
                        si[b + 4u * span] = e1.y - o1.y;
                    }
                    sr[b + 2u * span] = h.x;
                    si[b + 2u * span] = h.y;
                }
                sr[b] = u.x;
                si[b] = u.y;
                sr[b + span] = v.x;
                si[b + span] = v.y;
            }
            __syncthreads();
            tile = next;
            span *= radix;
        }
        for (unsigned k = threadIdx.x; k < size && line < lines; k += blockDim.x) {
            unsigned i = dst + 2u * (start + (k >> logLines) * stride + gap);
            output[i] = sr[tile + k];
            output[i + 1u] = si[tile + k];
        }
        if (first + gridDim.x * batch < lines)
            __syncthreads();
    }
}

// A bit-reversal permutation consists only of fixed points and swaps. In
// place, the lower index owns both halves of each swap. Out of place, every
// lane copies one value to a unique destination.
__global__ void permute(const float* input, unsigned src, float* output, unsigned dst, unsigned n,
                        unsigned count, unsigned stride, unsigned inplace, unsigned padded) {
    for (unsigned i = blockIdx.x * blockDim.x + threadIdx.x; i < count;
         i += blockDim.x * gridDim.x) {
        unsigned k = (i / stride) % n;
        unsigned j = i - k * stride;
        unsigned rev = 0u;
        for (unsigned bits = n; bits > 1u; bits >>= 1u) {
            rev = (rev << 1u) | (k & 1u);
            k >>= 1u;
        }
        j += rev * stride;
        if (inplace == 0u || i < j) {
            // The real transform reserves a trailing complex Nyquist bin
            // in each output row. Out-of-place real input has no padding.
            unsigned gap = padded != 0u ? 2u * (i / n) : 0u;
            unsigned a = src + 2u * i + (inplace != 0u ? gap : 0u);
            unsigned b = dst + 2u * j + gap;
            if (inplace != 0u) {
                // Use one read-write binding for the entire swap. A load
                // through the read-only input can move past the store to a.
                float re = output[a];
                float im = output[a + 1u];
                output[a] = output[b];
                output[a + 1u] = output[b + 1u];
                output[b] = re;
                output[b + 1u] = im;
            } else {
                output[b] = input[a];
                output[b + 1u] = input[a + 1u];
            }
        }
    }
}

// Each lane owns one disjoint radix-2 butterfly. A launch boundary supplies
// the cross-workgroup dependency before the next stage doubles its span.
__global__ void butterfly(float* data, unsigned offset, unsigned pairs, unsigned halfSpan,
                          unsigned stride, float angle, unsigned paddedLength) {
    for (unsigned i = blockIdx.x * blockDim.x + threadIdx.x; i < pairs;
         i += blockDim.x * gridDim.x) {
        // For a column transform adjacent lanes operate on adjacent columns
        // of the same row pair. The stride includes the entire row.
        unsigned j = i % halfSpan;
        unsigned a = offset + 2u * (2u * i - j);
        if (paddedLength != 0u)
            a += 2u * ((2u * i) / paddedLength);
        unsigned b = a + 2u * halfSpan;
        float t = angle * float(j / stride);
        float c = cosf(t);
        float s = sinf(t);
        float x = data[a];
        float y = data[a + 1u];
        float u = data[b];
        float v = data[b + 1u];
        float re = c * u - s * v;
        float im = c * v + s * u;
        data[a] = x + re;
        data[a + 1u] = y + im;
        data[b] = x - re;
        data[b + 1u] = y - im;
    }
}

// Pair the even and odd real samples into one complex sequence of length
// m = n / 2. A lane owns both k and m-k so the conversion can run in place.
// The inverse reconstructs twice the packed complex spectrum, compensating
// for the shorter unnormalized inverse FFT.
__global__ void real_pairs(const float* input, unsigned src, float* output, unsigned dst,
                           unsigned n, unsigned jobs, unsigned srcStep, unsigned dstStep,
                           unsigned inverse, unsigned inplace) {
    unsigned m = n / 2u;
    unsigned perBatch = m / 2u + 1u;
    for (unsigned i = blockIdx.x * blockDim.x + threadIdx.x; i < jobs;
         i += blockDim.x * gridDim.x) {
        unsigned batch = i / perBatch;
        unsigned k = i % perBatch;
        unsigned a = src + batch * srcStep + 2u * k;
        unsigned b = src + batch * srcStep + 2u * (m - k);
        unsigned x = dst + batch * dstStep + 2u * k;
        unsigned y = dst + batch * dstStep + 2u * (m - k);
        float ar = inplace != 0u ? output[a] : input[a];
        if (n == 1u) {
            output[x] = ar;
            if (inverse == 0u)
                output[x + 1u] = 0.0f;
        } else if (k == 0u) {
            if (inverse != 0u) {
                float nyquist = inplace != 0u ? output[b] : input[b];
                output[x] = ar + nyquist;
                output[x + 1u] = ar - nyquist;
            } else {
                float odd = output[a + 1u];
                output[x] = ar + odd;
                output[x + 1u] = 0.0f;
                output[y] = ar - odd;
                output[y + 1u] = 0.0f;
            }
        } else {
            float ai = inplace != 0u ? output[a + 1u] : input[a + 1u];
            float br = inplace != 0u ? output[b] : input[b];
            float bi = inplace != 0u ? output[b + 1u] : input[b + 1u];
            float angle = 3.141592653589793f * float(k) / float(m);
            float c = inverse != 0u ? cosf(angle) : -cosf(angle);
            float s = -sinf(angle);
            float dr = s * (ar - br) - c * (ai + bi);
            float di = s * (ai + bi) + c * (ar - br);
            float scale = inverse != 0u ? 1.0f : 0.5f;
            output[x] = (ar + br + dr) * scale;
            output[x + 1u] = (ai - bi + di) * scale;
            if (y != x) {
                output[y] = (ar + br - dr) * scale;
                output[y + 1u] = (bi - ai + di) * scale;
            }
        }
    }
}

// The compact C2R output fits a spectrum of paired even and odd samples.
// Recover twice that spectrum from the stored bins. The omitted bin at
// (z,y,k+m) is the conjugate of (-z,-y,m-k) in the same batch.
__global__ void pack_inverse(const float* input, unsigned src, float* output, unsigned dst,
                             unsigned depth, unsigned rows, unsigned pitch, unsigned m, unsigned count) {
    for (unsigned i = blockIdx.x * blockDim.x + threadIdx.x; i < count;
         i += blockDim.x * gridDim.x) {
        unsigned u = i / m;
        unsigned k = i % m;
        unsigned z = (u / rows) % depth;
        unsigned y = u % rows;
        unsigned first = u - z * rows - y;
        unsigned opposite = first + ((depth - z) % depth) * rows + (rows - y) % rows;
        unsigned a = src + 2u * (u * pitch + k);
        unsigned b = src + 2u * (opposite * pitch + m - k);
        float ar = input[a];
        float ai = input[a + 1u];
        float br = input[b];
        float bi = input[b + 1u];
        float angle = 3.141592653589793f * float(k) / float(m);
        float c = cosf(angle);
        float s = sinf(angle);
        output[dst + 2u * i] = ar + br - s * (ar - br) - c * (ai + bi);
        output[dst + 2u * i + 1u] = ai - bi + c * (ar - br) - s * (ai + bi);
    }
}

// Gather each strided line with zero extension, or scatter the first n
// convolution results. Conjugating on both sides reuses the forward chirp
// and spectrum for the unnormalized inverse.
__global__ void chirp_copy(const float* input, unsigned src, float* output, unsigned dst,
                           const float* table, unsigned n, unsigned m, unsigned count,
                           unsigned stride, unsigned padded, float conjugate, unsigned finish) {
    for (unsigned i = blockIdx.x * blockDim.x + threadIdx.x; i < count;
         i += blockDim.x * gridDim.x) {
        unsigned width = finish != 0u ? n : m;
        unsigned line = i / width;
        unsigned k = i % width;
        if (k >= n) {
            output[2u * i] = 0.0f;
            output[2u * i + 1u] = 0.0f;
        } else {
            unsigned index = (line / stride * n + k) * stride + line % stride;
            if (padded != 0u)
                index += line;
            unsigned a = src + 2u * (finish != 0u ? line * m + k : index);
            unsigned b = dst + 2u * (finish != 0u ? index : i);
            float x = input[a];
            float y = input[a + 1u] * (finish != 0u ? 1.0f : conjugate);
            float c = table[2u * k];
            float s = table[2u * k + 1u];
            output[b] = x * c - y * s;
            output[b + 1u] = (x * s + y * c) * (finish != 0u ? conjugate : 1.0f);
        }
    }
}

__global__ void chirp_product(float* data, const float* table, unsigned n, unsigned m,
                              unsigned count) {
    for (unsigned i = blockIdx.x * blockDim.x + threadIdx.x; i < count;
         i += blockDim.x * gridDim.x) {
        unsigned k = 2u * (n + (i & (m - 1u)));
        float x = data[2u * i];
        float y = data[2u * i + 1u];
        float c = table[k];
        float s = table[k + 1u];
        data[2u * i] = x * c - y * s;
        data[2u * i + 1u] = x * s + y * c;
    }
}

// Odd rows have no even/odd pair decomposition. Use a full complex
// transform, reflecting all frequency axes within the same batch when
// restoring the missing half of a Hermitian spectrum.
__global__ void real_copy(const float* input, unsigned src, float* output, unsigned dst, unsigned n,
                          unsigned rows, unsigned depth, unsigned count, unsigned realStep,
                          unsigned inverse, unsigned finish) {
    unsigned bins = n / 2u + 1u;
    for (unsigned i = blockIdx.x * blockDim.x + threadIdx.x; i < count;
         i += blockDim.x * gridDim.x) {
        unsigned line = i / n;
        unsigned k = i % n;
        unsigned sample = line * realStep + k;
        if (finish != 0u) {
            if (inverse != 0u) {
                output[dst + sample] = input[2u * i];
            } else if (k < bins) {
                unsigned b = dst + 2u * (line * bins + k);
                output[b] = input[2u * i];
                output[b + 1u] = input[2u * i + 1u];
            }
        } else if (inverse == 0u) {
            output[2u * i] = input[src + sample];
            output[2u * i + 1u] = 0.0f;
        } else {
            float sign = 1.0f;
            if (k >= bins) {
                unsigned z = (line / rows) % depth;
                unsigned y = line % rows;
                line = line - z * rows - y + ((depth - z) % depth) * rows + (rows - y) % rows;
                k = n - k;
                sign = -1.0f;
            }
            unsigned a = src + 2u * (line * bins + k);
            output[2u * i] = input[a];
            output[2u * i + 1u] = sign * input[a + 1u];
        }
    }
}

struct View {
    float* base;
    unsigned offset;
};

// Bind the allocation base so a complex subview need not satisfy Vulkan's
// potentially stricter storage-buffer descriptor alignment.
template <class T> bool view(T* ptr, unsigned count, View& result) {
    void* base;
    size_t bytes;
    if (!ptr || hipMemGetAddressRange(&base, &bytes, ptr) != hipSuccess)
        return false;
    const auto delta = reinterpret_cast<uintptr_t>(ptr) - reinterpret_cast<uintptr_t>(base);
    const uint64_t end = delta / sizeof(float) + uint64_t(count) * (sizeof(T) / sizeof(float));
    if (delta % alignof(T) || end > bytes / sizeof(float) || end > UINT32_MAX)
        return false;
    result = {static_cast<float*>(base), static_cast<unsigned>(delta / sizeof(float))};
    return true;
}

hipfftResult status(hipError_t error) {
    switch (error) {
    case hipSuccess:
        return HIPFFT_SUCCESS;
    case hipErrorOutOfMemory:
        return HIPFFT_ALLOC_FAILED;
    case hipErrorInvalidResourceHandle:
    case hipErrorInvalidDevicePointer:
    case hipErrorInvalidValue:
        return HIPFFT_INVALID_VALUE;
    case hipErrorNotSupported:
        return HIPFFT_NOT_SUPPORTED;
    default:
        return HIPFFT_EXEC_FAILED;
    }
}

unsigned groups(unsigned n) { return std::min(65535u, (n + 127u) / 128u); }

hipfftResult radix2(hipfftHandle plan, View src, View dst, unsigned count, unsigned length,
                    unsigned stride, int direction, bool padded = false) {
    if (length >= 2 && length <= 1024) {
        const unsigned lines = count / length;
        // Fill a wave for short contiguous lines. On outer axes, pack
        // adjacent lines up to the shared tile and thread count limits.
        unsigned batch = 1, logLines = 0;
        const unsigned limit = stride == 1 ? 128 : 1024;
        while (batch * length * 2 <= limit && batch < 128 && batch < lines) {
            batch *= 2;
            ++logLines;
        }
        const unsigned threads = std::min(128u, batch * length / 2);
        const unsigned blocks = std::min(65535u, (lines + batch - 1) / batch);
        const bool inplace = src.base == dst.base && src.offset == dst.offset;
        const float angle = float(direction) * 3.14159265358979323846f;
        return status(hipLaunchKernelGGL(local_fft, blocks, threads, 0, plan->stream,
                                         src.base, src.offset, dst.base, dst.offset,
                                         length, lines, stride, inplace, padded, angle, logLines));
    }
    auto err = hipLaunchKernelGGL(permute, groups(count), 128, 0, plan->stream, src.base,
                                  src.offset, dst.base, dst.offset, length, count, stride,
                                  src.base == dst.base && src.offset == dst.offset, padded);
    if (err != hipSuccess)
        return status(err);
    for (unsigned half = 1; half < length; half *= 2) {
        const float angle = float(direction) * 3.14159265358979323846f / float(half);
        err = hipLaunchKernelGGL(butterfly, groups(count / 2), 128, 0, plan->stream, dst.base,
                                 dst.offset, count / 2, half * stride, stride, angle,
                                 padded ? length : 0);
        if (err != hipSuccess)
            return status(err);
    }
    return HIPFFT_SUCCESS;
}

bool powerOfTwo(unsigned n) { return (n & (n - 1)) == 0; }

// At most nine stages are needed for a non-power-of-two tile. Pack their
// radices in three-bit fields so no factorization runs on the GPU.
unsigned factors(unsigned n) {
    if (n > 1024) return 0;
    unsigned code = 0;
    for (unsigned radix : {2u, 3u, 5u}) {
        while (n % radix == 0) {
            code = (code << 3) | radix;
            n /= radix;
        }
    }
    return n == 1 ? code : 0;
}

hipfftResult prepare(hipfftHandle plan) {
    const unsigned n = plan->length;
    const bool real = plan->type != HIPFFT_C2C;
    // With a trailing singleton, pack_inverse pairs the next axis.
    // Keep that shortcut for radix-2, otherwise use full Hermitian storage.
    const unsigned next = plan->rows > 1 ? plan->rows : plan->depth;
    const bool full = (real && n > 1 && n % 2) ||
                      (n == 1 && plan->type == HIPFFT_C2R && !powerOfTwo(next));
    const unsigned width = real && !full && n > 1 ? n / 2 : n;
    const unsigned pitch = real && !full ? n / 2 + 1 : n;
    const unsigned lengths[] = {width, plan->rows, plan->depth};
    const unsigned outer = (plan->count / n) * pitch;
    Chirp axes[3]{};
    unsigned scratch = 0;
    for (unsigned i = 0; i < 3; ++i) {
        unsigned length = lengths[i];
        if (powerOfTwo(length) || factors(length)) continue;
        uint64_t m = 1;
        while (m < 2ull * length - 1) m *= 2;
        const unsigned lines = i ? outer / length : plan->count / n;
        // Offsets address floats, including both components of each bin.
        if (m * lines > INT32_MAX || m + length > INT32_MAX) return HIPFFT_INVALID_SIZE;
        scratch = std::max(scratch, unsigned(m * lines));
        // Equal-length axes reuse one spectrum, even with different strides.
        for (auto& axis : axes) {
            if (axis.n == length) break;
            if (!axis.n) {
                axis = {length, unsigned(m)};
                break;
            }
        }
    }
    if (!scratch && !full) return HIPFFT_SUCCESS;
    std::unique_ptr<FftWorkspace> work(new (std::nothrow) FftWorkspace);
    if (!work) return HIPFFT_ALLOC_FAILED;
    if (full && hipMalloc(&work->full, plan->count * sizeof(hipfftComplex)))
        return HIPFFT_ALLOC_FAILED;
    if (scratch && hipMalloc(&work->scratch, scratch * sizeof(hipfftComplex)))
        return HIPFFT_ALLOC_FAILED;

    std::copy(std::begin(axes), std::end(axes), work->axes);
    for (auto& axis : work->axes) {
        if (!axis.n) break;
        auto err = hipMallocManaged(&axis.table, (axis.n + axis.m) * sizeof(hipfftComplex));
        if (err != hipSuccess) return status(err);
        // b[+k] = b[-k] = conjugate(w[k]). Fold 1/M into b here to
        // compensate for the unnormalized inverse in every convolution.
        float* b = axis.table + 2 * axis.n;
        std::fill_n(b, 2 * axis.m, 0.0f);
        for (unsigned k = 0; k < axis.n; ++k) {
            const auto phase = uint64_t(k) * k % (2ull * axis.n);
            const double t = 3.14159265358979323846 * double(phase) / axis.n;
            const float c = float(std::cos(t)), s = float(std::sin(t));
            axis.table[2 * k] = c;
            axis.table[2 * k + 1] = -s;
            b[2 * k] = c / axis.m;
            b[2 * k + 1] = s / axis.m;
            if (k) {
                b[2 * (axis.m - k)] = b[2 * k];
                b[2 * (axis.m - k) + 1] = b[2 * k + 1];
            }
        }
        View spectrum{axis.table, 2 * axis.n};
        auto result = radix2(plan, spectrum, spectrum, axis.m, axis.m, 1, HIPFFT_FORWARD);
        if (result != HIPFFT_SUCCESS) return result;
    }
    if (scratch) {
        auto err = hipStreamSynchronize(plan->stream);
        if (err != hipSuccess) return status(err);
    }
    auto destroy = [](void* ptr) { delete static_cast<FftWorkspace*>(ptr); };
    auto err = hipUserObjectCreate(&work->owner, work.get(), destroy, 1, hipUserObjectNoDestructorSync);
    if (err != hipSuccess) return status(err);
    plan->work = work.release();
    return HIPFFT_SUCCESS;
}

// Aurora submits all streams to one queue. Keep a plan's scratch-using
// dispatches together across host threads. A graph retains the workspace
// independently of the host handle, including through clone and replay.
hipfftResult beginExecution(hipfftHandle plan, std::unique_lock<std::mutex>& lock) {
    auto& work = *plan->work;
    lock = std::unique_lock<std::mutex>(work.submit);
    hipStreamCaptureStatus capture{};
    hipGraph_t graph{};
    auto err = hipStreamGetCaptureInfo_v2(plan->stream, &capture, nullptr, &graph);
    if (err != hipSuccess) return status(err);
    if (capture == hipStreamCaptureStatusActive)
        return status(hipGraphRetainUserObject(graph, work.owner));
    return HIPFFT_SUCCESS;
}

hipfftResult transform(hipfftHandle plan, View src, View dst, unsigned count, unsigned length,
                       unsigned stride, int direction, bool padded = false) {
    if (powerOfTwo(length))
        return radix2(plan, src, dst, count, length, stride, direction, padded);

    const unsigned lines = count / length;
    const bool inplace = src.base == dst.base && src.offset == dst.offset;
    if (unsigned code = factors(length)) {
        // The first stage has the largest radix and the fewest butterflies.
        // Use a whole number of packed lines even for partial final blocks.
        unsigned batch = 1, logLines = 0;
        const unsigned limit = stride == 1 ? 128 : 1024;
        while (batch * length * 2 <= limit && batch < 128 && batch < lines) {
            batch *= 2;
            ++logLines;
        }
        const unsigned threads = std::min(128u, batch * (length / (code & 7u)));
        const unsigned blocks = std::min(65535u, (lines + batch - 1) / batch);
        return status(hipLaunchKernelGGL(mixed_fft, blocks, threads, 0, plan->stream,
                                         src.base, src.offset, dst.base, dst.offset, length,
                                         lines, stride, inplace, padded, float(direction), logLines, code));
    }

    const auto& axes = plan->work->axes;
    auto axis = std::find_if(std::begin(axes), std::end(axes),
                             [length](const Chirp& a) { return a.n == length; });
    if (axis == std::end(axes)) return HIPFFT_INTERNAL_ERROR;
    const unsigned m = axis->m, total = m * lines;
    const float conjugate = direction == HIPFFT_FORWARD ? 1.f : -1.f;
    View temp{plan->work->scratch, 0};
    auto err = hipLaunchKernelGGL(chirp_copy, groups(total), 128, 0, plan->stream,
                                  src.base, src.offset, temp.base, 0, axis->table, length, m,
                                  total, stride, padded && inplace, conjugate, 0);
    if (err != hipSuccess) return status(err);
    auto result = radix2(plan, temp, temp, total, m, 1, HIPFFT_FORWARD);
    if (result != HIPFFT_SUCCESS) return result;
    err = hipLaunchKernelGGL(chirp_product, groups(total), 128, 0, plan->stream,
                             temp.base, axis->table, length, m, total);
    if (err != hipSuccess) return status(err);
    result = radix2(plan, temp, temp, total, m, 1, HIPFFT_BACKWARD);
    if (result != HIPFFT_SUCCESS) return result;
    return status(hipLaunchKernelGGL(chirp_copy, groups(count), 128, 0, plan->stream,
                                     temp.base, 0, dst.base, dst.offset, axis->table, length,
                                     m, count, stride, padded, conjugate, 1));
}

// The innermost transform is already complete. Each further axis
// starts one row or one plane apart, even in a compact real spectrum.
hipfftResult outerAxes(hipfftHandle plan, View data, unsigned count, unsigned width,
                       unsigned rows, unsigned depth, int direction) {
    if (rows > 1) {
        auto result = transform(plan, data, data, count, rows, width, direction);
        if (result != HIPFFT_SUCCESS) return result;
    }
    if (depth > 1)
        return transform(plan, data, data, count, depth, rows * width, direction);
    return HIPFFT_SUCCESS;
}

hipfftResult realTransform(hipfftHandle plan, hipfftReal* real, hipfftComplex* spectrum,
                           bool inverse) {
    if (!plan || plan->type != (inverse ? HIPFFT_C2R : HIPFFT_R2C))
        return HIPFFT_INVALID_PLAN;
    const unsigned n = plan->length;
    const unsigned batch = plan->count / n;
    const unsigned bins = n / 2 + 1;
    const unsigned packed = 2 * bins;
    const bool inplace = static_cast<void*>(real) == static_cast<void*>(spectrum);
    const unsigned realStep = inplace ? packed : n;
    View data, freq;
    if (!view(real, batch * realStep, data) || !view(spectrum, batch * bins, freq))
        return HIPFFT_INVALID_VALUE;
    if (!inplace && data.base == freq.base && data.offset < freq.offset + batch * packed &&
        freq.offset < data.offset + plan->count)
        return HIPFFT_INVALID_VALUE;

    std::unique_lock<std::mutex> lock;
    if (plan->work) {
        auto result = beginExecution(plan, lock);
        if (result != HIPFFT_SUCCESS) return result;
        if (plan->work->full) {
            View temp{plan->work->full, 0};
            const View src = inverse ? freq : data, dst = inverse ? data : freq;
            const int direction = inverse ? HIPFFT_BACKWARD : HIPFFT_FORWARD;
            const unsigned count = plan->count;
            auto err = hipLaunchKernelGGL(real_copy, groups(count), 128, 0, plan->stream,
                                          src.base, src.offset, temp.base, 0, n, plan->rows,
                                          plan->depth, count, realStep, inverse, 0);
            if (err != hipSuccess) return status(err);
            result = transform(plan, temp, temp, count, n, 1, direction);
            if (result != HIPFFT_SUCCESS) return result;
            result = outerAxes(plan, temp, count, n, plan->rows, plan->depth, direction);
            if (result != HIPFFT_SUCCESS) return result;
            return status(hipLaunchKernelGGL(real_copy, groups(count), 128, 0, plan->stream,
                                             temp.base, 0, dst.base, dst.offset, n, plan->rows,
                                             plan->depth, count, realStep, inverse, 1));
        }
    }

    if (inverse && (plan->rows > 1 || plan->depth > 1)) {
        if (!inplace) {
            unsigned depth = plan->depth, rows = plan->rows, width = n, pitch = bins;
            if (n == 1) {
                // A trailing singleton stores the full spectrum of the
                // next nontrivial axis. Pair along that axis instead.
                width = rows > 1 ? rows : depth;
                pitch = width;
                rows = rows > 1 ? depth : 1;
                depth = 1;
            }
            const unsigned count = plan->count / 2;
            auto err = hipLaunchKernelGGL(pack_inverse, groups(count), 128, 0, plan->stream,
                                          freq.base, freq.offset, data.base, data.offset,
                                          depth, rows, pitch, width / 2, count);
            if (err != hipSuccess) return status(err);
            auto result = outerAxes(plan, data, count, width / 2, rows, depth, HIPFFT_BACKWARD);
            if (result != HIPFFT_SUCCESS) return result;
            return transform(plan, data, data, count, width / 2, 1, HIPFFT_BACKWARD);
        }
        // In place the padded rows fit the full stored spectrum. Undo the
        // outer transforms before applying a real inverse to each row.
        auto result = outerAxes(plan, freq, batch * bins, bins, plan->rows, plan->depth, HIPFFT_BACKWARD);
        if (result != HIPFFT_SUCCESS) return result;
    }

    if (!inverse && n > 1) {
        auto result = transform(plan, data, freq, plan->count / 2, n / 2, 1, HIPFFT_FORWARD, true);
        if (result != HIPFFT_SUCCESS)
            return result;
    }
    // Forward pairs operate on the freshly transformed spectrum. Length
    // one has no complex butterfly, so read its real input directly.
    const bool unitForward = !inverse && n == 1;
    const View src = unitForward ? data : freq;
    const View dst = inverse ? data : freq;
    const unsigned jobs = batch * (n / 4 + 1);
    auto err =
        hipLaunchKernelGGL(real_pairs, groups(jobs), 128, 0, plan->stream, src.base, src.offset,
                           dst.base, dst.offset, n, jobs, unitForward ? realStep : packed,
                           inverse ? realStep : packed, inverse, inplace || (!inverse && n > 1));
    if (err != hipSuccess)
        return status(err);
    if (!inverse)
        return outerAxes(plan, freq, batch * bins, bins, plan->rows, plan->depth, HIPFFT_FORWARD);
    if (inverse && n > 1)
        return transform(plan, data, data, plan->count / 2, n / 2, 1, HIPFFT_BACKWARD, inplace);
    return HIPFFT_SUCCESS;
}
} // namespace

hipfftResult hipfftPlan1d(hipfftHandle* plan, int nx, hipfftType type, int batch) {
    return hipfftPlanMany(plan, 1, &nx, nullptr, 1, 0, nullptr, 1, 0, type, batch);
}

hipfftResult hipfftPlan2d(hipfftHandle* plan, int nx, int ny, hipfftType type) {
    int dims[] = {nx, ny};
    return hipfftPlanMany(plan, 2, dims, nullptr, 1, 0, nullptr, 1, 0, type, 1);
}

hipfftResult hipfftPlan3d(hipfftHandle* plan, int nx, int ny, int nz, hipfftType type) {
    int dims[] = {nx, ny, nz};
    return hipfftPlanMany(plan, 3, dims, nullptr, 1, 0, nullptr, 1, 0, type, 1);
}

hipfftResult hipfftPlanMany(hipfftHandle* plan, int rank, int* n, int* inembed, int istride,
                            int idist, int* onembed, int ostride, int odist, hipfftType type,
                            int batch) {
    if (!plan || !n)
        return HIPFFT_INVALID_VALUE;
    if (rank < 1 || rank > 3)
        return HIPFFT_NOT_SUPPORTED;
    if (inembed || onembed)
        return HIPFFT_NOT_SUPPORTED;
    // Null embeds select compact layouts. Only accept canonical or
    // unspecified strides and distances so no custom layout is lost.
    if (type != HIPFFT_C2C && type != HIPFFT_R2C && type != HIPFFT_C2R)
        return HIPFFT_INVALID_TYPE;
    int depth = rank == 3 ? n[0] : 1;
    int rows = rank >= 2 ? n[rank - 2] : 1;
    int cols = n[rank - 1];
    if (depth <= 0 || rows <= 0 || cols <= 0 || batch <= 0 ||
        uint64_t(rows) * cols > uint64_t(INT32_MAX) / batch / depth)
        return HIPFFT_INVALID_SIZE;
    int real = depth * rows * cols, bins = depth * rows * (cols / 2 + 1);
    if ((istride != 0 && istride != 1) || (ostride != 0 && ostride != 1) ||
        (idist && idist != (type == HIPFFT_C2R ? bins : real)) ||
        (odist && odist != (type == HIPFFT_R2C ? bins : real)))
        return HIPFFT_NOT_SUPPORTED;
    auto handle = new (std::nothrow) AuroraFftPlan{
        unsigned(cols), unsigned(real * batch), type, unsigned(rows), unsigned(depth)};
    if (!handle) return HIPFFT_ALLOC_FAILED;
    auto result = prepare(handle);
    if (result != HIPFFT_SUCCESS) {
        delete handle;
        return result;
    }
    *plan = handle;
    return HIPFFT_SUCCESS;
}

hipfftResult hipfftSetStream(hipfftHandle plan, hipStream_t stream) {
    if (!plan)
        return HIPFFT_INVALID_PLAN;
    plan->stream = stream;
    return HIPFFT_SUCCESS;
}

hipfftResult hipfftExecC2C(hipfftHandle plan, hipfftComplex* input, hipfftComplex* output,
                           int direction) {
    if (!plan || plan->type != HIPFFT_C2C)
        return HIPFFT_INVALID_PLAN;
    if (direction != HIPFFT_FORWARD && direction != HIPFFT_BACKWARD)
        return HIPFFT_INVALID_VALUE;
    View src, dst;
    const unsigned count = plan->count;
    if (!view(input, count, src) || !view(output, count, dst))
        return HIPFFT_INVALID_VALUE;
    if (src.base == dst.base && input != output &&
        std::max(src.offset, dst.offset) - std::min(src.offset, dst.offset) < 2u * count)
        return HIPFFT_INVALID_VALUE;

    std::unique_lock<std::mutex> lock;
    if (plan->work) {
        auto result = beginExecution(plan, lock);
        if (result != HIPFFT_SUCCESS) return result;
    }
    auto result = transform(plan, src, dst, count, plan->length, 1, direction);
    if (result != HIPFFT_SUCCESS) return result;
    return outerAxes(plan, dst, count, plan->length, plan->rows, plan->depth, direction);
}

hipfftResult hipfftExecR2C(hipfftHandle plan, hipfftReal* input, hipfftComplex* output) {
    return realTransform(plan, input, output, false);
}

hipfftResult hipfftExecC2R(hipfftHandle plan, hipfftComplex* input, hipfftReal* output) {
    return realTransform(plan, output, input, true);
}

hipfftResult hipfftDestroy(hipfftHandle plan) {
    if (!plan)
        return HIPFFT_INVALID_PLAN;
    // The last graph snapshot may outlive this handle. Aurora's user object
    // worker runs the deleter after all submitted uses of that snapshot.
    auto err = plan->work ? hipUserObjectRelease(plan->work->owner) : hipSuccess;
    delete plan;
    return status(err);
}

// rocFFT supplies a stream per execution. Copy only the launch metadata,
// leaving both the stream on the original handle and the tables immutable.
hipfftResult auroraFftExecute(hipfftHandle plan, hipStream_t stream, void* input, void* output,
                              int direction) {
    AuroraFftPlan local = *plan;
    local.stream = stream;
    switch (local.type) {
    case HIPFFT_C2C:
        return hipfftExecC2C(&local, static_cast<hipfftComplex*>(input),
                             static_cast<hipfftComplex*>(output), direction);
    case HIPFFT_R2C:
        return hipfftExecR2C(&local, static_cast<hipfftReal*>(input),
                             static_cast<hipfftComplex*>(output));
    case HIPFFT_C2R:
        return hipfftExecC2R(&local, static_cast<hipfftComplex*>(input),
                             static_cast<hipfftReal*>(output));
    }
    return HIPFFT_INVALID_TYPE;
}
