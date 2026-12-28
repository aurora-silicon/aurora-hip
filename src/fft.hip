#include <hipfft/hipfft.h>

#include <algorithm>
#include <new>

struct AuroraFftPlan {
    unsigned length, count;
    hipfftType type;
    unsigned rows = 1, depth = 1;
    hipStream_t stream = nullptr;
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

hipfftResult transform(hipfftHandle plan, View src, View dst, unsigned count, unsigned length,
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
    if (!plan)
        return HIPFFT_INVALID_VALUE;
    if (type != HIPFFT_C2C && type != HIPFFT_R2C && type != HIPFFT_C2R)
        return HIPFFT_INVALID_TYPE;
    if (nx <= 0 || (nx & (nx - 1)) || batch <= 0 || uint64_t(nx) * batch > UINT32_MAX / 2u)
        return HIPFFT_INVALID_SIZE;
    *plan = new (std::nothrow) AuroraFftPlan{unsigned(nx), unsigned(nx) * unsigned(batch), type};
    return *plan ? HIPFFT_SUCCESS : HIPFFT_ALLOC_FAILED;
}

hipfftResult hipfftPlan2d(hipfftHandle* plan, int nx, int ny, hipfftType type) {
    if (nx <= 0 || (nx & (nx - 1)))
        return HIPFFT_INVALID_SIZE;
    auto result = hipfftPlan1d(plan, ny, type, nx);
    if (result == HIPFFT_SUCCESS)
        (*plan)->rows = unsigned(nx);
    return result;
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
    if (depth <= 0 || (depth & (depth - 1)) || rows <= 0 || (rows & (rows - 1)) ||
        cols <= 0 || (cols & (cols - 1)) || batch <= 0 ||
        uint64_t(rows) * cols > uint64_t(INT32_MAX) / batch / depth)
        return HIPFFT_INVALID_SIZE;
    int real = depth * rows * cols, bins = depth * rows * (cols / 2 + 1);
    if ((istride != 0 && istride != 1) || (ostride != 0 && ostride != 1) ||
        (idist && idist != (type == HIPFFT_C2R ? bins : real)) ||
        (odist && odist != (type == HIPFFT_R2C ? bins : real)))
        return HIPFFT_NOT_SUPPORTED;
    auto result = hipfftPlan1d(plan, cols, type, depth * rows * batch);
    if (result == HIPFFT_SUCCESS) {
        (*plan)->rows = rows;
        (*plan)->depth = depth;
    }
    return result;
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
    delete plan;
    return HIPFFT_SUCCESS;
}
