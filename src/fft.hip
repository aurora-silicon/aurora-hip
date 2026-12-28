#include <hipfft/hipfft.h>

#include <algorithm>
#include <new>

struct AuroraFftPlan {
    unsigned length, count;
    hipfftType type;
    unsigned rows = 1;
    hipStream_t stream = nullptr;
};

namespace {
static_assert(sizeof(hipfftComplex) == 2 * sizeof(float));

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

// Out-of-place 2D C2R has room for only N real values per output row.
// Recover twice the spectrum of z[r,j] = x[r,2j] + i*x[r,2j+1] directly
// into that space. For m = N/2, the missing X[u,k+m] is the conjugate
// of X[-u,m-k]. The DC and Nyquist columns can be complex at nonzero u.
__global__ void pack_inverse_2d(const float* input, unsigned src, float* output, unsigned dst,
                                unsigned rows, unsigned m, unsigned count) {
    for (unsigned i = blockIdx.x * blockDim.x + threadIdx.x; i < count;
         i += blockDim.x * gridDim.x) {
        unsigned u = i / m;
        unsigned k = i % m;
        // Keep the conjugate partner in the same batched image.
        unsigned localRow = u % rows;
        unsigned opposite = localRow == 0u ? u : u - localRow + (rows - localRow);
        unsigned a = src + 2u * (u * (m + 1u) + k);
        unsigned b = src + 2u * (opposite * (m + 1u) + m - k);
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

    if (inverse && plan->rows > 1) {
        if (!inplace) {
            if (n == 1) {
                // A single stored column is a complete 1D spectrum. Its
                // nonnegative half suffices to produce the compact output.
                auto column = *plan;
                column.length = plan->rows;
                column.rows = 1;
                column.count = column.length;
                // Consecutive single-column images store full spectra,
                // whereas a 1D inverse consumes only the positive half.
                for (unsigned offset = 0; offset < plan->count; offset += column.length) {
                    auto result = realTransform(&column, real + offset, spectrum + offset, true);
                    if (result != HIPFFT_SUCCESS)
                        return result;
                }
                return HIPFFT_SUCCESS;
            }
            const unsigned count = plan->count / 2;
            auto err =
                hipLaunchKernelGGL(pack_inverse_2d, groups(count), 128, 0, plan->stream, freq.base,
                                   freq.offset, data.base, data.offset, plan->rows, n / 2, count);
            if (err != hipSuccess)
                return status(err);
            auto result = transform(plan, data, data, count, plan->rows, n / 2, HIPFFT_BACKWARD);
            if (result != HIPFFT_SUCCESS)
                return result;
            return transform(plan, data, data, count, n / 2, 1, HIPFFT_BACKWARD);
        }
        // In place, the padded rows can hold the inverse column transform.
        // This restores a Hermitian spectrum within each individual row.
        auto result = transform(plan, freq, freq, batch * bins, plan->rows, bins, HIPFFT_BACKWARD);
        if (result != HIPFFT_SUCCESS)
            return result;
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
    if (!inverse && plan->rows > 1)
        return transform(plan, freq, freq, batch * bins, plan->rows, bins, HIPFFT_FORWARD);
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

hipfftResult hipfftPlanMany(hipfftHandle* plan, int rank, int* n, int* inembed, int istride,
                            int idist, int* onembed, int ostride, int odist, hipfftType type,
                            int batch) {
    if (!plan || !n)
        return HIPFFT_INVALID_VALUE;
    if (rank != 1 && rank != 2)
        return HIPFFT_NOT_SUPPORTED;
    if (inembed || onembed)
        return HIPFFT_NOT_SUPPORTED;
    // Null embeds select compact layouts. Only accept canonical or
    // unspecified strides and distances so no custom layout is lost.
    if (type != HIPFFT_C2C && type != HIPFFT_R2C && type != HIPFFT_C2R)
        return HIPFFT_INVALID_TYPE;
    int rows = rank == 2 ? n[0] : 1;
    int cols = n[rank - 1];
    if (rows <= 0 || (rows & (rows - 1)) || cols <= 0 || (cols & (cols - 1)) ||
        batch <= 0 || uint64_t(rows) * cols > uint64_t(INT32_MAX) / batch)
        return HIPFFT_INVALID_SIZE;
    int real = rows * cols, bins = rows * (cols / 2 + 1);
    if ((istride != 0 && istride != 1) || (ostride != 0 && ostride != 1) ||
        (idist && idist != (type == HIPFFT_C2R ? bins : real)) ||
        (odist && odist != (type == HIPFFT_R2C ? bins : real)))
        return HIPFFT_NOT_SUPPORTED;
    auto result = hipfftPlan1d(plan, cols, type, rows * batch);
    if (result == HIPFFT_SUCCESS)
        (*plan)->rows = rows;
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
    if (result != HIPFFT_SUCCESS || plan->rows == 1)
        return result;
    return transform(plan, dst, dst, count, plan->rows, plan->length, direction);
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
