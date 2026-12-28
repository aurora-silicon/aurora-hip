#include <hipfft/hipfft.h>

#include <algorithm>
#include <new>

struct AuroraFftPlan {
    unsigned length, count, rows = 1;
    hipStream_t stream = nullptr;
};

namespace {
static_assert(sizeof(hipfftComplex) == 2 * sizeof(float));

// A bit-reversal permutation consists only of fixed points and swaps. In
// place, the lower index owns both halves of each swap. Out of place, every
// lane copies one value to a unique destination.
__global__ void permute(const float* input, unsigned src, float* output, unsigned dst, unsigned n,
                        unsigned count, unsigned stride, unsigned inplace) {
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
            unsigned a = src + 2u * i;
            unsigned b = dst + 2u * j;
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
                          unsigned stride, float angle) {
    for (unsigned i = blockIdx.x * blockDim.x + threadIdx.x; i < pairs;
         i += blockDim.x * gridDim.x) {
        // For a column transform adjacent lanes operate on adjacent columns
        // of the same row pair. The stride includes the entire row.
        unsigned j = i % halfSpan;
        unsigned a = offset + 2u * (2u * i - j);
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

struct View {
    float* base;
    unsigned offset;
};

// Bind the allocation base so a complex subview need not satisfy Vulkan's
// potentially stricter storage-buffer descriptor alignment.
bool view(hipfftComplex* ptr, unsigned count, View& result) {
    void* base;
    size_t bytes;
    if (!ptr || hipMemGetAddressRange(&base, &bytes, ptr) != hipSuccess)
        return false;
    const auto delta = reinterpret_cast<uintptr_t>(ptr) - reinterpret_cast<uintptr_t>(base);
    const uint64_t end = delta / sizeof(float) + 2ull * count;
    if (delta % alignof(hipfftComplex) || end > bytes / sizeof(float) || end > UINT32_MAX)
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

hipfftResult transform(hipfftHandle plan, View src, View dst, unsigned length, unsigned stride,
                       int direction) {
    const unsigned count = plan->count;
    auto err = hipLaunchKernelGGL(permute, groups(count), 128, 0, plan->stream, src.base,
                                  src.offset, dst.base, dst.offset, length, count, stride,
                                  src.base == dst.base && src.offset == dst.offset);
    if (err != hipSuccess)
        return status(err);
    for (unsigned half = 1; half < length; half *= 2) {
        const float angle = float(direction) * 3.14159265358979323846f / float(half);
        err = hipLaunchKernelGGL(butterfly, groups(count / 2), 128, 0, plan->stream, dst.base,
                                 dst.offset, count / 2, half * stride, stride, angle);
        if (err != hipSuccess)
            return status(err);
    }
    return HIPFFT_SUCCESS;
}

} // namespace

hipfftResult hipfftPlan1d(hipfftHandle* plan, int nx, hipfftType type, int batch) {
    if (!plan)
        return HIPFFT_INVALID_VALUE;
    if (type != HIPFFT_C2C)
        return HIPFFT_INVALID_TYPE;
    if (nx <= 0 || (nx & (nx - 1)) || batch <= 0 || uint64_t(nx) * batch > UINT32_MAX / 2u)
        return HIPFFT_INVALID_SIZE;
    *plan = new (std::nothrow) AuroraFftPlan{unsigned(nx), unsigned(nx) * unsigned(batch)};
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

hipfftResult hipfftSetStream(hipfftHandle plan, hipStream_t stream) {
    if (!plan)
        return HIPFFT_INVALID_PLAN;
    plan->stream = stream;
    return HIPFFT_SUCCESS;
}

hipfftResult hipfftExecC2C(hipfftHandle plan, hipfftComplex* input, hipfftComplex* output,
                           int direction) {
    if (!plan)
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

    auto result = transform(plan, src, dst, plan->length, 1, direction);
    if (result != HIPFFT_SUCCESS || plan->rows == 1)
        return result;
    return transform(plan, dst, dst, plan->rows, plan->length, direction);
}

hipfftResult hipfftDestroy(hipfftHandle plan) {
    if (!plan)
        return HIPFFT_INVALID_PLAN;
    delete plan;
    return HIPFFT_SUCCESS;
}
