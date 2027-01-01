#include "blas_workspace.hpp"
#include <hipblas/hipblas.h>
#include <hip/hip_fp16.h>

#include <algorithm>
#include <memory>
#include <new>
#include <type_traits>

namespace aurora {
hipError_t syrkTiles(bool trans, bool upper, unsigned count, unsigned k, float alpha,
                     const float* a, unsigned offA, unsigned lda,
                     float beta, float* c, unsigned offC, unsigned ldc, hipStream_t stream);
hipError_t blockUpdate(bool ta, bool tb, unsigned m, unsigned n, unsigned k,
                       const float* a, unsigned offA, unsigned lda,
                       const float* b, unsigned offB, unsigned ldb,
                       float* c, unsigned offC, unsigned ldc,
                       const float* alpha, unsigned offAlpha, const float* beta, unsigned offBeta,
                       bool solve, bool scaleC, hipStream_t stream);
hipError_t fastGemm(hipDataType input, bool isHalfOut, bool ta, bool tb,
                    int m, int n, int k, uint32_t alpha,
                    const void* baseA, unsigned offA, int lda, long long strideA,
                    const void* baseB, unsigned offB, int ldb, long long strideB,
                    uint32_t beta, void* baseC, unsigned offC, int ldc, long long strideC,
                    int batchCount, hipStream_t stream, bool& handled,
                    auroraGemmEpilogue_t epilogue = AURORA_EPILOGUE_NONE,
                    const float* bias = nullptr, unsigned offBias = 0,
                    SplitKWorkspace* workspace = nullptr);
} // namespace aurora

namespace {
constexpr unsigned max_partials = 512;
constexpr unsigned result_slot = 2 * max_partials; // NRM2 writes two floats per partial.

struct Context {
    hipStream_t stream = nullptr;
    float* workspace = nullptr;
    bool borrowed = false;
    float* planes = nullptr;
    size_t planeCapacity = 0;
    aurora::SplitKWorkspace splitk;
    size_t maxStorageRange = 0;
    hipblasPointerMode_t mode = HIPBLAS_POINTER_MODE_HOST;
};

hipblasStatus_t status(hipError_t result) {
    switch (result) {
    case hipSuccess: return HIPBLAS_STATUS_SUCCESS;
    case hipErrorOutOfMemory: return HIPBLAS_STATUS_ALLOC_FAILED;
    case hipErrorInvalidValue:
    case hipErrorInvalidMemcpyDirection:
    case hipErrorInvalidDevicePointer: return HIPBLAS_STATUS_INVALID_VALUE;
    case hipErrorNotSupported: return HIPBLAS_STATUS_NOT_SUPPORTED;
    default: return HIPBLAS_STATUS_EXECUTION_FAILED;
    }
}

template<class T, class Scale>
hipblasStatus_t scalar(hipblasHandle_t handle, const T* ptr, Scale& value) {
    if (!ptr) return HIPBLAS_STATUS_INVALID_VALUE;
    auto ctx = static_cast<Context*>(handle);
    if (ctx->mode == HIPBLAS_POINTER_MODE_DEVICE) {
        T stored;
        auto err = hipMemcpyAsync(&stored, ptr, sizeof(T), hipMemcpyDeviceToHost, ctx->stream);
        if (err == hipSuccess) err = hipStreamSynchronize(ctx->stream);
        if (err != hipSuccess) return status(err);
        value = static_cast<Scale>(stored);
    } else {
        value = static_cast<Scale>(*ptr);
    }
    return HIPBLAS_STATUS_SUCCESS;
}

// Descriptor offsets may require stricter alignment than the element type. Bind the
// whole allocation and add the subview offset inside the kernel instead.
template<class T> struct BufferView {
    T* base;
    unsigned offset;
};

using View = BufferView<float>;

template<class T>
bool view(const T* ptr, uint64_t last, BufferView<T>& result) {
    void* base;
    size_t size;
    if (!ptr || hipMemGetAddressRange(&base, &size, const_cast<T*>(ptr)) != hipSuccess)
        return false;
    size_t bytes = reinterpret_cast<uintptr_t>(ptr) - reinterpret_cast<uintptr_t>(base);
    // Rebase to a 4 KiB-aligned sub-window so matrices inside multi-GB BDA
    // allocations stay within Vulkan's 32-bit storage-buffer range and offset.
    const size_t window = bytes & ~size_t(4095);
    const size_t localBytes = bytes - window;
    const uint64_t offset = localBytes / sizeof(T);
    if (bytes % sizeof(T) || offset + last > UINT32_MAX ||
        offset + last >= (size - window) / sizeof(T))
        return false;
    result = {reinterpret_cast<T*>(reinterpret_cast<uintptr_t>(base) + window),
              static_cast<unsigned>(offset)};
    return true;
}

// Require disjoint output spans. Input batches may overlap, including a
// stride of zero for a matrix shared by every batch. Bound the stride before
// multiplying by a 32-bit batch count so the host calculation cannot wrap.
template<class T>
bool batch_view(const T* ptr, uint64_t last, int count, long long stride,
                bool output, BufferView<T>& result) {
    if (count == 1) return view(ptr, last, result);
    if (stride < 0 || stride > UINT32_MAX || (output && uint64_t(stride) <= last))
        return false;
    return view(ptr, last + uint64_t(stride) * (count - 1), result);
}

// Negative BLAS increments start at the far end of the vector. The shader
// uses unsigned arithmetic modulo 2^32 after we check both endpoints here.
template<class T>
bool vector_view(const T* ptr, int n, int inc, BufferView<T>& result,
                 int count = 1, long long stride = 0, bool output = false) {
    uint64_t last = uint64_t(n - 1) * (inc < 0 ? -int64_t(inc) : inc);
    if (!inc || !batch_view(ptr, last, count, stride, output, result)) return false;
    if (inc < 0) result.offset += static_cast<unsigned>(last);
    return true;
}

// All Vulkan 1.1 devices support at least 65535 groups per dimension.
// Grid-stride loops cover longer vectors and tall or wide matrices too.
unsigned groups(unsigned count, unsigned width) {
    return std::min(65535u, (count + width - 1) / width);
}

__global__ void transform_kernel(unsigned n, float alpha, const float* x, unsigned x0,
                                 unsigned incx, float* y, unsigned y0, unsigned incy, unsigned add) {
    for (unsigned i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += blockDim.x * gridDim.x) {
        unsigned xi = x0 + i * incx;
        unsigned yi = y0 + i * incy;
        float value = x[xi];
        if (alpha != 1.0f) value *= alpha;
        if (add != 0u) value += y[yi];
        y[yi] = value;
    }
}

hipblasStatus_t transform(Context* ctx, int n, float scale, const float* x, int incx,
                          float* y, int incy, bool add) {
    View vx, vy;
    if (!vector_view(x, n, incx, vx) || !vector_view(y, n, incy, vy))
        return HIPBLAS_STATUS_INVALID_VALUE;
    return status(hipLaunchKernelGGL(transform_kernel, dim3(groups(n, 128)), dim3(128), 0, ctx->stream,
                                     n, scale, vx.base, vx.offset, incx, vy.base, vy.offset, incy, add));
}

__global__ void swap_kernel(unsigned n, float* x, unsigned x0, unsigned incx,
                            float* y, unsigned y0, unsigned incy) {
    for (unsigned i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += blockDim.x * gridDim.x) {
        unsigned xi = x0 + i * incx;
        unsigned yi = y0 + i * incy;
        float temp = x[xi];
        x[xi] = y[yi];
        y[yi] = temp;
    }
}

__global__ void rotation_kernel(unsigned n, float* x, unsigned x0, unsigned incx,
                                float* y, unsigned y0, unsigned incy, float c, float s,
                                const float* cosine, unsigned c0, const float* sine, unsigned s0,
                                unsigned device) {
    float co = device != 0u ? cosine[c0] : c;
    float si = device != 0u ? sine[s0] : s;
    for (unsigned i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += blockDim.x * gridDim.x) {
        unsigned xi = x0 + i * incx;
        unsigned yi = y0 + i * incy;
        float a = x[xi];
        float b = y[yi];
        x[xi] = co * a + si * b;
        y[yi] = co * b - si * a;
    }
}

// Compare actual element addresses, so even and odd views of one allocation
// can be rotated together. Validated view endpoints fit unsigned 32 bits.
template<class T> struct TypedVectorRange {
    T* base;
    int64_t first, last, step;

    TypedVectorRange(BufferView<T> v, int n, int inc) : base(v.base) {
        int64_t end = v.offset + int64_t(n - 1) * inc;
        first = std::min<int64_t>(v.offset, end);
        last = std::max<int64_t>(v.offset, end);
        step = inc < 0 ? -int64_t(inc) : inc;
    }

    bool contains(BufferView<T> v) const {
        return base == v.base && first <= v.offset && v.offset <= last && (v.offset - first) % step == 0;
    }

    bool overlaps(const TypedVectorRange& b) const {
        if (base != b.base || first > b.last || b.first > last) return false;
        // Solve first + i*step = b.first (mod b.step) by extended Euclid.
        // Find the first solution in the intersecting address interval.
        int64_t a0 = step, a1 = b.step, u0 = 1, u1 = 0;
        while (a1) {
            int64_t q = a0 / a1;
            int64_t rem = a0 % a1, next = u0 - q * u1;
            a0 = a1;
            a1 = rem;
            u0 = u1;
            u1 = next;
        }
        int64_t delta = b.first - first;
        if (delta % a0) return false;
        int64_t period = b.step / a0;
        int64_t i = ((delta / a0) % period * u0) % period;
        if (i < 0) i += period;
        int64_t pos = first + i * step;
        int64_t stride = period * step;
        if (pos < b.first) pos += ((b.first - pos + stride - 1) / stride) * stride;
        return pos <= std::min(last, b.last);
    }
};

using VectorRange = TypedVectorRange<float>;

// The first launch writes one partial sum per block. A second launch
// sums those partials without floating-point atomics or a CPU reduction.
__global__ void reduce_kernel(unsigned n, const float* x, unsigned x0, unsigned incx,
                              const float* y, unsigned y0, unsigned incy, unsigned op,
                              float* result, unsigned start) {
    __shared__ float sums[128];
    unsigned lane = threadIdx.x;
    float sum = 0.0f;
    for (unsigned i = blockIdx.x * blockDim.x + lane; i < n; i += blockDim.x * gridDim.x) {
        float term = x[x0 + i * incx];
        if (op == 1u) term *= y[y0 + i * incy];
        if (op == 2u) term = fabsf(term);
        sum += term;
    }
    sums[lane] = sum;
    __syncthreads();
    for (unsigned step = 64u; step > 0u; step >>= 1u) {
        if (lane < step) sums[lane] += sums[lane + step];
        __syncthreads();
    }
    if (lane == 0u) result[start + blockIdx.x] = sums[0];
}

// A norm partial is represented as scale² * ssq. Rescale the smaller
// partial before adding, so squaring a finite input never overflows.
__global__ void norm_kernel(unsigned n, const float* x, unsigned x0, unsigned incx,
                            unsigned partials, float* result, unsigned start) {
    __shared__ float scales[128];
    __shared__ float sums[128];
    unsigned lane = threadIdx.x;
    float scale = 0.0f;
    float ssq = 0.0f;
    for (unsigned i = blockIdx.x * blockDim.x + lane; i < n; i += blockDim.x * gridDim.x) {
        // Mode 2 walks both components of a strided complex vector.
        unsigned index = partials == 2u ? x0 + (i / 2u) * incx + i % 2u : x0 + i * incx;
        float other = fabsf(x[index]);
        float weight = other == 0.0f ? 0.0f : 1.0f;
        if (partials == 1u) weight = x[index + 1u];
        if (other > scale) {
            float ratio = scale / other;
            ssq = weight + ssq * ratio * ratio;
            scale = other;
        } else if (scale == other) {
            ssq += weight;
        } else {
            float ratio = other / scale;
            ssq += weight * ratio * ratio;
        }
    }
    scales[lane] = scale;
    sums[lane] = ssq;
    __syncthreads();
    for (unsigned step = 64u; step > 0u; step >>= 1u) {
        if (lane < step) {
            float other = scales[lane + step];
            float weight = sums[lane + step];
            if (other > scale) {
                float ratio = scale / other;
                ssq = weight + ssq * ratio * ratio;
                scale = other;
            } else if (scale == other) {
                ssq += weight;
            } else {
                float ratio = other / scale;
                ssq += weight * ratio * ratio;
            }
            scales[lane] = scale;
            sums[lane] = ssq;
        }
        __syncthreads();
    }
    if (lane == 0u) {
        if (gridDim.x == 1u) result[start] = scale * sqrtf(ssq);
        else {
            result[start + 2u * blockIdx.x] = scale;
            result[start + 2u * blockIdx.x + 1u] = ssq;
        }
    }
}

enum class Reduction : unsigned { Sum, Dot, Absolute, Norm };

hipblasStatus_t reduce(hipblasHandle_t handle, Reduction op, int n, const float* x, int incx,
                       const float* y, int incy, float* result) {
    if (!handle) return HIPBLAS_STATUS_NOT_INITIALIZED;
    if (!result) return HIPBLAS_STATUS_INVALID_VALUE;
    auto ctx = static_cast<Context*>(handle);
    bool host = ctx->mode == HIPBLAS_POINTER_MODE_HOST;
    if (n <= 0 || (op != Reduction::Dot && incx <= 0)) {
        if (!host) return status(hipMemsetAsync(result, 0, sizeof(float), ctx->stream));
        *result = 0;
        return HIPBLAS_STATUS_SUCCESS;
    }
    View vx, dst{};
    if (!vector_view(x, n, incx, vx) || (!host && !view(result, 0, dst)))
        return HIPBLAS_STATUS_INVALID_VALUE;
    View vy = vx;
    if (op == Reduction::Dot && !vector_view(y, n, incy, vy)) return HIPBLAS_STATUS_INVALID_VALUE;
    unsigned count = std::min(max_partials, groups(n, 512));
    if ((host || count > 1) && !ctx->workspace) {
        auto err = hipMalloc(&ctx->workspace, (result_slot + 1) * sizeof(float));
        if (err != hipSuccess) return status(err);
    }
    if (host) dst = {ctx->workspace, result_slot};
    View partial = count == 1 ? dst : View{ctx->workspace, 0};
    auto pass = [&](bool first, View dest) {
        dim3 grid(first ? count : 1u);
        unsigned length = first ? static_cast<unsigned>(n) : count;
        View src = first ? vx : partial;
        if (op == Reduction::Norm) {
            return hipLaunchKernelGGL(norm_kernel, grid, dim3(128), 0, ctx->stream, length, src.base,
                                      src.offset, first ? incx : 2, !first, dest.base, dest.offset);
        }
        unsigned mode = static_cast<unsigned>(first ? op : Reduction::Sum);
        return hipLaunchKernelGGL(reduce_kernel, grid, dim3(128), 0, ctx->stream, length, src.base,
                                  src.offset, first ? incx : 1, vy.base, vy.offset, incy, mode,
                                  dest.base, dest.offset);
    };
    auto err = pass(true, partial);
    if (err == hipSuccess && count > 1) err = pass(false, dst);
    if (err != hipSuccess) return status(err);
    if (!host) return HIPBLAS_STATUS_SUCCESS;
    err = hipMemcpyAsync(result, dst.base + dst.offset, sizeof(float), hipMemcpyDeviceToHost, ctx->stream);
    return status(err == hipSuccess ? hipStreamSynchronize(ctx->stream) : err);
}

// Both passes retain the original logical index, so the tie break is
// independent of workgroup order and of the vector's storage stride.
__global__ void extrema_kernel(unsigned n, const float* x, unsigned x0, unsigned incx,
                               unsigned minimum, unsigned second, const int* partials,
                               int* result, unsigned start) {
    __shared__ unsigned keys[128];
    __shared__ unsigned indices[128];
    unsigned lane = threadIdx.x;
    unsigned best = 0u;
    unsigned index = 0xffffffffu;
    for (unsigned i = blockIdx.x * blockDim.x + lane; i < n; i += blockDim.x * gridDim.x) {
        unsigned j = i;
        if (second != 0u) j = unsigned(partials[i]) - 1u;
        // Signless IEEE words order magnitudes exactly, including subnormals.
        // NaNs rank below every number in either operation.
        unsigned bits = __float_as_uint(x[x0 + j * incx]) & 0x7fffffffu;
        unsigned key = 0u;
        if (bits <= 0x7f800000u) key = minimum != 0u ? 0x7f800001u - bits : bits + 1u;
        if (key > best || (key == best && j < index)) {
            best = key;
            index = j;
        }
    }
    keys[lane] = best;
    indices[lane] = index;
    __syncthreads();
    for (unsigned step = 64u; step > 0u; step >>= 1u) {
        if (lane < step) {
            unsigned key = keys[lane + step];
            unsigned j = indices[lane + step];
            if (key > best || (key == best && j < index)) {
                best = key;
                index = j;
                keys[lane] = best;
                indices[lane] = index;
            }
        }
        __syncthreads();
    }
    if (lane == 0u) result[start + blockIdx.x] = int(index + 1u);
}

hipblasStatus_t extrema(hipblasHandle_t handle, int n, const float* x, int incx,
                        int* result, bool minimum) {
    if (!handle) return HIPBLAS_STATUS_NOT_INITIALIZED;
    if (!result) return HIPBLAS_STATUS_INVALID_VALUE;
    auto ctx = static_cast<Context*>(handle);
    const bool host = ctx->mode == HIPBLAS_POINTER_MODE_HOST;
    BufferView<int> dst{};
    if (host) {
        hipStreamCaptureStatus capture;
        auto err = hipStreamIsCapturing(ctx->stream, &capture);
        if (err != hipSuccess) return status(err);
        if (capture != hipStreamCaptureStatusNone) return HIPBLAS_STATUS_NOT_SUPPORTED;
    } else if (!view(result, 0, dst)) {
        return HIPBLAS_STATUS_INVALID_VALUE;
    }
    if (n <= 0 || incx <= 0) {
        if (!host) return status(hipMemsetAsync(result, 0, sizeof(int), ctx->stream));
        *result = 0;
        return HIPBLAS_STATUS_SUCCESS;
    }
    View vx;
    if (!vector_view(x, n, incx, vx)) return HIPBLAS_STATUS_INVALID_VALUE;
    const unsigned count = std::min(max_partials, groups(n, 512));
    if ((host || count > 1) && !ctx->workspace) {
        auto err = hipMalloc(&ctx->workspace, (result_slot + 1) * sizeof(float));
        if (err != hipSuccess) return status(err);
    }
    auto scratch = reinterpret_cast<int*>(ctx->workspace);
    if (host) dst = {scratch, result_slot};
    // Store a single one-based index per workgroup. The second pass rereads
    // only those winning input values, at most max_partials elements.
    auto partial = count == 1 ? dst : BufferView<int>{scratch, 0};
    auto err = hipLaunchKernelGGL(extrema_kernel, count, 128, 0, ctx->stream, n, vx.base,
        vx.offset, incx, unsigned(minimum), 0u, partial.base, partial.base, partial.offset);
    if (err == hipSuccess && count > 1)
        err = hipLaunchKernelGGL(extrema_kernel, 1, 128, 0, ctx->stream, count, vx.base,
            vx.offset, incx, unsigned(minimum), 1u, partial.base, dst.base, dst.offset);
    if (err != hipSuccess || !host) return status(err);
    err = hipMemcpyAsync(result, dst.base + dst.offset, sizeof(int), hipMemcpyDeviceToHost, ctx->stream);
    return status(err == hipSuccess ? hipStreamSynchronize(ctx->stream) : err);
}

using ComplexView = BufferView<hipComplex>;

__global__ void complex_update(unsigned n, float ax, float ay, const float2* coefficient,
                               unsigned alpha0, unsigned device, const float2* x, unsigned x0,
                               unsigned ix, float2* y, unsigned y0, unsigned iy,
                               unsigned add, unsigned same) {
    float2 factor = make_float2(ax, ay);
    if (device != 0u) factor = coefficient[alpha0];
    if (add != 0u && factor.x == 0.0f && factor.y == 0.0f) return;
    for (unsigned i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) {
        unsigned pos = y0 + i * iy;
        float2 z = same != 0u ? y[pos] : x[x0 + i * ix];
        float real = factor.x * z.x - factor.y * z.y;
        float imag = factor.x * z.y + factor.y * z.x;
        if (add != 0u) {
            float2 old = y[pos];
            real += old.x;
            imag += old.y;
        }
        y[pos] = make_float2(real, imag);
    }
}

hipblasStatus_t updateComplex(hipblasHandle_t handle, int n, const hipComplex* alpha,
                              const hipComplex* x, int ix, hipComplex* y, int iy, bool add) {
    if (!handle) return HIPBLAS_STATUS_NOT_INITIALIZED;
    if (n <= 0 || (!add && ix <= 0)) return HIPBLAS_STATUS_SUCCESS;
    if (!alpha || !ix || !iy) return HIPBLAS_STATUS_INVALID_VALUE;
    auto ctx = static_cast<Context*>(handle);
    const bool device = ctx->mode == HIPBLAS_POINTER_MODE_DEVICE;
    hipComplex scale{};
    if (!device) {
        scale = *alpha;
        if (add && scale.x == 0 && scale.y == 0) return HIPBLAS_STATUS_SUCCESS;
    }
    ComplexView vx, vy;
    if (!vector_view(x, n, ix, vx) || !vector_view(y, n, iy, vy))
        return HIPBLAS_STATUS_INVALID_VALUE;
    ComplexView coeff = vx;
    if (device && !view(alpha, 0, coeff)) return HIPBLAS_STATUS_INVALID_VALUE;
    return status(hipLaunchKernelGGL(complex_update, groups(n, 128), 128, 0, ctx->stream, n,
                                     scale.x, scale.y, coeff.base, coeff.offset, device,
                                     vx.base, vx.offset, ix, vy.base, vy.offset, iy,
                                     add, x == y && ix == iy));
}

// A single grid-stride workgroup writes the two components together.
// Device-result capture therefore needs no handle-owned scratch buffer.
__global__ void complex_dot(unsigned n, const float2* x, unsigned x0, unsigned ix,
                            const float2* y, unsigned y0, unsigned iy, float sign,
                            float2* result, unsigned offset) {
    __shared__ float re[128];
    __shared__ float im[128];
    unsigned lane = threadIdx.x;
    float real = 0.0f;
    float imag = 0.0f;
    for (unsigned i = lane; i < n; i += 128u) {
        float2 a = x[x0 + i * ix];
        float2 b = y[y0 + i * iy];
        float ai = sign * a.y;
        real += a.x * b.x - ai * b.y;
        imag += a.x * b.y + ai * b.x;
    }
    re[lane] = real;
    im[lane] = imag;
    __syncthreads();
    for (unsigned step = 64u; step > 0u; step >>= 1u) {
        if (lane < step) {
            re[lane] += re[lane + step];
            im[lane] += im[lane + step];
        }
        __syncthreads();
    }
    if (lane == 0u) result[offset] = make_float2(re[0], im[0]);
}

template<class Result>
hipblasStatus_t reduceComplex(hipblasHandle_t handle, int n, const hipComplex* x, int ix,
                              const hipComplex* y, int iy, bool conjugate, Result* result) {
    if (!handle) return HIPBLAS_STATUS_NOT_INITIALIZED;
    if (!result) return HIPBLAS_STATUS_INVALID_VALUE;
    constexpr bool norm = std::is_same_v<Result, float>;
    auto ctx = static_cast<Context*>(handle);
    const bool host = ctx->mode == HIPBLAS_POINTER_MODE_HOST;
    if (host) {
        hipStreamCaptureStatus capture;
        auto err = hipStreamIsCapturing(ctx->stream, &capture);
        if (err != hipSuccess) return status(err);
        if (capture != hipStreamCaptureStatusNone) return HIPBLAS_STATUS_NOT_SUPPORTED;
    }
    if (n <= 0 || (norm && ix <= 0)) {
        if (!host) return status(hipMemsetAsync(result, 0, sizeof(Result), ctx->stream));
        *result = Result{};
        return HIPBLAS_STATUS_SUCCESS;
    }
    ComplexView vx, vy;
    BufferView<Result> dst{};
    if (!vector_view(x, n, ix, vx) || (!norm && !vector_view(y, n, iy, vy)) ||
        (!host && !view(result, 0, dst))) return HIPBLAS_STATUS_INVALID_VALUE;
    if (host) {
        if (!ctx->workspace) {
            auto err = hipMalloc(&ctx->workspace, (result_slot + 1) * sizeof(float));
            if (err != hipSuccess) return status(err);
        }
        dst = {reinterpret_cast<Result*>(ctx->workspace), 0};
    }
    hipError_t err;
    if constexpr (norm) {
        if (uint64_t(vx.offset) + uint64_t(n-1) * ix >= UINT32_MAX / 2)
            return HIPBLAS_STATUS_INVALID_VALUE;
        err = hipLaunchKernelGGL(norm_kernel, 1, 128, 0, ctx->stream, unsigned(n) * 2u,
                                 reinterpret_cast<const float*>(vx.base), vx.offset * 2u,
                                 unsigned(ix) * 2u, 2u, dst.base, dst.offset);
    } else {
        err = hipLaunchKernelGGL(complex_dot, 1, 128, 0, ctx->stream, n,
                                 vx.base, vx.offset, ix, vy.base, vy.offset, iy,
                                 conjugate ? -1.0f : 1.0f, dst.base, dst.offset);
    }
    if (err != hipSuccess) return status(err);
    if (!host) return HIPBLAS_STATUS_SUCCESS;
    err = hipMemcpyAsync(result, dst.base, sizeof(Result), hipMemcpyDeviceToHost, ctx->stream);
    return status(err == hipSuccess ? hipStreamSynchronize(ctx->stream) : err);
}

bool operation(hipblasOperation_t op) {
    return op == HIPBLAS_OP_N || op == HIPBLAS_OP_T || op == HIPBLAS_OP_C;
}

uint64_t last_element(int rows, int cols, int ld) {
    return uint64_t(cols - 1) * ld + rows - 1;
}

template<class T>
bool matrix_view(const T* ptr, int rows, int cols, int ld, int count, long long stride,
                 bool output, BufferView<T>& result) {
    return batch_view(ptr, last_element(rows, cols, ld), count, stride, output, result);
}

// Add row i to this bias for a stored (i,j) in column-packed storage.
// The host validates the final offset in 64 bits. Halve the even factor
// first so an intermediate product cannot overflow a 32-bit shader index.
__device__ unsigned packed_bias(unsigned n, unsigned upper, unsigned j) {
    unsigned factor = upper != 0u ? j + 1u : 2u * n - j - 1u;
    return (j & 1u) == 0u ? (j / 2u) * factor : j * (factor / 2u);
}

// Each selected matrix element has one writer. Do not mirror the update
// into the other triangle, which may hold unrelated application data.
__global__ void ssyr_kernel(unsigned n, unsigned upper, const float* x, unsigned x0, unsigned incx,
                            float* a, unsigned a0, unsigned lda, float hostAlpha,
                            const float* alphaPtr, unsigned p0, unsigned device) {
    float alpha = device != 0u ? alphaPtr[p0] : hostAlpha;
    if (alpha == 0.0f) return;
    for (unsigned col = blockIdx.y * blockDim.y + threadIdx.y; col < n; col += gridDim.y * blockDim.y) {
        float factor = alpha * x[x0 + col * incx];
        unsigned bias = lda == 0u ? packed_bias(n, upper, col) : col * lda;
        for (unsigned row = blockIdx.x * blockDim.x + threadIdx.x; row < n; row += gridDim.x * blockDim.x) {
            if (upper != 0u ? row <= col : row >= col)
                a[a0 + row + bias] += x[x0 + row * incx] * factor;
        }
    }
}

// SYR2 and SPR2 combine both cross terms in one dispatch and write the diagonal
// once, including both terms even when x and y share their storage.
__global__ void ssyr2_kernel(unsigned n, unsigned upper, const float* x, unsigned x0, unsigned incx,
                             const float* y, unsigned y0, unsigned incy, float* a, unsigned a0,
                             unsigned lda, float hostAlpha, const float* alphaPtr, unsigned p0,
                             unsigned device) {
    float alpha = device != 0u ? alphaPtr[p0] : hostAlpha;
    if (alpha == 0.0f) return;
    for (unsigned col = blockIdx.y * blockDim.y + threadIdx.y; col < n; col += gridDim.y * blockDim.y) {
        float sx = alpha * x[x0 + col * incx];
        float sy = alpha * y[y0 + col * incy];
        unsigned bias = lda == 0u ? packed_bias(n, upper, col) : col * lda;
        for (unsigned row = blockIdx.x * blockDim.x + threadIdx.x; row < n; row += gridDim.x * blockDim.x) {
            if (upper != 0u ? row <= col : row >= col)
                a[a0 + row + bias] += x[x0 + row * incx] * sy + y[y0 + row * incy] * sx;
        }
    }
}

// The stored index ku + row - col + col*lda is affine in both
// coordinates. Swap strides and band widths for a transposed product.
// Trim each row to the logical matrix so unused corners are never read.
__global__ void sgbmv_kernel(unsigned rows, unsigned inner, unsigned below, unsigned above,
                             const float* a, unsigned diagonal, unsigned ar, unsigned ac,
                             const float* x, unsigned x0, unsigned incx, float* y, unsigned y0,
                             unsigned incy, float hostAlpha, float hostBeta, const float* alphaPtr,
                             unsigned p0, const float* betaPtr, unsigned q0, unsigned device) {
    float alpha = device != 0u ? alphaPtr[p0] : hostAlpha;
    float beta = device != 0u ? betaPtr[q0] : hostBeta;
    if (alpha == 0.0f && beta == 1.0f) return;
    for (unsigned row = blockIdx.x * blockDim.x + threadIdx.x; row < rows; row += gridDim.x * blockDim.x) {
        float value = 0.0f;
        if (alpha != 0.0f) {
            unsigned first = row > below ? row - below : 0u;
            unsigned limit = row + above + 1u;
            unsigned end = limit < inner ? limit : inner;
            float sum = 0.0f;
            for (unsigned col = first; col < end; ++col)
                sum += a[diagonal + row * ar + col * ac] * x[x0 + col * incx];
            value = alpha * sum;
        }
        unsigned pos = y0 + row * incy;
        if (beta != 0.0f) value += beta * y[pos];
        y[pos] = value;
    }
}

// Reflect the row and column across the diagonal before loading A. The
// unused triangle may contain arbitrary data, including NaNs.
__global__ void ssymv_kernel(unsigned n, unsigned upper, unsigned bandwidth, unsigned isPacked,
                             const float* a, unsigned diagonal, unsigned pitch,
                             const float* x, unsigned x0, unsigned incx, float* y, unsigned y0,
                             unsigned incy, float hostAlpha, float hostBeta, const float* alphaPtr,
                             unsigned p0, const float* betaPtr, unsigned q0, unsigned device) {
    float alpha = device != 0u ? alphaPtr[p0] : hostAlpha;
    float beta = device != 0u ? betaPtr[q0] : hostBeta;
    if (alpha == 0.0f && beta == 1.0f) return;
    for (unsigned row = blockIdx.x * blockDim.x + threadIdx.x; row < n; row += gridDim.x * blockDim.x) {
        float value = 0.0f;
        if (alpha != 0.0f) {
            float sum = 0.0f;
            unsigned first = row > bandwidth ? row - bandwidth : 0u;
            unsigned limit = row + bandwidth + 1u;
            unsigned end = limit < n ? limit : n;
            for (unsigned col = first; col < end; ++col) {
                bool stored = upper != 0u ? row <= col : row >= col;
                unsigned i = stored ? row : col;
                unsigned j = stored ? col : row;
                unsigned pos = i + (isPacked != 0u ? packed_bias(n, upper, j) : j * pitch);
                sum += a[diagonal + pos] * x[x0 + col * incx];
            }
            value = alpha * sum;
        }
        unsigned yi = y0 + row * incy;
        if (beta != 0.0f) value += beta * y[yi];
        y[yi] = value;
    }
}

// Fold the side into two vector strides. With incx == 0 both strides
// vanish, so the same device element scales every matrix entry.
__global__ void sdgmm_kernel(unsigned m, unsigned n, const float* a, unsigned a0, unsigned lda,
                             const float* x, unsigned x0, unsigned xr, unsigned xc,
                             float* c, unsigned c0, unsigned ldc) {
    for (unsigned col = blockIdx.y * blockDim.y + threadIdx.y; col < n; col += gridDim.y * blockDim.y) {
        for (unsigned row = blockIdx.x * blockDim.x + threadIdx.x; row < m; row += gridDim.x * blockDim.x) {
            float value = a[a0 + row + col * lda] * x[x0 + row * xr + col * xc];
            c[c0 + row + col * ldc] = value;
        }
    }
}

// For AB each output uses a column of B. For BA it uses a row of B
// and symmetry lets us read the corresponding row of A in either case.
__global__ void ssymm_kernel(unsigned m, unsigned n, unsigned order, unsigned right, unsigned upper,
                             const float* a, unsigned a0, unsigned lda, const float* b, unsigned b0,
                             unsigned ldb, float* c, unsigned c0, unsigned ldc, float hostAlpha,
                             float hostBeta, const float* alphaPtr, unsigned p0,
                             const float* betaPtr, unsigned q0, unsigned device) {
    float alpha = hostAlpha;
    float beta = hostBeta;
    if (device != 0u) {
        if (order != 0u) alpha = alphaPtr[p0];
        beta = betaPtr[q0];
    }
    if (alpha == 0.0f && beta == 1.0f) return;
    unsigned step = right != 0u ? ldb : 1u;
    for (unsigned col = blockIdx.y * blockDim.y + threadIdx.y; col < n; col += gridDim.y * blockDim.y) {
        for (unsigned row = blockIdx.x * blockDim.x + threadIdx.x; row < m; row += gridDim.x * blockDim.x) {
            float value = 0.0f;
            if (alpha != 0.0f) {
                unsigned i = right != 0u ? col : row;
                unsigned start = b0 + (right != 0u ? row : col * ldb);
                float sum = 0.0f;
                for (unsigned k = 0u; k < order; ++k) {
                    bool stored = upper != 0u ? i <= k : i >= k;
                    unsigned pos = stored ? i + k * lda : k + i * lda;
                    sum += a[a0 + pos] * b[start + k * step];
                }
                value = alpha * sum;
            }
            unsigned dest = c0 + row + col * ldc;
            if (beta != 0.0f) value += beta * c[dest];
            c[dest] = value;
        }
    }
}

// One writer per output element. For a legal in-place operand that same
// lane is its only reader. Zero coefficients skip the corresponding loads.
__global__ void sgeam_kernel(unsigned m, unsigned n, const float* a, unsigned a0, unsigned ar,
                             unsigned ac, const float* b, unsigned b0, unsigned br, unsigned bc,
                             float* c, unsigned c0, unsigned ldc, float hostAlpha, float hostBeta,
                             const float* alphaPtr, unsigned x0, const float* betaPtr, unsigned y0,
                             unsigned device) {
    float alpha = device != 0u ? alphaPtr[x0] : hostAlpha;
    float beta = device != 0u ? betaPtr[y0] : hostBeta;
    for (unsigned col = blockIdx.y * blockDim.y + threadIdx.y; col < n; col += gridDim.y * blockDim.y) {
        for (unsigned row = blockIdx.x * blockDim.x + threadIdx.x; row < m; row += gridDim.x * blockDim.x) {
            float result = 0.0f;
            if (alpha != 0.0f) result = alpha * a[a0 + row * ar + col * ac];
            if (beta != 0.0f) result += beta * b[b0 + row * br + col * bc];
            c[c0 + row + col * ldc] = result;
        }
    }
}

// Each active lane writes a selected entry. The caller may store
// unrelated data in the opposite triangle.
__global__ void ssyrk_kernel(unsigned n, unsigned k, unsigned upper, const float* a,
                             unsigned a0, unsigned ar, unsigned ac, float* c, unsigned c0,
                             unsigned ldc, unsigned batches, unsigned sa, unsigned sc,
                             float hostAlpha, float hostBeta, const float* alphaPtr, unsigned x0,
                             const float* betaPtr, unsigned y0, unsigned device) {
    float alpha = hostAlpha;
    float beta = hostBeta;
    if (device != 0u) {
        if (k != 0u) alpha = alphaPtr[x0];
        beta = betaPtr[y0];
        if (alpha == 0.0f && beta == 1.0f) return;
    }
    for (unsigned batch = blockIdx.z; batch < batches; batch += gridDim.z) {
        unsigned ai = a0 + batch * sa;
        unsigned ci = c0 + batch * sc;
        for (unsigned col = blockIdx.y * blockDim.y + threadIdx.y; col < n; col += gridDim.y * blockDim.y) {
            for (unsigned row = blockIdx.x * blockDim.x + threadIdx.x; row < n; row += gridDim.x * blockDim.x) {
                if (upper != 0u ? row <= col : row >= col) {
                    unsigned pos = ci + row + col * ldc;
                    float value = 0.0f;
                    if (alpha != 0.0f) {
                        float sum = 0.0f;
                        for (unsigned p = 0u; p < k; ++p)
                            sum += a[ai + row * ar + p * ac] * a[ai + col * ar + p * ac];
                        value = alpha * sum;
                    }
                    if (beta != 0.0f) value += beta * c[pos];
                    c[pos] = value;
                }
            }
        }
    }
}

// Accumulate both dot products before applying beta. Each selected entry
// is written once, including diagonal entries where both dots are equal.
__global__ void ssyr2k_kernel(unsigned n, unsigned k, unsigned upper,
                              const float* a, unsigned a0, unsigned ar, unsigned ac,
                              const float* b, unsigned b0, unsigned br, unsigned bc,
                              float* c, unsigned c0, unsigned ldc, float hostAlpha, float hostBeta,
                              const float* alphaPtr, unsigned x0, const float* betaPtr, unsigned y0,
                              unsigned device, unsigned batches, unsigned sa, unsigned sb, unsigned sc) {
    float alpha = hostAlpha;
    float beta = hostBeta;
    if (device != 0u) {
        if (k != 0u) alpha = alphaPtr[x0];
        beta = betaPtr[y0];
    }
    if (alpha == 0.0f && beta == 1.0f) return;
    for (unsigned batch = blockIdx.z; batch < batches; batch += gridDim.z) {
        unsigned ai = a0 + batch * sa;
        unsigned bi = b0 + batch * sb;
        unsigned ci = c0 + batch * sc;
        for (unsigned col = blockIdx.y * blockDim.y + threadIdx.y; col < n; col += gridDim.y * blockDim.y) {
            for (unsigned row = blockIdx.x * blockDim.x + threadIdx.x; row < n; row += gridDim.x * blockDim.x) {
                if (upper != 0u ? row <= col : row >= col) {
                    float value = 0.0f;
                    if (alpha != 0.0f) {
                        float ab = 0.0f;
                        float ba = 0.0f;
                        for (unsigned p = 0u; p < k; ++p) {
                            ab += a[ai + row * ar + p * ac] * b[bi + col * br + p * bc];
                            ba += b[bi + row * br + p * bc] * a[ai + col * ar + p * ac];
                        }
                        value = alpha * ab + alpha * ba;
                    }
                    unsigned pos = ci + row + col * ldc;
                    if (beta != 0.0f) value += beta * c[pos];
                    c[pos] = value;
                }
            }
        }
    }
}

// Each lane owns the same vector positions throughout the operation.
// For a solve, broadcast the newly solved component and subtract its
// contribution from the remaining equations. For a product, reverse the
// traversal so the broadcast reads an original, still untouched value.
__global__ void triangular_vector_kernel(unsigned n, const float* a, unsigned a0,
    unsigned ar, unsigned ac, float* x, unsigned x0, unsigned incx,
    unsigned lower, unsigned unit, unsigned solve, unsigned bandwidth,
    unsigned isPacked, unsigned upper) {
    __shared__ float pivot[1];
    unsigned lane = threadIdx.x;
    for (unsigned step = 0u; step < n; ++step) {
        unsigned j = lower == solve ? step : n - 1u - step;
        // For packed storage, ar == 0 means the stored column varies
        // with i after transposition. Otherwise all lanes share column j.
        unsigned column = a0 + (isPacked != 0u && ac == 0u ? packed_bias(n, upper, j) : j * ac);
        bool packedTranspose = isPacked != 0u && ar == 0u;
        if (lane == j % blockDim.x) {
            unsigned pos = x0 + j * incx;
            float original = x[pos];
            float value = original;
            if (unit == 0u) {
                float d = a[column + (packedTranspose ? packed_bias(n, upper, j) : j * ar)];
                value = solve != 0u ? original / d : original * d;
                x[pos] = value;
            }
            pivot[0] = solve != 0u ? -value : original;
        }
        __syncthreads();
        unsigned first = lower != 0u ? j + 1u : (j > bandwidth ? j - bandwidth : 0u);
        unsigned limit = j + bandwidth + 1u;
        unsigned end = lower != 0u ? (limit < n ? limit : n) : j;
        unsigned begin = (first / blockDim.x) * blockDim.x;
        for (unsigned i = begin + lane; i < end; i += blockDim.x) {
            if (i >= first) {
                unsigned offset = packedTranspose ? packed_bias(n, upper, i) : i * ar;
                x[x0 + i * incx] += a[column + offset] * pivot[0];
            }
        }
        __syncthreads();
    }
}

// Treat a right product as a left product on transposed views. In-place
// launches use exactly one lane per independent vector. Traversing lower
// products backwards (upper forwards) preserves all unread source entries.
__global__ void strmm_kernel(unsigned order, unsigned systems, const float* a, unsigned a0,
                             unsigned ar, unsigned ac, const float* b, unsigned b0, unsigned br,
                             unsigned bc, float* c, unsigned c0, unsigned cr, unsigned cc,
                             unsigned lower, unsigned unit, float hostAlpha, const float* coeff,
                             unsigned coeff0, unsigned device, unsigned inplace) {
    float alpha = device != 0u ? coeff[coeff0] : hostAlpha;
    for (unsigned j = blockIdx.y * blockDim.y + threadIdx.y; j < systems; j += gridDim.y * blockDim.y) {
        unsigned src = b0 + j * bc;
        unsigned dst = c0 + j * cc;
        for (unsigned i = blockIdx.x * blockDim.x + threadIdx.x; i < order; i += gridDim.x * blockDim.x) {
            unsigned row = lower != 0u ? order - 1u - i : i;
            float result = 0.0f;
            if (alpha != 0.0f) {
                unsigned begin = lower != 0u ? 0u : row;
                unsigned end = lower != 0u ? row + 1u : order;
                float sum = 0.0f;
                for (unsigned k = begin; k < end; ++k) {
                    float element = 1.0f;
                    if (unit == 0u || k != row) element = a[a0 + row * ar + k * ac];
                    float value = inplace != 0u ? c[dst + k * cr] : b[src + k * br];
                    sum += element * value;
                }
                result = alpha * sum;
            }
            c[dst + row * cr] = result;
        }
    }
}

// Read four complete systems into shared memory before any in-place
// stores. Adjacent rows reuse the same input vector on each step.
__global__ void strmm_panel(const float* a, unsigned a0, unsigned ar, unsigned ac,
                            const float* b, unsigned b0, unsigned br, unsigned bc,
                            float* c, unsigned c0, unsigned cr, unsigned cc,
                            unsigned lower, unsigned unit, float alpha) {
    __shared__ float rhs[256];
    unsigned row = threadIdx.x;
    unsigned src = b0 + blockIdx.x * 4u * bc + row * br;
    unsigned dst = c0 + blockIdx.x * 4u * cc + row * cr;
    for (unsigned j = 0u; j < 4u; ++j) rhs[row + 64u * j] = b[src + j * bc];
    __syncthreads();
    float x = 0.0f, y = 0.0f, z = 0.0f, w = 0.0f;
    unsigned start = lower != 0u ? 0u : row;
    unsigned end = lower != 0u ? row + 1u : 64u;
    for (unsigned k = start; k < end; ++k) {
        float element = 1.0f;
        if (unit == 0u || row != k) element = a[a0 + row * ar + k * ac];
        x += element * rhs[k];
        y += element * rhs[k + 64u];
        z += element * rhs[k + 128u];
        w += element * rhs[k + 192u];
    }
    c[dst] = alpha * x;
    c[dst + cc] = alpha * y;
    c[dst + 2u * cc] = alpha * z;
    c[dst + 3u * cc] = alpha * w;
}

// A full panel keeps two residuals per lane. Publish each pivot once
// and reuse the same triangular coefficient across both systems.
__global__ void strsm_panel(const float* a, unsigned a0, unsigned ar, unsigned ac,
                            float* b, unsigned b0, unsigned step, unsigned pitch,
                            unsigned lower, unsigned unit, float alpha) {
    __shared__ float pivots[128];
    unsigned i = threadIdx.x;
    unsigned row = lower != 0u ? i : 63u - i;
    unsigned pos = b0 + blockIdx.x * 2u * pitch + row * step;
    unsigned ai = a0 + row * ar;
    float x = alpha * b[pos];
    float y = alpha * b[pos + pitch];
    float diagonal = 1.0f;
    if (unit == 0u) diagonal = a[ai + row * ac];
    for (unsigned j = 0u; j < 64u; ++j) {
        unsigned col = lower != 0u ? j : 63u - j;
        float element = 0.0f;
        if (i > j) element = a[ai + col * ac];
        if (i == j) {
            x /= diagonal;
            y /= diagonal;
            pivots[j] = x;
            pivots[j + 64u] = y;
        }
        __syncthreads();
        if (i > j) {
            x -= element * pivots[j];
            y -= element * pivots[j + 64u];
        }
    }
    b[pos] = x;
    b[pos + pitch] = y;
}

// One invocation performs substitution for one independent right-hand
// side. Previously solved components stay in B and have a single owner.
// For right-side solves, the host passes strides for the transposed equation.
__global__ void strsm_kernel(unsigned order, unsigned systems, const float* a, unsigned a0,
                             unsigned ar, unsigned ac, float* b, unsigned b0, unsigned step,
                             unsigned pitch, unsigned lower, unsigned unit, float hostAlpha,
                             const float* coefficient, unsigned coeff0, unsigned device,
                             unsigned scaled) {
    float alpha = device != 0u ? coefficient[coeff0] : hostAlpha;
    if (scaled != 0u && alpha != 0.0f) alpha = 1.0f;
    for (unsigned rhs = blockIdx.x * blockDim.x + threadIdx.x; rhs < systems;
         rhs += blockDim.x * gridDim.x) {
        unsigned start = b0 + rhs * pitch;
        for (unsigned i = 0u; i < order; ++i) {
            unsigned row = lower != 0u ? i : order - 1u - i;
            unsigned pos = start + row * step;
            float value = 0.0f;
            if (alpha != 0.0f) {
                value = alpha * b[pos];
                unsigned ai = a0 + row * ar;
                for (unsigned j = 0u; j < i; ++j) {
                    unsigned col = lower != 0u ? j : order - 1u - j;
                    value -= a[ai + col * ac] * b[start + col * step];
                }
                if (unit == 0u)
                    value /= a[ai + row * ac];
            }
            b[pos] = value;
        }
    }
}

__global__ void sgemm_kernel(unsigned m, unsigned n, unsigned k, float alpha,
                             const float* a, unsigned a0, unsigned ar, unsigned ac,
                             const float* b, unsigned b0, unsigned br, unsigned bc,
                             float beta, float* c, unsigned c0, unsigned cr, unsigned ldc,
                             unsigned batches, unsigned sa, unsigned sb, unsigned sc) {
    for (unsigned batch = blockIdx.z; batch < batches; batch += gridDim.z) {
        unsigned ai = a0 + batch * sa;
        unsigned bi = b0 + batch * sb;
        unsigned ci = c0 + batch * sc;
        for (unsigned col = blockIdx.y * blockDim.y + threadIdx.y; col < n; col += gridDim.y * blockDim.y) {
            for (unsigned row = blockIdx.x * blockDim.x + threadIdx.x; row < m; row += gridDim.x * blockDim.x) {
                float sum = 0.0f;
                for (unsigned p = 0u; p < k; ++p)
                    sum += a[ai + row * ar + p * ac] * b[bi + p * br + col * bc];
                unsigned i = ci + col * ldc + row * cr;
                // BLAS permits uninitialized C when beta is zero, including NaNs.
                float result = alpha * sum;
                if (beta != 0.0f) result += beta * c[i];
                c[i] = result;
            }
        }
    }
}

// The imaginary diagonal is implicitly zero on input. Never feed its
// storage into the arithmetic, even if it contains a NaN.
__global__ void cher_kernel(unsigned n, unsigned upper, float hostAlpha, const float* coefficient,
    unsigned p0, unsigned device, const float2* x, unsigned x0, unsigned incx,
    float2* a, unsigned a0, unsigned lda) {
    float alpha = device != 0u ? coefficient[p0] : hostAlpha;
    if (alpha == 0.0f) return;
    for (unsigned j = blockIdx.y * blockDim.y + threadIdx.y; j < n; j += gridDim.y * blockDim.y) {
        float2 v = x[x0 + j * incx];
        for (unsigned i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) {
            if (upper != 0u ? i <= j : i >= j) {
                float2 u = x[x0 + i * incx];
                unsigned pos = a0 + i + j * lda;
                float2 old = a[pos];
                float real = old.x + alpha * (u.x * v.x + u.y * v.y);
                float imag = i == j ? 0.0f : old.y + alpha * (u.y * v.x - u.x * v.y);
                a[pos] = make_float2(real, imag);
            }
        }
    }
}

// GERC conjugates y before scaling by alpha. Each lane owns one
// matrix entry and the x and y vectors can share their storage.
__global__ void cger_kernel(unsigned m, unsigned n, float ax, float ay,
    const float2* coefficient, unsigned p0, unsigned device, const float2* x, unsigned x0,
    unsigned incx, const float2* y, unsigned y0, unsigned incy, float signY,
    float2* a, unsigned a0, unsigned lda) {
    float2 alpha = make_float2(ax, ay);
    if (device != 0u) alpha = coefficient[p0];
    if (alpha.x == 0.0f && alpha.y == 0.0f) return;
    for (unsigned j = blockIdx.y * blockDim.y + threadIdx.y; j < n; j += gridDim.y * blockDim.y) {
        float2 v = y[y0 + j * incy];
        float vi = signY * v.y;
        float real = alpha.x * v.x - alpha.y * vi;
        float imag = alpha.x * vi + alpha.y * v.x;
        for (unsigned i = blockIdx.x * blockDim.x + threadIdx.x; i < m; i += gridDim.x * blockDim.x) {
            float2 u = x[x0 + i * incx];
            unsigned pos = a0 + i + j * lda;
            float2 old = a[pos];
            a[pos] = make_float2(old.x + (u.x * real - u.y * imag),
                                 old.y + (u.x * imag + u.y * real));
        }
    }
}

// Only the selected triangle is defined. The reflected entry is its
// complex conjugate, and a diagonal entry contributes only its real part.
__global__ void chemv_kernel(unsigned n, unsigned upper, unsigned rowMajor, const float2* a, unsigned a0,
    unsigned lda, const float2* x, unsigned x0, unsigned incx, float2* y, unsigned y0,
    unsigned incy, float ax, float ay, float bx, float by, const float2* alphaPtr,
    unsigned p0, const float2* betaPtr, unsigned q0, unsigned device,
    unsigned batches, unsigned sa, unsigned sx, unsigned sy) {
    float2 alpha = make_float2(ax, ay);
    float2 beta = make_float2(bx, by);
    if (device != 0u) {
        alpha = alphaPtr[p0];
        beta = betaPtr[q0];
    }
    bool product = alpha.x != 0.0f || alpha.y != 0.0f;
    if (!product && beta.x == 1.0f && beta.y == 0.0f) return;
    for (unsigned batch = blockIdx.z; batch < batches; batch += gridDim.z) {
        for (unsigned i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) {
            float real = 0.0f;
            float imag = 0.0f;
            if (product) {
                float rx = 0.0f;
                float ry = 0.0f;
                for (unsigned j = 0u; j < n; ++j) {
                    bool stored = upper != 0u ? i <= j : i >= j;
                    unsigned index = stored ? i + j * lda : j + i * lda;
                    float2 u = a[a0 + batch * sa + index];
                    float2 v = x[x0 + batch * sx + j * incx];
                    // A row-major view transposes the stored triangle, which
                    // reverses which half requires conjugation.
                    bool conjugate = rowMajor != 0u ? stored : !stored;
                    float ui = i == j ? 0.0f : (conjugate ? -u.y : u.y);
                    rx += u.x * v.x - ui * v.y;
                    ry += u.x * v.y + ui * v.x;
                }
                real = alpha.x * rx - alpha.y * ry;
                imag = alpha.x * ry + alpha.y * rx;
            }
            unsigned pos = y0 + batch * sy + i * incy;
            if (beta.x != 0.0f || beta.y != 0.0f) {
                float2 old = y[pos];
                real += beta.x * old.x - beta.y * old.y;
                imag += beta.x * old.y + beta.y * old.x;
            }
            y[pos] = make_float2(real, imag);
        }
    }
}

// The matrix strides describe op(A). Only the matrix's imaginary
// component changes sign for conjugate transpose.
__global__ void cgemv_kernel(unsigned rows, unsigned inner, const float2* a, unsigned a0,
    unsigned ar, unsigned ac, float signA, const float2* x, unsigned x0, unsigned incx,
    float2* y, unsigned y0, unsigned incy, float ax, float ay, float bx, float by,
    const float2* alphaPtr, unsigned p0, const float2* betaPtr, unsigned q0, unsigned device,
    unsigned batches, unsigned sa, unsigned sx, unsigned sy) {
    float2 alpha = make_float2(ax, ay);
    float2 beta = make_float2(bx, by);
    if (device != 0u) {
        alpha = alphaPtr[p0];
        beta = betaPtr[q0];
    }
    bool product = alpha.x != 0.0f || alpha.y != 0.0f;
    if (!product && beta.x == 1.0f && beta.y == 0.0f) return;
    for (unsigned batch = blockIdx.z; batch < batches; batch += gridDim.z) {
        for (unsigned i = blockIdx.x * blockDim.x + threadIdx.x; i < rows; i += gridDim.x * blockDim.x) {
            float real = 0.0f;
            float imag = 0.0f;
            if (product) {
                float rx = 0.0f;
                float ry = 0.0f;
                for (unsigned j = 0u; j < inner; ++j) {
                    float2 u = a[a0 + batch * sa + i * ar + j * ac];
                    float2 v = x[x0 + batch * sx + j * incx];
                    float ui = signA * u.y;
                    rx += u.x * v.x - ui * v.y;
                    ry += u.x * v.y + ui * v.x;
                }
                real = alpha.x * rx - alpha.y * ry;
                imag = alpha.x * ry + alpha.y * rx;
            }
            unsigned pos = y0 + batch * sy + i * incy;
            if (beta.x != 0.0f || beta.y != 0.0f) {
                float2 old = y[pos];
                real += beta.x * old.x - beta.y * old.y;
                imag += beta.x * old.y + beta.y * old.x;
            }
            y[pos] = make_float2(real, imag);
        }
    }
}

// Strides and offsets count complex elements. The signs encode conjugation
// independently of the row and column strides that implement transposition.
// Each batch contributes three consecutive matrices in the original stored
// orientation. Keep transpose in SGEMM so both split kernels read contiguously.
__global__ void complex_split(const float2* src, unsigned offset, unsigned ld, unsigned stride,
                              float sign, unsigned rows, unsigned cols,
                              float* dst, unsigned base) {
    unsigned batch = blockIdx.z;
    unsigned size = rows * cols;
    unsigned r = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned c = blockIdx.y * blockDim.y + threadIdx.y;
    if (r < rows && c < cols) {
        float2 v = src[offset + batch * stride + c * ld + r];
        unsigned i = base + batch * 3u * size + c * rows + r;
        float im = v.y * sign;
        dst[i] = v.x;
        dst[i + size] = im;
        dst[i + 2u * size] = v.x + im;
    }
}

__global__ void complex_join(const float* products, unsigned base, unsigned m, unsigned n,
                             float ax, float ay, float bx, float by,
                             float2* c, unsigned c0, unsigned ldc, unsigned stride) {
    unsigned batch = blockIdx.z;
    unsigned row = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned col = blockIdx.y * blockDim.y + threadIdx.y;
    if (row < m && col < n) {
        unsigned size = m * n;
        unsigned i = base + batch * 3u * size + col * m + row;
        float p1 = products[i], p2 = products[i + size];
        float real = p1 - p2;
        float imag = products[i + 2u * size] - p1 - p2;
        float rx = ax * real - ay * imag;
        float ry = ax * imag + ay * real;
        unsigned pos = c0 + batch * stride + col * ldc + row;
        if (bx != 0.0f || by != 0.0f) {
            float2 old = c[pos];
            rx += bx * old.x - by * old.y;
            ry += bx * old.y + by * old.x;
        }
        c[pos] = make_float2(rx, ry);
    }
}

// Gauss's three products share a single strided SGEMM launch. Keep the
// allocation within Vulkan's minimum storage buffer range, and never capture
// a pointer whose lifetime depends on the handle or a later resize.
hipError_t complex_gemm(Context* ctx, bool ta, bool tb, unsigned m, unsigned n, unsigned k,
                        hipComplex alpha, BufferView<hipComplex> a, int lda, unsigned sa, float signA,
                        BufferView<hipComplex> b, int ldb, unsigned sb, float signB,
                        hipComplex beta, BufferView<hipComplex> c, int ldc, unsigned sc,
                        unsigned batches, bool& handled) {
    if (std::min({m, n, k}) < 64 || batches > 65535 / 3) return hipSuccess;
    const uint64_t sizeA = uint64_t(m) * k, sizeB = uint64_t(n) * k, sizeC = uint64_t(m) * n;
    const unsigned count = batches * 3;
    if (sizeA + sizeB + sizeC > (128u << 20) / sizeof(float) / count) return hipSuccess;
    hipStreamCaptureStatus capture;
    auto err = hipStreamIsCapturing(ctx->stream, &capture);
    if (err != hipSuccess || capture != hipStreamCaptureStatusNone) return err;
    size_t needed = count * (sizeA + sizeB + sizeC);
    if (ctx->planeCapacity < needed) {
        if (auto e = hipFree(ctx->planes)) return e;
        ctx->planes = nullptr;
        ctx->planeCapacity = 0;
        if (auto e = hipMalloc(&ctx->planes, needed * sizeof(float))) return e;
        ctx->planeCapacity = needed;
    }
    unsigned baseB = count * sizeA, baseC = baseB + count * sizeB;
    auto split = [&](BufferView<hipComplex> v, unsigned ld, unsigned stride, float sign,
                     unsigned rows, unsigned cols, unsigned base) {
        dim3 grid(groups(rows, 32), groups(cols, 4), batches);
        return hipLaunchKernelGGL(complex_split, grid, dim3(32, 4), 0, ctx->stream,
            v.base, v.offset, ld, stride, sign, rows, cols, ctx->planes, base);
    };
    unsigned rowsA = ta ? k : m, rowsB = tb ? n : k;
    if (auto e = split(a, lda, sa, signA, rowsA, ta ? m : k, 0)) return e;
    if (auto e = split(b, ldb, sb, signB, rowsB, tb ? k : n, baseB)) return e;
    err = aurora::fastGemm(HIP_R_32F, false, ta, tb, m, n, k, aurora::bits(1.0f),
        ctx->planes, 0, rowsA, sizeA, ctx->planes, baseB, rowsB, sizeB,
        aurora::bits(0.0f), ctx->planes, baseC, m, sizeC, count, ctx->stream, handled);
    if (err != hipSuccess || !handled) return err;
    dim3 grid(groups(m, 32), groups(n, 4), batches);
    return hipLaunchKernelGGL(complex_join, grid, dim3(32, 4), 0, ctx->stream,
        ctx->planes, baseC, m, n, alpha.x, alpha.y, beta.x, beta.y, c.base, c.offset, ldc, sc);
}

// A 16x8 group accumulates a 32x32 tile without temporary device allocations.
// All threads participate in both barriers, including on the last partial tile.
__global__ void cgemm_kernel(unsigned m, unsigned n, unsigned k, float ax, float ay,
                             const float2* a, unsigned a0, unsigned ar, unsigned ac, float signA,
                             const float2* b, unsigned b0, unsigned br, unsigned bc, float signB,
                             float bx, float by, float2* c, unsigned c0, unsigned ldc,
                             unsigned batches, unsigned sa, unsigned sb, unsigned sc) {
    __shared__ float xr[256];
    __shared__ float xi[256];
    __shared__ float yr[256];
    __shared__ float yi[256];
    unsigned tx = threadIdx.x, ty = threadIdx.y;
    unsigned tid = ty * 16u + tx;
    for (unsigned batch = blockIdx.z; batch < batches; batch += gridDim.z) {
        unsigned ai = a0 + batch * sa;
        unsigned bi = b0 + batch * sb;
        unsigned ci = c0 + batch * sc;
        for (unsigned col0 = blockIdx.y * 32u; col0 < n; col0 += gridDim.y * 32u) {
            for (unsigned row0 = blockIdx.x * 32u; row0 < m; row0 += gridDim.x * 32u) {
                float real[8] = {0.0f};
                float imag[8] = {0.0f};
                for (unsigned p = 0u; p < k; p += 8u) {
                    for (unsigned t = tid; t < 256u; t += 128u) {
                        unsigned r = row0 + t % 32u, q = p + t / 32u;
                        unsigned s = col0 + t / 8u, l = p + t % 8u;
                        float2 u = make_float2(0.0f, 0.0f);
                        float2 v = make_float2(0.0f, 0.0f);
                        if (r < m && q < k) u = a[ai + r * ar + q * ac];
                        if (s < n && l < k) v = b[bi + l * br + s * bc];
                        xr[t] = u.x;
                        xi[t] = u.y * signA;
                        yr[t] = v.x;
                        yi[t] = v.y * signB;
                    }
                    __syncthreads();
                    for (unsigned q = 0u; q < 8u; ++q) {
                        for (unsigned j = 0u; j < 4u; ++j) {
                            unsigned y = (ty + j * 8u) * 8u + q;
                            for (unsigned i = 0u; i < 2u; ++i) {
                                unsigned x = q * 32u + tx + i * 16u;
                                real[2u*j+i] += xr[x] * yr[y] - xi[x] * yi[y];
                                imag[2u*j+i] += xr[x] * yi[y] + xi[x] * yr[y];
                            }
                        }
                    }
                    __syncthreads();
                }
                for (unsigned j = 0u; j < 4u; ++j) {
                    unsigned col = col0 + ty + j * 8u;
                    for (unsigned i = 0u; i < 2u; ++i) {
                        unsigned row = row0 + tx + i * 16u;
                        if (row < m && col < n) {
                            unsigned pos = ci + col * ldc + row;
                            float rx = ax * real[2u*j+i] - ay * imag[2u*j+i];
                            float ry = ax * imag[2u*j+i] + ay * real[2u*j+i];
                            if (bx != 0.0f || by != 0.0f) {
                                float2 old = c[pos];
                                rx += bx * old.x - by * old.y;
                                ry += bx * old.y + by * old.x;
                            }
                            c[pos] = make_float2(rx, ry);
                        }
                    }
                }
            }
        }
    }
}

// Half precision is limited to storage. Widen both operands before multiplying
// and round once after applying both FP32 coefficients.
__global__ void hgemm_kernel(unsigned m, unsigned n, unsigned k, float alpha,
                             const __half* a, unsigned a0, unsigned ar, unsigned ac,
                             const __half* b, unsigned b0, unsigned br, unsigned bc,
                             float beta, __half* c, unsigned c0, unsigned cr, unsigned ldc,
                             unsigned batches, unsigned sa, unsigned sb, unsigned sc) {
    for (unsigned batch = blockIdx.z; batch < batches; batch += gridDim.z) {
        unsigned ai = a0 + batch * sa;
        unsigned bi = b0 + batch * sb;
        unsigned ci = c0 + batch * sc;
        for (unsigned col = blockIdx.y * blockDim.y + threadIdx.y; col < n; col += gridDim.y * blockDim.y) {
            for (unsigned row = blockIdx.x * blockDim.x + threadIdx.x; row < m; row += gridDim.x * blockDim.x) {
                float sum = 0.0f;
                for (unsigned p = 0u; p < k; ++p)
                    sum += __half2float(a[ai + row * ar + p * ac]) *
                           __half2float(b[bi + p * br + col * bc]);
                unsigned i = ci + col * ldc + row * cr;
                float result = alpha * sum;
                if (beta != 0.0f) result += beta * __half2float(c[i]);
                c[i] = __float2half_rn(result);
            }
        }
    }
}

// A float destination keeps the full reduction and the previous C in FP32.
__global__ void mixed_gemm_kernel(unsigned m, unsigned n, unsigned k, float alpha,
                             const __half* a, unsigned a0, unsigned ar, unsigned ac,
                             const __half* b, unsigned b0, unsigned br, unsigned bc,
                             float beta, float* c, unsigned c0, unsigned cr, unsigned ldc,
                             unsigned batches, unsigned sa, unsigned sb, unsigned sc) {
    for (unsigned batch = blockIdx.z; batch < batches; batch += gridDim.z) {
        unsigned ai = a0 + batch * sa;
        unsigned bi = b0 + batch * sb;
        unsigned ci = c0 + batch * sc;
        for (unsigned col = blockIdx.y * blockDim.y + threadIdx.y; col < n; col += gridDim.y * blockDim.y) {
            for (unsigned row = blockIdx.x * blockDim.x + threadIdx.x; row < m; row += gridDim.x * blockDim.x) {
                float sum = 0.0f;
                for (unsigned p = 0u; p < k; ++p)
                    sum += __half2float(a[ai + row * ar + p * ac]) *
                           __half2float(b[bi + p * br + col * bc]);
                unsigned i = ci + col * ldc + row * cr;
                float result = alpha * sum;
                if (beta != 0.0f) result += beta * c[i];
                c[i] = result;
            }
        }
    }
}

// BF16 storage holds the high 16 bits of a float. Widen both operands
// before multiplying to retain the FP32 exponent range and accumulator.
__global__ void bf16_gemm_kernel(unsigned m, unsigned n, unsigned k, float alpha,
                             const __hip_bfloat16* a, unsigned a0, unsigned ar, unsigned ac,
                             const __hip_bfloat16* b, unsigned b0, unsigned br, unsigned bc,
                             float beta, float* c, unsigned c0, unsigned cr, unsigned ldc,
                             unsigned batches, unsigned sa, unsigned sb, unsigned sc) {
    for (unsigned batch = blockIdx.z; batch < batches; batch += gridDim.z) {
        unsigned ai = a0 + batch * sa;
        unsigned bi = b0 + batch * sb;
        unsigned ci = c0 + batch * sc;
        for (unsigned col = blockIdx.y * blockDim.y + threadIdx.y; col < n; col += gridDim.y * blockDim.y) {
            for (unsigned row = blockIdx.x * blockDim.x + threadIdx.x; row < m; row += gridDim.x * blockDim.x) {
                float sum = 0.0f;
                for (unsigned p = 0u; p < k; ++p)
                    sum += __bfloat162float(a[ai + row * ar + p * ac]) *
                           __bfloat162float(b[bi + p * br + col * bc]);
                unsigned i = ci + col * ldc + row * cr;
                float result = alpha * sum;
                if (beta != 0.0f) result += beta * c[i];
                c[i] = result;
            }
        }
    }
}

__global__ void bf16_out_gemm_kernel(unsigned m, unsigned n, unsigned k, float alpha,
                             const __hip_bfloat16* a, unsigned a0, unsigned ar, unsigned ac,
                             const __hip_bfloat16* b, unsigned b0, unsigned br, unsigned bc,
                             float beta, __hip_bfloat16* c, unsigned c0, unsigned cr, unsigned ldc,
                             unsigned batches, unsigned sa, unsigned sb, unsigned sc) {
    for (unsigned batch = blockIdx.z; batch < batches; batch += gridDim.z) {
        unsigned ai = a0 + batch * sa;
        unsigned bi = b0 + batch * sb;
        unsigned ci = c0 + batch * sc;
        for (unsigned col = blockIdx.y * blockDim.y + threadIdx.y; col < n; col += gridDim.y * blockDim.y) {
            for (unsigned row = blockIdx.x * blockDim.x + threadIdx.x; row < m; row += gridDim.x * blockDim.x) {
                float sum = 0.0f;
                for (unsigned p = 0u; p < k; ++p)
                    sum += __bfloat162float(a[ai + row * ar + p * ac]) *
                           __bfloat162float(b[bi + p * br + col * bc]);
                unsigned i = ci + col * ldc + row * cr;
                float result = alpha * sum;
                if (beta != 0.0f) result += beta * __bfloat162float(c[i]);
                c[i] = __float2bfloat16(result);
            }
        }
    }
}

// A 16 x 8 block covers 32 rows and 32 columns. Adjacent lanes read
// adjacent rows, reusing each A value four times and each B value twice.
// Keep the same reduction order and FP32 accumulation as the scalar kernels.
template <typename T>
__global__ void gemm_tile(unsigned k, float alpha, const T* a, unsigned baseA, unsigned lda,
                         const T* b, unsigned baseB, unsigned ldb, float beta,
                         T* out, unsigned c0, unsigned ldc) {
    unsigned row = blockIdx.x * blockDim.x * 2u + threadIdx.x;
    unsigned col = blockIdx.y * blockDim.y * 4u + threadIdx.y;
    unsigned ai = baseA + row;
    unsigned bi = baseB + col * ldb;
    unsigned ci = c0 + col * ldc + row;
    float s00 = 0.0f, s01 = 0.0f;
    float s10 = 0.0f, s11 = 0.0f;
    float s20 = 0.0f, s21 = 0.0f;
    float s30 = 0.0f, s31 = 0.0f;
    for (unsigned p = 0u; p < k; ++p) {
        float a0 = float(a[ai]);
        float a1 = float(a[ai + blockDim.x]);
        float b0 = float(b[bi]);
        float b1 = float(b[bi + blockDim.y * ldb]);
        float b2 = float(b[bi + 2u * blockDim.y * ldb]);
        float b3 = float(b[bi + 3u * blockDim.y * ldb]);
        s00 += a0 * b0;
        s01 += a1 * b0;
        s10 += a0 * b1;
        s11 += a1 * b1;
        s20 += a0 * b2;
        s21 += a1 * b2;
        s30 += a0 * b3;
        s31 += a1 * b3;
        ai += lda;
        bi += 1u;
    }
    out[ci] = T(alpha * s00 + (beta != 0.0f ? beta * float(out[ci]) : 0.0f));
    out[ci + blockDim.x] = T(alpha * s01 + (beta != 0.0f ? beta * float(out[ci + blockDim.x]) : 0.0f));
    ci += blockDim.y * ldc;
    out[ci] = T(alpha * s10 + (beta != 0.0f ? beta * float(out[ci]) : 0.0f));
    out[ci + blockDim.x] = T(alpha * s11 + (beta != 0.0f ? beta * float(out[ci + blockDim.x]) : 0.0f));
    ci += blockDim.y * ldc;
    out[ci] = T(alpha * s20 + (beta != 0.0f ? beta * float(out[ci]) : 0.0f));
    out[ci + blockDim.x] = T(alpha * s21 + (beta != 0.0f ? beta * float(out[ci + blockDim.x]) : 0.0f));
    ci += blockDim.y * ldc;
    out[ci] = T(alpha * s30 + (beta != 0.0f ? beta * float(out[ci]) : 0.0f));
    out[ci + blockDim.x] = T(alpha * s31 + (beta != 0.0f ? beta * float(out[ci + blockDim.x]) : 0.0f));
}

template<class T, class Output, class Scale, class Kernel>
hipblasStatus_t dispatch_gemm(Kernel kernel, hipblasHandle_t handle, hipblasOperation_t transA,
                              hipblasOperation_t transB, int m, int n, int k,
                              Scale scaleA, BufferView<T> va, int lda, long long strideA,
                              BufferView<T> vb, int ldb, long long strideB, Scale scaleC,
                              BufferView<Output> vc, int ldc, long long strideC, int batchCount,
                              auroraGemmEpilogue_t epilogue, View biasView) {
    constexpr bool complex = std::is_same_v<Scale, hipComplex>;
    constexpr bool integer = std::is_same_v<T, int8_t>;
    bool ta = transA != HIPBLAS_OP_N, tb = transB != HIPBLAS_OP_N;
    auto stream = static_cast<Context*>(handle)->stream;
    dim3 grid(groups(m, 16), groups(n, 8), groups(batchCount, 1));
    if constexpr (complex) {
        float signA = transA == HIPBLAS_OP_C ? -1.f : 1.f;
        float signB = transB == HIPBLAS_OP_C ? -1.f : 1.f;
        bool handled = false;
        auto fast = complex_gemm(static_cast<Context*>(handle), ta, tb, m, n, k, scaleA,
            va, lda, strideA, signA, vb, ldb, strideB, signB, scaleC, vc, ldc, strideC,
            batchCount, handled);
        if (fast != hipSuccess || handled) return status(fast);
        grid = dim3(groups(m, 32), groups(n, 32), groups(batchCount, 1));
        return status(hipLaunchKernelGGL(kernel, grid, dim3(16, 8), 0, stream, m, n, k,
            scaleA.x, scaleA.y, va.base, va.offset, ta ? lda : 1, ta ? 1 : lda,
            signA, vb.base, vb.offset, tb ? ldb : 1, tb ? 1 : ldb,
            signB, scaleC.x, scaleC.y, vc.base, vc.offset, ldc,
            batchCount, strideA, strideB, strideC));
    } else {
        constexpr auto input = integer ? HIP_R_8I : std::is_same_v<T, float> ? HIP_R_32F :
                               std::is_same_v<T, __half> ? HIP_R_16F : HIP_R_16BF;
        constexpr bool halfOut = std::is_same_v<Output, __half> ||
                                 std::is_same_v<Output, __hip_bfloat16>;
        auto ctx = static_cast<Context*>(handle);
        bool handled = false;
        auto fast = aurora::fastGemm(input, halfOut, ta, tb,
                                     m, n, k, aurora::bits(scaleA), va.base, va.offset, lda, strideA,
                                     vb.base, vb.offset, ldb, strideB, aurora::bits(scaleC), vc.base,
                                     vc.offset, ldc, strideC, batchCount, stream, handled,
                                     epilogue, biasView.base, biasView.offset,
                                     &ctx->splitk);
        if (handled || fast != hipSuccess) return status(fast);
        if (epilogue != AURORA_EPILOGUE_NONE) return HIPBLAS_STATUS_NOT_SUPPORTED;
        if constexpr (std::is_same_v<T, Output> &&
                      (std::is_same_v<T, float> || std::is_same_v<T, __half>)) {
            // Whole tiles only. Larger grids need the scalar grid-stride loop.
            if (!ta && !tb && batchCount == 1 && k >= 64 && m % 32 == 0 && n % 32 == 0 &&
                m / 32 <= 65535 && n / 32 <= 65535) {
                dim3 tiles(m / 32, n / 32);
                if constexpr (std::is_same_v<T, float>)
                    return status(hipLaunchKernelGGL(gemm_tile<float>, tiles, dim3(16, 8), 0, stream,
                        k, scaleA, va.base, va.offset, lda, vb.base, vb.offset, ldb,
                        scaleC, vc.base, vc.offset, ldc));
                else
                    return status(hipLaunchKernelGGL(gemm_tile<__half>, tiles, dim3(16, 8), 0, stream,
                        k, scaleA, va.base, va.offset, lda, vb.base, vb.offset, ldb,
                        scaleC, vc.base, vc.offset, ldc));
            }
        }
        if constexpr (integer)
            return HIPBLAS_STATUS_NOT_SUPPORTED;
        else
            return status(hipLaunchKernelGGL(kernel, grid, dim3(16, 8), 0, stream, m, n, k, scaleA,
                va.base, va.offset, ta ? lda : 1, ta ? 1 : lda,
                vb.base, vb.offset, tb ? ldb : 1, tb ? 1 : ldb,
                scaleC, vc.base, vc.offset, 1, ldc, batchCount, strideA, strideB, strideC));
    }
}

struct GemmArrays {
    const void* a;
    const void* b;
    const void* c;
};

template<class T, class Output, class Scale, class Kernel>
hipblasStatus_t gemm(Kernel kernel, hipblasHandle_t handle, hipblasOperation_t transA,
                     hipblasOperation_t transB, int m, int n, int k,
                     const Scale* alpha, const T* a, int lda, long long strideA,
                     const T* b, int ldb, long long strideB, const Scale* beta,
                     Output* c, int ldc, long long strideC, int batchCount,
                     auroraGemmEpilogue_t epilogue = AURORA_EPILOGUE_NONE,
                     const float* bias = nullptr, const GemmArrays* arrays = nullptr) {
    if (!handle) return HIPBLAS_STATUS_NOT_INITIALIZED;
    if (!operation(transA) || !operation(transB)) return HIPBLAS_STATUS_INVALID_ENUM;
    bool ta = transA != HIPBLAS_OP_N, tb = transB != HIPBLAS_OP_N;
    if (m < 0 || n < 0 || k < 0 || batchCount < 0 || lda < std::max(1, ta ? k : m) ||
        ldb < std::max(1, tb ? n : k) || ldc < std::max(1, m))
        return HIPBLAS_STATUS_INVALID_VALUE;
    if (!m || !n || !batchCount) return HIPBLAS_STATUS_SUCCESS;
    constexpr bool complex = std::is_same_v<Scale, hipComplex>;
    constexpr bool integer = std::is_same_v<T, int8_t>;
    using Coefficient = std::conditional_t<complex || integer, Scale, float>;
    View biasView{};
    if ((epilogue & AURORA_EPILOGUE_BIAS) && !view(bias, m - 1, biasView))
        return HIPBLAS_STATUS_INVALID_VALUE;
    auto stream = static_cast<Context*>(handle)->stream;
    if (arrays) {
        // A host snapshot would silently freeze a device pointer table on
        // replay. Reject it before even a device scalar copy can invalidate capture.
        hipStreamCaptureStatus capture;
        if (auto rc = hipStreamIsCapturing(stream, &capture)) return status(rc);
        if (capture != hipStreamCaptureStatusNone) return HIPBLAS_STATUS_NOT_SUPPORTED;
    }
    Coefficient scaleA{}, scaleC;
    auto err = scalar(handle, beta, scaleC);
    if (err != HIPBLAS_STATUS_SUCCESS) return err;
    if (k) {
        err = scalar(handle, alpha, scaleA);
        if (err != HIPBLAS_STATUS_SUCCESS) return err;
    }
    if constexpr (complex) {
        if (scaleA.x == 0 && scaleA.y == 0) k = 0;
        if (!k && scaleC.x == 1 && scaleC.y == 0) return HIPBLAS_STATUS_SUCCESS;
    } else {
        if (scaleA == 0) k = 0;
        if (!k && scaleC == 1 && epilogue == AURORA_EPILOGUE_NONE) return HIPBLAS_STATUS_SUCCESS;
    }

    struct Matrices {
        BufferView<T> a, b;
        BufferView<Output> c;
    };
    auto validate = [&](Matrices& v, const T* pa, const T* pb, Output* pc, int count) {
        if (!matrix_view(pc, m, n, ldc, count, strideC, true, v.c)) return false;
        // Supply legal descriptors even when the reduction is empty.
        v.a = v.b = {reinterpret_cast<T*>(v.c.base), 0};
        return !k || (matrix_view(pa, ta ? k : m, ta ? m : k, lda, count, strideA, false, v.a) &&
                      matrix_view(pb, tb ? n : k, tb ? k : n, ldb, count, strideB, false, v.b));
    };
    auto dispatch = [&](const Matrices& v, int count) {
        return dispatch_gemm(kernel, handle, transA, transB, m, n, k, scaleA, v.a, lda, strideA,
                             v.b, ldb, strideB, scaleC, v.c, ldc, strideC, count, epilogue, biasView);
    };
    if (!arrays) {
        // Large matrices (e.g. 7B lm_head [151936, 8192] BF16 = 2.49 GiB) can
        // exceed Vulkan's maxStorageBufferRange. Tile cleanly along N/M/K in
        // 64-element multiples so every sub-matrix fits inside one descriptor.
        const uint64_t spanC = (last_element(m, n, ldc) + 1) * sizeof(Output);
        const uint64_t spanA = k ? (last_element(ta ? k : m, ta ? m : k, lda) + 1) * sizeof(T) : 0;
        const uint64_t spanB = k ? (last_element(tb ? n : k, tb ? k : n, ldb) + 1) * sizeof(T) : 0;
        constexpr uint64_t kMinVulkanStorageRange = 128ull << 20;
        if (batchCount == 1 &&
            (spanC > kMinVulkanStorageRange || spanA > kMinVulkanStorageRange ||
             spanB > kMinVulkanStorageRange)) {
            auto ctx = static_cast<Context*>(handle);
            if (!ctx->maxStorageRange) {
                int dev = 0, maxPitch = 0;
                size_t limit = size_t(INT32_MAX) & ~size_t(4095);
                if (hipGetDevice(&dev) == hipSuccess &&
                    hipDeviceGetAttribute(&maxPitch, hipDeviceAttributeMaxPitch, dev) == hipSuccess &&
                    maxPitch > 8192) {
                    limit = size_t(maxPitch) & ~size_t(4095);
                }
                ctx->maxStorageRange = limit > 4096 ? limit - 4096 : limit;
            }
            const uint64_t maxSpan = ctx->maxStorageRange;
            if (spanC > maxSpan || spanA > maxSpan || spanB > maxSpan) {
                auto fitsAlloc = [](const void* ptr, size_t elemSize, uint64_t last) {
                    void* base = nullptr;
                    size_t size = 0;
                    if (!ptr || hipMemGetAddressRange(&base, &size, const_cast<void*>(ptr)) != hipSuccess)
                        return false;
                    size_t off = reinterpret_cast<uintptr_t>(ptr) - reinterpret_cast<uintptr_t>(base);
                    return off % elemSize == 0 && last < (size - off) / elemSize;
                };
                if (!fitsAlloc(c, sizeof(Output), last_element(m, n, ldc)) ||
                    (k && (!fitsAlloc(a, sizeof(T), last_element(ta ? k : m, ta ? m : k, lda)) ||
                           !fitsAlloc(b, sizeof(T), last_element(tb ? n : k, tb ? k : n, ldb)))))
                    return HIPBLAS_STATUS_INVALID_VALUE;

                auto stepCols = [&](int rows, int cols, int ld, size_t elemBytes) -> int {
                    if ((last_element(rows, cols, ld) + 1) * elemBytes <= maxSpan) return cols;
                    const uint64_t maxElems = maxSpan / elemBytes;
                    if (uint64_t(rows) > maxElems) return 0;
                    uint64_t maxCols = 1 + (maxElems - uint64_t(rows)) / uint64_t(ld);
                    if (maxCols >= 64) maxCols &= ~uint64_t(63);
                    if (maxCols == 0) return 0;
                    uint64_t chunks = (uint64_t(cols) + maxCols - 1) / maxCols;
                    uint64_t balanced = (uint64_t(cols) + chunks - 1) / chunks;
                    if (maxCols >= 64) {
                        balanced = (balanced + 63) & ~uint64_t(63);
                        if (balanced > maxCols) balanced = maxCols;
                    }
                    return int(balanced);
                };
                int nStep = stepCols(m, n, ldc, sizeof(Output));
                if (k && !tb && nStep > 0) nStep = std::min(nStep, stepCols(k, n, ldb, sizeof(T)));
                int mStep = (k && ta) ? stepCols(k, m, lda, sizeof(T)) : m;
                int kStep = k;
                if (k && epilogue == AURORA_EPILOGUE_NONE) {
                    if (!ta) kStep = std::min(kStep, stepCols(m, k, lda, sizeof(T)));
                    if (tb && kStep > 0) kStep = std::min(kStep, stepCols(n, k, ldb, sizeof(T)));
                }
                if (nStep <= 0 || mStep <= 0 || (k && kStep <= 0))
                    return HIPBLAS_STATUS_INVALID_VALUE;
                // Confirm chunked sub-spans actually fit inside maxSpan (e.g. a fused
                // epilogue cannot split K across multiple launches).
                const uint64_t subSpanC = (last_element(mStep, nStep, ldc) + 1) * sizeof(Output);
                const uint64_t subSpanA = k ? (last_element(ta ? kStep : mStep, ta ? mStep : kStep, lda) + 1) * sizeof(T) : 0;
                const uint64_t subSpanB = k ? (last_element(tb ? nStep : kStep, tb ? kStep : nStep, ldb) + 1) * sizeof(T) : 0;
                if (subSpanC > maxSpan || subSpanA > maxSpan || subSpanB > maxSpan)
                    return HIPBLAS_STATUS_INVALID_VALUE;

                Coefficient one{};
                if constexpr (complex) one = {1.f, 0.f};
                else one = Coefficient(1);
                for (int j0 = 0; j0 < n; j0 += nStep) {
                    const int jn = std::min(nStep, n - j0);
                    for (int i0 = 0; i0 < m; i0 += mStep) {
                        const int im = std::min(mStep, m - i0);
                        View chunkBias = biasView;
                        if ((epilogue & AURORA_EPILOGUE_BIAS) && !view(bias + i0, im - 1, chunkBias))
                            return HIPBLAS_STATUS_INVALID_VALUE;
                        int p0 = 0;
                        do {
                            const int pk = k ? std::min(kStep, k - p0) : 0;
                            const T* subA = pk ? a + (ta ? size_t(i0) * lda + p0 : size_t(p0) * lda + i0) : a;
                            const T* subB = pk ? b + (tb ? size_t(p0) * ldb + j0 : size_t(j0) * ldb + p0) : b;
                            Output* subC = c + size_t(j0) * ldc + i0;
                            Matrices v;
                            if (!matrix_view(subC, im, jn, ldc, 1, 0, true, v.c))
                                return HIPBLAS_STATUS_INVALID_VALUE;
                            v.a = v.b = {reinterpret_cast<T*>(v.c.base), 0};
                            if (pk && (!matrix_view(subA, ta ? pk : im, ta ? im : pk, lda, 1, 0, false, v.a) ||
                                       !matrix_view(subB, tb ? jn : pk, tb ? pk : jn, ldb, 1, 0, false, v.b)))
                                return HIPBLAS_STATUS_INVALID_VALUE;
                            auto rc = dispatch_gemm(kernel, handle, transA, transB, im, jn, pk, scaleA,
                                                    v.a, lda, 0, v.b, ldb, 0, p0 == 0 ? scaleC : one,
                                                    v.c, ldc, 0, 1, epilogue, chunkBias);
                            if (rc != HIPBLAS_STATUS_SUCCESS) return rc;
                            p0 += kStep;
                        } while (p0 < k);
                    }
                }
                return HIPBLAS_STATUS_SUCCESS;
            }
        }
        Matrices v;
        if (!validate(v, a, b, c, batchCount)) return HIPBLAS_STATUS_INVALID_VALUE;
        return dispatch(v, batchCount);
    }

    // Pageable copies complete in stream order before returning. Validate
    // every matrix before submitting the first product, including subviews.
    if (!arrays->c || (k && (!arrays->a || !arrays->b))) return HIPBLAS_STATUS_INVALID_VALUE;
    std::unique_ptr<Matrices[]> views(new (std::nothrow) Matrices[batchCount]);
    std::unique_ptr<void*[]> data(new (std::nothrow) void*[size_t(batchCount) * (k ? 3 : 1)]);
    if (!views || !data) return HIPBLAS_STATUS_ALLOC_FAILED;
    auto copy = [&](int slot, const void* table) {
        return hipMemcpyAsync(data.get() + size_t(slot) * batchCount, table,
                              sizeof(void*) * batchCount, hipMemcpyDefault, stream);
    };
    if (auto rc = copy(0, arrays->c)) return status(rc);
    if (k) {
        if (auto rc = copy(1, arrays->a)) return status(rc);
        if (auto rc = copy(2, arrays->b)) return status(rc);
    }
    for (size_t i = 0; i < size_t(batchCount); ++i) {
        auto pa = k ? static_cast<const T*>(data[i + batchCount]) : nullptr;
        auto pb = k ? static_cast<const T*>(data[i + 2u * batchCount]) : nullptr;
        if (!validate(views[i], pa, pb, static_cast<Output*>(data[i]), 1))
            return HIPBLAS_STATUS_INVALID_VALUE;
    }
    // Match the disjoint spans required of strided outputs. Sort the
    // snapshot only, preserving dispatch order and the caller's table.
    const auto address = [](void* ptr) { return reinterpret_cast<uintptr_t>(ptr); };
    std::sort(data.get(), data.get() + batchCount,
              [&](void* lhs, void* rhs) { return address(lhs) < address(rhs); });
    const auto span = (last_element(m, n, ldc) + 1) * sizeof(Output);
    for (int i = 1; i < batchCount; ++i)
        if (address(data[i]) - address(data[i - 1]) < span) return HIPBLAS_STATUS_INVALID_VALUE;
    for (int i = 0; i < batchCount; ++i) {
        auto rc = dispatch(views[i], 1);
        if (rc != HIPBLAS_STATUS_SUCCESS) return rc;
    }
    return HIPBLAS_STATUS_SUCCESS;
}
} // namespace

hipblasStatus_t hipblasCreate(hipblasHandle_t* handle) {
    if (!handle) return HIPBLAS_STATUS_INVALID_VALUE;
    *handle = new (std::nothrow) Context;
    return *handle ? HIPBLAS_STATUS_SUCCESS : HIPBLAS_STATUS_ALLOC_FAILED;
}

hipblasStatus_t hipblasDestroy(hipblasHandle_t handle) {
    if (!handle) return HIPBLAS_STATUS_NOT_INITIALIZED;
    auto ctx = static_cast<Context*>(handle);
    auto err = ctx->borrowed ? hipSuccess : hipFree(ctx->workspace);
    auto planes = hipFree(ctx->planes);
    if (err == hipSuccess) err = planes;
    auto splitk = hipFree(ctx->splitk.current);
    if (err == hipSuccess) err = splitk;
    for (unsigned i = 0; i < ctx->splitk.count; ++i) {
        auto rc = hipFree(ctx->splitk.retained[i]);
        if (err == hipSuccess) err = rc;
    }
    delete ctx;
    return status(err);
}

hipblasStatus_t hipblasSetWorkspace(hipblasHandle_t handle, void* workspace, size_t bytes) {
    if (!handle) return HIPBLAS_STATUS_NOT_INITIALIZED;
    if (bytes && (!workspace || reinterpret_cast<uintptr_t>(workspace) % alignof(float)))
        return HIPBLAS_STATUS_INVALID_VALUE;
    auto ctx = static_cast<Context*>(handle);
    if (!ctx->borrowed && ctx->workspace) {
        auto err = hipFree(ctx->workspace);
        if (err != hipSuccess) return status(err);
    }
    // Only reductions need scratch storage. Smaller buffers leave automatic
    // allocation enabled. The caller retains ownership of supplied memory.
    ctx->borrowed = bytes >= (result_slot + 1) * sizeof(float);
    ctx->workspace = ctx->borrowed ? static_cast<float*>(workspace) : nullptr;
    return HIPBLAS_STATUS_SUCCESS;
}

hipblasStatus_t hipblasSetStream(hipblasHandle_t handle, hipStream_t stream) {
    if (!handle) return HIPBLAS_STATUS_NOT_INITIALIZED;
    auto ctx = static_cast<Context*>(handle);
    if (ctx->stream != stream && (ctx->workspace || ctx->planes || ctx->splitk.current)) {
        auto err = hipStreamSynchronize(ctx->stream);
        if (err != hipSuccess) return status(err);
    }
    ctx->stream = stream;
    return HIPBLAS_STATUS_SUCCESS;
}

hipblasStatus_t hipblasGetStream(hipblasHandle_t handle, hipStream_t* stream) {
    if (!handle) return HIPBLAS_STATUS_NOT_INITIALIZED;
    if (!stream) return HIPBLAS_STATUS_INVALID_VALUE;
    *stream = static_cast<Context*>(handle)->stream;
    return HIPBLAS_STATUS_SUCCESS;
}

hipblasStatus_t hipblasSetPointerMode(hipblasHandle_t handle, hipblasPointerMode_t mode) {
    if (!handle) return HIPBLAS_STATUS_NOT_INITIALIZED;
    if (mode != HIPBLAS_POINTER_MODE_HOST && mode != HIPBLAS_POINTER_MODE_DEVICE)
        return HIPBLAS_STATUS_INVALID_ENUM;
    static_cast<Context*>(handle)->mode = mode;
    return HIPBLAS_STATUS_SUCCESS;
}

hipblasStatus_t hipblasGetPointerMode(hipblasHandle_t handle, hipblasPointerMode_t* mode) {
    if (!handle) return HIPBLAS_STATUS_NOT_INITIALIZED;
    if (!mode) return HIPBLAS_STATUS_INVALID_VALUE;
    *mode = static_cast<Context*>(handle)->mode;
    return HIPBLAS_STATUS_SUCCESS;
}

hipblasStatus_t hipblasCscal(hipblasHandle_t h, int n, const hipComplex* alpha, hipComplex* x, int ix) {
    return updateComplex(h, n, alpha, x, ix, x, ix, false);
}
hipblasStatus_t hipblasCaxpy(hipblasHandle_t h, int n, const hipComplex* alpha,
                             const hipComplex* x, int ix, hipComplex* y, int iy) {
    return updateComplex(h, n, alpha, x, ix, y, iy, true);
}
hipblasStatus_t hipblasCdotu(hipblasHandle_t h, int n, const hipComplex* x, int ix,
                             const hipComplex* y, int iy, hipComplex* result) {
    return reduceComplex(h, n, x, ix, y, iy, false, result);
}
hipblasStatus_t hipblasCdotc(hipblasHandle_t h, int n, const hipComplex* x, int ix,
                             const hipComplex* y, int iy, hipComplex* result) {
    return reduceComplex(h, n, x, ix, y, iy, true, result);
}
hipblasStatus_t hipblasScnrm2(hipblasHandle_t h, int n, const hipComplex* x, int ix, float* result) {
    return reduceComplex(h, n, x, ix, nullptr, 0, false, result);
}

hipblasStatus_t hipblasSaxpy(hipblasHandle_t handle, int n, const float* alpha,
                             const float* x, int incx, float* y, int incy) {
    if (!handle) return HIPBLAS_STATUS_NOT_INITIALIZED;
    if (n <= 0) return HIPBLAS_STATUS_SUCCESS;
    if (!incx || !incy) return HIPBLAS_STATUS_INVALID_VALUE;
    float scale;
    auto err = scalar(handle, alpha, scale);
    if (err != HIPBLAS_STATUS_SUCCESS || scale == 0) return err;

    return transform(static_cast<Context*>(handle), n, scale, x, incx, y, incy, true);
}

hipblasStatus_t hipblasScopy(hipblasHandle_t handle, int n, const float* x, int incx,
                             float* y, int incy) {
    if (!handle) return HIPBLAS_STATUS_NOT_INITIALIZED;
    if (n <= 0) return HIPBLAS_STATUS_SUCCESS;
    return transform(static_cast<Context*>(handle), n, 1, x, incx, y, incy, false);
}

hipblasStatus_t hipblasSscal(hipblasHandle_t handle, int n, const float* alpha, float* x, int incx) {
    if (!handle) return HIPBLAS_STATUS_NOT_INITIALIZED;
    if (n <= 0 || incx <= 0) return HIPBLAS_STATUS_SUCCESS;
    float scale;
    auto err = scalar(handle, alpha, scale);
    if (err != HIPBLAS_STATUS_SUCCESS || scale == 1) return err;
    return transform(static_cast<Context*>(handle), n, scale, x, incx, x, incx, false);
}

hipblasStatus_t hipblasSswap(hipblasHandle_t handle, int n, float* x, int incx, float* y, int incy) {
    if (!handle) return HIPBLAS_STATUS_NOT_INITIALIZED;
    if (n <= 0) return HIPBLAS_STATUS_SUCCESS;
    View vx, vy;
    if (!vector_view(x, n, incx, vx) || !vector_view(y, n, incy, vy))
        return HIPBLAS_STATUS_INVALID_VALUE;
    auto stream = static_cast<Context*>(handle)->stream;
    return status(hipLaunchKernelGGL(swap_kernel, dim3(groups(n, 128)), dim3(128), 0, stream,
                                     n, vx.base, vx.offset, incx, vy.base, vy.offset, incy));
}

hipblasStatus_t hipblasSrot(hipblasHandle_t handle, int n, float* x, int incx, float* y, int incy,
                            const float* c, const float* s) {
    if (!handle) return HIPBLAS_STATUS_NOT_INITIALIZED;
    if (n <= 0) return HIPBLAS_STATUS_SUCCESS;
    View vx, vy;
    if (!c || !s || !vector_view(x, n, incx, vx) || !vector_view(y, n, incy, vy))
        return HIPBLAS_STATUS_INVALID_VALUE;
    VectorRange rx(vx, n, incx), ry(vy, n, incy);
    if (rx.overlaps(ry)) return HIPBLAS_STATUS_INVALID_VALUE;
    auto ctx = static_cast<Context*>(handle);
    const bool device = ctx->mode == HIPBLAS_POINTER_MODE_DEVICE;
    View vc = vx, vs = vy;
    if (device && (!view(c, 0, vc) || !view(s, 0, vs) ||
                   rx.contains(vc) || ry.contains(vc) || rx.contains(vs) || ry.contains(vs)))
        return HIPBLAS_STATUS_INVALID_VALUE;
    return status(hipLaunchKernelGGL(rotation_kernel, groups(n, 128), 128, 0, ctx->stream,
        n, vx.base, vx.offset, incx, vy.base, vy.offset, incy, device ? 0.f : *c, device ? 0.f : *s,
        vc.base, vc.offset, vs.base, vs.offset, unsigned(device)));
}

hipblasStatus_t hipblasSdot(hipblasHandle_t handle, int n, const float* x, int incx,
                            const float* y, int incy, float* result) {
    return reduce(handle, Reduction::Dot, n, x, incx, y, incy, result);
}

hipblasStatus_t hipblasSasum(hipblasHandle_t handle, int n, const float* x, int incx, float* result) {
    return reduce(handle, Reduction::Absolute, n, x, incx, nullptr, 0, result);
}

hipblasStatus_t hipblasSnrm2(hipblasHandle_t handle, int n, const float* x, int incx, float* result) {
    return reduce(handle, Reduction::Norm, n, x, incx, nullptr, 0, result);
}

hipblasStatus_t hipblasIsamax(hipblasHandle_t handle, int n, const float* x, int incx, int* result) {
    return extrema(handle, n, x, incx, result, false);
}

hipblasStatus_t hipblasIsamin(hipblasHandle_t handle, int n, const float* x, int incx, int* result) {
    return extrema(handle, n, x, incx, result, true);
}

hipblasStatus_t hipblasSger(hipblasHandle_t handle, int m, int n, const float* alpha,
                            const float* x, int incx, const float* y, int incy, float* a, int lda) {
    if (!handle) return HIPBLAS_STATUS_NOT_INITIALIZED;
    if (m < 0 || n < 0 || lda < std::max(1, m) || !incx || !incy)
        return HIPBLAS_STATUS_INVALID_VALUE;
    if (!m || !n) return HIPBLAS_STATUS_SUCCESS;
    float scale;
    auto err = scalar(handle, alpha, scale);
    if (err != HIPBLAS_STATUS_SUCCESS || scale == 0) return err;
    View vx, vy, va;
    if (!vector_view(x, m, incx, vx) || !vector_view(y, n, incy, vy) ||
        !view(a, last_element(m, n, lda), va)) return HIPBLAS_STATUS_INVALID_VALUE;
    auto stream = static_cast<Context*>(handle)->stream;
    dim3 grid(groups(m, 16), groups(n, 8));
    return status(hipLaunchKernelGGL(sgemm_kernel, grid, dim3(16, 8), 0, stream, m, n, 1, scale,
                                     vx.base, vx.offset, incx, 0, vy.base, vy.offset, 0, incy,
                                     1, va.base, va.offset, 1, lda, 1, 0, 0, 0));
}

namespace {
uint64_t packed_last(int n) {
    return uint64_t(n) * (uint64_t(n) + 1) / 2 - 1;
}

hipblasStatus_t symmetric_update(hipblasHandle_t handle, hipblasFillMode_t uplo, int n,
    const float* alpha, const float* x, int incx, const float* y, int incy, float* a, int lda,
    bool rankTwo, bool packed = false) {
    if (!handle) return HIPBLAS_STATUS_NOT_INITIALIZED;
    if (uplo != HIPBLAS_FILL_MODE_UPPER && uplo != HIPBLAS_FILL_MODE_LOWER)
        return HIPBLAS_STATUS_INVALID_ENUM;
    if (n < 0 || (!packed && lda < std::max(1, n)) || !incx || (rankTwo && !incy))
        return HIPBLAS_STATUS_INVALID_VALUE;
    if (!n) return HIPBLAS_STATUS_SUCCESS;
    if (!alpha) return HIPBLAS_STATUS_INVALID_VALUE;
    auto ctx = static_cast<Context*>(handle);
    const bool device = ctx->mode == HIPBLAS_POINTER_MODE_DEVICE;
    float scale = device ? 0.f : *alpha;
    if (!device && scale == 0) return HIPBLAS_STATUS_SUCCESS;
    View va, vx, vy, p{};
    if (device) {
        if (!view(alpha, 0, p)) return HIPBLAS_STATUS_INVALID_VALUE;
        if (!a || !x || (rankTwo && !y)) {
            // A zero device coefficient can excuse null data only outside
            // capture, since the value may change between graph replays.
            hipStreamCaptureStatus capture;
            auto err = hipStreamIsCapturing(ctx->stream, &capture);
            if (err != hipSuccess) return status(err);
            if (capture != hipStreamCaptureStatusNone) return HIPBLAS_STATUS_NOT_SUPPORTED;
            auto rc = scalar(handle, alpha, scale);
            if (rc != HIPBLAS_STATUS_SUCCESS) return rc;
            return scale == 0 ? HIPBLAS_STATUS_SUCCESS : HIPBLAS_STATUS_INVALID_VALUE;
        }
    }
    const auto last = packed ? packed_last(n) : last_element(n, n, lda);
    if (!view(a, last, va)) return HIPBLAS_STATUS_INVALID_VALUE;
    const int64_t end = va.offset + last;
    auto input_view = [&](const float* data, int inc, View& v) {
        if (!vector_view(data, n, inc, v)) return false;
        VectorRange input(v, n, inc);
        return v.base != va.base || input.first > end || va.offset > input.last;
    };
    if (!input_view(x, incx, vx) || (rankTwo && !input_view(y, incy, vy)) ||
        (device && p.base == va.base && p.offset >= va.offset && p.offset <= end))
        return HIPBLAS_STATUS_INVALID_VALUE;
    if (!device) p = vx;
    dim3 grid(groups(n, 16), groups(n, 8));
    if (rankTwo)
        return status(hipLaunchKernelGGL(ssyr2_kernel, grid, dim3(16, 8), 0, ctx->stream,
            n, unsigned(uplo == HIPBLAS_FILL_MODE_UPPER), vx.base, vx.offset, incx, vy.base,
            vy.offset, incy, va.base, va.offset, lda, scale, p.base, p.offset, unsigned(device)));
    return status(hipLaunchKernelGGL(ssyr_kernel, grid, dim3(16, 8), 0, ctx->stream,
        n, unsigned(uplo == HIPBLAS_FILL_MODE_UPPER), vx.base, vx.offset, incx, va.base,
        va.offset, lda, scale, p.base, p.offset, unsigned(device)));
}
} // namespace

hipblasStatus_t hipblasSspr(hipblasHandle_t handle, hipblasFillMode_t uplo, int n,
                            const float* alpha, const float* x, int incx, float* a) {
    return symmetric_update(handle, uplo, n, alpha, x, incx, nullptr, 0, a, 0, false, true);
}

hipblasStatus_t hipblasSspr2(hipblasHandle_t handle, hipblasFillMode_t uplo, int n,
                             const float* alpha, const float* x, int incx, const float* y,
                             int incy, float* a) {
    return symmetric_update(handle, uplo, n, alpha, x, incx, y, incy, a, 0, true, true);
}

hipblasStatus_t hipblasSsyr(hipblasHandle_t handle, hipblasFillMode_t uplo, int n,
                            const float* alpha, const float* x, int incx, float* a, int lda) {
    return symmetric_update(handle, uplo, n, alpha, x, incx, nullptr, 0, a, lda, false);
}

hipblasStatus_t hipblasSsyr2(hipblasHandle_t handle, hipblasFillMode_t uplo, int n,
                             const float* alpha, const float* x, int incx, const float* y,
                             int incy, float* a, int lda) {
    return symmetric_update(handle, uplo, n, alpha, x, incx, y, incy, a, lda, true);
}

namespace {
hipblasStatus_t complex_ger(hipblasHandle_t handle, int m, int n, const hipComplex* alpha,
    const hipComplex* x, int incx, const hipComplex* y, int incy, hipComplex* a, int lda,
    bool conjugate) {
    if (!handle) return HIPBLAS_STATUS_NOT_INITIALIZED;
    if (m < 0 || n < 0 || !incx || !incy || lda < std::max(1, m))
        return HIPBLAS_STATUS_INVALID_VALUE;
    if (!m || !n) return HIPBLAS_STATUS_SUCCESS;
    if (!alpha) return HIPBLAS_STATUS_INVALID_VALUE;
    auto ctx = static_cast<Context*>(handle);
    const bool device = ctx->mode == HIPBLAS_POINTER_MODE_DEVICE;
    hipComplex scale{};
    ComplexView va, vx, vy, p{};
    if (device) {
        if (!view(alpha, 0, p)) return HIPBLAS_STATUS_INVALID_VALUE;
        if (!a || !x || !y) {
            // A zero device coefficient can only excuse missing operands
            // outside capture, where it cannot change on later replays.
            hipStreamCaptureStatus capture;
            auto err = hipStreamIsCapturing(ctx->stream, &capture);
            if (err != hipSuccess) return status(err);
            if (capture != hipStreamCaptureStatusNone) return HIPBLAS_STATUS_NOT_SUPPORTED;
            auto rc = scalar(handle, alpha, scale);
            if (rc != HIPBLAS_STATUS_SUCCESS) return rc;
            return scale.x == 0 && scale.y == 0 ? HIPBLAS_STATUS_SUCCESS : HIPBLAS_STATUS_INVALID_VALUE;
        }
    } else {
        scale = *alpha;
        if (scale.x == 0 && scale.y == 0) return HIPBLAS_STATUS_SUCCESS;
    }
    const auto last = last_element(m, n, lda);
    if (!view(a, last, va) || !vector_view(x, m, incx, vx) || !vector_view(y, n, incy, vy))
        return HIPBLAS_STATUS_INVALID_VALUE;
    const int64_t end = va.offset + last;
    auto overlaps = [&](ComplexView v, int length, int inc) {
        TypedVectorRange<hipComplex> input(v, length, inc);
        return v.base == va.base && input.first <= end && va.offset <= input.last;
    };
    if (overlaps(vx, m, incx) || overlaps(vy, n, incy) || (device && overlaps(p, 1, 1)))
        return HIPBLAS_STATUS_INVALID_VALUE;
    if (!device) p = vx;
    dim3 grid(groups(m, 16), groups(n, 8));
    return status(hipLaunchKernelGGL(cger_kernel, grid, dim3(16, 8), 0, ctx->stream,
        m, n, scale.x, scale.y, p.base, p.offset, unsigned(device), vx.base, vx.offset, incx,
        vy.base, vy.offset, incy, conjugate ? -1.f : 1.f, va.base, va.offset, lda));
}
} // namespace

hipblasStatus_t hipblasCher(hipblasHandle_t handle, hipblasFillMode_t uplo, int n,
                            const float* alpha, const hipComplex* x, int incx,
                            hipComplex* a, int lda) {
    if (!handle) return HIPBLAS_STATUS_NOT_INITIALIZED;
    if (uplo != HIPBLAS_FILL_MODE_UPPER && uplo != HIPBLAS_FILL_MODE_LOWER)
        return HIPBLAS_STATUS_INVALID_ENUM;
    if (n < 0 || !incx || lda < std::max(1, n)) return HIPBLAS_STATUS_INVALID_VALUE;
    if (!n) return HIPBLAS_STATUS_SUCCESS;
    if (!alpha) return HIPBLAS_STATUS_INVALID_VALUE;
    auto ctx = static_cast<Context*>(handle);
    const bool device = ctx->mode == HIPBLAS_POINTER_MODE_DEVICE;
    float scale = device ? 0.f : *alpha;
    if (!device && scale == 0) return HIPBLAS_STATUS_SUCCESS;
    View p{};
    if (device) {
        if (!view(alpha, 0, p)) return HIPBLAS_STATUS_INVALID_VALUE;
        if (!x || !a) {
            hipStreamCaptureStatus capture;
            auto err = hipStreamIsCapturing(ctx->stream, &capture);
            if (err != hipSuccess) return status(err);
            if (capture != hipStreamCaptureStatusNone) return HIPBLAS_STATUS_NOT_SUPPORTED;
            auto rc = scalar(handle, alpha, scale);
            if (rc != HIPBLAS_STATUS_SUCCESS) return rc;
            return scale == 0 ? HIPBLAS_STATUS_SUCCESS : HIPBLAS_STATUS_INVALID_VALUE;
        }
    }
    ComplexView vx, va;
    const auto last = last_element(n, n, lda);
    if (!view(a, last, va) || !vector_view(x, n, incx, vx)) return HIPBLAS_STATUS_INVALID_VALUE;
    const int64_t end = va.offset + last;
    TypedVectorRange<hipComplex> input(vx, n, incx);
    if (vx.base == va.base && input.first <= end && va.offset <= input.last)
        return HIPBLAS_STATUS_INVALID_VALUE;
    // A real scalar can alias either component of a complex matrix entry.
    if (device && static_cast<void*>(p.base) == va.base &&
        p.offset / 2 >= va.offset && p.offset / 2 <= end)
        return HIPBLAS_STATUS_INVALID_VALUE;
    if (!device) p = {reinterpret_cast<float*>(vx.base), 0};
    dim3 grid(groups(n, 16), groups(n, 8));
    return status(hipLaunchKernelGGL(cher_kernel, grid, dim3(16, 8), 0, ctx->stream,
        n, unsigned(uplo == HIPBLAS_FILL_MODE_UPPER), scale, p.base, p.offset, unsigned(device),
        vx.base, vx.offset, incx, va.base, va.offset, lda));
}

hipblasStatus_t hipblasCgeru(hipblasHandle_t handle, int m, int n, const hipComplex* alpha,
                             const hipComplex* x, int incx, const hipComplex* y, int incy,
                             hipComplex* a, int lda) {
    return complex_ger(handle, m, n, alpha, x, incx, y, incy, a, lda, false);
}

hipblasStatus_t hipblasCgerc(hipblasHandle_t handle, int m, int n, const hipComplex* alpha,
                             const hipComplex* x, int incx, const hipComplex* y, int incy,
                             hipComplex* a, int lda) {
    return complex_ger(handle, m, n, alpha, x, incx, y, incy, a, lda, true);
}

hipblasStatus_t hipblasCgemv(hipblasHandle_t handle, hipblasOperation_t trans, int m, int n,
                             const hipComplex* alpha, const hipComplex* a, int lda,
                             const hipComplex* x, int incx, const hipComplex* beta,
                             hipComplex* y, int incy) {
    return hipblasCgemvStridedBatched(handle, trans, m, n, alpha, a, lda, 0, x, incx, 0,
                                      beta, y, incy, 0, 1);
}

namespace {
enum class ComplexMatrix { General, HermitianLower, HermitianUpper };

hipblasStatus_t complex_mv(
    hipblasHandle_t handle, hipblasOperation_t trans, int m, int n, const hipComplex* alpha,
    const hipComplex* a, int lda, hipblasStride strideA, const hipComplex* x, int incx,
    hipblasStride strideX, const hipComplex* beta, hipComplex* y, int incy,
    hipblasStride strideY, int batchCount, ComplexMatrix matrix, bool rowMajor = false) {
    if (!handle) return HIPBLAS_STATUS_NOT_INITIALIZED;
    if (!operation(trans)) return HIPBLAS_STATUS_INVALID_ENUM;
    if (m < 0 || n < 0 || batchCount < 0 || lda < std::max(1, m) || !incx || !incy)
        return HIPBLAS_STATUS_INVALID_VALUE;
    if (!m || !n || !batchCount) return HIPBLAS_STATUS_SUCCESS;
    if (!alpha || !beta) return HIPBLAS_STATUS_INVALID_VALUE;
    auto ctx = static_cast<Context*>(handle);
    const bool device = ctx->mode == HIPBLAS_POINTER_MODE_DEVICE;
    hipComplex scaleA = device ? hipComplex{} : *alpha;
    hipComplex scaleY = device ? hipComplex{} : *beta;
    if (!device && scaleA.x == 0 && scaleA.y == 0 && scaleY.x == 1 && scaleY.y == 0)
        return HIPBLAS_STATUS_SUCCESS;
    const bool transpose = trans != HIPBLAS_OP_N;
    const int rows = transpose ? n : m;
    const int inner = transpose ? m : n;
    ComplexView vy;
    if (!vector_view(y, rows, incy, vy, batchCount, strideY, true))
        return HIPBLAS_STATUS_INVALID_VALUE;
    TypedVectorRange<hipComplex> out(vy, rows, incy);
    // For multiple batches, reserve the entire span including batch gaps.
    // This also catches aliases between different batches in one dispatch.
    if (batchCount > 1) {
        out.last += (batchCount - 1) * strideY;
        out.step = 1;
    }
    ComplexView va = vy, vx = vy, p = vy, q = vy;
    if (device && (!view(alpha, 0, p) || !view(beta, 0, q) || out.contains(p) || out.contains(q)))
        return HIPBLAS_STATUS_INVALID_VALUE;
    bool product = device || scaleA.x != 0 || scaleA.y != 0;
    if (device && (!a || !x)) {
        // Verify a zero alpha before omitting an input. Replayed device
        // coefficients can change, so capture requires both inputs.
        hipStreamCaptureStatus capture;
        auto err = hipStreamIsCapturing(ctx->stream, &capture);
        if (err != hipSuccess) return status(err);
        if (capture != hipStreamCaptureStatusNone) return HIPBLAS_STATUS_NOT_SUPPORTED;
        auto rc = scalar(handle, alpha, scaleA);
        if (rc != HIPBLAS_STATUS_SUCCESS) return rc;
        if (scaleA.x != 0 || scaleA.y != 0) return HIPBLAS_STATUS_INVALID_VALUE;
        product = false;
    }
    if (product) {
        if (!matrix_view(a, m, n, lda, batchCount, strideA, false, va) ||
            !vector_view(x, inner, incx, vx, batchCount, strideX))
            return HIPBLAS_STATUS_INVALID_VALUE;
        TypedVectorRange<hipComplex> input(vx, inner, incx);
        if (batchCount > 1) {
            input.last += (batchCount - 1) * strideX;
            input.step = 1;
        }
        const auto last = last_element(m, n, lda) + uint64_t(strideA) * (batchCount - 1);
        if (out.overlaps(input) ||
            (va.base == vy.base && va.offset <= out.last && out.first <= int64_t(va.offset + last)))
            return HIPBLAS_STATUS_INVALID_VALUE;
    }
    dim3 grid(groups(rows, 128), 1, groups(batchCount, 1));
    if (matrix != ComplexMatrix::General) {
        return status(hipLaunchKernelGGL(chemv_kernel, grid, 128, 0, ctx->stream,
            n, unsigned((matrix == ComplexMatrix::HermitianUpper) != rowMajor), unsigned(rowMajor),
            va.base, va.offset, lda,
            vx.base, vx.offset, incx, vy.base, vy.offset, incy, scaleA.x, scaleA.y,
            scaleY.x, scaleY.y, p.base, p.offset, q.base, q.offset, unsigned(device),
            batchCount, strideA, strideX, strideY));
    }
    return status(hipLaunchKernelGGL(cgemv_kernel, grid, 128, 0, ctx->stream,
        rows, product ? inner : 0, va.base, va.offset, transpose ? lda : 1, transpose ? 1 : lda,
        trans == HIPBLAS_OP_C ? -1.f : 1.f, vx.base, vx.offset, incx, vy.base, vy.offset, incy,
        scaleA.x, scaleA.y, scaleY.x, scaleY.y, p.base, p.offset, q.base, q.offset, unsigned(device),
        batchCount, strideA, strideX, strideY));
}
} // namespace

hipblasStatus_t hipblasCgemvStridedBatched(
    hipblasHandle_t handle, hipblasOperation_t trans, int m, int n, const hipComplex* alpha,
    const hipComplex* a, int lda, hipblasStride strideA, const hipComplex* x, int incx,
    hipblasStride strideX, const hipComplex* beta, hipComplex* y, int incy,
    hipblasStride strideY, int batchCount) {
    return complex_mv(handle, trans, m, n, alpha, a, lda, strideA, x, incx, strideX, beta,
                      y, incy, strideY, batchCount, ComplexMatrix::General);
}

namespace {
hipblasStatus_t hermitian_mv(hipblasHandle_t handle, hipblasFillMode_t uplo, int n,
    const hipComplex* alpha, const hipComplex* a, int lda, const hipComplex* x, int incx,
    const hipComplex* beta, hipComplex* y, int incy, bool rowMajor,
    hipblasStride strideA = 0, hipblasStride strideX = 0, hipblasStride strideY = 0,
    int batchCount = 1) {
    if (!handle) return HIPBLAS_STATUS_NOT_INITIALIZED;
    if (uplo != HIPBLAS_FILL_MODE_LOWER && uplo != HIPBLAS_FILL_MODE_UPPER)
        return HIPBLAS_STATUS_INVALID_ENUM;
    const auto matrix = uplo == HIPBLAS_FILL_MODE_UPPER ? ComplexMatrix::HermitianUpper
                                                        : ComplexMatrix::HermitianLower;
    return complex_mv(handle, HIPBLAS_OP_N, n, n, alpha, a, lda, strideA, x, incx, strideX,
                      beta, y, incy, strideY, batchCount, matrix, rowMajor);
}
} // namespace

hipblasStatus_t hipblasChemvStridedBatched(
    hipblasHandle_t handle, hipblasFillMode_t uplo, int n, const hipComplex* alpha,
    const hipComplex* a, int lda, hipblasStride strideA, const hipComplex* x, int incx,
    hipblasStride strideX, const hipComplex* beta, hipComplex* y, int incy,
    hipblasStride strideY, int batchCount) {
    return hermitian_mv(handle, uplo, n, alpha, a, lda, x, incx, beta, y, incy, false,
                        strideA, strideX, strideY, batchCount);
}

hipblasStatus_t hipblasChemv(hipblasHandle_t handle, hipblasFillMode_t uplo, int n,
                             const hipComplex* alpha, const hipComplex* a, int lda,
                             const hipComplex* x, int incx, const hipComplex* beta,
                             hipComplex* y, int incy) {
    return hermitian_mv(handle, uplo, n, alpha, a, lda, x, incx, beta, y, incy, false);
}

hipblasStatus_t auroraChemvRowMajorStridedBatched(
    hipblasHandle_t handle, hipblasFillMode_t uplo, int n, const hipComplex* alpha,
    const hipComplex* a, int lda, hipblasStride strideA, const hipComplex* x, int incx,
    hipblasStride strideX, const hipComplex* beta, hipComplex* y, int incy,
    hipblasStride strideY, int batchCount) {
    return hermitian_mv(handle, uplo, n, alpha, a, lda, x, incx, beta, y, incy, true,
                        strideA, strideX, strideY, batchCount);
}

hipblasStatus_t auroraChemvRowMajor(hipblasHandle_t handle, hipblasFillMode_t uplo, int n,
                             const hipComplex* alpha, const hipComplex* a, int lda,
                             const hipComplex* x, int incx, const hipComplex* beta,
                             hipComplex* y, int incy) {
    return hermitian_mv(handle, uplo, n, alpha, a, lda, x, incx, beta, y, incy, true);
}

hipblasStatus_t hipblasSgbmv(hipblasHandle_t handle, hipblasOperation_t trans, int m, int n,
                             int kl, int ku, const float* alpha, const float* a, int lda,
                             const float* x, int incx, const float* beta, float* y, int incy) {
    if (!handle) return HIPBLAS_STATUS_NOT_INITIALIZED;
    if (!operation(trans)) return HIPBLAS_STATUS_INVALID_ENUM;
    const int64_t band = int64_t(kl) + ku + 1;
    if (m < 0 || n < 0 || kl < 0 || ku < 0 || band > lda || !incx || !incy)
        return HIPBLAS_STATUS_INVALID_VALUE;
    if (!m || !n) return HIPBLAS_STATUS_SUCCESS;
    if (!alpha || !beta) return HIPBLAS_STATUS_INVALID_VALUE;
    auto ctx = static_cast<Context*>(handle);
    const bool device = ctx->mode == HIPBLAS_POINTER_MODE_DEVICE;
    float scaleA = device ? 0.f : *alpha;
    float scaleY = device ? 0.f : *beta;
    if (!device && scaleA == 0 && scaleY == 1) return HIPBLAS_STATUS_SUCCESS;
    const bool transpose = trans != HIPBLAS_OP_N;
    const int rows = transpose ? n : m;
    const int inner = transpose ? m : n;
    View vy;
    if (!vector_view(y, rows, incy, vy)) return HIPBLAS_STATUS_INVALID_VALUE;
    VectorRange out(vy, rows, incy);
    View va = vy, vx = vy, p = vy, q = vy;
    if (device && (!view(alpha, 0, p) || !view(beta, 0, q) || out.contains(p) || out.contains(q)))
        return HIPBLAS_STATUS_INVALID_VALUE;
    bool product = device || scaleA != 0;
    if (device && (!a || !x)) {
        // Verify a zero alpha before omitting an input. Replayed device
        // coefficients can change, so capture requires both inputs.
        hipStreamCaptureStatus capture;
        auto err = hipStreamIsCapturing(ctx->stream, &capture);
        if (err != hipSuccess) return status(err);
        if (capture != hipStreamCaptureStatusNone) return HIPBLAS_STATUS_NOT_SUPPORTED;
        auto rc = scalar(handle, alpha, scaleA);
        if (rc != HIPBLAS_STATUS_SUCCESS) return rc;
        if (scaleA != 0) return HIPBLAS_STATUS_INVALID_VALUE;
        product = false;
    }
    if (product) {
        const auto last = last_element(int(band), n, lda);
        if (!view(a, last, va) || !vector_view(x, inner, incx, vx) ||
            out.overlaps(VectorRange(vx, inner, incx)) ||
            (va.base == vy.base && va.offset <= out.last && out.first <= int64_t(va.offset + last)))
            return HIPBLAS_STATUS_INVALID_VALUE;
    }
    return status(hipLaunchKernelGGL(sgbmv_kernel, groups(rows, 128), 128, 0, ctx->stream,
        rows, product ? inner : 0, transpose ? ku : kl, transpose ? kl : ku,
        va.base, va.offset + unsigned(ku), transpose ? lda - 1 : 1, transpose ? 1 : lda - 1,
        vx.base, vx.offset, incx, vy.base, vy.offset, incy, scaleA, scaleY, p.base, p.offset,
        q.base, q.offset, unsigned(device)));
}

namespace {
hipblasStatus_t symmetric_mv(hipblasHandle_t handle, hipblasFillMode_t uplo, int n, int k,
    const float* alpha, const float* a, int lda, const float* x, int incx, const float* beta,
    float* y, int incy, bool banded, bool packed = false) {
    if (!handle) return HIPBLAS_STATUS_NOT_INITIALIZED;
    if (uplo != HIPBLAS_FILL_MODE_UPPER && uplo != HIPBLAS_FILL_MODE_LOWER)
        return HIPBLAS_STATUS_INVALID_ENUM;
    if (n < 0 || k < 0 || !incx || !incy || (!packed && (banded ? lda <= k : lda < std::max(1, n))))
        return HIPBLAS_STATUS_INVALID_VALUE;
    if (!n) return HIPBLAS_STATUS_SUCCESS;
    if (!alpha || !beta) return HIPBLAS_STATUS_INVALID_VALUE;
    auto ctx = static_cast<Context*>(handle);
    const bool device = ctx->mode == HIPBLAS_POINTER_MODE_DEVICE;
    float scaleA = device ? 0.f : *alpha;
    float scaleY = device ? 0.f : *beta;
    if (!device && scaleA == 0 && scaleY == 1) return HIPBLAS_STATUS_SUCCESS;
    View vy;
    if (!vector_view(y, n, incy, vy)) return HIPBLAS_STATUS_INVALID_VALUE;
    VectorRange out(vy, n, incy);
    View va = vy, vx = vy, p = vy, q = vy;
    if (device && (!view(alpha, 0, p) || !view(beta, 0, q) || out.contains(p) || out.contains(q)))
        return HIPBLAS_STATUS_INVALID_VALUE;
    bool product = device || scaleA != 0;
    if (device && (!a || !x)) {
        // During replay a previously zero device coefficient could change.
        hipStreamCaptureStatus capture;
        auto err = hipStreamIsCapturing(ctx->stream, &capture);
        if (err != hipSuccess) return status(err);
        if (capture != hipStreamCaptureStatusNone) return HIPBLAS_STATUS_NOT_SUPPORTED;
        auto rc = scalar(handle, alpha, scaleA);
        if (rc != HIPBLAS_STATUS_SUCCESS) return rc;
        if (scaleA != 0) return HIPBLAS_STATUS_INVALID_VALUE;
        product = false;
    }
    if (product) {
        const auto last = packed ? packed_last(n) : last_element(banded ? k + 1 : n, n, lda);
        if (!view(a, last, va) || !vector_view(x, n, incx, vx) ||
            out.overlaps(VectorRange(vx, n, incx)) ||
            (va.base == vy.base && va.offset <= out.last && out.first <= int64_t(va.offset + last)))
            return HIPBLAS_STATUS_INVALID_VALUE;
    }
    // For stored (i,j), SBMV addresses diagonal + i - j + j*lda.
    // Grouping the column terms lets dense and band storage share the
    // same triangular reflection without scanning outside the band.
    const bool upper = uplo == HIPBLAS_FILL_MODE_UPPER;
    const unsigned diagonal = va.offset + (banded && upper && product ? unsigned(k) : 0u);
    return status(hipLaunchKernelGGL(ssymv_kernel, groups(n, 128), 128, 0, ctx->stream,
        n, unsigned(upper), banded ? k : n - 1, unsigned(packed), va.base, diagonal,
        banded ? lda - 1 : lda, vx.base, vx.offset,
        incx, vy.base, vy.offset, incy, scaleA, scaleY, p.base, p.offset, q.base, q.offset,
        unsigned(device)));
}
} // namespace

hipblasStatus_t hipblasSspmv(hipblasHandle_t handle, hipblasFillMode_t uplo, int n,
                             const float* alpha, const float* a, const float* x,
                             int incx, const float* beta, float* y, int incy) {
    return symmetric_mv(handle, uplo, n, 0, alpha, a, 0, x, incx, beta, y, incy, false, true);
}

hipblasStatus_t hipblasSsbmv(hipblasHandle_t handle, hipblasFillMode_t uplo, int n, int k,
                             const float* alpha, const float* a, int lda, const float* x,
                             int incx, const float* beta, float* y, int incy) {
    return symmetric_mv(handle, uplo, n, k, alpha, a, lda, x, incx, beta, y, incy, true);
}

hipblasStatus_t hipblasSsymv(hipblasHandle_t handle, hipblasFillMode_t uplo, int n,
                             const float* alpha, const float* a, int lda, const float* x,
                             int incx, const float* beta, float* y, int incy) {
    return symmetric_mv(handle, uplo, n, 0, alpha, a, lda, x, incx, beta, y, incy, false);
}

hipblasStatus_t hipblasSgemv(hipblasHandle_t handle, hipblasOperation_t trans, int m, int n,
                             const float* alpha, const float* a, int lda, const float* x,
                             int incx, const float* beta, float* y, int incy) {
    return hipblasSgemvStridedBatched(handle, trans, m, n, alpha, a, lda, 0,
                                      x, incx, 0, beta, y, incy, 0, 1);
}

hipblasStatus_t hipblasSgemvStridedBatched(
    hipblasHandle_t handle, hipblasOperation_t trans, int m, int n, const float* alpha,
    const float* a, int lda, hipblasStride strideA, const float* x, int incx, hipblasStride strideX,
    const float* beta, float* y, int incy, hipblasStride strideY, int batchCount) {
    if (!handle) return HIPBLAS_STATUS_NOT_INITIALIZED;
    if (!operation(trans)) return HIPBLAS_STATUS_INVALID_ENUM;
    if (m < 0 || n < 0 || batchCount < 0 || lda < std::max(1, m) || !incx || !incy)
        return HIPBLAS_STATUS_INVALID_VALUE;
    if (!m || !n || !batchCount) return HIPBLAS_STATUS_SUCCESS;
    float scaleA, scaleY;
    auto err = scalar(handle, alpha, scaleA);
    if (err != HIPBLAS_STATUS_SUCCESS) return err;
    err = scalar(handle, beta, scaleY);
    if (err != HIPBLAS_STATUS_SUCCESS) return err;
    if (scaleA == 0 && scaleY == 1) return HIPBLAS_STATUS_SUCCESS;

    bool ta = trans != HIPBLAS_OP_N;
    int rows = ta ? n : m;
    int k = scaleA == 0 ? 0 : (ta ? m : n);
    View vy;
    if (!vector_view(y, rows, incy, vy, batchCount, strideY, true))
        return HIPBLAS_STATUS_INVALID_VALUE;
    View va = vy, vx = vy;
    if (k && (!matrix_view(a, m, n, lda, batchCount, strideA, false, va) ||
              !vector_view(x, k, incx, vx, batchCount, strideX)))
        return HIPBLAS_STATUS_INVALID_VALUE;
    // Each vector is a single column. The row stride encodes the signed
    // increment within a vector, independent of the distance between batches.
    auto stream = static_cast<Context*>(handle)->stream;
    // Reuse the split-K reduction for dense vectors. It coalesces along
    // rows for OP_N and along the reduction dimension for OP_T.
    if (incx == 1 && incy == 1 && k >= 64) {
        bool handled = false;
        auto fast = aurora::fastGemm(HIP_R_32F, false, ta, false, rows, 1, k, aurora::bits(scaleA),
                                     va.base, va.offset, lda, strideA, vx.base, vx.offset, k,
                                     strideX, aurora::bits(scaleY), vy.base, vy.offset, rows, strideY,
                                     batchCount, stream, handled);
        if (handled) return status(fast);
    }
    dim3 grid(groups(rows, 128), 1, groups(batchCount, 1));
    return status(hipLaunchKernelGGL(sgemm_kernel, grid, dim3(128), 0, stream, rows, 1, k, scaleA,
                                     va.base, va.offset, ta ? lda : 1, ta ? 1 : lda,
                                     vx.base, vx.offset, incx, 0, scaleY, vy.base, vy.offset, incy, 0,
                                     batchCount, strideA, strideX, strideY));
}

hipblasStatus_t hipblasSdgmm(hipblasHandle_t handle, hipblasSideMode_t side, int m, int n,
                             const float* a, int lda, const float* x, int incx, float* c, int ldc) {
    if (!handle) return HIPBLAS_STATUS_NOT_INITIALIZED;
    if (side != HIPBLAS_SIDE_LEFT && side != HIPBLAS_SIDE_RIGHT) return HIPBLAS_STATUS_INVALID_ENUM;
    if (m < 0 || n < 0 || lda < m || ldc < m) return HIPBLAS_STATUS_INVALID_VALUE;
    if (!m || !n) return HIPBLAS_STATUS_SUCCESS;
    const bool right = side == HIPBLAS_SIDE_RIGHT;
    // DGMM permits a zero increment, unlike routines that update x.
    const int length = incx ? (right ? n : m) : 1;
    const int step = incx ? incx : 1;
    View va, vx, vc;
    const auto lastA = last_element(m, n, lda);
    const auto lastC = last_element(m, n, ldc);
    if (!view(a, lastA, va) || !view(c, lastC, vc) || !vector_view(x, length, step, vx))
        return HIPBLAS_STATUS_INVALID_VALUE;
    // Only exact in-place matrix views have a single reader and writer
    // per element. A diagonal entry may be read by many different lanes.
    if (va.base == vc.base && va.offset <= vc.offset + lastC && vc.offset <= va.offset + lastA &&
        (a != c || lda != ldc)) return HIPBLAS_STATUS_INVALID_VALUE;
    VectorRange diagonal(vx, length, step);
    if (vx.base == vc.base && diagonal.first <= int64_t(vc.offset + lastC) && vc.offset <= diagonal.last)
        return HIPBLAS_STATUS_INVALID_VALUE;
    auto stream = static_cast<Context*>(handle)->stream;
    dim3 grid(groups(m, 16), groups(n, 8));
    return status(hipLaunchKernelGGL(sdgmm_kernel, grid, dim3(16, 8), 0, stream, m, n,
        va.base, va.offset, lda, vx.base, vx.offset, right ? 0 : incx, right ? incx : 0,
        vc.base, vc.offset, ldc));
}

namespace {
// The outer routine has validated the complete spans, including any padding.
// Keep offsets in elements so unaligned submatrices share their descriptors.
View sub(View v, unsigned offset) {
    return {v.base, v.offset + offset};
}

constexpr int panel = 64;
int split(int n) {
    // Keep the leading panels aligned, including when the final one is short.
    return ((n + panel - 1) / (2 * panel)) * panel;
}

struct BlockProduct {
    Context* ctx;
    float alpha, beta;
    View x, y;

    hipblasStatus_t multiply(bool ta, bool tb, int m, int n, int k, View a, int lda,
                             View b, int ldb, View c, int ldc, bool solve, bool scaleC) const {
        if (ctx->mode == HIPBLAS_POINTER_MODE_DEVICE) {
            // Either free dimension can be a very large number of systems.
            // Split only when the guarded GEMM exceeds Vulkan's grid limit.
            constexpr unsigned rows = 65535u * 64, cols = 65535u * 32;
            for (unsigned j = 0; j < unsigned(n); j += cols)
                for (unsigned i = 0; i < unsigned(m); i += rows) {
                    auto err = aurora::blockUpdate(ta, tb, std::min(rows, m - i),
                        std::min(cols, n - j), k, a.base, a.offset + (ta ? i * lda : i), lda,
                        b.base, b.offset + (tb ? j : j * ldb), ldb,
                        c.base, c.offset + i + j * ldc, ldc, x.base, x.offset,
                        y.base, y.offset, solve, scaleC, ctx->stream);
                    if (err != hipSuccess) return status(err);
                }
            return HIPBLAS_STATUS_SUCCESS;
        }
        const float factor = solve ? -1.f : alpha;
        const float old = scaleC ? beta : 1.f;
        return hipblasSgemm(ctx, ta ? HIPBLAS_OP_T : HIPBLAS_OP_N,
                           tb ? HIPBLAS_OP_T : HIPBLAS_OP_N, m, n, k, &factor,
                           a.base + a.offset, lda, b.base + b.offset, ldb,
                           &old, c.base + c.offset, ldc);
    }
};

enum class SideOp { Solve, Triangular, Symmetric };

// Work in the left-sided equation. For a right-sided operation, transpose
// the whole update when dispatching GEMM, leaving the physical strides intact.
template<class Leaf>
hipblasStatus_t side_blocks(SideOp op, const BlockProduct& product, const Leaf& leaf,
                            bool right, bool lower, bool transpose, int order, int systems,
                            View a, int lda, View b, int ldb, View c, int ldc, bool scaled = false) {
    if (order <= panel) return leaf(order, a, b, c, scaled);
    const int cut = split(order);
    const int size[] = {cut, order - cut};
    const unsigned step = cut;
    const View source[] = {b, sub(b, right ? step * ldb : step)};
    const View dest[] = {c, sub(c, right ? step * ldc : step)};
    const View off = sub(a, (lower != transpose) ? step : step * lda);
    const bool solve = op == SideOp::Solve;
    auto diagonal = [&](int i, bool done) {
        View block = i ? sub(a, step * (lda + 1u)) : a;
        return side_blocks(op, product, leaf, right, lower, transpose, size[i], systems,
                           block, lda, source[i], ldb, dest[i], ldc, done);
    };
    auto update = [&](int i, bool trans) {
        int j = 1 - i;
        if (right)
            return product.multiply(false, !trans, systems, size[i], size[j], source[j], ldb,
                                    off, lda, dest[i], ldc, solve, solve && !scaled);
        return product.multiply(trans, false, size[i], systems, size[j], off, lda,
                                source[j], ldb, dest[i], ldc, solve, solve && !scaled);
    };
    const int dst = lower ? 1 : 0;
    // Solve the independent half first. For in-place multiplication reverse
    // that order so the off-diagonal product still reads the original B.
    const int first = solve ? 1 - dst : dst;
    auto rc = diagonal(first, scaled);
    if (rc != HIPBLAS_STATUS_SUCCESS) return rc;
    rc = update(dst, transpose);
    if (rc != HIPBLAS_STATUS_SUCCESS) return rc;
    rc = diagonal(1 - first, solve);
    if (rc != HIPBLAS_STATUS_SUCCESS || op != SideOp::Symmetric) return rc;
    return update(1 - dst, !transpose);
}
} // namespace

hipblasStatus_t hipblasSsymm(hipblasHandle_t handle, hipblasSideMode_t side, hipblasFillMode_t uplo,
                             int m, int n, const float* alpha, const float* a, int lda,
                             const float* b, int ldb, const float* beta, float* c, int ldc) {
    if (!handle) return HIPBLAS_STATUS_NOT_INITIALIZED;
    if ((side != HIPBLAS_SIDE_LEFT && side != HIPBLAS_SIDE_RIGHT) ||
        (uplo != HIPBLAS_FILL_MODE_UPPER && uplo != HIPBLAS_FILL_MODE_LOWER))
        return HIPBLAS_STATUS_INVALID_ENUM;
    const bool right = side == HIPBLAS_SIDE_RIGHT;
    int order = right ? n : m;
    if (m < 0 || n < 0 || lda < std::max(1, order) || ldb < std::max(1, m) ||
        ldc < std::max(1, m)) return HIPBLAS_STATUS_INVALID_VALUE;
    if (!m || !n) return HIPBLAS_STATUS_SUCCESS;
    if (!alpha || !beta) return HIPBLAS_STATUS_INVALID_VALUE;
    auto ctx = static_cast<Context*>(handle);
    const bool device = ctx->mode == HIPBLAS_POINTER_MODE_DEVICE;
    float scale = device ? 0.f : *alpha, scaleC = device ? 0.f : *beta;
    if (!device && scale == 0) {
        if (scaleC == 1) return HIPBLAS_STATUS_SUCCESS;
        order = 0;
    }
    View vc;
    const auto lastC = last_element(m, n, ldc);
    if (!view(c, lastC, vc)) return HIPBLAS_STATUS_INVALID_VALUE;
    auto read_view = [&](const float* ptr, uint64_t last, View& v) {
        return view(ptr, last, v) && (v.base != vc.base || v.offset > vc.offset + lastC ||
                                     vc.offset > v.offset + last);
    };
    View va = vc, vb = vc, p = vc, q = vc;
    if (device) {
        if (!read_view(alpha, 0, p) || !read_view(beta, 0, q)) return HIPBLAS_STATUS_INVALID_VALUE;
        if (!a || !b) {
            // Only a known zero alpha can excuse a missing operand. Pin
            // this launch to scaling C, even if the device scalar changes.
            hipStreamCaptureStatus capture;
            auto err = hipStreamIsCapturing(ctx->stream, &capture);
            if (err != hipSuccess) return status(err);
            if (capture != hipStreamCaptureStatusNone) return HIPBLAS_STATUS_NOT_SUPPORTED;
            auto rc = scalar(handle, alpha, scale);
            if (rc != HIPBLAS_STATUS_SUCCESS) return rc;
            if (scale != 0) return HIPBLAS_STATUS_INVALID_VALUE;
            order = 0;
        }
    }
    if (order && (!read_view(a, last_element(order, order, lda), va) ||
                  !read_view(b, last_element(m, n, ldb), vb))) return HIPBLAS_STATUS_INVALID_VALUE;
    auto leaf = [&](int size, View av, View bv, View cv, bool) {
        int rows = right ? m : size, cols = right ? size : n;
        dim3 grid(groups(rows, 16), groups(cols, 8));
        return status(hipLaunchKernelGGL(ssymm_kernel, grid, dim3(16, 8), 0, ctx->stream,
            rows, cols, order ? size : 0, unsigned(right), unsigned(uplo == HIPBLAS_FILL_MODE_UPPER),
            av.base, av.offset, lda, bv.base, bv.offset, ldb, cv.base, cv.offset, ldc,
            scale, scaleC, p.base, p.offset, q.base, q.offset, unsigned(device)));
    };
    if (!order) return leaf(right ? n : m, va, vb, vc, false);
    return side_blocks(SideOp::Symmetric, {ctx, scale, scaleC, p, q}, leaf, right,
                       uplo == HIPBLAS_FILL_MODE_LOWER, false, order, right ? m : n,
                       va, lda, vb, ldb, vc, ldc);
}

hipblasStatus_t hipblasSgeam(hipblasHandle_t handle, hipblasOperation_t transA,
                             hipblasOperation_t transB, int m, int n, const float* alpha,
                             const float* a, int lda, const float* beta, const float* b, int ldb,
                             float* c, int ldc) {
    if (!handle) return HIPBLAS_STATUS_NOT_INITIALIZED;
    if (!operation(transA) || !operation(transB)) return HIPBLAS_STATUS_INVALID_ENUM;
    const bool ta = transA != HIPBLAS_OP_N, tb = transB != HIPBLAS_OP_N;
    if (m < 0 || n < 0 || lda < std::max(1, ta ? n : m) || ldb < std::max(1, tb ? n : m) ||
        ldc < std::max(1, m)) return HIPBLAS_STATUS_INVALID_VALUE;
    if (!m || !n) return HIPBLAS_STATUS_SUCCESS;
    if (!alpha || !beta || !c || (a == c && (ta || lda != ldc)) || (b == c && (tb || ldb != ldc)))
        return HIPBLAS_STATUS_INVALID_VALUE;

    auto ctx = static_cast<Context*>(handle);
    const bool device = ctx->mode == HIPBLAS_POINTER_MODE_DEVICE;
    const auto lastC = last_element(m, n, ldc);
    View vc;
    if (!view(c, lastC, vc)) return HIPBLAS_STATUS_INVALID_VALUE;
    auto overlapsC = [&](View input, uint64_t last) {
        return input.base == vc.base && input.offset <= vc.offset + lastC &&
               vc.offset <= input.offset + last;
    };
    View vx = vc, vy = vc, va = vc, vb = vc;
    float scaleA = 0, scaleB = 0;
    if (device) {
        if (!view(alpha, 0, vx) || !view(beta, 0, vy) || overlapsC(vx, 0) || overlapsC(vy, 0))
            return HIPBLAS_STATUS_INVALID_VALUE;
        // A missing matrix requires a zero coefficient. A captured device
        // scalar can change on replay, so both addresses must then exist.
        if (!a || !b) {
            hipStreamCaptureStatus capture;
            auto err = hipStreamIsCapturing(ctx->stream, &capture);
            if (err != hipSuccess) return status(err);
            if (capture != hipStreamCaptureStatusNone) return HIPBLAS_STATUS_NOT_SUPPORTED;
            if (!a) {
                auto rc = scalar(handle, alpha, scaleA);
                if (rc != HIPBLAS_STATUS_SUCCESS) return rc;
            }
            if (!b) {
                auto rc = scalar(handle, beta, scaleB);
                if (rc != HIPBLAS_STATUS_SUCCESS) return rc;
            }
        }
    } else {
        scaleA = *alpha;
        scaleB = *beta;
    }
    auto input = [&](const float* ptr, bool transpose, int ld, float scale, View& v) {
        if (!ptr) return scale == 0;
        auto last = last_element(transpose ? n : m, transpose ? m : n, ld);
        return view(ptr, last, v) && (ptr == c || !overlapsC(v, last));
    };
    if (!input(a, ta, lda, scaleA, va) || !input(b, tb, ldb, scaleB, vb))
        return HIPBLAS_STATUS_INVALID_VALUE;

    dim3 grid(groups(m, 16), groups(n, 8));
    return status(hipLaunchKernelGGL(sgeam_kernel, grid, dim3(16, 8), 0, ctx->stream, m, n,
        va.base, va.offset, ta ? lda : 1, ta ? 1 : lda, vb.base, vb.offset, tb ? ldb : 1,
        tb ? 1 : ldb, vc.base, vc.offset, ldc, scaleA, scaleB, vx.base, vx.offset,
        vy.base, vy.offset, device));
}

hipblasStatus_t hipblasSsyrk(hipblasHandle_t handle, hipblasFillMode_t uplo,
                             hipblasOperation_t transA, int n, int k, const float* alpha,
                             const float* a, int lda, const float* beta, float* c, int ldc) {
    return hipblasSsyrkStridedBatched(handle, uplo, transA, n, k, alpha, a, lda, 0,
                                       beta, c, ldc, 0, 1);
}

namespace {
hipblasStatus_t symmetric_rank_k(
    hipblasHandle_t handle, hipblasFillMode_t uplo, hipblasOperation_t transA,
    int n, int k, const float* alpha, const float* a, int lda, hipblasStride strideA,
    const float* beta, float* c, int ldc, hipblasStride strideC, int batchCount,
    bool rankTwo, const float* b, int ldb, hipblasStride strideB) {
    if (!handle) return HIPBLAS_STATUS_NOT_INITIALIZED;
    if (!operation(transA) || (uplo != HIPBLAS_FILL_MODE_UPPER && uplo != HIPBLAS_FILL_MODE_LOWER))
        return HIPBLAS_STATUS_INVALID_ENUM;
    const bool trans = transA != HIPBLAS_OP_N;
    if (n < 0 || k < 0 || batchCount < 0 || lda < std::max(1, trans ? k : n) ||
        (rankTwo && ldb < std::max(1, trans ? k : n)) || ldc < std::max(1, n))
        return HIPBLAS_STATUS_INVALID_VALUE;
    if (!n || !batchCount) return HIPBLAS_STATUS_SUCCESS;
    if (!beta || (k && !alpha)) return HIPBLAS_STATUS_INVALID_VALUE;

    auto ctx = static_cast<Context*>(handle);
    const bool device = ctx->mode == HIPBLAS_POINTER_MODE_DEVICE;
    float scaleA = 0, scaleC = 0;
    if (!device) {
        scaleC = *beta;
        if (k) scaleA = *alpha;
        if (scaleA == 0) k = 0;
        if (!k && scaleC == 1) return HIPBLAS_STATUS_SUCCESS;
    } else if (k && (!a || (rankTwo && !b))) {
        // A null input is legal only when alpha is zero. Its value cannot
        // be guaranteed for future replays of a captured device pointer.
        hipStreamCaptureStatus capture;
        auto err = hipStreamIsCapturing(ctx->stream, &capture);
        if (err != hipSuccess) return status(err);
        if (capture != hipStreamCaptureStatusNone) return HIPBLAS_STATUS_NOT_SUPPORTED;
        auto result = scalar(handle, alpha, scaleA);
        if (result != HIPBLAS_STATUS_SUCCESS) return result;
        if (scaleA != 0) return HIPBLAS_STATUS_INVALID_VALUE;
        k = 0;
    }

    View vc;
    if (!matrix_view(c, n, n, ldc, batchCount, strideC, true, vc))
        return HIPBLAS_STATUS_INVALID_VALUE;
    const auto lastC = last_element(n, n, ldc) + uint64_t(strideC) * (batchCount - 1);
    auto overlapsC = [&](View input, uint64_t last) {
        return input.base == vc.base && input.offset <= vc.offset + lastC &&
               vc.offset <= input.offset + last;
    };
    View va = vc, vb = vc, vx = vc, vy = vc;
    if (device && (!view(beta, 0, vy) || overlapsC(vy, 0) ||
                   (k && (!view(alpha, 0, vx) || overlapsC(vx, 0)))))
        return HIPBLAS_STATUS_INVALID_VALUE;
    if (k) {
        const int rows = trans ? k : n;
        const int cols = trans ? n : k;
        if (!matrix_view(a, rows, cols, lda, batchCount, strideA, false, va) ||
            overlapsC(va, last_element(rows, cols, lda) + uint64_t(strideA) * (batchCount - 1)))
            return HIPBLAS_STATUS_INVALID_VALUE;
        if (rankTwo) {
            const auto lastB = last_element(rows, cols, ldb);
            if (!batch_view(b, lastB, batchCount, strideB, false, vb) ||
                overlapsC(vb, lastB + uint64_t(strideB) * (batchCount - 1)))
                return HIPBLAS_STATUS_INVALID_VALUE;
        }
    }

    dim3 grid(groups(n, 16), groups(n, 8), groups(batchCount, 1));
    if (rankTwo)
        return status(hipLaunchKernelGGL(ssyr2k_kernel, grid, dim3(16, 8), 0, ctx->stream, n, k,
            unsigned(uplo == HIPBLAS_FILL_MODE_UPPER), va.base, va.offset, trans ? lda : 1,
            trans ? 1 : lda, vb.base, vb.offset, trans ? ldb : 1, trans ? 1 : ldb,
            vc.base, vc.offset, ldc, scaleA, scaleC, vx.base, vx.offset, vy.base, vy.offset,
            unsigned(device), batchCount, strideA, strideB, strideC));
    const bool upper = uplo == HIPBLAS_FILL_MODE_UPPER;
    // The portable aligned GEMM can dispatch every level together. Keep
    // cooperative-matrix devices on their native off-diagonal kernels.
    if (batchCount == 1 && !device && k && n % panel == 0 && k % 16 == 0 &&
        (va.offset | lda) % 4 == 0) {
        const auto caps = aurora::coopMatrixCaps();
        if (caps.maxInvocations >= 256 && !(caps.mask & aurora::CoopMatFP32_8x8x8_F32))
            return status(aurora::syrkTiles(trans, upper, n / panel, k, scaleA, va.base,
                          va.offset, lda, scaleC, vc.base, vc.offset, ldc, ctx->stream));
    }
    // Equal halves give identical, independent GEMMs at each recursion
    // depth. Dispatch the entire level in Z, including the diagonal leaves.
    if (batchCount == 1 && !device && k && n >= panel && (n & (n - 1)) == 0) {
        const unsigned row = trans ? lda : 1;
        const unsigned diag = ldc + 1u;
        for (int width = n; width > panel; width /= 2) {
            unsigned half = width / 2;
            auto rc = hipblasSgemmStridedBatched(handle, transA, trans ? HIPBLAS_OP_N : HIPBLAS_OP_T,
                half, half, k, &scaleA, a + (upper ? 0 : half * row), lda, width * row,
                a + (upper ? half * row : 0), lda, width * row, &scaleC,
                c + (upper ? half * ldc : half), ldc, width * diag, n / width);
            if (rc != HIPBLAS_STATUS_SUCCESS) return rc;
        }
        return status(hipLaunchKernelGGL(ssyrk_kernel, dim3(4, 8, n / panel), dim3(16, 8), 0,
            ctx->stream, panel, k, upper, va.base, va.offset, row, trans ? 1 : lda,
            vc.base, vc.offset, ldc, n / panel, panel * row, panel * diag, scaleA, scaleC,
            vx.base, vx.offset, vy.base, vy.offset, device));
    }
    const BlockProduct product{ctx, scaleA, scaleC, vx, vy};
    auto recurse = [&](auto&& self, int size, View av, View cv) -> hipblasStatus_t {
        if (size <= panel || !k || batchCount != 1) {
            dim3 tiles(groups(size, 16), groups(size, 8), groups(batchCount, 1));
            return status(hipLaunchKernelGGL(ssyrk_kernel, tiles, dim3(16, 8), 0, ctx->stream,
                size, k, upper, av.base, av.offset, trans ? lda : 1, trans ? 1 : lda,
                cv.base, cv.offset, ldc, batchCount, strideA, strideC, scaleA, scaleC,
                vx.base, vx.offset, vy.base, vy.offset, device));
        }
        unsigned cut = split(size);
        View second = sub(av, trans ? cut * lda : cut);
        auto rc = self(self, cut, av, cv);
        if (rc != HIPBLAS_STATUS_SUCCESS) return rc;
        rc = self(self, size - cut, second, sub(cv, cut * (ldc + 1u)));
        if (rc != HIPBLAS_STATUS_SUCCESS) return rc;
        return product.multiply(trans, !trans, upper ? cut : size - cut,
                                upper ? size - cut : cut, k, upper ? av : second, lda,
                                upper ? second : av, lda, sub(cv, upper ? cut * ldc : cut),
                                ldc, false, true);
    };
    return recurse(recurse, n, va, vc);
}
} // namespace

hipblasStatus_t hipblasSsyrkStridedBatched(
    hipblasHandle_t handle, hipblasFillMode_t uplo, hipblasOperation_t transA,
    int n, int k, const float* alpha, const float* a, int lda, hipblasStride strideA,
    const float* beta, float* c, int ldc, hipblasStride strideC, int batchCount) {
    return symmetric_rank_k(handle, uplo, transA, n, k, alpha, a, lda, strideA, beta, c, ldc,
                            strideC, batchCount, false, nullptr, 0, 0);
}

hipblasStatus_t hipblasSsyr2k(hipblasHandle_t handle, hipblasFillMode_t uplo,
                              hipblasOperation_t transA, int n, int k, const float* alpha,
                              const float* a, int lda, const float* b, int ldb,
                              const float* beta, float* c, int ldc) {
    return symmetric_rank_k(handle, uplo, transA, n, k, alpha, a, lda, 0, beta, c, ldc,
                            0, 1, true, b, ldb, 0);
}

hipblasStatus_t hipblasSsyr2kStridedBatched(
    hipblasHandle_t handle, hipblasFillMode_t uplo, hipblasOperation_t transA,
    int n, int k, const float* alpha, const float* a, int lda, hipblasStride strideA,
    const float* b, int ldb, hipblasStride strideB, const float* beta, float* c,
    int ldc, hipblasStride strideC, int batchCount) {
    return symmetric_rank_k(handle, uplo, transA, n, k, alpha, a, lda, strideA, beta, c, ldc,
                            strideC, batchCount, true, b, ldb, strideB);
}

namespace {
enum class TriangleLayout { Dense, Band, Packed };

hipblasStatus_t triangular_vector(hipblasHandle_t handle, hipblasFillMode_t uplo,
    hipblasOperation_t transA, hipblasDiagType_t diag, int n, const float* a, int lda,
    float* x, int incx, bool solve, TriangleLayout layout = TriangleLayout::Dense, int k = 0) {
    const bool banded = layout == TriangleLayout::Band;
    const bool packed = layout == TriangleLayout::Packed;
    if (!handle) return HIPBLAS_STATUS_NOT_INITIALIZED;
    if (!operation(transA) || (uplo != HIPBLAS_FILL_MODE_LOWER && uplo != HIPBLAS_FILL_MODE_UPPER) ||
        (diag != HIPBLAS_DIAG_UNIT && diag != HIPBLAS_DIAG_NON_UNIT))
        return HIPBLAS_STATUS_INVALID_ENUM;
    if (n < 0 || !incx || (banded ? (k < 0 || lda <= k) : (!packed && lda < std::max(1, n))))
        return HIPBLAS_STATUS_INVALID_VALUE;
    if (!n) return HIPBLAS_STATUS_SUCCESS;
    View va, vx;
    const auto last = packed ? packed_last(n) : last_element(banded ? k + 1 : n, n, lda);
    if (!view(a, last, va) || !vector_view(x, n, incx, vx)) return HIPBLAS_STATUS_INVALID_VALUE;
    VectorRange out(vx, n, incx);
    if (va.base == vx.base && va.offset <= out.last && out.first <= int64_t(va.offset + last))
        return HIPBLAS_STATUS_INVALID_VALUE;
    const bool transpose = transA != HIPBLAS_OP_N;
    const bool lower = (uplo == HIPBLAS_FILL_MODE_LOWER) != transpose;
    // Band column j stores row i at (upper ? k : 0) + i - j.
    // Fold the -j into the column stride before transposing the view.
    const unsigned origin = va.offset + (banded && uplo == HIPBLAS_FILL_MODE_UPPER ? k : 0);
    const int pitch = banded ? lda - 1 : lda;
    auto stream = static_cast<Context*>(handle)->stream;
    return status(hipLaunchKernelGGL(triangular_vector_kernel, 1, 128, 0, stream, n, va.base,
        origin, transpose ? pitch : 1, transpose ? 1 : pitch, vx.base, vx.offset, incx,
        unsigned(lower), unsigned(diag == HIPBLAS_DIAG_UNIT), unsigned(solve), banded ? k : n - 1,
        unsigned(packed), unsigned(uplo == HIPBLAS_FILL_MODE_UPPER)));
}
} // namespace

hipblasStatus_t hipblasStrmv(hipblasHandle_t handle, hipblasFillMode_t uplo,
                             hipblasOperation_t transA, hipblasDiagType_t diag, int n,
                             const float* a, int lda, float* x, int incx) {
    return triangular_vector(handle, uplo, transA, diag, n, a, lda, x, incx, false);
}

hipblasStatus_t hipblasStrsv(hipblasHandle_t handle, hipblasFillMode_t uplo,
                             hipblasOperation_t transA, hipblasDiagType_t diag, int n,
                             const float* a, int lda, float* x, int incx) {
    return triangular_vector(handle, uplo, transA, diag, n, a, lda, x, incx, true);
}

hipblasStatus_t hipblasStbmv(hipblasHandle_t handle, hipblasFillMode_t uplo,
                             hipblasOperation_t transA, hipblasDiagType_t diag, int n, int k,
                             const float* a, int lda, float* x, int incx) {
    return triangular_vector(handle, uplo, transA, diag, n, a, lda, x, incx, false, TriangleLayout::Band, k);
}

hipblasStatus_t hipblasStbsv(hipblasHandle_t handle, hipblasFillMode_t uplo,
                             hipblasOperation_t transA, hipblasDiagType_t diag, int n, int k,
                             const float* a, int lda, float* x, int incx) {
    return triangular_vector(handle, uplo, transA, diag, n, a, lda, x, incx, true, TriangleLayout::Band, k);
}

hipblasStatus_t hipblasStpmv(hipblasHandle_t handle, hipblasFillMode_t uplo,
                             hipblasOperation_t transA, hipblasDiagType_t diag, int n,
                             const float* a, float* x, int incx) {
    return triangular_vector(handle, uplo, transA, diag, n, a, 0, x, incx, false, TriangleLayout::Packed);
}

hipblasStatus_t hipblasStpsv(hipblasHandle_t handle, hipblasFillMode_t uplo,
                             hipblasOperation_t transA, hipblasDiagType_t diag, int n,
                             const float* a, float* x, int incx) {
    return triangular_vector(handle, uplo, transA, diag, n, a, 0, x, incx, true, TriangleLayout::Packed);
}

hipblasStatus_t hipblasStrmm(hipblasHandle_t handle, hipblasSideMode_t side, hipblasFillMode_t uplo,
                             hipblasOperation_t transA, hipblasDiagType_t diag, int m, int n,
                             const float* alpha, const float* a, int lda, const float* b, int ldb,
                             float* c, int ldc) {
    if (!handle) return HIPBLAS_STATUS_NOT_INITIALIZED;
    if (!operation(transA) || (side != HIPBLAS_SIDE_LEFT && side != HIPBLAS_SIDE_RIGHT) ||
        (uplo != HIPBLAS_FILL_MODE_UPPER && uplo != HIPBLAS_FILL_MODE_LOWER) ||
        (diag != HIPBLAS_DIAG_NON_UNIT && diag != HIPBLAS_DIAG_UNIT))
        return HIPBLAS_STATUS_INVALID_ENUM;
    const bool right = side == HIPBLAS_SIDE_RIGHT;
    const int order = right ? n : m;
    const int systems = right ? m : n;
    if (m < 0 || n < 0 || lda < std::max(1, order) || ldb < std::max(1, m) ||
        ldc < std::max(1, m)) return HIPBLAS_STATUS_INVALID_VALUE;
    if (!m || !n) return HIPBLAS_STATUS_SUCCESS;
    const bool inplace = b == c;
    if (!alpha || (inplace && ldb != ldc)) return HIPBLAS_STATUS_INVALID_VALUE;
    View vc;
    const auto lastC = last_element(m, n, ldc);
    if (!view(c, lastC, vc)) return HIPBLAS_STATUS_INVALID_VALUE;
    auto separate = [&](const float* ptr, uint64_t last, View& v) {
        return view(ptr, last, v) && (v.base != vc.base || v.offset > vc.offset + lastC ||
                                     vc.offset > v.offset + last);
    };
    auto ctx = static_cast<Context*>(handle);
    bool device = ctx->mode == HIPBLAS_POINTER_MODE_DEVICE;
    View va = vc, vb = vc, coeff = vc;
    float scale = 0;
    if (device && !separate(alpha, 0, coeff)) return HIPBLAS_STATUS_INVALID_VALUE;
    if (device && (!a || !b)) {
        // A device scalar can change between replays. Only allow a missing
        // operand if we can verify zero alpha and freeze it for this launch.
        hipStreamCaptureStatus capture;
        auto err = hipStreamIsCapturing(ctx->stream, &capture);
        if (err != hipSuccess) return status(err);
        if (capture != hipStreamCaptureStatusNone) return HIPBLAS_STATUS_NOT_SUPPORTED;
        device = false;
    }
    if (!device) {
        auto rc = scalar(handle, alpha, scale);
        if (rc != HIPBLAS_STATUS_SUCCESS) return rc;
    }
    if (device || scale != 0) {
        if (!separate(a, last_element(order, order, lda), va) ||
            (!inplace && !separate(b, last_element(m, n, ldb), vb)))
            return HIPBLAS_STATUS_INVALID_VALUE;
    }
    const bool transpose = (transA != HIPBLAS_OP_N) != right;
    const bool lower = (uplo == HIPBLAS_FILL_MODE_LOWER) != transpose;
    auto leaf = [&](int size, View av, View bv, View cv, bool) {
        if (size == panel && !device && scale != 0 && systems % 4 == 0 && systems / 4 <= 65535)
            return status(hipLaunchKernelGGL(strmm_panel, systems / 4, 64, 0, ctx->stream,
                av.base, av.offset, transpose ? lda : 1, transpose ? 1 : lda,
                bv.base, bv.offset, right ? ldb : 1, right ? 1 : ldb,
                cv.base, cv.offset, right ? ldc : 1, right ? 1 : ldc, lower,
                diag == HIPBLAS_DIAG_UNIT, scale));
        dim3 block = inplace ? dim3(1, 128) : dim3(16, 8);
        dim3 grid(inplace ? 1u : groups(size, 16), groups(systems, block.y));
        return status(hipLaunchKernelGGL(strmm_kernel, grid, block, 0, ctx->stream,
            size, systems, av.base, av.offset, transpose ? lda : 1, transpose ? 1 : lda,
            bv.base, bv.offset, right ? ldb : 1, right ? 1 : ldb,
            cv.base, cv.offset, right ? ldc : 1, right ? 1 : ldc, unsigned(lower),
            unsigned(diag == HIPBLAS_DIAG_UNIT), scale, coeff.base, coeff.offset,
            unsigned(device), unsigned(inplace)));
    };
    if (!device && scale == 0) return leaf(order, va, vb, vc, false);
    return side_blocks(SideOp::Triangular, {ctx, scale, 1, coeff, coeff}, leaf,
                       right, lower, transpose, order, systems, va, lda, vb, ldb, vc, ldc);
}

hipblasStatus_t hipblasStrsmBatched(hipblasHandle_t handle, hipblasSideMode_t side,
                                    hipblasFillMode_t uplo, hipblasOperation_t transA,
                                    hipblasDiagType_t diag, int m, int n, const float* alpha,
                                    const float* const a[], int lda, float* const b[], int ldb,
                                    int batchCount) {
    if (!handle) return HIPBLAS_STATUS_NOT_INITIALIZED;
    if (batchCount < 0 || m < 0 || n < 0) return HIPBLAS_STATUS_INVALID_VALUE;
    if (!batchCount || !m || !n) return HIPBLAS_STATUS_SUCCESS;
    if (!a || !b || !alpha) return HIPBLAS_STATUS_INVALID_VALUE;
    auto stream = static_cast<Context*>(handle)->stream;
    hipStreamCaptureStatus capture;
    if (auto err = hipStreamIsCapturing(stream, &capture)) return status(err);
    if (capture != hipStreamCaptureStatusNone) return HIPBLAS_STATUS_NOT_SUPPORTED;
    // As for pointer-array GEMM, snapshot the tables in stream order. No
    // matrix data is staged and the solves use the normal panel kernels.
    std::unique_ptr<const float*[]> aa(new (std::nothrow) const float*[batchCount]);
    std::unique_ptr<float*[]> bb(new (std::nothrow) float*[batchCount]);
    if (!aa || !bb) return HIPBLAS_STATUS_ALLOC_FAILED;
    const size_t bytes = sizeof(float*) * batchCount;
    if (auto err = hipMemcpyAsync(aa.get(), a, bytes, hipMemcpyDefault, stream)) return status(err);
    if (auto err = hipMemcpyAsync(bb.get(), b, bytes, hipMemcpyDefault, stream)) return status(err);
    for (int i = 0; i < batchCount; ++i) {
        auto rc = hipblasStrsm(handle, side, uplo, transA, diag, m, n, alpha, aa[i], lda, bb[i], ldb);
        if (rc != HIPBLAS_STATUS_SUCCESS) return rc;
    }
    return HIPBLAS_STATUS_SUCCESS;
}

hipblasStatus_t hipblasStrsm(hipblasHandle_t handle, hipblasSideMode_t side, hipblasFillMode_t uplo,
                             hipblasOperation_t transA, hipblasDiagType_t diag, int m, int n,
                             const float* alpha, const float* a, int lda, float* b, int ldb) {
    if (!handle) return HIPBLAS_STATUS_NOT_INITIALIZED;
    if (!operation(transA) || (side != HIPBLAS_SIDE_LEFT && side != HIPBLAS_SIDE_RIGHT) ||
        (uplo != HIPBLAS_FILL_MODE_UPPER && uplo != HIPBLAS_FILL_MODE_LOWER) ||
        (diag != HIPBLAS_DIAG_NON_UNIT && diag != HIPBLAS_DIAG_UNIT))
        return HIPBLAS_STATUS_INVALID_ENUM;
    const bool right = side == HIPBLAS_SIDE_RIGHT;
    const int order = right ? n : m;
    const int systems = right ? m : n;
    if (m < 0 || n < 0 || lda < std::max(1, order) || ldb < std::max(1, m))
        return HIPBLAS_STATUS_INVALID_VALUE;
    if (!m || !n) return HIPBLAS_STATUS_SUCCESS;
    const auto ctx = static_cast<Context*>(handle);
    const auto lastB = last_element(m, n, ldb);
    View vb;
    if (!alpha || !view(b, lastB, vb)) return HIPBLAS_STATUS_INVALID_VALUE;
    auto overlapsB = [&](View input, uint64_t last) {
        return input.base == vb.base && input.offset <= vb.offset + lastB &&
               vb.offset <= input.offset + last;
    };

    // Read device alpha inside the shader so graph replay sees the current
    // scalar. If A is absent, a zero coefficient must be known before launch.
    bool device = ctx->mode == HIPBLAS_POINTER_MODE_DEVICE;
    View coeff = vb, va = vb;
    float scale = 0;
    if (device && (!view(alpha, 0, coeff) || overlapsB(coeff, 0)))
        return HIPBLAS_STATUS_INVALID_VALUE;
    if (device && !a) {
        hipStreamCaptureStatus capture;
        auto err = hipStreamIsCapturing(ctx->stream, &capture);
        if (err != hipSuccess) return status(err);
        if (capture != hipStreamCaptureStatusNone) return HIPBLAS_STATUS_NOT_SUPPORTED;
        device = false;
    }
    if (!device) {
        auto err = scalar(handle, alpha, scale);
        if (err != HIPBLAS_STATUS_SUCCESS) return err;
    }
    if (device || scale != 0) {
        const auto lastA = last_element(order, order, lda);
        if (!view(a, lastA, va) || overlapsB(va, lastA)) return HIPBLAS_STATUS_INVALID_VALUE;
    }

    // X op(A) = alpha B becomes op(A)^T X^T = alpha B^T. Transposing
    // the coefficient matrix reverses the direction of substitution.
    const bool transpose = (transA != HIPBLAS_OP_N) != right;
    const bool lower = (uplo == HIPBLAS_FILL_MODE_LOWER) != transpose;
    auto leaf = [&](int size, View av, View bv, View, bool scaled) {
        if (size == panel && !device && scale != 0 && systems % 2 == 0 && systems / 2 <= 65535)
            return status(hipLaunchKernelGGL(strsm_panel, systems / 2, 64, 0, ctx->stream,
                av.base, av.offset, transpose ? lda : 1, transpose ? 1 : lda,
                bv.base, bv.offset, right ? ldb : 1, right ? 1 : ldb, lower,
                diag == HIPBLAS_DIAG_UNIT, scaled ? 1.f : scale));
        return status(hipLaunchKernelGGL(strsm_kernel, groups(systems, 128), 128, 0, ctx->stream,
            size, systems, av.base, av.offset, transpose ? lda : 1, transpose ? 1 : lda,
            bv.base, bv.offset, right ? ldb : 1, right ? 1 : ldb, lower,
            diag == HIPBLAS_DIAG_UNIT, scale, coeff.base, coeff.offset, device, scaled));
    };
    if (!device && scale == 0) return leaf(order, va, vb, vb, false);
    return side_blocks(SideOp::Solve, {ctx, scale, scale, coeff, coeff}, leaf,
                       right, lower, transpose, order, systems, va, lda, vb, ldb, vb, ldb);
}

hipblasStatus_t hipblasSgemm(hipblasHandle_t handle, hipblasOperation_t transA,
                             hipblasOperation_t transB, int m, int n, int k,
                             const float* alpha, const float* a, int lda,
                             const float* b, int ldb, const float* beta, float* c, int ldc) {
    return hipblasSgemmStridedBatched(handle, transA, transB, m, n, k, alpha, a, lda, 0,
                                      b, ldb, 0, beta, c, ldc, 0, 1);
}

hipblasStatus_t hipblasSgemmBatched(
    hipblasHandle_t handle, hipblasOperation_t transA, hipblasOperation_t transB,
    int m, int n, int k, const float* alpha, const float* const a[], int lda,
    const float* const b[], int ldb, const float* beta, float* const c[], int ldc,
    int batchCount) {
    const GemmArrays arrays{a, b, c};
    return gemm<float, float>(sgemm_kernel, handle, transA, transB, m, n, k,
                alpha, nullptr, lda, 0, nullptr, ldb, 0, beta, nullptr, ldc, 0, batchCount,
                AURORA_EPILOGUE_NONE, nullptr, &arrays);
}

hipblasStatus_t hipblasSgemmStridedBatched(
    hipblasHandle_t handle, hipblasOperation_t transA, hipblasOperation_t transB,
    int m, int n, int k, const float* alpha, const float* a, int lda, long long strideA,
    const float* b, int ldb, long long strideB, const float* beta, float* c, int ldc,
    long long strideC, int batchCount) {
    return gemm(sgemm_kernel, handle, transA, transB, m, n, k, alpha, a, lda, strideA,
                b, ldb, strideB, beta, c, ldc, strideC, batchCount);
}

hipblasStatus_t hipblasCgemm(hipblasHandle_t handle, hipblasOperation_t transA,
                             hipblasOperation_t transB, int m, int n, int k,
                             const hipComplex* alpha, const hipComplex* a, int lda,
                             const hipComplex* b, int ldb, const hipComplex* beta, hipComplex* c, int ldc) {
    return hipblasCgemmStridedBatched(handle, transA, transB, m, n, k, alpha, a, lda, 0,
                                      b, ldb, 0, beta, c, ldc, 0, 1);
}

hipblasStatus_t hipblasCgemmBatched(
    hipblasHandle_t handle, hipblasOperation_t transA, hipblasOperation_t transB,
    int m, int n, int k, const hipComplex* alpha, const hipComplex* const a[], int lda,
    const hipComplex* const b[], int ldb, const hipComplex* beta, hipComplex* const c[], int ldc,
    int batchCount) {
    const GemmArrays arrays{a, b, c};
    return gemm<hipComplex, hipComplex>(cgemm_kernel, handle, transA, transB, m, n, k,
                alpha, nullptr, lda, 0, nullptr, ldb, 0, beta, nullptr, ldc, 0, batchCount,
                AURORA_EPILOGUE_NONE, nullptr, &arrays);
}

hipblasStatus_t hipblasCgemmStridedBatched(
    hipblasHandle_t handle, hipblasOperation_t transA, hipblasOperation_t transB,
    int m, int n, int k, const hipComplex* alpha, const hipComplex* a, int lda, long long strideA,
    const hipComplex* b, int ldb, long long strideB, const hipComplex* beta, hipComplex* c, int ldc,
    long long strideC, int batchCount) {
    return gemm(cgemm_kernel, handle, transA, transB, m, n, k, alpha, a, lda, strideA,
                b, ldb, strideB, beta, c, ldc, strideC, batchCount);
}

hipblasStatus_t hipblasHgemm(hipblasHandle_t handle, hipblasOperation_t transA,
                             hipblasOperation_t transB, int m, int n, int k,
                             const hipblasHalf* alpha, const hipblasHalf* a, int lda,
                             const hipblasHalf* b, int ldb, const hipblasHalf* beta, hipblasHalf* c, int ldc) {
    return hipblasHgemmStridedBatched(handle, transA, transB, m, n, k, alpha, a, lda, 0,
                                      b, ldb, 0, beta, c, ldc, 0, 1);
}

hipblasStatus_t hipblasHgemmBatched(
    hipblasHandle_t handle, hipblasOperation_t transA, hipblasOperation_t transB,
    int m, int n, int k, const hipblasHalf* alpha, const hipblasHalf* const a[], int lda,
    const hipblasHalf* const b[], int ldb, const hipblasHalf* beta, hipblasHalf* const c[], int ldc,
    int batchCount) {
    const GemmArrays arrays{a, b, c};
    return gemm<hipblasHalf, hipblasHalf>(hgemm_kernel, handle, transA, transB, m, n, k,
                alpha, nullptr, lda, 0, nullptr, ldb, 0, beta, nullptr, ldc, 0, batchCount,
                AURORA_EPILOGUE_NONE, nullptr, &arrays);
}

hipblasStatus_t hipblasHgemmStridedBatched(
    hipblasHandle_t handle, hipblasOperation_t transA, hipblasOperation_t transB,
    int m, int n, int k, const hipblasHalf* alpha, const hipblasHalf* a, int lda, long long strideA,
    const hipblasHalf* b, int ldb, long long strideB, const hipblasHalf* beta, hipblasHalf* c, int ldc,
    long long strideC, int batchCount) {
    return gemm(hgemm_kernel, handle, transA, transB, m, n, k, alpha, a, lda, strideA,
                b, ldb, strideB, beta, c, ldc, strideC, batchCount);
}

hipblasStatus_t hipblasGemmEx(
    hipblasHandle_t handle, hipblasOperation_t transA, hipblasOperation_t transB,
    int m, int n, int k, const void* alpha, const void* a, hipDataType aType, int lda,
    const void* b, hipDataType bType, int ldb, const void* beta, void* c, hipDataType cType,
    int ldc, hipblasComputeType_t computeType, hipblasGemmAlgo_t algo) {
    return hipblasGemmStridedBatchedEx(handle, transA, transB, m, n, k, alpha, a, aType, lda, 0,
                                        b, bType, ldb, 0, beta, c, cType, ldc, 0, 1, computeType, algo);
}

static hipblasStatus_t gemmEx(
    hipblasHandle_t handle, hipblasOperation_t transA, hipblasOperation_t transB,
    int m, int n, int k, const void* alpha, const void* a, hipDataType aType, int lda,
    hipblasStride strideA, const void* b, hipDataType bType, int ldb, hipblasStride strideB,
    const void* beta, void* c, hipDataType cType, int ldc, hipblasStride strideC,
    int batchCount, hipblasComputeType_t computeType, hipblasGemmAlgo_t algo,
    auroraGemmEpilogue_t epilogue, const float* bias, const GemmArrays* arrays = nullptr) {
    if (!handle) return HIPBLAS_STATUS_NOT_INITIALIZED;
    if (algo != HIPBLAS_GEMM_DEFAULT || aType != bType)
        return HIPBLAS_STATUS_NOT_SUPPORTED;
    if (aType == HIP_R_8I && cType == HIP_R_32I && computeType == HIPBLAS_COMPUTE_32I &&
        epilogue == AURORA_EPILOGUE_NONE)
        return gemm(nullptr, handle, transA, transB, m, n, k, static_cast<const int32_t*>(alpha),
                    static_cast<const int8_t*>(a), lda, strideA, static_cast<const int8_t*>(b),
                    ldb, strideB, static_cast<const int32_t*>(beta), static_cast<int32_t*>(c),
                    ldc, strideC, batchCount, epilogue, bias, arrays);
    const bool compute16 = computeType == HIPBLAS_COMPUTE_16F ||
                           computeType == HIPBLAS_COMPUTE_16F_PEDANTIC;
    const bool compute32 = computeType == HIPBLAS_COMPUTE_32F ||
                           computeType == HIPBLAS_COMPUTE_32F_PEDANTIC ||
                           computeType == HIPBLAS_COMPUTE_32F_FAST_16F ||
                           computeType == HIPBLAS_COMPUTE_32F_FAST_16BF ||
                           computeType == HIPBLAS_COMPUTE_32F_FAST_TF32;
    if (compute16) {
        if (aType != HIP_R_16F) return HIPBLAS_STATUS_NOT_SUPPORTED;
        auto x = static_cast<const hipblasHalf*>(alpha);
        auto y = static_cast<const hipblasHalf*>(beta);
        auto ha = static_cast<const hipblasHalf*>(a);
        auto hb = static_cast<const hipblasHalf*>(b);
        if (cType == HIP_R_16F)
            return gemm(hgemm_kernel, handle, transA, transB, m, n, k, x, ha, lda, strideA,
                        hb, ldb, strideB, y, static_cast<hipblasHalf*>(c), ldc, strideC, batchCount,
                        epilogue, bias, arrays);
        if (cType == HIP_R_32F)
            return gemm(mixed_gemm_kernel, handle, transA, transB, m, n, k, x, ha, lda, strideA,
                        hb, ldb, strideB, y, static_cast<float*>(c), ldc, strideC, batchCount,
                        epilogue, bias, arrays);
        return HIPBLAS_STATUS_NOT_SUPPORTED;
    }
    if (!compute32)
        return HIPBLAS_STATUS_NOT_SUPPORTED;
    auto x = static_cast<const float*>(alpha);
    auto y = static_cast<const float*>(beta);
    if (aType == HIP_R_32F && cType == HIP_R_32F) {
        return gemm(sgemm_kernel, handle, transA, transB, m, n, k, x,
                    static_cast<const float*>(a), lda, strideA,
                    static_cast<const float*>(b), ldb, strideB, y,
                    static_cast<float*>(c), ldc, strideC, batchCount, epilogue, bias, arrays);
    }
    if (aType == HIP_R_16BF && cType == HIP_R_32F)
        return gemm(bf16_gemm_kernel, handle, transA, transB, m, n, k, x,
                    static_cast<const __hip_bfloat16*>(a), lda, strideA,
                    static_cast<const __hip_bfloat16*>(b), ldb, strideB, y,
                    static_cast<float*>(c), ldc, strideC, batchCount, epilogue, bias, arrays);
    if (aType == HIP_R_16BF && cType == HIP_R_16BF)
        return gemm(bf16_out_gemm_kernel, handle, transA, transB, m, n, k, x,
                    static_cast<const __hip_bfloat16*>(a), lda, strideA,
                    static_cast<const __hip_bfloat16*>(b), ldb, strideB, y,
                    static_cast<__hip_bfloat16*>(c), ldc, strideC, batchCount, epilogue, bias, arrays);
    if (aType != HIP_R_16F) return HIPBLAS_STATUS_NOT_SUPPORTED;
    auto ha = static_cast<const hipblasHalf*>(a);
    auto hb = static_cast<const hipblasHalf*>(b);
    if (cType == HIP_R_16F)
        return gemm(hgemm_kernel, handle, transA, transB, m, n, k, x, ha, lda, strideA,
                    hb, ldb, strideB, y, static_cast<hipblasHalf*>(c), ldc, strideC, batchCount,
                    epilogue, bias, arrays);
    if (cType == HIP_R_32F)
        return gemm(mixed_gemm_kernel, handle, transA, transB, m, n, k, x, ha, lda, strideA,
                    hb, ldb, strideB, y, static_cast<float*>(c), ldc, strideC, batchCount, epilogue, bias, arrays);
    return HIPBLAS_STATUS_NOT_SUPPORTED;
}

hipblasStatus_t hipblasGemmBatchedEx(
    hipblasHandle_t handle, hipblasOperation_t transA, hipblasOperation_t transB,
    int m, int n, int k, const void* alpha, const void* const a[], hipDataType aType, int lda,
    const void* const b[], hipDataType bType, int ldb, const void* beta, void* const c[],
    hipDataType cType, int ldc, int batchCount, hipblasComputeType_t computeType,
    hipblasGemmAlgo_t algo) {
    const GemmArrays arrays{a, b, c};
    return gemmEx(handle, transA, transB, m, n, k, alpha, nullptr, aType, lda, 0,
                  nullptr, bType, ldb, 0, beta, nullptr, cType, ldc, 0, batchCount,
                  computeType, algo, AURORA_EPILOGUE_NONE, nullptr, &arrays);
}

hipblasStatus_t hipblasGemmStridedBatchedEx(
    hipblasHandle_t handle, hipblasOperation_t transA, hipblasOperation_t transB,
    int m, int n, int k, const void* alpha, const void* a, hipDataType aType, int lda,
    hipblasStride strideA, const void* b, hipDataType bType, int ldb, hipblasStride strideB,
    const void* beta, void* c, hipDataType cType, int ldc, hipblasStride strideC,
    int batchCount, hipblasComputeType_t computeType, hipblasGemmAlgo_t algo) {
    return gemmEx(handle, transA, transB, m, n, k, alpha, a, aType, lda, strideA,
                  b, bType, ldb, strideB, beta, c, cType, ldc, strideC, batchCount,
                  computeType, algo, AURORA_EPILOGUE_NONE, nullptr);
}

hipblasStatus_t auroraGemmFusedEx(
    hipblasHandle_t handle, hipblasOperation_t transA, hipblasOperation_t transB,
    int m, int n, int k, const void* alpha, const void* a, hipDataType aType, int lda,
    const void* b, hipDataType bType, int ldb, const void* beta, void* c, hipDataType cType,
    int ldc, hipblasComputeType_t computeType, hipblasGemmAlgo_t algo,
    auroraGemmEpilogue_t epilogue, const float* bias) {
    if (!handle) return HIPBLAS_STATUS_NOT_INITIALIZED;
    switch (epilogue) {
    case AURORA_EPILOGUE_NONE:
    case AURORA_EPILOGUE_RELU:
    case AURORA_EPILOGUE_GELU:
    case AURORA_EPILOGUE_SILU:
    case AURORA_EPILOGUE_BIAS:
    case AURORA_EPILOGUE_BIAS_RELU:
    case AURORA_EPILOGUE_BIAS_GELU:
    case AURORA_EPILOGUE_BIAS_SILU:
        return gemmEx(handle, transA, transB, m, n, k, alpha, a, aType, lda, 0,
                      b, bType, ldb, 0, beta, c, cType, ldc, 0, 1, computeType, algo, epilogue, bias);
    default: return HIPBLAS_STATUS_INVALID_ENUM;
    }
}
