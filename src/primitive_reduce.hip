// Each level reduces groups of 256 into disjoint caller-provided storage.
// Only the last dispatch consumes the optional initial value.
#include <rocprim/device/device_reduce.hpp>

#include <algorithm>
#include <cstdint>

namespace {
// Integer addition uses modulo-2^32 arithmetic. Flipping the sign bit
// for comparisons gives signed ordering without changing the stored bits.
__device__ unsigned combine_words(unsigned a, unsigned b, unsigned op, unsigned flip) {
    if (op == 0u)
        return a + b;
    if (op == 1u)
        return (a ^ flip) < (b ^ flip) ? a : b;
    return (a ^ flip) < (b ^ flip) ? b : a;
}

__device__ float combine_floats(float a, float b, unsigned op) {
    if (op == 0u)
        return a + b;
    if (op == 1u)
        return a < b ? a : b;
    return a < b ? b : a;
}

// A partial group only combines existing elements. This also handles
// min/max without inventing a neutral value for floating-point inputs.
__global__ void reduce_words(const unsigned* input, unsigned* output, unsigned count,
                             unsigned initial, unsigned useInitial, unsigned op, unsigned flip) {
    __shared__ unsigned tree[128];
    unsigned block = blockIdx.x + gridDim.x * blockIdx.y;
    unsigned start = block * 256u;
    if (start >= count && block != 0u)
        return;
    unsigned lane = threadIdx.x;
    unsigned i = start + lane;
    unsigned value = 0u;
    if (i < count)
        value = input[i];
    if (i + 128u < count)
        value = combine_words(value, input[i + 128u], op, flip);
    tree[lane] = value;
    __syncthreads();
    for (unsigned step = 64u; step > 0u; step >>= 1u) {
        if (lane < step && i + step < count)
            tree[lane] = combine_words(tree[lane], tree[lane + step], op, flip);
        __syncthreads();
    }
    if (lane == 0u) {
        value = tree[0];
        if (count == 0u)
            value = initial;
        else if (useInitial != 0u)
            value = combine_words(initial, value, op, flip);
        output[block] = value;
    }
}

__global__ void reduce_floats(const float* input, float* output, unsigned count, float initial,
                              unsigned useInitial, unsigned op) {
    __shared__ float tree[128];
    unsigned block = blockIdx.x + gridDim.x * blockIdx.y;
    unsigned start = block * 256u;
    if (start >= count && block != 0u)
        return;
    unsigned lane = threadIdx.x;
    unsigned i = start + lane;
    float value = 0.0f;
    if (i < count)
        value = input[i];
    if (i + 128u < count)
        value = combine_floats(value, input[i + 128u], op);
    tree[lane] = value;
    __syncthreads();
    for (unsigned step = 64u; step > 0u; step >>= 1u) {
        if (lane < step && i + step < count)
            tree[lane] = combine_floats(tree[lane], tree[lane + step], op);
        __syncthreads();
    }
    if (lane == 0u) {
        value = tree[0];
        if (count == 0u)
            value = initial;
        else if (useInitial != 0u)
            value = combine_floats(initial, value, op);
        output[block] = value;
    }
}

unsigned blocks(unsigned count) { return std::max(1u, (count + 255u) / 256u); }

size_t required(unsigned count) {
    size_t words = 0;
    for (unsigned groups = blocks(count); groups > 1; groups = blocks(groups))
        words += groups;
    return std::max<size_t>(1, words) * sizeof(unsigned);
}

bool fits(const void* ptr, size_t bytes) {
    void* base;
    size_t size;
    if (!ptr || hipMemGetAddressRange(&base, &size, const_cast<void*>(ptr)) != hipSuccess)
        return false;
    const auto offset = reinterpret_cast<uintptr_t>(ptr) - reinterpret_cast<uintptr_t>(base);
    return !(offset % alignof(unsigned)) && bytes <= size - offset;
}

bool overlaps(const void* a, size_t aBytes, const void* b, size_t bBytes) {
    const auto x = reinterpret_cast<uintptr_t>(a);
    const auto y = reinterpret_cast<uintptr_t>(b);
    return x <= y ? y - x < aBytes : x - y < bBytes;
}
} // namespace

namespace rocprim::detail {
template <class T>
hipError_t reduceLevels(void* temporary, size_t& bytes, const T* input, T* output, T initial,
                        bool useInitial, size_t size, Reduction op, hipStream_t stream,
                        bool debug) {
    static_assert(sizeof(T) == 4);
    if (size > UINT32_MAX / sizeof(T))
        return hipErrorInvalidValue;
    auto count = static_cast<unsigned>(size);
    const auto needed = required(count);
    if (!temporary) {
        bytes = needed;
        return hipSuccess;
    }
    const auto span = size * sizeof(T);
    if (bytes < needed || !fits(temporary, needed) || !fits(output, sizeof(T)) ||
        overlaps(temporary, needed, output, sizeof(T)) ||
        (count && (!fits(input, span) || overlaps(input, span, output, sizeof(T)) ||
                   overlaps(input, span, temporary, needed))))
        return hipErrorInvalidValue;

    auto* scratch = static_cast<T*>(temporary);
    // Vulkan still needs a valid input descriptor for an empty range.
    if (!count)
        input = scratch;
    for (;;) {
        const unsigned groups = blocks(count);
        const unsigned rows = (groups + 65534u) / 65535u;
        const dim3 grid((groups + rows - 1) / rows, rows);
        auto* dst = groups == 1 ? output : scratch;
        const unsigned apply = groups == 1 && useInitial;
        const auto operation = static_cast<unsigned>(op);
        hipError_t err;
        if constexpr (std::is_same_v<T, float>) {
            err = hipLaunchKernelGGL(reduce_floats, grid, 128, 0, stream, input, dst, count,
                                     initial, apply, operation);
        } else {
            constexpr unsigned sign = std::is_signed_v<T> ? 0x80000000u : 0u;
            err = hipLaunchKernelGGL(reduce_words, grid, 128, 0, stream,
                                     reinterpret_cast<const unsigned*>(input),
                                     reinterpret_cast<unsigned*>(dst), count,
                                     static_cast<unsigned>(initial), apply, operation, sign);
        }
        if (debug && err == hipSuccess)
            err = hipStreamSynchronize(stream);
        if (err != hipSuccess || groups == 1)
            return err;
        input = dst;
        scratch += groups;
        count = groups;
    }
}

template hipError_t reduceLevels(void*, size_t&, const int*, int*, int, bool, size_t, Reduction,
                                 hipStream_t, bool);
template hipError_t reduceLevels(void*, size_t&, const unsigned*, unsigned*, unsigned, bool, size_t,
                                 Reduction, hipStream_t, bool);
template hipError_t reduceLevels(void*, size_t&, const float*, float*, float, bool, size_t,
                                 Reduction, hipStream_t, bool);
} // namespace rocprim::detail
