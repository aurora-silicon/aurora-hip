// Reduce tiles, recursively scan their totals, then write final prefixes.
// Reading the source twice avoids a second read-modify-write of the output.
#include <rocprim/device/device_scan.hpp>

#include <algorithm>

namespace {
static_assert(sizeof(int) == 4 && sizeof(unsigned) == 4 && sizeof(float) == 4);

// Give the compiler four adjacent accesses on complete tiles. Use the writable
// descriptor for both reads and writes when the caller scans in place.
template <class T>
__device__ void load_four(const T* input, T* output, unsigned i, unsigned count, unsigned inplace,
                          T& a, T& b, T& c, T& d) {
    if (i + 3u < count) {
        if (inplace != 0u) {
            a = output[i];
            b = output[i + 1u];
            c = output[i + 2u];
            d = output[i + 3u];
        } else {
            a = input[i];
            b = input[i + 1u];
            c = input[i + 2u];
            d = input[i + 3u];
        }
    } else {
        a = i < count ? (inplace != 0u ? output[i] : input[i]) : T(0);
        b = i + 1u < count ? (inplace != 0u ? output[i + 1u] : input[i + 1u]) : T(0);
        c = i + 2u < count ? (inplace != 0u ? output[i + 2u] : input[i + 2u]) : T(0);
        d = T(0);
    }
}

template <class T>
__device__ void store_four(T* output, unsigned i, unsigned count, unsigned inclusive, T prefix, T a,
                           T b, T c, T d) {
    T first = prefix + a;
    T second = first + b;
    T third = second + c;
    if (i + 3u < count) {
        output[i] = inclusive != 0u ? first : prefix;
        output[i + 1u] = inclusive != 0u ? second : first;
        output[i + 2u] = inclusive != 0u ? third : second;
        output[i + 3u] = inclusive != 0u ? third + d : third;
    } else if (i < count) {
        output[i] = inclusive != 0u ? first : prefix;
        if (i + 1u < count)
            output[i + 1u] = inclusive != 0u ? second : first;
        if (i + 2u < count)
            output[i + 2u] = inclusive != 0u ? third : second;
    }
}

template <class T> __device__ T warp_prefix(T value, unsigned lane) {
    for (unsigned delta = 1u; delta < 32u; delta <<= 1u) {
        T left = __shfl_up(value, delta, 32);
        if (lane >= delta)
            value += left;
    }
    return value;
}

template <class T>
__global__ void scan_warp(const T* input, T* output, T* sums, unsigned count, T initial,
                          unsigned inclusive, unsigned inplace, unsigned totalsOnly) {
    __shared__ T warps[8];
    unsigned block = blockIdx.x + gridDim.x * blockIdx.y;
    unsigned start = block * 1024u;
    if (start >= count)
        return;
    // Use eight logical 32-lane partitions even on wider hardware.
    unsigned lane = threadIdx.x & 31u;
    unsigned warp = threadIdx.x >> 5u;
    unsigned i = start + threadIdx.x * 4u;
    T a, b, c, d;
    load_four<T>(input, output, i, count, inplace, a, b, c, d);
    T sum = warp_prefix<T>((a + b) + (c + d), lane);
    if (lane == 31u)
        warps[warp] = sum;
    __syncthreads();
    if (warp == 0u) {
        T total = lane < 8u ? warps[lane] : T(0);
        total = warp_prefix<T>(total, lane);
        if (lane < 8u)
            warps[lane] = total;
        if (totalsOnly != 0u && lane == 7u)
            sums[block] = total;
    }
    if (totalsOnly != 0u)
        return;
    __syncthreads();

    // Shift the inclusive sum instead of subtracting the current lane.
    // Subtraction would lose precision and propagate infinities backwards.
    T preceding = __shfl_up(sum, 1, 32);
    T prefix = block == 0u ? initial : initial + sums[block];
    if (warp != 0u)
        prefix += warps[warp - 1u];
    if (lane != 0u)
        prefix += preceding;
    store_four<T>(output, i, count, inclusive, prefix, a, b, c, d);
}

// Keep the portable shader free of subgroup capabilities. All lanes,
// including those beyond the tail, participate in the Blelloch tree.
template <class T>
__global__ void scan_shared(const T* input, T* output, T* sums, unsigned count, T initial,
                            unsigned inclusive, unsigned inplace, unsigned totalsOnly) {
    __shared__ T tree[128];
    unsigned block = blockIdx.x + gridDim.x * blockIdx.y;
    unsigned start = block * 512u;
    if (start >= count)
        return;
    unsigned lane = threadIdx.x;
    unsigned i = start + lane * 4u;
    T a, b, c, d;
    load_four<T>(input, output, i, count, inplace, a, b, c, d);
    tree[lane] = (a + b) + (c + d);
    __syncthreads();

    for (unsigned step = 1u; step < 128u; step <<= 1u) {
        unsigned right = (lane + 1u) * (step * 2u) - 1u;
        if (right < 128u)
            tree[right] += tree[right - step];
        __syncthreads();
    }
    if (lane == 0u) {
        if (totalsOnly != 0u)
            sums[block] = tree[127];
        tree[127] = T(0);
    }
    if (totalsOnly != 0u)
        return;
    __syncthreads();
    for (unsigned step = 64u; step > 0u; step >>= 1u) {
        unsigned right = (lane + 1u) * (step * 2u) - 1u;
        if (right < 128u) {
            T left = tree[right - step];
            tree[right - step] = tree[right];
            tree[right] += left;
        }
        __syncthreads();
    }

    T prefix = block == 0u ? initial : initial + sums[block];
    store_four<T>(output, i, count, inclusive, prefix + tree[lane], a, b, c, d);
}

size_t required(unsigned count) {
    // Keep the query result nonzero for empty ranges so a zero-size HIP
    // allocation cannot accidentally select the query path again.
    size_t words = 0;
    do {
        // Preserve the published 256-element workspace query used by
        // composed primitives. Both larger tiles fit in this allocation.
        count = (count + 255u) / 256u;
        words += count;
    } while (count > 1);
    return std::max<size_t>(1, words) * sizeof(unsigned);
}

template <class T>
hipError_t run(const T* input, T* output, T* sums, unsigned count, T initial, bool inclusive,
               hipStream_t stream, bool debug, bool shuffle) {
    const unsigned lanes = shuffle ? 256 : 128;
    const unsigned width = 4 * lanes;
    const unsigned groups = (count + width - 1) / width;
    const unsigned rows = (groups + 65534) / 65535;
    const dim3 grid((groups + rows - 1) / rows, rows);
    auto launch = [&](bool totalsOnly) {
        hipError_t err;
        if constexpr (std::is_same_v<T, float>) {
            if (shuffle)
                err = hipLaunchKernelGGL(scan_warp<float>, grid, lanes, 0, stream, input, output,
                                         sums, count, initial, inclusive, input == output,
                                         totalsOnly);
            else
                err = hipLaunchKernelGGL(scan_shared<float>, grid, lanes, 0, stream, input, output,
                                         sums, count, initial, inclusive, input == output,
                                         totalsOnly);
        } else {
            if (shuffle)
                err = hipLaunchKernelGGL(scan_warp<unsigned>, grid, lanes, 0, stream, input, output,
                                         sums, count, initial, inclusive, input == output,
                                         totalsOnly);
            else
                err = hipLaunchKernelGGL(scan_shared<unsigned>, grid, lanes, 0, stream, input,
                                         output, sums, count, initial, inclusive, input == output,
                                         totalsOnly);
        }
        return debug && err == hipSuccess ? hipStreamSynchronize(stream) : err;
    };
    if (groups > 1) {
        auto err = launch(true);
        if (err != hipSuccess)
            return err;
        err = run(sums, sums, sums + groups, groups, T(0), false, stream, debug, shuffle);
        if (err != hipSuccess)
            return err;
    }
    return launch(false);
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

template <class T>
hipError_t scanImpl(void* temporary, size_t& bytes, const T* input, T* output, size_t size,
                    T initial, bool inclusive, hipStream_t stream, bool debug) {
    if (size > UINT32_MAX / sizeof(unsigned))
        return hipErrorInvalidValue;
    const auto count = static_cast<unsigned>(size);
    const auto needed = required(count);
    if (!temporary) {
        bytes = needed;
        return hipSuccess;
    }
    if (bytes < needed)
        return hipErrorInvalidValue;
    if (!count)
        return hipSuccess;
    const auto span = count * sizeof(unsigned);
    if (!fits(temporary, needed) || !fits(input, span) || !fits(output, span) ||
        (input != output && overlaps(input, span, output, span)) ||
        overlaps(temporary, needed, input, span) || overlaps(temporary, needed, output, span))
        return hipErrorInvalidValue;
    hipDeviceProp_t props{};
    auto err = hipGetDeviceProperties(&props, 0);
    if (err != hipSuccess)
        return err;
    const bool shuffle = props.hasShuffle && props.warpSize >= 32 &&
                         props.maxThreadsPerBlock >= 256 && props.maxThreadsDim[0] >= 256;
    return run(input, output, static_cast<T*>(temporary), count, initial, inclusive, stream, debug,
               shuffle);
}
} // namespace

hipError_t rocprim::detail::scan(void* temporary, size_t& bytes, const void* input, void* output,
                                 size_t size, unsigned initial, bool inclusive, hipStream_t stream,
                                 bool debug) {
    return scanImpl(temporary, bytes, static_cast<const unsigned*>(input),
                    static_cast<unsigned*>(output), size, initial, inclusive, stream, debug);
}

hipError_t rocprim::detail::scanFloat(void* temporary, size_t& bytes, const float* input,
                                      float* output, size_t size, float initial, bool inclusive,
                                      hipStream_t stream, bool debug) {
    return scanImpl(temporary, bytes, input, output, size, initial, inclusive, stream, debug);
}
