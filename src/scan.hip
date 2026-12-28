// Each level writes one total per workgroup into caller-supplied storage.
// The recursive scan overwrites these totals with the preceding block sums.
#include <rocprim/device/device_scan.hpp>

#include <algorithm>

namespace {
static_assert(sizeof(int) == 4 && sizeof(unsigned) == 4);
constexpr unsigned lanes = 128;
constexpr unsigned width = 2 * lanes;

// Blelloch scan over pair sums. Each invocation loads and writes its own
// two elements, including for in-place scans. Inactive lanes contribute zero
// and still reach every workgroup barrier.
__global__ void scan_blocks(const unsigned* input, unsigned* output, unsigned* sums, unsigned count,
                            unsigned initial, unsigned inclusive, unsigned inplace) {
    __shared__ unsigned tree[128];
    unsigned block = blockIdx.x + gridDim.x * blockIdx.y;
    unsigned start = block * 256u;
    if (start >= count)
        return;
    unsigned lane = threadIdx.x;
    unsigned i = start + 2u * lane;
    unsigned a = 0u;
    unsigned b = 0u;
    if (i < count)
        a = inplace != 0u ? output[i] : input[i];
    if (i + 1u < count)
        b = inplace != 0u ? output[i + 1u] : input[i + 1u];
    tree[lane] = a + b;
    __syncthreads();

    for (unsigned step = 1u; step < 128u; step <<= 1u) {
        unsigned right = (lane + 1u) * (step * 2u) - 1u;
        if (right < 128u)
            tree[right] += tree[right - step];
        __syncthreads();
    }
    if (lane == 0u) {
        sums[block] = tree[127];
        tree[127] = 0u;
    }
    __syncthreads();
    for (unsigned step = 64u; step > 0u; step >>= 1u) {
        unsigned right = (lane + 1u) * (step * 2u) - 1u;
        if (right < 128u) {
            unsigned left = tree[right - step];
            tree[right - step] = tree[right];
            tree[right] += left;
        }
        __syncthreads();
    }

    // The initial value participates once in every final prefix, never
    // in the block totals propagated to the higher levels.
    unsigned prefix = initial + tree[lane];
    if (i < count)
        output[i] = prefix + (inclusive != 0u ? a : 0u);
    if (i + 1u < count)
        output[i + 1u] = prefix + a + (inclusive != 0u ? b : 0u);
}

__global__ void add_offsets(unsigned* output, const unsigned* offsets, unsigned count) {
    unsigned block = blockIdx.x + gridDim.x * blockIdx.y;
    unsigned i = block * 256u + 2u * threadIdx.x;
    if (i < count) {
        unsigned offset = offsets[block];
        output[i] += offset;
        if (i + 1u < count)
            output[i + 1u] += offset;
    }
}

unsigned blocks(unsigned count) { return (count + width - 1) / width; }

size_t required(unsigned count) {
    // Keep the query result nonzero for empty ranges so a zero-size HIP
    // allocation cannot accidentally select the query path again.
    size_t words = 0;
    do {
        count = blocks(count);
        words += count;
    } while (count > 1);
    return std::max<size_t>(1, words) * sizeof(unsigned);
}

hipError_t run(const unsigned* input, unsigned* output, unsigned* sums, unsigned count,
               unsigned initial, bool inclusive, hipStream_t stream, bool debug) {
    const unsigned groups = blocks(count);
    // Vulkan guarantees at least 65535 groups per axis. Flatten the last
    // partial row in the shader when very long arrays require a 2D grid.
    const unsigned rows = (groups + 65534) / 65535;
    const dim3 grid((groups + rows - 1) / rows, rows);
    auto err = hipLaunchKernelGGL(scan_blocks, grid, lanes, 0, stream, input, output, sums, count,
                                  initial, inclusive, input == output);
    if (err != hipSuccess)
        return err;
    if (debug && (err = hipStreamSynchronize(stream)) != hipSuccess)
        return err;
    if (groups == 1)
        return hipSuccess;

    err = run(sums, sums, sums + groups, groups, 0, false, stream, debug);
    if (err != hipSuccess)
        return err;
    err = hipLaunchKernelGGL(add_offsets, grid, lanes, 0, stream, output, sums, count);
    return debug && err == hipSuccess ? hipStreamSynchronize(stream) : err;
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

hipError_t rocprim::detail::scan(void* temporary, size_t& bytes, const void* input, void* output,
                                 size_t size, unsigned initial, bool inclusive, hipStream_t stream,
                                 bool debug) {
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
    return run(static_cast<const unsigned*>(input), static_cast<unsigned*>(output),
               static_cast<unsigned*>(temporary), count, initial, inclusive, stream, debug);
}
