// Each block summarizes its last segment sum and the first lane at which
// a segment starts. Recursively scanning those summaries connects blocks
// without carrying a previous sum across an intervening key change.
#include <cstdint>
#include <rocprim/device/device_scan_by_key.hpp>

namespace {
__device__ unsigned key_add(unsigned a, unsigned b, unsigned fp) {
    if (fp != 0u)
        return __float_as_uint(__uint_as_float(a) + __uint_as_float(b));
    return a + b;
}

__global__ void scan_segments(const unsigned* keys, const unsigned* input, unsigned* output,
                              unsigned* heads, unsigned* totals, unsigned count, unsigned initial,
                              unsigned exclusive, unsigned fp, unsigned summaries,
                              unsigned inplace) {
    __shared__ unsigned sums[128];
    __shared__ unsigned first[128];
    unsigned block = blockIdx.x + gridDim.x * blockIdx.y;
    unsigned lane = threadIdx.x;
    unsigned i = block * 128u + lane;
    unsigned head = 0u;
    unsigned sum = 0u;
    if (i < count) {
        sum = inplace != 0u ? output[i] : input[i];
        if (summaries != 0u) {
            if (keys[i] != 0u)
                head = lane + 1u;
        } else if (i == 0u || keys[i] != keys[i - 1u]) {
            head = lane + 1u;
        }
    }
    unsigned mark = head;
    sums[lane] = sum;
    first[lane] = mark;
    __syncthreads();
    for (unsigned step = 1u; step < 128u; step <<= 1u) {
        if (lane >= step) {
            unsigned left = first[lane - step];
            if (mark == 0u)
                sum = key_add(sums[lane - step], sum, fp);
            if (left != 0u)
                mark = left;
        }
        __syncthreads();
        sums[lane] = sum;
        first[lane] = mark;
        __syncthreads();
    }
    if (i < count) {
        if (lane == 127u || i + 1u == count) {
            heads[block] = mark;
            totals[block] = sum;
        }
        if (exclusive != 0u) {
            sum = initial;
            if (lane != 0u && head == 0u)
                sum = key_add(initial, sums[lane - 1u], fp);
        }
        output[i] = sum;
    }
}

__global__ void carry_segments(unsigned* output, const unsigned* heads, const unsigned* totals,
                               unsigned count, unsigned fp) {
    unsigned block = blockIdx.x + gridDim.x * blockIdx.y;
    unsigned i = block * 128u + threadIdx.x;
    if (block != 0u && i < count) {
        unsigned mark = heads[block];
        if (mark == 0u || threadIdx.x + 1u < mark)
            output[i] = key_add(totals[block - 1u], output[i], fp);
    }
}

unsigned blocks(unsigned count) { return (count + 127u) / 128u; }

hipError_t runKeys(const unsigned* keys, const unsigned* input, unsigned* output, unsigned* scratch,
                   unsigned count, unsigned initial, bool exclusive, bool fp, bool summaries,
                   hipStream_t stream, bool debug) {
    const unsigned groups = blocks(count);
    const unsigned rows = (groups + 65534u) / 65535u;
    const dim3 grid((groups + rows - 1) / rows, rows);
    auto* heads = scratch;
    auto* totals = heads + groups;
    auto err =
        hipLaunchKernelGGL(scan_segments, grid, 128, 0, stream, keys, input, output, heads, totals,
                           count, initial, exclusive, fp, summaries, input == output);
    if (err != hipSuccess)
        return err;
    if (debug && (err = hipStreamSynchronize(stream)) != hipSuccess)
        return err;
    if (groups == 1)
        return hipSuccess;
    err =
        runKeys(heads, totals, totals, totals + groups, groups, 0, false, fp, true, stream, debug);
    if (err != hipSuccess)
        return err;
    err =
        hipLaunchKernelGGL(carry_segments, grid, 128, 0, stream, output, heads, totals, count, fp);
    return debug && err == hipSuccess ? hipStreamSynchronize(stream) : err;
}

struct Span {
    const void* ptr;
    size_t bytes;
    bool valid() const {
        void* base;
        size_t size;
        auto addr = reinterpret_cast<uintptr_t>(ptr);
        return ptr && !(addr % 4) &&
               hipMemGetAddressRange(&base, &size, const_cast<void*>(ptr)) == hipSuccess &&
               bytes <= size - (addr - reinterpret_cast<uintptr_t>(base));
    }
    bool overlaps(Span other) const {
        auto a = reinterpret_cast<uintptr_t>(ptr), b = reinterpret_cast<uintptr_t>(other.ptr);
        return a <= b ? b - a < bytes : a - b < other.bytes;
    }
};
} // namespace

hipError_t rocprim::detail::scanKeys(void* temporary, size_t& bytes, const void* keys,
                                     const void* input, void* output, size_t size, unsigned initial,
                                     bool exclusive, bool floating, hipStream_t stream,
                                     bool debug) {
    if (size > UINT32_MAX / 4)
        return hipErrorInvalidValue;
    unsigned count = static_cast<unsigned>(size);
    size_t needed = 0;
    unsigned groups = count;
    do {
        groups = blocks(groups);
        needed += groups * 2 * sizeof(unsigned);
    } while (groups > 1);
    if (!count)
        needed = 4;
    if (!temporary) {
        bytes = needed;
        return hipSuccess;
    }
    if (bytes < needed)
        return hipErrorInvalidValue;
    if (!count)
        return hipSuccess;
    Span scratch{temporary, needed}, k{keys, size * 4}, in{input, size * 4}, out{output, size * 4};
    if (!scratch.valid() || !k.valid() || !in.valid() || !out.valid() || scratch.overlaps(k) ||
        scratch.overlaps(in) || scratch.overlaps(out) || k.overlaps(out) ||
        (input != output && in.overlaps(out)))
        return hipErrorInvalidValue;
    return runKeys(static_cast<const unsigned*>(keys), static_cast<const unsigned*>(input),
                   static_cast<unsigned*>(output), static_cast<unsigned*>(temporary), count,
                   initial, exclusive, floating, false, stream, debug);
}
