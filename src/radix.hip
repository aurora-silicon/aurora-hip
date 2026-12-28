// Stable least-significant-digit radix sort. Scanning the digit-major
// histogram gives the base of every digit in every tile in one operation.
#include <rocprim/device/device_radix_sort.hpp>
#include <rocprim/device/device_scan.hpp>

#include <cstdint>

namespace {
// Convert to unsigned comparison bits only. The scatter preserves the
// original representation, including the sign of each zero. The kind
// values follow detail::RadixKey (u32, i32, fp32).
__device__ unsigned radix_order(unsigned key, unsigned kind) {
    if (kind == 0u)
        return key;
    if (kind == 2u) {
        if ((key & 0x7fffffffu) == 0u)
            return 0x80000000u;
        if ((key & 0x80000000u) != 0u)
            return key ^ 0xffffffffu;
    }
    return key ^ 0x80000000u;
}

constexpr unsigned threads = 128;
constexpr unsigned tile = 1024;

__device__ unsigned digit_of(unsigned key, unsigned kind, unsigned bit, unsigned mask,
                             unsigned reverse) {
    return ((radix_order(key, kind) >> bit) & mask) ^ reverse;
}

__global__ void radix_hist_4bit(const unsigned* keys, unsigned* counts, unsigned size,
                                unsigned groups, unsigned bit, unsigned mask, unsigned reverse,
                                unsigned kind) {
    // Stripe the counters to limit contention even for identical keys.
    __shared__ unsigned bins[16][17];
    unsigned block = blockIdx.x + gridDim.x * blockIdx.y;
    if (block >= groups)
        return;
    unsigned lane = threadIdx.x;
    unsigned stripe = lane & 15u;
    bins[lane >> 4u][stripe] = 0u;
    bins[(lane >> 4u) + 8u][stripe] = 0u;
    __syncthreads();
    for (unsigned j = 0u; j < 8u; ++j) {
        unsigned i = block * 1024u + lane + j * 128u;
        if (i < size) {
            unsigned digit = digit_of(keys[i], kind, bit, mask, reverse);
            atomicAdd(&bins[digit][stripe], 1u);
        }
    }
    __syncthreads();
    if (lane < 16u) {
        unsigned sum = 0u;
        for (unsigned j = 0u; j < 16u; ++j)
            sum += bins[lane][j];
        counts[lane * groups + block] = sum;
    }
}

__global__ void radix_scatter_4bit(const unsigned* keys, const unsigned* values,
                                   const unsigned* offsets, unsigned* outKeys, unsigned* outValues,
                                   unsigned size, unsigned groups, unsigned bit, unsigned mask,
                                   unsigned reverse, unsigned kind, unsigned pairs) {
    // Each word represents 32 consecutive input positions. Setting a bit
    // records membership independently of the order of the atomic updates.
    __shared__ unsigned members[16][33];
    __shared__ unsigned totals[16][8];
    __shared__ unsigned bases[16][33];
    unsigned block = blockIdx.x + gridDim.x * blockIdx.y;
    if (block >= groups)
        return;
    unsigned lane = threadIdx.x;
    unsigned start = block * 1024u + lane;
    unsigned key[8];
    unsigned digit[8];
    for (unsigned j = 0u; j < 4u; ++j)
        members[(lane >> 5u) + 4u * j][lane & 31u] = 0u;
    __syncthreads();
    unsigned flag = 1u << (lane & 31u);
    for (unsigned j = 0u; j < 8u; ++j) {
        unsigned i = start + j * 128u;
        // Padding follows every valid item, so it cannot affect any live rank.
        key[j] = i < size ? keys[i] : 0u;
        digit[j] = digit_of(key[j], kind, bit, mask, reverse);
        atomicOr(&members[digit[j]][(lane >> 5u) + 4u * j], flag);
    }
    __syncthreads();

    // Eight threads per digit each scan four words. Add the counts of
    // earlier 128-item stripes to get each word's absolute output base.
    unsigned bin = lane >> 3u;
    unsigned stripe = lane & 7u;
    unsigned word = stripe * 4u;
    unsigned a = __popc(members[bin][word]);
    unsigned b = __popc(members[bin][word + 1u]);
    unsigned c = __popc(members[bin][word + 2u]);
    unsigned d = __popc(members[bin][word + 3u]);
    totals[bin][stripe] = a + b + c + d;
    __syncthreads();
    unsigned base = offsets[bin * groups + block];
    for (unsigned j = 0u; j < 7u; ++j)
        base += j < stripe ? totals[bin][j] : 0u;
    bases[bin][word] = base;
    bases[bin][word + 1u] = base + a;
    bases[bin][word + 2u] = base + a + b;
    bases[bin][word + 3u] = base + a + b + c;
    __syncthreads();
    for (unsigned j = 0u; j < 8u; ++j) {
        unsigned i = start + j * 128u;
        if (i < size) {
            unsigned chunk = (lane >> 5u) + 4u * j;
            unsigned rank = __popc(members[digit[j]][chunk] & (flag - 1u));
            unsigned dst = bases[digit[j]][chunk] + rank;
            outKeys[dst] = key[j];
            if (pairs != 0u)
                outValues[dst] = values[i];
        }
    }
}

// Build the mask of lanes carrying a given digit from its four bit planes.
__device__ unsigned matches(unsigned a, unsigned b, unsigned c, unsigned d, unsigned digit) {
    return ((digit & 1u) != 0u ? a : ~a) & ((digit & 2u) != 0u ? b : ~b) &
           ((digit & 4u) != 0u ? c : ~c) & ((digit & 8u) != 0u ? d : ~d);
}

__device__ unsigned prefix16(unsigned value, unsigned lane) {
    for (unsigned step = 1u; step < 16u; step <<= 1u) {
        unsigned prior = __shfl_up(value, step, 16);
        if (lane >= step)
            value += prior;
    }
    return value;
}

__global__ void radix_scatter_warp(const unsigned* keys, const unsigned* values,
                                   const unsigned* offsets, unsigned* outKeys, unsigned* outValues,
                                   unsigned size, unsigned groups, unsigned bit, unsigned mask,
                                   unsigned reverse, unsigned kind, unsigned pairs) {
    __shared__ unsigned counts[16][33];
    __shared__ unsigned totals[16];
    __shared__ unsigned delta[16];
    __shared__ unsigned sorted[1024];
    __shared__ unsigned payload[1024];
    unsigned block = blockIdx.x + gridDim.x * blockIdx.y;
    if (block >= groups)
        return;
    unsigned tid = threadIdx.x;
    unsigned lane = tid & 31u;
    unsigned start = block * 1024u + tid;
    unsigned key[4];
    unsigned digit[4];
    unsigned rank[4];
    // Each 32-lane partition contributes one count per digit. The high
    // half of a 64-lane ballot is a separate partition. Tail padding goes
    // last even for descending sorts, past every live key of digit 15.
    unsigned high = warpSize == 64 ? tid & 32u : 0u;
    for (unsigned j = 0u; j < 4u; ++j) {
        unsigned i = start + j * 256u;
        key[j] = i < size ? keys[i] : 0u;
        digit[j] = i < size ? digit_of(key[j], kind, bit, mask, reverse) : 15u;
        auto bits0 = __ballot(digit[j] & 1u);
        auto bits1 = __ballot(digit[j] & 2u);
        auto bits2 = __ballot(digit[j] & 4u);
        auto bits3 = __ballot(digit[j] & 8u);
        unsigned a = high != 0u ? unsigned(bits0 >> 32) : unsigned(bits0);
        unsigned b = high != 0u ? unsigned(bits1 >> 32) : unsigned(bits1);
        unsigned c = high != 0u ? unsigned(bits2 >> 32) : unsigned(bits2);
        unsigned d = high != 0u ? unsigned(bits3 >> 32) : unsigned(bits3);
        rank[j] = __popc(matches(a, b, c, d, digit[j]) & ((1u << lane) - 1u));
        if (lane < 16u)
            counts[lane][(tid >> 5u) + 8u * j] = __popc(matches(a, b, c, d, lane));
    }
    __syncthreads();
    // Each group of 16 lanes scans all 32 partitions of one digit.
    unsigned bin = tid >> 4u;
    unsigned pos = tid & 15u;
    unsigned first = counts[bin][pos * 2u];
    unsigned second = counts[bin][pos * 2u + 1u];
    unsigned sum = prefix16(first + second, pos);
    if (pos == 15u)
        totals[bin] = sum;
    __syncthreads();
    // Scan the digit totals to place each run in shared memory. All
    // partitions compute the same 16 bases and select their own digit.
    unsigned total = totals[pos];
    unsigned base = prefix16(total, pos) - total;
    if (tid < 16u)
        delta[pos] = offsets[pos * groups + block] - base;
    base = __shfl(base, bin, 16);
    counts[bin][pos * 2u] = base + sum - second - first;
    counts[bin][pos * 2u + 1u] = base + sum - second;
    __syncthreads();
    for (unsigned j = 0u; j < 4u; ++j) {
        unsigned dst = counts[digit[j]][(tid >> 5u) + 8u * j] + rank[j];
        sorted[dst] = key[j];
        if (pairs != 0u && start + j * 256u < size)
            payload[dst] = values[start + j * 256u];
    }
    __syncthreads();
    // Reading the sorted tile in order coalesces the global writes.
    // The unsigned delta translates tile positions to global positions.
    for (unsigned j = 0u; j < 4u; ++j) {
        unsigned index = tid + j * 256u;
        if (block * 1024u + index < size) {
            unsigned k = sorted[index];
            unsigned dst = index + delta[digit_of(k, kind, bit, mask, reverse)];
            outKeys[dst] = k;
            if (pairs != 0u)
                outValues[dst] = payload[index];
        }
    }
}

struct Span {
    const void* ptr;
    size_t bytes;
    bool valid() const {
        void* base{};
        size_t size{};
        const auto addr = reinterpret_cast<uintptr_t>(ptr);
        if (!ptr || addr % sizeof(unsigned) ||
            hipMemGetAddressRange(&base, &size, const_cast<void*>(ptr)) != hipSuccess)
            return false;
        return bytes <= size - (addr - reinterpret_cast<uintptr_t>(base));
    }
    bool overlaps(Span other) const {
        const auto a = reinterpret_cast<uintptr_t>(ptr);
        const auto b = reinterpret_cast<uintptr_t>(other.ptr);
        return a <= b ? b - a < bytes : a - b < other.bytes;
    }
};
} // namespace

hipError_t rocprim::detail::radixSort(void* temporary, size_t& bytes, const void* keysInput,
                                      void* keysOutput, const void* valuesInput, void* valuesOutput,
                                      bool pairs, RadixKey keyKind, bool descending, size_t size,
                                      unsigned beginBit, unsigned endBit, hipStream_t stream,
                                      bool debug) {
    static_assert(sizeof(unsigned) == 4 && sizeof(int) == 4 && sizeof(float) == 4);
    if (beginBit >= endBit || endBit > 32 ||
        (keyKind == RadixKey::fp32 && (beginBit != 0 || endBit != 32)))
        return hipErrorInvalidValue;
    if (size > UINT32_MAX / sizeof(unsigned))
        return hipErrorInvalidValue;
    const auto count = static_cast<unsigned>(size);
    const unsigned groups = (count + tile - 1) / tile;
    const unsigned bins = 16 * groups;
    size_t scanBytes = 0;
    auto err = scan(nullptr, scanBytes, nullptr, nullptr, bins, 0, false, stream, debug);
    if (err != hipSuccess)
        return err;
    // One pass already copies a singleton into its destination.
    if (size == 1)
        endBit = beginBit + 1;
    const size_t span = size * sizeof(unsigned);
    const bool multiple = endBit - beginBit > 4;
    const size_t needed =
        scanBytes + bins * sizeof(unsigned) + (multiple ? span * (pairs ? 2 : 1) : 0);
    if (!temporary) {
        bytes = needed;
        return hipSuccess;
    }
    if (bytes < needed)
        return hipErrorInvalidValue;
    if (!size)
        return hipSuccess;
    const Span ranges[] = {{temporary, needed},
                           {keysInput, span},
                           {keysOutput, span},
                           {valuesInput, span},
                           {valuesOutput, span}};
    for (unsigned i = 0; i < (pairs ? 5u : 3u); ++i) {
        if (!ranges[i].valid())
            return hipErrorInvalidValue;
        for (unsigned j = 0; j < i; ++j)
            if (ranges[i].overlaps(ranges[j]))
                return hipErrorInvalidValue;
    }

    const unsigned rows = (groups + 65534u) / 65535u;
    const dim3 grid((groups + rows - 1) / rows, rows);
    auto* offsets = static_cast<unsigned*>(temporary);
    auto* scanStorage = offsets + bins;
    auto* tmpKeys = multiple ? scanStorage + scanBytes / sizeof(unsigned) : nullptr;
    auto* tmpValues = multiple && pairs ? tmpKeys + size : nullptr;
    auto* keys = static_cast<const unsigned*>(keysInput);
    auto* values = static_cast<const unsigned*>(valuesInput);
    const unsigned kind = static_cast<unsigned>(keyKind);
    hipDeviceProp_t props{};
    err = hipGetDeviceProperties(&props, 0);
    if (err != hipSuccess)
        return err;
    const bool warp = props.hasBallot && props.hasShuffle &&
                      (props.warpSize == 32 || props.warpSize == 64) &&
                      props.maxThreadsPerBlock >= 256 && props.maxThreadsDim[0] >= 256;
    const unsigned reverse = descending ? 15u : 0u;
    for (unsigned bit = beginBit; bit < endBit; bit += 4) {
        const unsigned remaining = endBit - bit;
        const unsigned mask = remaining >= 4 ? 15u : (1u << remaining) - 1u;
        err = hipLaunchKernelGGL(radix_hist_4bit, grid, threads, 0, stream, keys, offsets, count,
                                 groups, bit, mask, reverse, kind);
        if (err != hipSuccess)
            return err;
        if (debug && (err = hipStreamSynchronize(stream)) != hipSuccess)
            return err;
        err = scan(scanStorage, scanBytes, offsets, offsets, bins, 0, false, stream, debug);
        if (err != hipSuccess)
            return err;

        // Choose the first destination by parity so the final pass always
        // writes the caller's output. The original input remains read-only.
        const bool finalBuffer = ((remaining + 3) / 4) % 2 != 0;
        auto* dst = finalBuffer ? static_cast<unsigned*>(keysOutput) : tmpKeys;
        auto* dstValues = finalBuffer ? static_cast<unsigned*>(valuesOutput) : tmpValues;
        if (warp)
            err = hipLaunchKernelGGL(radix_scatter_warp, grid, 256, 0, stream, keys,
                                     pairs ? values : keys, offsets, dst, pairs ? dstValues : dst,
                                     count, groups, bit, mask, reverse, kind, pairs);
        else
            err = hipLaunchKernelGGL(radix_scatter_4bit, grid, threads, 0, stream, keys,
                                     pairs ? values : keys, offsets, dst, pairs ? dstValues : dst,
                                     count, groups, bit, mask, reverse, kind, pairs);
        if (err != hipSuccess)
            return err;
        if (debug && (err = hipStreamSynchronize(stream)) != hipSuccess)
            return err;
        keys = dst;
        values = dstValues;
    }
    return hipSuccess;
}
