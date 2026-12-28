// Stable least-significant-bit partitions. Scanning the first bucket
// gives both a unique rank for each element and the second bucket's base.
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

__global__ void radix_flags(const unsigned* keys, unsigned* ranks, unsigned size, unsigned mask,
                            unsigned first, unsigned kind) {
    unsigned block = blockIdx.x + gridDim.x * blockIdx.y;
    unsigned i = block * 128u + threadIdx.x;
    if (i < size)
        ranks[i] = (radix_order(keys[i], kind) & mask) == first ? 1u : 0u;
}

__global__ void radix_scatter(const unsigned* keys, const unsigned* values, const unsigned* ranks,
                              unsigned* outKeys, unsigned* outValues, unsigned size, unsigned mask,
                              unsigned first, unsigned kind, unsigned pairs) {
    unsigned block = blockIdx.x + gridDim.x * blockIdx.y;
    unsigned i = block * 128u + threadIdx.x;
    if (i < size) {
        unsigned key = keys[i];
        unsigned rank = ranks[i];
        unsigned dst =
            (radix_order(key, kind) & mask) == first ? rank - 1u : ranks[size - 1u] + i - rank;
        outKeys[dst] = key;
        if (pairs != 0u)
            outValues[dst] = values[i];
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
    size_t scanBytes = 0;
    auto err = scan(nullptr, scanBytes, nullptr, nullptr, size, 0, true, stream, debug);
    if (err != hipSuccess)
        return err;
    // One partition already copies a singleton into its destination.
    if (size == 1)
        endBit = beginBit + 1;
    const size_t span = size * sizeof(unsigned);
    const bool multiple = endBit - beginBit > 1;
    const size_t needed = scanBytes + span + (multiple ? span * (pairs ? 2 : 1) : 0);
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

    const auto count = static_cast<unsigned>(size);
    const unsigned groups = (count + 127u) / 128u;
    const unsigned rows = (groups + 65534u) / 65535u;
    const dim3 grid((groups + rows - 1) / rows, rows);
    auto* ranks = static_cast<unsigned*>(temporary);
    auto* scanStorage = ranks + size;
    auto* tmpKeys = multiple ? scanStorage + scanBytes / sizeof(unsigned) : nullptr;
    auto* tmpValues = multiple && pairs ? tmpKeys + size : nullptr;
    auto* keys = static_cast<const unsigned*>(keysInput);
    auto* values = static_cast<const unsigned*>(valuesInput);
    const unsigned kind = static_cast<unsigned>(keyKind);
    for (unsigned bit = beginBit; bit < endBit; ++bit) {
        // Reverse bucket priority, never the order of equal items.
        const unsigned mask = 1u << bit;
        const unsigned first = descending ? mask : 0u;
        err = hipLaunchKernelGGL(radix_flags, grid, 128, 0, stream, keys, ranks, count, mask, first,
                                 kind);
        if (err != hipSuccess)
            return err;
        if (debug && (err = hipStreamSynchronize(stream)) != hipSuccess)
            return err;
        err = scan(scanStorage, scanBytes, ranks, ranks, size, 0, true, stream, debug);
        if (err != hipSuccess)
            return err;

        // Choose the first destination by parity so the final pass always
        // writes the caller's output. The original input remains read-only.
        const bool finalBuffer = (endBit - bit) % 2 != 0;
        auto* dst = finalBuffer ? static_cast<unsigned*>(keysOutput) : tmpKeys;
        auto* dstValues = finalBuffer ? static_cast<unsigned*>(valuesOutput) : tmpValues;
        err = hipLaunchKernelGGL(radix_scatter, grid, 128, 0, stream, keys, pairs ? values : keys,
                                 ranks, dst, pairs ? dstValues : dst, count, mask, first, kind,
                                 pairs);
        if (err != hipSuccess)
            return err;
        if (debug && (err = hipStreamSynchronize(stream)) != hipSuccess)
            return err;
        keys = dst;
        values = dstValues;
    }
    return hipSuccess;
}
