// An inclusive segmented scan puts each sum at its run's last element.
// Scanning the tail flags supplies stable, unique destinations for those sums.
#include <rocprim/device/device_reduce_by_key.hpp>
#include <rocprim/device/device_scan.hpp>

#include <algorithm>
#include <cstdint>

namespace {
__global__ void mark_tails(const unsigned* keys, unsigned* ranks, unsigned size) {
    unsigned block = blockIdx.x + gridDim.x * blockIdx.y;
    unsigned i = block * 128u + threadIdx.x;
    if (i < size)
        ranks[i] = i + 1u == size || keys[i] != keys[i + 1u] ? 1u : 0u;
}

__global__ void scatter_tails(const unsigned* keys, const unsigned* sums, const unsigned* ranks,
                              unsigned* unique, unsigned* aggregates, unsigned* total,
                              unsigned size, unsigned capacity, unsigned wide) {
    unsigned block = blockIdx.x + gridDim.x * blockIdx.y;
    unsigned i = block * 128u + threadIdx.x;
    if (i < size) {
        unsigned rank = ranks[i];
        unsigned before = 0u;
        if (i > 0u)
            before = ranks[i - 1u];
        if (rank != before && before < capacity) {
            unique[before] = keys[i];
            aggregates[before] = sums[i];
        }
        if (i + 1u == size) {
            total[0] = rank;
            if (wide != 0u)
                total[1] = 0u;
        }
    }
}

size_t remaining(const void* ptr, size_t alignment) {
    void* base{};
    size_t bytes{};
    const auto addr = reinterpret_cast<uintptr_t>(ptr);
    if (!ptr || addr % alignment ||
        hipMemGetAddressRange(&base, &bytes, const_cast<void*>(ptr)) != hipSuccess)
        return 0;
    return bytes - (addr - reinterpret_cast<uintptr_t>(base));
}

struct Span {
    const void* ptr;
    size_t bytes;
    bool overlaps(Span other) const {
        auto a = reinterpret_cast<uintptr_t>(ptr), b = reinterpret_cast<uintptr_t>(other.ptr);
        return a <= b ? b - a < bytes : a - b < other.bytes;
    }
};
} // namespace

hipError_t rocprim::detail::reduceKeys(void* temporary, size_t& bytes, const void* keys,
                                       const void* input, size_t size, void* unique,
                                       void* aggregates, void* total, size_t totalBytes,
                                       bool floating, hipStream_t stream, bool debug) {
    size_t segmentBytes = 0, scanBytes = 0;
    auto err = scanKeys(nullptr, segmentBytes, nullptr, nullptr, nullptr, size, 0, false, floating,
                        stream, debug);
    if (err != hipSuccess)
        return err;
    err = scan(nullptr, scanBytes, nullptr, nullptr, size, 0, true, stream, debug);
    if (err != hipSuccess)
        return err;
    const size_t span = size * sizeof(unsigned);
    const size_t needed = 2 * span + std::max(segmentBytes, scanBytes);
    if (!temporary) {
        bytes = needed;
        return hipSuccess;
    }
    const Span workspace{temporary, needed}, result{total, totalBytes};
    if (bytes < needed || remaining(temporary, 4) < needed ||
        remaining(total, totalBytes) < totalBytes || workspace.overlaps(result))
        return hipErrorInvalidValue;
    if (!size) {
        err = hipMemsetAsync(total, 0, totalBytes, stream);
        return debug && err == hipSuccess ? hipStreamSynchronize(stream) : err;
    }

    const size_t capacity =
        std::min({size, remaining(unique, 4) / 4, remaining(aggregates, 4) / 4});
    if (!capacity || remaining(keys, 4) < span || remaining(input, 4) < span)
        return hipErrorInvalidValue;
    const Span outputs[] = {workspace, result, {unique, capacity * 4}, {aggregates, capacity * 4}};
    for (const auto& out : outputs) {
        if (out.overlaps({keys, span}) || out.overlaps({input, span}))
            return hipErrorInvalidValue;
        for (auto prior = outputs; prior != &out; ++prior)
            if (out.overlaps(*prior))
                return hipErrorInvalidValue;
    }
    auto* sums = static_cast<unsigned*>(temporary);
    auto* ranks = sums + size;
    auto* scratch = ranks + size;
    // Sequential scans share their block-summary storage on the same stream.
    err =
        scanKeys(scratch, segmentBytes, keys, input, sums, size, 0, false, floating, stream, debug);
    if (err != hipSuccess)
        return err;
    const auto count = static_cast<unsigned>(size);
    const unsigned groups = (count + 127u) / 128u;
    const unsigned rows = (groups + 65534u) / 65535u;
    const dim3 grid((groups + rows - 1) / rows, rows);
    auto* k = static_cast<const unsigned*>(keys);
    err = hipLaunchKernelGGL(mark_tails, grid, 128, 0, stream, k, ranks, count);
    if (err != hipSuccess)
        return err;
    if (debug && (err = hipStreamSynchronize(stream)) != hipSuccess)
        return err;
    err = scan(scratch, scanBytes, ranks, ranks, size, 0, true, stream, debug);
    if (err != hipSuccess)
        return err;
    err = hipLaunchKernelGGL(scatter_tails, grid, 128, 0, stream, k, sums, ranks,
                             static_cast<unsigned*>(unique), static_cast<unsigned*>(aggregates),
                             static_cast<unsigned*>(total), count, unsigned(capacity),
                             totalBytes == 8);
    return debug && err == hipSuccess ? hipStreamSynchronize(stream) : err;
}
