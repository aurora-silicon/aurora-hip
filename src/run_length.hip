// The inclusive prefix of run heads is the one-based run index of
// every element, including runs that span multiple workgroups.
#include <rocprim/device/device_run_length_encode.hpp>
#include <rocprim/device/device_scan.hpp>

#include <algorithm>
#include <cstdint>

namespace {
__global__ void mark_runs(const unsigned* input, unsigned* ranks, unsigned size) {
    unsigned block = blockIdx.x + gridDim.x * blockIdx.y;
    unsigned i = block * 128u + threadIdx.x;
    if (i < size) {
        unsigned head = 1u;
        if (i != 0u && input[i] == input[i - 1u])
            head = 0u;
        ranks[i] = head;
    }
}

// Store the start offset in the low word of each length. A later kernel
// consumes this intermediate value, avoiding a second N-element workspace.
__global__ void scatter_runs(const unsigned* input, const unsigned* ranks, unsigned* keys,
                             unsigned* counts, unsigned* total, unsigned size, unsigned step,
                             unsigned wideTotal, unsigned capacity) {
    unsigned block = blockIdx.x + gridDim.x * blockIdx.y;
    unsigned i = block * 128u + threadIdx.x;
    if (i < size) {
        unsigned rank = ranks[i];
        if (rank <= capacity && (i == 0u || ranks[i - 1u] != rank)) {
            keys[rank - 1u] = input[i];
            if (step != 0u)
                counts[(rank - 1u) * step] = i;
        }
        if (i + 1u == size) {
            total[0] = rank;
            if (wideTotal != 0u)
                total[1] = 0u;
        }
    }
}

// Each tail owns exactly one output slot. It never reads another tail's
// slot, even if the two runs are consecutive singletons.
__global__ void finish_runs(const unsigned* ranks, unsigned* counts, unsigned size, unsigned step,
                            unsigned capacity) {
    unsigned block = blockIdx.x + gridDim.x * blockIdx.y;
    unsigned i = block * 128u + threadIdx.x;
    if (i < size) {
        unsigned rank = ranks[i];
        if (rank <= capacity && (i + 1u == size || ranks[i + 1u] != rank)) {
            unsigned slot = (rank - 1u) * step;
            counts[slot] = i + 1u - counts[slot];
            if (step == 2u)
                counts[slot + 1u] = 0u;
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
        if (!bytes || !other.bytes)
            return false;
        const auto a = reinterpret_cast<uintptr_t>(ptr);
        const auto b = reinterpret_cast<uintptr_t>(other.ptr);
        return a <= b ? b - a < bytes : a - b < other.bytes;
    }
};
} // namespace

hipError_t rocprim::detail::encodeRuns(void* temporary, size_t& bytes, const void* input,
                                       unsigned size, void* keys, void* counts, size_t countBytes,
                                       void* total, size_t totalBytes, hipStream_t stream,
                                       bool debug) {
    static_assert(sizeof(unsigned) == 4 && sizeof(int) == 4);
    size_t scanBytes = 0;
    auto err = scan(nullptr, scanBytes, nullptr, nullptr, size, 0, true, stream, debug);
    if (err != hipSuccess)
        return err;
    const size_t span = size * sizeof(unsigned);
    const size_t needed = span + scanBytes;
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

    // The API permits compact output allocations if the caller knows
    // how many runs fit. Bound both stores by the shorter allocation.
    size_t capacity = std::min<size_t>(size, remaining(keys, 4) / 4);
    if (countBytes)
        capacity = std::min(capacity, remaining(counts, countBytes) / countBytes);
    if (!capacity || remaining(input, 4) < span)
        return hipErrorInvalidValue;
    const Span ranges[] = {
        workspace, result, {input, span}, {keys, capacity * 4}, {counts, capacity * countBytes}};
    for (const auto& range : ranges)
        for (auto previous = ranges; previous != &range; ++previous)
            if (range.overlaps(*previous))
                return hipErrorInvalidValue;

    const unsigned groups = (size + 127u) / 128u;
    const unsigned rows = (groups + 65534u) / 65535u;
    const dim3 grid((groups + rows - 1) / rows, rows);
    auto* ranks = static_cast<unsigned*>(temporary);
    auto* data = static_cast<const unsigned*>(input);
    // unique supplies no length array. Bind a valid unused descriptor for
    // its zero stride and omit the entire tail pass.
    auto* lengths = static_cast<unsigned*>(countBytes ? counts : keys);
    const unsigned step = unsigned(countBytes / 4);
    err = hipLaunchKernelGGL(mark_runs, grid, 128, 0, stream, data, ranks, size);
    if (err != hipSuccess)
        return err;
    if (debug && (err = hipStreamSynchronize(stream)) != hipSuccess)
        return err;
    err = scan(ranks + size, scanBytes, ranks, ranks, size, 0, true, stream, debug);
    if (err != hipSuccess)
        return err;
    err = hipLaunchKernelGGL(scatter_runs, grid, 128, 0, stream, data, ranks,
                             static_cast<unsigned*>(keys), lengths, static_cast<unsigned*>(total),
                             size, step, totalBytes == 8, unsigned(capacity));
    if (err != hipSuccess)
        return err;
    if (debug && (err = hipStreamSynchronize(stream)) != hipSuccess)
        return err;
    if (!countBytes)
        return hipSuccess;
    err = hipLaunchKernelGGL(finish_runs, grid, 128, 0, stream, ranks, lengths, size, step,
                             unsigned(capacity));
    return debug && err == hipSuccess ? hipStreamSynchronize(stream) : err;
}
