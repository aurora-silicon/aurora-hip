// Normalize nonzero flags and scan them in place. Adjacent inclusive
// prefixes differ exactly where an item is kept, giving its unique rank.
#include <rocprim/device/device_scan.hpp>
#include <rocprim/device/device_select.hpp>

#include <algorithm>
#include <cstdint>

namespace {
__global__ void normalize_flags(const unsigned* flags, unsigned* ranks, unsigned count) {
    unsigned block = blockIdx.x + gridDim.x * blockIdx.y;
    unsigned i = block * 128u + threadIdx.x;
    if (i < count)
        ranks[i] = flags[i] != 0u ? 1u : 0u;
}

__global__ void scatter_selected(const unsigned* input, const unsigned* ranks, unsigned* output,
                                 unsigned* selected, unsigned count, unsigned wide,
                                 unsigned capacity) {
    unsigned block = blockIdx.x + gridDim.x * blockIdx.y;
    unsigned i = block * 128u + threadIdx.x;
    if (i < count) {
        unsigned rank = ranks[i];
        unsigned before = 0u;
        if (i > 0u)
            before = ranks[i - 1u];
        if (before != rank && before < capacity)
            output[before] = input[i];
        if (i + 1u == count) {
            selected[0] = rank;
            if (wide != 0u)
                selected[1] = 0u;
        }
    }
}

__global__ void clear_selected(unsigned* selected, unsigned wide) {
    selected[0] = 0u;
    if (wide != 0u)
        selected[1] = 0u;
}

size_t remaining(const void* ptr) {
    void* base{};
    size_t bytes{};
    if (!ptr || hipMemGetAddressRange(&base, &bytes, const_cast<void*>(ptr)) != hipSuccess)
        return 0;
    const auto offset = reinterpret_cast<uintptr_t>(ptr) - reinterpret_cast<uintptr_t>(base);
    return offset % alignof(unsigned) ? 0 : bytes - offset;
}

bool overlaps(const void* a, size_t aBytes, const void* b, size_t bBytes) {
    const auto x = reinterpret_cast<uintptr_t>(a);
    const auto y = reinterpret_cast<uintptr_t>(b);
    return x <= y ? y - x < aBytes : x - y < bBytes;
}
} // namespace

hipError_t rocprim::detail::selectFlags(void* temporary, size_t& bytes, const void* input,
                                        const void* flags, void* output, void* selected,
                                        size_t countBytes, size_t size, hipStream_t stream,
                                        bool debug) {
    static_assert(sizeof(unsigned) == 4 && sizeof(int) == 4 && sizeof(float) == 4);
    size_t scanBytes = 0;
    auto err = scan(nullptr, scanBytes, nullptr, nullptr, size, 0, true, stream, debug);
    if (err != hipSuccess)
        return err;
    const auto span = size * sizeof(unsigned);
    const auto needed = span + scanBytes;
    if (!temporary) {
        bytes = needed;
        return hipSuccess;
    }
    if (bytes < needed || remaining(temporary) < needed || remaining(selected) < countBytes ||
        reinterpret_cast<uintptr_t>(selected) % countBytes ||
        overlaps(temporary, needed, selected, countBytes))
        return hipErrorInvalidValue;
    auto* total = static_cast<unsigned*>(selected);
    const unsigned wide = countBytes == 8;
    if (!size) {
        err = hipLaunchKernelGGL(clear_selected, 1, 1, 0, stream, total, wide);
        return debug && err == hipSuccess ? hipStreamSynchronize(stream) : err;
    }

    // A caller can provide a shorter output if it fits all kept values.
    // Bound stores by the allocation and still report the full device count.
    const auto outputBytes = std::min(remaining(output), span);
    if (outputBytes < sizeof(unsigned) || remaining(input) < span || remaining(flags) < span ||
        overlaps(output, outputBytes, selected, countBytes) ||
        overlaps(temporary, needed, output, outputBytes))
        return hipErrorInvalidValue;
    for (const void* source : {input, flags}) {
        if (overlaps(source, span, temporary, needed) ||
            overlaps(source, span, output, outputBytes) ||
            overlaps(source, span, selected, countBytes))
            return hipErrorInvalidValue;
    }
    const auto count = static_cast<unsigned>(size);
    const auto capacity = static_cast<unsigned>(outputBytes / sizeof(unsigned));
    const unsigned groups = (count + 127u) / 128u;
    const unsigned rows = (groups + 65534u) / 65535u;
    const dim3 grid((groups + rows - 1) / rows, rows);
    auto* ranks = static_cast<unsigned*>(temporary);
    err = hipLaunchKernelGGL(normalize_flags, grid, 128, 0, stream,
                             static_cast<const unsigned*>(flags), ranks, count);
    if (err != hipSuccess)
        return err;
    if (debug && (err = hipStreamSynchronize(stream)) != hipSuccess)
        return err;
    err = scan(ranks + size, scanBytes, ranks, ranks, size, 0, true, stream, debug);
    if (err != hipSuccess)
        return err;
    err = hipLaunchKernelGGL(scatter_selected, grid, 128, 0, stream,
                             static_cast<const unsigned*>(input), ranks,
                             static_cast<unsigned*>(output), total, count, wide, capacity);
    return debug && err == hipSuccess ? hipStreamSynchronize(stream) : err;
}
