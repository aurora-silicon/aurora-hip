// SPDX-License-Identifier: MIT
#pragma once

#include <aurora/ane.h>
#include <cstddef>

namespace aurora::ane {

inline constexpr size_t kAneSurfaceRowAlignBytes = 64;
inline constexpr size_t kAneSurfacePageAlignBytes = 16384;

inline size_t alignUp(size_t value, size_t alignment) {
    if (alignment == 0) {
        return value;
    }
    const size_t rem = value % alignment;
    return rem == 0 ? value : (value + (alignment - rem));
}

// In-place row-major bias add: y[r, c] += bias[c] on `stream` without host sync.
hipError_t addBiasRows(void* yDev, const void* biasDev, hipDataType dtype,
                       size_t m, size_t outCols, hipStream_t stream);

} // namespace aurora::ane
