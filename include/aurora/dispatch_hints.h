// SPDX-License-Identifier: MIT
#pragma once
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// Describes a single device buffer span touched by the next GPU launch on the
// calling thread so the eager and graph DAG barrier trackers can elide
// redundant Vulkan pipeline barriers between disjoint dispatches.
typedef struct AuroraAccessHint {
    const void* ptr;
    size_t bytes;   // 0 means the remaining allocation extent from ptr.
    uint8_t write;  // 0 = read-only, non-zero = written (or read-modify-write).
} AuroraAccessHint;

// Arms one-shot DAG hazard hints for the immediately following launch on the
// calling thread. Copies up to 16 entries into thread-local storage so callers
// may pass stack arrays safely. Both successful and failing launches consume
// and clear the armed hints; counts above 16 fall back conservatively to opaque.
void auroraSetNextLaunchAccessHints(const AuroraAccessHint* hints, size_t count);
void auroraClearNextLaunchAccessHints(void);

#ifdef __cplusplus
}

namespace aurora {
struct ScopedLaunchAccessHints {
    ScopedLaunchAccessHints(const AuroraAccessHint* hints, size_t count) {
        auroraSetNextLaunchAccessHints(hints, count);
    }
    ~ScopedLaunchAccessHints() { auroraClearNextLaunchAccessHints(); }
    ScopedLaunchAccessHints(const ScopedLaunchAccessHints&) = delete;
    ScopedLaunchAccessHints& operator=(const ScopedLaunchAccessHints&) = delete;
};
} // namespace aurora
#endif
