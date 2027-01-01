// SPDX-License-Identifier: MIT
#pragma once
#include <cstddef>

namespace aurora {
// Captured launches bind an address, so moving the current workspace must
// not retire storage still referenced by a graph. A handle grows from at
// least 4 MiB by doubling up to 64 MiB, at most four replacements.
struct SplitKWorkspace {
    float* current = nullptr;
    std::size_t bytes = 0;
    bool captured = false;
    float* retained[4]{};
    unsigned count = 0;
};
} // namespace aurora
