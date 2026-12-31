// SPDX-License-Identifier: MIT
#pragma once

#include <aurora/ane.h>
#include <cstddef>
#include <cstdint>

namespace aurora::ane {

// Chip family constants matching accel/ane ABI v3 / lily_ane.h.
inline constexpr uint32_t kChipH15 = 15u;
inline constexpr uint32_t kChipH16 = 16u;
inline constexpr uint32_t kChipH17 = 17u;

// Computes token-row split count in [0, m] for concurrent ANE [0..split) +
// GPU [split..m) execution (ported from aurora-lily
// src/ane/ffn/calibration.rs::token_split_ane_rows).
size_t computeTokenSplitAneRows(bool dmabufSync, AuroraAneSplitPolicy policy,
                                double defaultShare, double explicitAneShare,
                                size_t chunkM, size_t gpuTile,
                                size_t minSplitRows, size_t m);

} // namespace aurora::ane
