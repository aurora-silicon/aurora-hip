// SPDX-License-Identifier: MIT
// Analytical GPU+ANE bandwidth-contention split model ported from aurora-lily
// src/ane/ffn/calibration.rs.
#include "calibration.hpp"

#include <algorithm>
#include <cmath>
#include <limits>

namespace {

constexpr double kDefaultAutoChannelShare = 0.84;
constexpr double kDefaultAutoTokenShare = 0.75;
constexpr double kChunkNoise = 0.02;
constexpr double kMaxSampleSpread = 0.25;
constexpr double kMonotonicityNoise = 0.08;
constexpr size_t kSearchSteps = 1000;

struct Line {
    double at0 = 0.0;
    double slope = 0.0;

    double eval(double share) const { return at0 + slope * share; }
};

bool isPositiveFinite(double v) { return std::isfinite(v) && v > 0.0; }

bool isValidShare(double s) { return std::isfinite(s) && s > 0.0 && s < 1.0; }

double evalModel(const Line& gpu, const Line& ane, double u, double share) {
    const double a = ane.eval(share);
    const double g = gpu.eval(share) + u * a;
    if (std::isnan(a) || std::isnan(g)) {
        return std::numeric_limits<double>::quiet_NaN();
    }
    return a > g ? a : g;
}

} // namespace

namespace aurora::ane {

size_t computeTokenSplitAneRows(bool dmabufSync, AuroraAneSplitPolicy policy,
                                double defaultShare, double explicitAneShare,
                                size_t chunkM, size_t gpuTile,
                                size_t minSplitRows, size_t m) {
    if (m == 0) {
        return 0;
    }
    double share = defaultShare;
    switch (policy) {
    case AURORA_ANE_SPLIT_GPU_ONLY:
        return 0;
    case AURORA_ANE_SPLIT_FULL_ANE:
        return m;
    case AURORA_ANE_SPLIT_EXPLICIT:
        share = explicitAneShare;
        break;
    case AURORA_ANE_SPLIT_AUTO:
        share = defaultShare;
        break;
    default:
        share = defaultShare;
        break;
    }
    if (std::isfinite(share) && share <= 0.0) {
        return 0;
    }
    if (!dmabufSync || chunkM == 0 || m < minSplitRows || !std::isfinite(share)) {
        return m;
    }
    if (share >= 1.0) {
        return m;
    }
    const size_t target = static_cast<size_t>(std::floor(static_cast<double>(m) * share));
    if (m >= chunkM * 2) {
        const size_t chunks = std::max<size_t>(1, target / chunkM);
        return std::min(m, chunks * chunkM);
    }
    const size_t tile = std::max<size_t>(1, gpuTile);
    const size_t upper = std::min(chunkM, m);
    const size_t lower = std::min(tile, upper);
    const size_t aligned = (target / tile) * tile;
    return std::clamp(aligned, lower, upper);
}

} // namespace aurora::ane

extern "C" {

double auroraAneDefaultChannelShare(uint32_t chipFamily, int hasGpuMatrixUnits) {
    if (hasGpuMatrixUnits != 0) {
        return 0.50;
    }
    switch (chipFamily) {
    case aurora::ane::kChipH15:
        return 0.78;
    case aurora::ane::kChipH17:
        return 0.80;
    default:
        return kDefaultAutoChannelShare;
    }
}

double auroraAneDefaultTokenShare(uint32_t chipFamily, int hasGpuMatrixUnits) {
    if (hasGpuMatrixUnits != 0) {
        return 0.55;
    }
    switch (chipFamily) {
    case aurora::ane::kChipH15:
        return 0.70;
    default:
        return kDefaultAutoTokenShare;
    }
}

size_t auroraAneAlignSplitUnits(size_t total, double share, size_t unit) {
    if (total == 0 || !std::isfinite(share) || share <= 0.0) {
        return 0;
    }
    if (share >= 1.0) {
        return total;
    }
    if (unit <= 1) {
        const double raw = std::round(static_cast<double>(total) * share);
        return static_cast<size_t>(std::clamp(raw, 0.0, static_cast<double>(total)));
    }
    const size_t units = total / unit;
    if (units == 0) {
        return share >= 0.5 ? total : 0;
    }
    if (units == 1) {
        return share >= 0.5 ? unit : 0;
    }
    const double rounded = std::round(share * static_cast<double>(units));
    const double clamped = std::clamp(rounded, 1.0, static_cast<double>(units - 1));
    return static_cast<size_t>(clamped) * unit;
}

hipError_t auroraAneSolveTwoPointSplit(double gpuOnlyNs,
                                       const AuroraAneCalibrationPoint* lowPoint,
                                       const AuroraAneCalibrationPoint* highPoint,
                                       double minGain,
                                       AuroraAneSplitDecision* out) {
    if (!lowPoint || !highPoint || !out) {
        return hipErrorInvalidValue;
    }
    *out = AuroraAneSplitDecision{0.0, 0.0, 0.0, 0};

    if (!isPositiveFinite(gpuOnlyNs) || !std::isfinite(minGain) ||
        minGain < 0.0 || minGain >= 1.0) {
        return hipErrorInvalidValue;
    }
    if (!isValidShare(lowPoint->share) || !isValidShare(highPoint->share) ||
        !(lowPoint->share < highPoint->share)) {
        return hipErrorInvalidValue;
    }
    if (!isPositiveFinite(lowPoint->aneNs) || !isPositiveFinite(lowPoint->gpuNs) ||
        !isPositiveFinite(lowPoint->combinedNs) ||
        !isPositiveFinite(highPoint->aneNs) || !isPositiveFinite(highPoint->gpuNs) ||
        !isPositiveFinite(highPoint->combinedNs)) {
        return hipErrorInvalidValue;
    }

    // Reject inverted or noisy probe points matching calibration.rs::fit_measured.
    if (!(highPoint->gpuNs < lowPoint->gpuNs)) {
        return hipErrorInvalidValue;
    }
    if (lowPoint->gpuNs > gpuOnlyNs * (1.0 + kMonotonicityNoise)) {
        return hipErrorInvalidValue;
    }
    if (!(highPoint->aneNs > lowPoint->aneNs)) {
        return hipErrorInvalidValue;
    }
    const double minLowSplit =
        std::max(lowPoint->gpuNs, lowPoint->aneNs) * (1.0 - kMaxSampleSpread);
    const double minHighSplit =
        std::max(highPoint->gpuNs, highPoint->aneNs) * (1.0 - kMaxSampleSpread);
    if (lowPoint->combinedNs < minLowSplit || highPoint->combinedNs < minHighSplit) {
        return hipErrorInvalidValue;
    }

    const double ds = highPoint->share - lowPoint->share;
    const double gpuSlope = (highPoint->gpuNs - lowPoint->gpuNs) / ds;
    const double gpuAt0 = lowPoint->gpuNs - gpuSlope * lowPoint->share;
    if (!(gpuAt0 > 0.0 && std::isfinite(gpuAt0) && gpuSlope < 0.0 && std::isfinite(gpuSlope))) {
        return hipErrorInvalidValue;
    }
    const Line gpuLine{gpuAt0, gpuSlope};

    const double rawAneSlope = (highPoint->aneNs - lowPoint->aneNs) / ds;
    const double rawAneAt0 = lowPoint->aneNs - rawAneSlope * lowPoint->share;
    const Line aneLine =
        (rawAneAt0 >= 0.0 && std::isfinite(rawAneAt0))
            ? Line{rawAneAt0, rawAneSlope}
            : Line{0.0, highPoint->aneNs / highPoint->share};
    if (!(aneLine.slope > 0.0 && std::isfinite(aneLine.slope) &&
          aneLine.at0 >= 0.0 && std::isfinite(aneLine.at0))) {
        return hipErrorInvalidValue;
    }

    // Weighted estimate of unified-memory bandwidth contention factor u in [0, 1].
    double uNum = 0.0;
    double uDen = 0.0;
    const AuroraAneCalibrationPoint* points[2] = {lowPoint, highPoint};
    for (const auto* pt : points) {
        if (pt->aneNs > 0.0 &&
            (pt->gpuNs > pt->aneNs || pt->combinedNs > pt->aneNs * (1.0 + kChunkNoise))) {
            const double uPt = std::clamp((pt->combinedNs - pt->gpuNs) / pt->aneNs, 0.0, 1.0);
            uNum += uPt * pt->aneNs;
            uDen += pt->aneNs;
        }
    }
    const double u = uDen > 0.0 ? std::clamp(uNum / uDen, 0.0, 1.0) : 0.0;

    // Minimize T(s) = max(A(s), G(s) + u * A(s)) over s in (0, 1).
    double bestShare = 0.0;
    double bestNs = std::numeric_limits<double>::infinity();
    for (size_t i = 1; i < kSearchSteps; ++i) {
        const double s = static_cast<double>(i) / static_cast<double>(kSearchSteps);
        const double t = evalModel(gpuLine, aneLine, u, s);
        if (isPositiveFinite(t) && t < bestNs) {
            bestNs = t;
            bestShare = s;
        }
    }
    // Check full ANE (s = 1.0) as well; prefer it only when strictly faster
    // beyond CHUNK_NOISE.
    const double fullAneNs = aneLine.eval(1.0);
    if (isPositiveFinite(fullAneNs) && fullAneNs < bestNs * (1.0 - kChunkNoise)) {
        bestNs = fullAneNs;
        bestShare = 1.0;
    }

    if (!isPositiveFinite(bestNs)) {
        out->contentionFactor = u;
        return hipSuccess;
    }

    const double predictedGain = gpuOnlyNs / bestNs;
    const bool useAne = bestNs <= (1.0 - minGain) * gpuOnlyNs;
    out->aneShare = useAne ? bestShare : 0.0;
    out->contentionFactor = u;
    out->predictedGain = predictedGain;
    out->useAne = useAne ? 1 : 0;
    return hipSuccess;
}

} // extern "C"
