// SPDX-License-Identifier: MIT
// Verification suite for libaurora_gdn against FP64 CPU references:
//   - auroraGdnCausalConv1d: FP32/FP16/BF16, seqLen=1,5,37, kernelSize=1,4,
//     bias/no-bias, SiLU/no-SiLU, in-place stateIn==stateOut, chunked vs full
//   - auroraGdnGatedRmsNorm: FP32/FP16/BF16, dim=64,128,192, in-place out==x
//   - auroraGdnStep / auroraGdnPrefill: FP32/FP16/BF16, GQA (2->8 heads),
//     dk=dv=64 and dk=dv=128, l2NormQk=0/1, scale<=0 default, step==prefill
//   - auroraStateCodecEncode / Decode: bit-exact vs CPU encoder/decoder across
//     zeros, -0.0, subnormals, ties-to-even, near-max, normals, and Inf/NaN
//   - auroraLoraAdd: FP32/FP16/BF16 vs FP64, bit-exact per-row parity between
//     M=1 and M=17 with nonzero yColOffset & yStride > outDim, cached & explicit
//     scratch, and zero-B identity preservation
//   - Input validation tests across all 7 entry points
#include <algorithm>
#include <aurora/gdn.h>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <hip/hip_bfloat16.h>
#include <hip/hip_runtime.h>
#include <limits>
#include <random>
#include <type_traits>
#include <vector>

namespace {
using I = int64_t;
using BF = hip_bfloat16;
using F16 = _Float16;

hipStream_t gStream = nullptr;
size_t gChecks = 0;

#define OK(expr)                                                                                   \
    do {                                                                                           \
        auto rc_ = (expr);                                                                         \
        if (rc_ != hipSuccess) {                                                                   \
            std::fprintf(stderr, "HIP error at line %d: %s -> %s (%d)\n", __LINE__, #expr,         \
                         hipGetErrorString(rc_), int(rc_));                                        \
            std::exit(1);                                                                          \
        }                                                                                          \
    } while (0)

#define REQUIRE(expr)                                                                              \
    do {                                                                                           \
        if (!(expr)) {                                                                             \
            std::fprintf(stderr, "Assertion failed at line %d: %s\n", __LINE__, #expr);            \
            std::exit(1);                                                                          \
        }                                                                                          \
    } while (0)

template <class T> constexpr hipDataType kDtype = HIP_R_32F;
template <> constexpr hipDataType kDtype<F16> = HIP_R_16F;
template <> constexpr hipDataType kDtype<BF> = HIP_R_16BF;

template <class T> const char* dtypeName() {
    if constexpr (std::is_same_v<T, float>)
        return "FP32";
    else if constexpr (std::is_same_v<T, F16>)
        return "FP16";
    else
        return "BF16";
}

template <class T> double tolFor() {
    if constexpr (std::is_same_v<T, float>)
        return 1e-4;
    else if constexpr (std::is_same_v<T, F16>)
        return 5e-3;
    else
        return 4e-2;
}

template <class T> double relTolFor() {
    if constexpr (std::is_same_v<T, float>)
        return 1e-4;
    else if constexpr (std::is_same_v<T, F16>)
        return 5e-3;
    else
        return 3e-2;
}

uint32_t f32Bits(float v) {
    uint32_t u = 0;
    std::memcpy(&u, &v, sizeof(u));
    return u;
}

float bitsToF32(uint32_t u) {
    float v = 0.0f;
    std::memcpy(&v, &u, sizeof(v));
    return v;
}

template <class T> bool bitsEqual(T a, T b) {
    static_assert(sizeof(T) == 2 || sizeof(T) == 4);
    uint32_t ua = 0, ub = 0;
    std::memcpy(&ua, &a, sizeof(T));
    std::memcpy(&ub, &b, sizeof(T));
    return ua == ub;
}

uint16_t cpuBf16FromF32(float f) {
    uint32_t u = f32Bits(f);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u)
        return uint16_t((u >> 16) | 0x40u);
    uint32_t r = u + 0x7FFFu + ((u >> 16) & 1u);
    return uint16_t(r >> 16);
}

float cpuF32FromBf16(uint16_t b) {
    return bitsToF32(uint32_t(b) << 16);
}

double silu64(double x) {
    if (x >= 0.0)
        return x / (1.0 + std::exp(-x));
    double e = std::exp(x);
    return x * e / (1.0 + e);
}

template <class T> struct DevBuf {
    T* ptr = nullptr;
    size_t count = 0;
    explicit DevBuf(size_t n) : count(n) {
        if (n > 0)
            OK(hipMalloc(&ptr, n * sizeof(T)));
    }
    DevBuf(const DevBuf&) = delete;
    DevBuf& operator=(const DevBuf&) = delete;
    ~DevBuf() {
        if (ptr)
            OK(hipFree(ptr));
    }
    void upload(const std::vector<T>& h) {
        REQUIRE(h.size() == count);
        if (count > 0)
            OK(hipMemcpyAsync(ptr, h.data(), count * sizeof(T), hipMemcpyHostToDevice, gStream));
    }
    std::vector<T> download() const {
        std::vector<T> h(count);
        if (count > 0) {
            OK(hipMemcpyAsync(h.data(), ptr, count * sizeof(T), hipMemcpyDeviceToHost, gStream));
            OK(hipStreamSynchronize(gStream));
        }
        return h;
    }
};

template <class T>
void checkClose(const std::vector<T>& got, const std::vector<double>& ref, const char* label,
                double absTol = -1.0, double relTol = -1.0) {
    REQUIRE(got.size() == ref.size());
    if (absTol < 0.0)
        absTol = tolFor<T>();
    if (relTol < 0.0)
        relTol = relTolFor<T>();
    double maxAbs = 0.0;
    size_t bad = 0;
    for (size_t i = 0; i < got.size(); ++i) {
        double g = double(float(got[i]));
        double r = ref[i];
        double err = std::fabs(g - r);
        maxAbs = std::max(maxAbs, err);
        double limit = absTol + relTol * std::fabs(r);
        if (!std::isfinite(g) || err > limit) {
            if (bad < 5) {
                std::fprintf(stderr, "MISMATCH [%s %s] idx=%zu got=%g ref=%g err=%g limit=%g\n",
                             label, dtypeName<T>(), i, g, r, err, limit);
            }
            ++bad;
        }
    }
    if (bad > 0) {
        std::fprintf(stderr, "FAILED [%s %s]: %zu/%zu mismatched (maxAbs=%g)\n", label,
                     dtypeName<T>(), bad, got.size(), maxAbs);
        std::exit(1);
    }
    ++gChecks;
}

void checkCloseF32(const std::vector<float>& got, const std::vector<double>& ref, const char* label,
                   double absTol = 1e-4, double relTol = 1e-4) {
    checkClose<float>(got, ref, label, absTol, relTol);
}

template <class T>
void checkBitExact(const std::vector<T>& a, const std::vector<T>& b, const char* label) {
    REQUIRE(a.size() == b.size());
    for (size_t i = 0; i < a.size(); ++i) {
        if (!bitsEqual(a[i], b[i])) {
            std::fprintf(stderr, "BIT MISMATCH [%s %s] idx=%zu a=%g b=%g\n", label,
                         dtypeName<T>(), i, double(float(a[i])), double(float(b[i])));
            std::exit(1);
        }
    }
    ++gChecks;
}

// -----------------------------------------------------------------------------
// 1. Causal depthwise conv1d
// -----------------------------------------------------------------------------
void cpuCausalConv1d(const std::vector<double>& x, const std::vector<float>& w,
                     const std::vector<float>* bias, const std::vector<float>* stateIn,
                     std::vector<double>& stateOut, std::vector<double>& out, I seqLen, I channels,
                     int kernelSize, bool applySilu) {
    const int sLen = kernelSize - 1;
    out.assign(size_t(seqLen * channels), 0.0);
    stateOut.assign(size_t(sLen) * size_t(channels), 0.0);
    for (I c = 0; c < channels; ++c) {
        std::vector<double> win(size_t(sLen), 0.0);
        if (stateIn) {
            for (int tap = 0; tap < sLen; ++tap)
                win[size_t(tap)] = double((*stateIn)[size_t(tap * channels + c)]);
        }
        double b = bias ? double((*bias)[size_t(c)]) : 0.0;
        for (I t = 0; t < seqLen; ++t) {
            double xv = x[size_t(t * channels + c)];
            double acc = b;
            for (int tap = 0; tap < sLen; ++tap)
                acc += win[size_t(tap)] * double(w[size_t(c * kernelSize + tap)]);
            acc += xv * double(w[size_t(c * kernelSize + sLen)]);
            out[size_t(t * channels + c)] = applySilu ? silu64(acc) : acc;
            if (sLen > 0) {
                for (int tap = 0; tap + 1 < sLen; ++tap)
                    win[size_t(tap)] = win[size_t(tap + 1)];
                win[size_t(sLen - 1)] = xv;
            }
        }
        for (int tap = 0; tap < sLen; ++tap)
            stateOut[size_t(tap * channels + c)] = win[size_t(tap)];
    }
}

template <class T> void testCausalConv1d() {
    std::mt19937 rng(101u + uint32_t(kDtype<T>));
    std::normal_distribution<float> dist(0.0f, 0.7f);
    const I channels = 193; // odd, crosses 128-thread workgroup boundary

    for (int kernelSize : {1, 4}) {
        const int sLen = kernelSize - 1;
        std::vector<float> hW(size_t(channels * kernelSize));
        std::vector<float> hBias(static_cast<size_t>(channels));
        for (auto& v : hW)
            v = dist(rng);
        for (auto& v : hBias)
            v = dist(rng);
        DevBuf<float> dW(hW.size()), dBias(hBias.size());
        dW.upload(hW);
        dBias.upload(hBias);

        for (I seqLen : {I(1), I(5), I(37)}) {
            std::vector<T> hX(size_t(seqLen * channels));
            std::vector<double> hX64(hX.size());
            for (size_t i = 0; i < hX.size(); ++i) {
                hX[i] = T(dist(rng));
                hX64[i] = double(float(hX[i]));
            }
            std::vector<float> hStateIn(size_t(sLen) * size_t(channels));
            for (auto& v : hStateIn)
                v = dist(rng);

            DevBuf<T> dX(hX.size()), dOut(hX.size());
            dX.upload(hX);

            for (int useBias = 0; useBias <= 1; ++useBias) {
                for (int applySilu = 0; applySilu <= 1; ++applySilu) {
                    DevBuf<float> dState(hStateIn.size());
                    if (sLen > 0)
                        dState.upload(hStateIn);

                    std::vector<double> refOut, refState;
                    cpuCausalConv1d(hX64, hW, useBias ? &hBias : nullptr,
                                    sLen > 0 ? &hStateIn : nullptr, refState, refOut, seqLen,
                                    channels, kernelSize, applySilu != 0);

                    // Test in-place aliasing: stateOut == stateIn!
                    OK(auroraGdnCausalConv1d(
                        dX.ptr, dW.ptr, useBias ? dBias.ptr : nullptr,
                        sLen > 0 ? dState.ptr : nullptr, sLen > 0 ? dState.ptr : nullptr, dOut.ptr,
                        kDtype<T>, seqLen, channels, kernelSize, applySilu, gStream));

                    checkClose<T>(dOut.download(), refOut, "conv1d_inplace");
                    if (sLen > 0)
                        checkCloseF32(dState.download(), refState, "conv1d_state_inplace");
                }
            }
        }

        // Chunked prefill + 1-step decode must match single full-sequence conv.
        if (kernelSize == 4) {
            const I totalSeq = 37;
            const I split1 = 13;
            const I split2 = totalSeq - 1;
            std::vector<T> hX(size_t(totalSeq * channels));
            for (auto& v : hX)
                v = T(dist(rng));

            DevBuf<T> dX(hX.size()), dOutFull(hX.size()), dOutChunk(hX.size());
            DevBuf<float> dStateFull(size_t(sLen) * size_t(channels));
            DevBuf<float> dStateChunk(size_t(sLen) * size_t(channels));
            dX.upload(hX);

            OK(auroraGdnCausalConv1d(dX.ptr, dW.ptr, dBias.ptr, nullptr, dStateFull.ptr,
                                     dOutFull.ptr, kDtype<T>, totalSeq, channels, kernelSize, 1,
                                     gStream));

            // Chunk 1: [0, split1)
            OK(auroraGdnCausalConv1d(dX.ptr, dW.ptr, dBias.ptr, nullptr, dStateChunk.ptr,
                                     dOutChunk.ptr, kDtype<T>, split1, channels, kernelSize, 1,
                                     gStream));
            // Chunk 2: [split1, split2) with in-place rolling state
            OK(auroraGdnCausalConv1d(dX.ptr + split1 * channels, dW.ptr, dBias.ptr, dStateChunk.ptr,
                                     dStateChunk.ptr, dOutChunk.ptr + split1 * channels, kDtype<T>,
                                     split2 - split1, channels, kernelSize, 1, gStream));
            // Final 1-step decode: [split2, totalSeq)
            OK(auroraGdnCausalConv1d(dX.ptr + split2 * channels, dW.ptr, dBias.ptr, dStateChunk.ptr,
                                     dStateChunk.ptr, dOutChunk.ptr + split2 * channels, kDtype<T>,
                                     1, channels, kernelSize, 1, gStream));

            checkBitExact(dOutChunk.download(), dOutFull.download(), "conv1d_chunked_vs_full");
            checkBitExact(dStateChunk.download(), dStateFull.download(),
                          "conv1d_chunked_state_vs_full");
        }
    }
}

// -----------------------------------------------------------------------------
// 2. Gated RMSNorm
// -----------------------------------------------------------------------------
template <class T> void testGatedRmsNorm() {
    std::mt19937 rng(202u + uint32_t(kDtype<T>));
    std::normal_distribution<float> dist(0.0f, 1.0f);
    const I rows = 23;
    const float eps = 1e-6f;

    for (I dim : {I(64), I(128), I(192)}) {
        std::vector<T> hX(size_t(rows * dim)), hZ(size_t(rows * dim));
        std::vector<float> hW(static_cast<size_t>(dim));
        for (auto& v : hX)
            v = T(dist(rng));
        for (auto& v : hZ)
            v = T(dist(rng));
        for (auto& v : hW)
            v = dist(rng);

        std::vector<double> ref(hX.size());
        for (I r = 0; r < rows; ++r) {
            double ss = 0.0;
            for (I c = 0; c < dim; ++c) {
                double xv = double(float(hX[size_t(r * dim + c)]));
                ss += xv * xv;
            }
            double invRms = 1.0 / std::sqrt(ss / double(dim) + double(eps));
            for (I c = 0; c < dim; ++c) {
                double xv = double(float(hX[size_t(r * dim + c)]));
                double zv = double(float(hZ[size_t(r * dim + c)]));
                double wv = double(hW[size_t(c)]);
                ref[size_t(r * dim + c)] = xv * invRms * wv * silu64(zv);
            }
        }

        DevBuf<T> dX(hX.size()), dZ(hZ.size()), dOut(hX.size());
        DevBuf<float> dW(hW.size());
        dX.upload(hX);
        dZ.upload(hZ);
        dW.upload(hW);

        OK(auroraGdnGatedRmsNorm(dX.ptr, dZ.ptr, dW.ptr, dOut.ptr, kDtype<T>, rows, dim, eps,
                                 gStream));
        checkClose<T>(dOut.download(), ref, "gated_rmsnorm");

        // In-place out == x must be identical.
        OK(auroraGdnGatedRmsNorm(dX.ptr, dZ.ptr, dW.ptr, dX.ptr, kDtype<T>, rows, dim, eps,
                                 gStream));
        checkBitExact(dX.download(), dOut.download(), "gated_rmsnorm_inplace");
    }
}

// -----------------------------------------------------------------------------
// 3. Gated DeltaNet step vs prefill
// -----------------------------------------------------------------------------
void cpuGdnPrefill(const std::vector<double>& q, const std::vector<double>& k,
                   const std::vector<double>& v, const std::vector<float>& decay,
                   const std::vector<float>& beta, std::vector<double>& state,
                   std::vector<double>& out, I seqLen, int numKHeads, int numHeads, int dk, int dv,
                   float scale, int l2NormQk) {
    const double effScale = (scale <= 0.0f) ? (1.0 / std::sqrt(double(dk))) : double(scale);
    const int gqa = numHeads / numKHeads;
    out.assign(size_t(seqLen) * size_t(numHeads) * size_t(dv), 0.0);

    for (I t = 0; t < seqLen; ++t) {
        for (int h = 0; h < numHeads; ++h) {
            int hk = h / gqa;
            const size_t qBase = size_t((t * numKHeads + hk) * dk);
            const size_t kBase = size_t((t * numKHeads + hk) * dk);
            double invQ = effScale;
            double invK = 1.0;
            if (l2NormQk) {
                double sq = 0.0, sk = 0.0;
                for (int i = 0; i < dk; ++i) {
                    sq += q[qBase + size_t(i)] * q[qBase + size_t(i)];
                    sk += k[kBase + size_t(i)] * k[kBase + size_t(i)];
                }
                invQ = effScale / std::sqrt(sq + 1e-6);
                invK = 1.0 / std::sqrt(sk + 1e-6);
            }

            double dec = double(decay[size_t(t * numHeads + h)]);
            double bet = double(beta[size_t(t * numHeads + h)]);
            size_t sBase = size_t(h) * size_t(dk) * size_t(dv);
            size_t vBase = size_t(t * numHeads + h) * size_t(dv);

            for (int col = 0; col < dv; ++col) {
                double kvPred = 0.0;
                for (int i = 0; i < dk; ++i) {
                    double sv = state[sBase + size_t(i * dv + col)] * dec;
                    state[sBase + size_t(i * dv + col)] = sv;
                    kvPred += sv * (k[kBase + size_t(i)] * invK);
                }
                double delta = bet * (v[vBase + size_t(col)] - kvPred);
                double acc = 0.0;
                for (int i = 0; i < dk; ++i) {
                    double sv =
                        state[sBase + size_t(i * dv + col)] + (k[kBase + size_t(i)] * invK) * delta;
                    state[sBase + size_t(i * dv + col)] = sv;
                    acc += sv * (q[qBase + size_t(i)] * invQ);
                }
                out[vBase + size_t(col)] = acc;
            }
        }
    }
}

template <class T> void testGdnStepAndPrefill() {
    std::mt19937 rng(303u + uint32_t(kDtype<T>));
    std::normal_distribution<float> dist(0.0f, 0.5f);
    std::uniform_real_distribution<float> gateDist(0.1f, 0.95f);

    struct Case {
        I seqLen;
        int numKHeads, numHeads, dk, dv;
        float scale;
    };
    const Case cases[] = {
        {7, 2, 8, 64, 64, -1.0f},   // required GQA test, scale <= 0 default
        {5, 2, 8, 64, 64, 0.2f},    // explicit scale
        {4, 1, 2, 128, 128, -1.0f}, // Qwen4/lily head dim (streams state)
    };

    for (const auto& cs : cases) {
        const size_t qkCount = size_t(cs.seqLen) * size_t(cs.numKHeads) * size_t(cs.dk);
        const size_t voCount = size_t(cs.seqLen) * size_t(cs.numHeads) * size_t(cs.dv);
        const size_t gCount = size_t(cs.seqLen) * size_t(cs.numHeads);
        const size_t sCount = size_t(cs.numHeads) * size_t(cs.dk) * size_t(cs.dv);

        std::vector<T> hQ(qkCount), hK(qkCount), hV(voCount);
        std::vector<double> hQ64(qkCount), hK64(qkCount), hV64(voCount);
        for (size_t i = 0; i < qkCount; ++i) {
            hQ[i] = T(dist(rng));
            hK[i] = T(dist(rng));
            hQ64[i] = double(float(hQ[i]));
            hK64[i] = double(float(hK[i]));
        }
        for (size_t i = 0; i < voCount; ++i) {
            hV[i] = T(dist(rng));
            hV64[i] = double(float(hV[i]));
        }
        std::vector<float> hDecay(gCount), hBeta(gCount), hStateInit(sCount);
        for (auto& x : hDecay)
            x = gateDist(rng);
        for (auto& x : hBeta)
            x = gateDist(rng);
        for (auto& x : hStateInit)
            x = dist(rng);

        DevBuf<T> dQ(qkCount), dK(qkCount), dV(voCount), dOutPrefill(voCount), dOutStep(voCount);
        DevBuf<float> dDecay(gCount), dBeta(gCount), dStatePrefill(sCount), dStateStep(sCount);
        dQ.upload(hQ);
        dK.upload(hK);
        dV.upload(hV);
        dDecay.upload(hDecay);
        dBeta.upload(hBeta);

        for (int l2NormQk = 0; l2NormQk <= 1; ++l2NormQk) {
            std::vector<double> refState(sCount), refOut;
            for (size_t i = 0; i < sCount; ++i)
                refState[i] = double(hStateInit[i]);
            cpuGdnPrefill(hQ64, hK64, hV64, hDecay, hBeta, refState, refOut, cs.seqLen,
                          cs.numKHeads, cs.numHeads, cs.dk, cs.dv, cs.scale, l2NormQk);

            dStatePrefill.upload(hStateInit);
            dStateStep.upload(hStateInit);

            OK(auroraGdnPrefill(dQ.ptr, dK.ptr, dV.ptr, dDecay.ptr, dBeta.ptr, dStatePrefill.ptr,
                                dOutPrefill.ptr, kDtype<T>, cs.seqLen, cs.numKHeads, cs.numHeads,
                                cs.dk, cs.dv, cs.scale, l2NormQk, gStream));

            for (I t = 0; t < cs.seqLen; ++t) {
                OK(auroraGdnStep(dQ.ptr + t * cs.numKHeads * cs.dk,
                                 dK.ptr + t * cs.numKHeads * cs.dk,
                                 dV.ptr + t * cs.numHeads * cs.dv, dDecay.ptr + t * cs.numHeads,
                                 dBeta.ptr + t * cs.numHeads, dStateStep.ptr,
                                 dOutStep.ptr + t * cs.numHeads * cs.dv, kDtype<T>, cs.numKHeads,
                                 cs.numHeads, cs.dk, cs.dv, cs.scale, l2NormQk, gStream));
            }

            auto gotOutPrefill = dOutPrefill.download();
            auto gotOutStep = dOutStep.download();
            auto gotStatePrefill = dStatePrefill.download();
            auto gotStateStep = dStateStep.download();

            checkClose<T>(gotOutPrefill, refOut, "gdn_prefill_out");
            checkCloseF32(gotStatePrefill, refState, "gdn_prefill_state");
            checkClose<T>(gotOutStep, refOut, "gdn_step_out");
            checkCloseF32(gotStateStep, refState, "gdn_step_state");
            // Exact step == prefill agreement.
            checkBitExact(gotOutPrefill, gotOutStep, "gdn_prefill_eq_step_out");
            checkBitExact(gotStatePrefill, gotStateStep, "gdn_prefill_eq_step_state");
        }
    }
}

// -----------------------------------------------------------------------------
// 4. INT8 block-32 state codec (exact bit-level checks)
// -----------------------------------------------------------------------------
int8_t cpuNearestCode(float x, float scale) {
    float q = std::nearbyintf(x / scale); // FE_TONEAREST default = roundEven
    float rest = x - q * scale;
    float twice = 2.0f * std::fabs(rest);
    bool odd = (int(q) & 1) != 0;
    bool off = (twice > scale) || (twice == scale && odd);
    if (off) {
        if (rest > 0.0f)
            q += 1.0f;
        else if (rest < 0.0f)
            q -= 1.0f;
    }
    q = std::fmin(std::fmax(q, -127.0f), 127.0f);
    return int8_t(int(q));
}

void cpuStateCodecEncode(const std::vector<float>& src, std::vector<int8_t>& codes,
                         std::vector<uint16_t>& scales) {
    const size_t nBlocks = src.size() / 32;
    codes.assign(src.size(), 0);
    scales.assign(nBlocks, 0);
    for (size_t b = 0; b < nBlocks; ++b) {
        uint32_t amax = 0;
        for (size_t i = 0; i < 32; ++i)
            amax = std::max(amax, f32Bits(src[b * 32 + i]) & 0x7FFFFFFFu);
        uint16_t scaleBits =
            (amax < 0x7F800000u) ? cpuBf16FromF32(bitsToF32(amax) * (1.0f / 127.0f)) : 0x7FC0u;
        scales[b] = scaleBits;
        float wide = cpuF32FromBf16(scaleBits);
        bool valid = (amax < 0x7F800000u) && (wide > 0.0f);
        for (size_t i = 0; i < 32; ++i)
            codes[b * 32 + i] = valid ? cpuNearestCode(src[b * 32 + i], wide) : 0;
    }
}

void cpuStateCodecDecode(const std::vector<int8_t>& codes, const std::vector<uint16_t>& scales,
                         std::vector<float>& dst) {
    const size_t nBlocks = scales.size();
    dst.assign(nBlocks * 32, 0.0f);
    for (size_t b = 0; b < nBlocks; ++b) {
        uint16_t sb = scales[b];
        if ((sb & 0x7F80u) == 0x7F80u) {
            float qnan = bitsToF32(0x7FC00000u);
            for (size_t i = 0; i < 32; ++i)
                dst[b * 32 + i] = qnan;
        } else {
            float s = cpuF32FromBf16(sb);
            for (size_t i = 0; i < 32; ++i)
                dst[b * 32 + i] = float(codes[b * 32 + i]) * s;
        }
    }
}

void testStateCodec() {
    const I rows = 3;
    const I cols = 256; // 8 blocks/row = 24 blocks total
    std::vector<float> hSrc(size_t(rows * cols), 0.0f);
    std::mt19937 rng(404u);
    std::normal_distribution<float> dist(0.0f, 3.0f);

    // Block 0: all zeros with -0.0
    for (int i = 0; i < 32; ++i)
        hSrc[size_t(i)] = (i & 1) ? -0.0f : 0.0f;
    // Block 1: ultra-tiny subnormal where amax / 127 rounds to BF16 zero
    hSrc[32] = std::numeric_limits<float>::denorm_min();
    // Block 2: non-zero BF16 subnormal scale
    hSrc[64] = 1e-37f;
    hSrc[65] = -5e-38f;
    // Block 3: exact midpoint ties (scale = BF16(1.0) when amax = 127.0)
    hSrc[96] = 127.0f;
    for (int i = 1; i < 32; ++i)
        hSrc[96 + size_t(i)] = float(i - 16) + 0.5f;
    // Block 4: +Inf -> 0x7FC0 scale, zero codes, qNaN decode
    hSrc[128] = 1.0f;
    hSrc[129] = std::numeric_limits<float>::infinity();
    // Block 5: -Inf
    hSrc[160] = -std::numeric_limits<float>::infinity();
    // Block 6: quiet NaN
    hSrc[192] = bitsToF32(0x7FC01234u);
    // Block 7: signaling NaN
    hSrc[224] = bitsToF32(0x7F800001u);
    // Remaining blocks: random normals
    for (size_t i = 256; i < hSrc.size(); ++i)
        hSrc[i] = dist(rng);

    std::vector<int8_t> refCodes;
    std::vector<uint16_t> refScales;
    std::vector<float> refDst;
    cpuStateCodecEncode(hSrc, refCodes, refScales);
    cpuStateCodecDecode(refCodes, refScales, refDst);

    DevBuf<float> dSrc(hSrc.size()), dDst(hSrc.size());
    DevBuf<int8_t> dCodes(hSrc.size());
    DevBuf<uint16_t> dScales(refScales.size());
    dSrc.upload(hSrc);

    OK(auroraStateCodecEncode(dSrc.ptr, dCodes.ptr, dScales.ptr, rows, cols, gStream));
    OK(auroraStateCodecDecode(dCodes.ptr, dScales.ptr, dDst.ptr, rows, cols, gStream));

    auto gotCodes = dCodes.download();
    auto gotScales = dScales.download();
    auto gotDst = dDst.download();

    for (size_t i = 0; i < gotCodes.size(); ++i) {
        if (gotCodes[i] != refCodes[i]) {
            const size_t b = i / 32;
            std::fprintf(stderr,
                         "CODEC CODE MISMATCH idx=%zu (block=%zu lane=%zu) src=%g gotCode=%d "
                         "refCode=%d gotScale=0x%04x refScale=0x%04x\n",
                         i, b, i % 32, hSrc[i], int(gotCodes[i]), int(refCodes[i]),
                         unsigned(gotScales[b]), unsigned(refScales[b]));
            std::exit(1);
        }
    }
    REQUIRE(gotCodes == refCodes);
    REQUIRE(gotScales == refScales);
    for (size_t i = 0; i < gotDst.size(); ++i) {
        if (f32Bits(gotDst[i]) != f32Bits(refDst[i])) {
            std::fprintf(stderr, "CODEC BIT MISMATCH idx=%zu got=0x%08x ref=0x%08x\n", i,
                         f32Bits(gotDst[i]), f32Bits(refDst[i]));
            std::exit(1);
        }
    }
    // Spot-check NaN propagation on blocks 4..7
    for (size_t b = 4; b <= 7; ++b) {
        REQUIRE(gotScales[b] == 0x7FC0u);
        for (size_t i = 0; i < 32; ++i) {
            REQUIRE(gotCodes[b * 32 + i] == 0);
            REQUIRE(f32Bits(gotDst[b * 32 + i]) == 0x7FC00000u);
        }
    }
    ++gChecks;
}

// -----------------------------------------------------------------------------
// 5. Position-invariant LoRA side-branch
// -----------------------------------------------------------------------------
template <class T> void testLoraAdd() {
    std::mt19937 rng(505u + uint32_t(kDtype<T>));
    std::normal_distribution<float> dist(0.0f, 0.4f);

    const I m = 17;
    const I inDim = 131;  // odd inner dim
    const I outDim = 197; // odd output dim, crosses 128-thread WG boundary
    const I rank = 19;    // odd rank
    const I yColOffset = 37;
    const I yStride = yColOffset + outDim + 23;
    const float scale = 0.75f;

    std::vector<T> hX(size_t(m * inDim));
    std::vector<T> hA(size_t(rank * inDim));
    std::vector<T> hB(size_t(outDim * rank));
    std::vector<T> hYInit(size_t(m * yStride));
    for (auto& v : hX)
        v = T(dist(rng));
    for (auto& v : hA)
        v = T(dist(rng));
    for (auto& v : hB)
        v = T(dist(rng));
    for (auto& v : hYInit)
        v = T(dist(rng));

    // FP64 reference
    std::vector<double> refY(hYInit.size());
    for (size_t i = 0; i < hYInit.size(); ++i)
        refY[i] = double(float(hYInit[i]));
    for (I row = 0; row < m; ++row) {
        std::vector<double> h(size_t(rank), 0.0);
        for (I r = 0; r < rank; ++r) {
            double acc = 0.0;
            for (I k = 0; k < inDim; ++k)
                acc += double(float(hX[size_t(row * inDim + k)])) *
                       double(float(hA[size_t(r * inDim + k)]));
            h[size_t(r)] = acc;
        }
        for (I n = 0; n < outDim; ++n) {
            double acc = 0.0;
            for (I r = 0; r < rank; ++r)
                acc += h[size_t(r)] * double(float(hB[size_t(n * rank + r)]));
            refY[size_t(row * yStride + yColOffset + n)] += double(scale) * acc;
        }
    }

    DevBuf<T> dX(hX.size()), dA(hA.size()), dB(hB.size());
    DevBuf<T> dYBatched(hYInit.size()), dYExplicit(hYInit.size()), dYSingle(hYInit.size());
    DevBuf<float> dScratch(size_t(m * rank));
    dX.upload(hX);
    dA.upload(hA);
    dB.upload(hB);
    dYBatched.upload(hYInit);
    dYExplicit.upload(hYInit);
    dYSingle.upload(hYInit);

    // 1. Batched M=17 with internal cached scratch (scratch == nullptr).
    OK(auroraLoraAdd(dX.ptr, dA.ptr, dB.ptr, dYBatched.ptr, kDtype<T>, m, inDim, outDim, rank,
                     yStride, yColOffset, scale, nullptr, gStream));
    // 2. Batched M=17 with explicit scratch buffer.
    OK(auroraLoraAdd(dX.ptr, dA.ptr, dB.ptr, dYExplicit.ptr, kDtype<T>, m, inDim, outDim, rank,
                     yStride, yColOffset, scale, dScratch.ptr, gStream));
    // 3. Row-by-row M=1 single-row calls.
    for (I row = 0; row < m; ++row) {
        OK(auroraLoraAdd(dX.ptr + row * inDim, dA.ptr, dB.ptr, dYSingle.ptr + row * yStride,
                         kDtype<T>, 1, inDim, outDim, rank, yStride, yColOffset, scale, nullptr,
                         gStream));
    }

    auto gotBatched = dYBatched.download();
    auto gotExplicit = dYExplicit.download();
    auto gotSingle = dYSingle.download();

    checkClose<T>(gotBatched, refY, "lora_batched_vs_fp64");
    checkBitExact(gotBatched, gotExplicit, "lora_cached_vs_explicit_scratch");
    checkBitExact(gotBatched, gotSingle, "lora_M1_vs_M17_bit_exact");

    // 4. Verify columns outside [yColOffset, yColOffset + outDim) are untouched.
    for (I row = 0; row < m; ++row) {
        for (I col = 0; col < yStride; ++col) {
            if (col < yColOffset || col >= yColOffset + outDim) {
                size_t idx = size_t(row * yStride + col);
                REQUIRE(bitsEqual(gotBatched[idx], hYInit[idx]));
            }
        }
    }

    // 5. Verify zero-initialized B leaves Y bit-identical.
    std::vector<T> hBZero(hB.size(), T(0.0f));
    dB.upload(hBZero);
    dYBatched.upload(hYInit);
    OK(auroraLoraAdd(dX.ptr, dA.ptr, dB.ptr, dYBatched.ptr, kDtype<T>, m, inDim, outDim, rank,
                     yStride, yColOffset, scale, nullptr, gStream));
    checkBitExact(dYBatched.download(), hYInit, "lora_zero_b_identity");
}

// -----------------------------------------------------------------------------
// 5b. Concurrent two-stream auroraLoraAdd (per-stream scratch isolation)
// -----------------------------------------------------------------------------
void testLoraTwoStreamConcurrent() {
    std::mt19937 rng(707u);
    std::normal_distribution<float> dist(0.0f, 0.35f);

    const I m = 19;
    const I inDim = 128;
    const I outDim = 160;
    const I rank = 16;
    const float scale1 = 0.5f;
    const float scale2 = -0.25f;

    auto fill = [&](size_t n) {
        std::vector<float> v(n);
        for (auto& x : v)
            x = dist(rng);
        return v;
    };

    auto hX1 = fill(size_t(m * inDim));
    auto hA1 = fill(size_t(rank * inDim));
    auto hB1 = fill(size_t(outDim * rank));
    auto hY1Init = fill(size_t(m * outDim));

    auto hX2 = fill(size_t(m * inDim));
    auto hA2 = fill(size_t(rank * inDim));
    auto hB2 = fill(size_t(outDim * rank));
    auto hY2Init = fill(size_t(m * outDim));

    auto computeRef = [&](const std::vector<float>& x, const std::vector<float>& a,
                          const std::vector<float>& b, const std::vector<float>& yInit,
                          float scale) {
        std::vector<double> ref(yInit.size());
        for (size_t i = 0; i < yInit.size(); ++i)
            ref[i] = double(yInit[i]);
        for (I row = 0; row < m; ++row) {
            std::vector<double> h(size_t(rank), 0.0);
            for (I r = 0; r < rank; ++r) {
                double acc = 0.0;
                for (I k = 0; k < inDim; ++k)
                    acc += double(x[size_t(row * inDim + k)]) * double(a[size_t(r * inDim + k)]);
                h[size_t(r)] = acc;
            }
            for (I n = 0; n < outDim; ++n) {
                double acc = 0.0;
                for (I r = 0; r < rank; ++r)
                    acc += h[size_t(r)] * double(b[size_t(n * rank + r)]);
                ref[size_t(row * outDim + n)] += double(scale) * acc;
            }
        }
        return ref;
    };

    auto ref1 = computeRef(hX1, hA1, hB1, hY1Init, scale1);
    auto ref2 = computeRef(hX2, hA2, hB2, hY2Init, scale2);

    hipStream_t s1 = nullptr, s2 = nullptr;
    OK(hipStreamCreate(&s1));
    OK(hipStreamCreate(&s2));

    DevBuf<float> dX1(hX1.size()), dA1(hA1.size()), dB1(hB1.size()), dY1(hY1Init.size());
    DevBuf<float> dX2(hX2.size()), dA2(hA2.size()), dB2(hB2.size()), dY2(hY2Init.size());
    dX1.upload(hX1);
    dA1.upload(hA1);
    dB1.upload(hB1);
    dX2.upload(hX2);
    dA2.upload(hA2);
    dB2.upload(hB2);
    OK(hipStreamSynchronize(gStream));

    // Repeat back-to-back across both streams without syncing between launches.
    for (int iter = 0; iter < 8; ++iter) {
        OK(hipMemcpyAsync(dY1.ptr, hY1Init.data(), hY1Init.size() * sizeof(float),
                          hipMemcpyHostToDevice, s1));
        OK(hipMemcpyAsync(dY2.ptr, hY2Init.data(), hY2Init.size() * sizeof(float),
                          hipMemcpyHostToDevice, s2));
        OK(auroraLoraAdd(dX1.ptr, dA1.ptr, dB1.ptr, dY1.ptr, HIP_R_32F, m, inDim, outDim, rank,
                         outDim, 0, scale1, nullptr, s1));
        OK(auroraLoraAdd(dX2.ptr, dA2.ptr, dB2.ptr, dY2.ptr, HIP_R_32F, m, inDim, outDim, rank,
                         outDim, 0, scale2, nullptr, s2));
    }

    OK(hipStreamSynchronize(s1));
    OK(hipStreamSynchronize(s2));

    std::vector<float> got1(hY1Init.size()), got2(hY2Init.size());
    OK(hipMemcpy(got1.data(), dY1.ptr, got1.size() * sizeof(float), hipMemcpyDeviceToHost));
    OK(hipMemcpy(got2.data(), dY2.ptr, got2.size() * sizeof(float), hipMemcpyDeviceToHost));

    checkCloseF32(got1, ref1, "lora_two_stream_s1");
    checkCloseF32(got2, ref2, "lora_two_stream_s2");

    OK(hipStreamDestroy(s1));
    OK(hipStreamDestroy(s2));
}

// -----------------------------------------------------------------------------
// 5c. kernelSize == 1 causal conv1d with null AND dummy non-null state pointers
// -----------------------------------------------------------------------------
void testConv1dKernelSize1StatePointers() {
    std::mt19937 rng(808u);
    std::normal_distribution<float> dist(0.0f, 0.5f);
    const I seqLen = 5;
    const I channels = 32;
    std::vector<float> hX(static_cast<size_t>(seqLen * channels));
    std::vector<float> hW(static_cast<size_t>(channels));
    for (auto& v : hX)
        v = dist(rng);
    for (auto& v : hW)
        v = dist(rng);

    std::vector<double> ref(hX.size());
    for (I t = 0; t < seqLen; ++t) {
        for (I c = 0; c < channels; ++c) {
            ref[size_t(t * channels + c)] =
                double(hX[size_t(t * channels + c)]) * double(hW[size_t(c)]);
        }
    }

    DevBuf<float> dX(hX.size()), dW(hW.size()), dOutNull(hX.size()), dOutDummy(hX.size());
    dX.upload(hX);
    dW.upload(hW);

    // 1. Explicit null state pointers.
    OK(auroraGdnCausalConv1d(dX.ptr, dW.ptr, nullptr, nullptr, nullptr, dOutNull.ptr, HIP_R_32F,
                             seqLen, channels, 1, 0, gStream));
    // 2. Dummy non-null pointers (must be masked to nullptr before aurora::launch).
    auto* dummyState = reinterpret_cast<float*>(uintptr_t(0x1000));
    OK(auroraGdnCausalConv1d(dX.ptr, dW.ptr, nullptr, dummyState, dummyState, dOutDummy.ptr,
                             HIP_R_32F, seqLen, channels, 1, 0, gStream));

    auto gotNull = dOutNull.download();
    auto gotDummy = dOutDummy.download();
    checkCloseF32(gotNull, ref, "conv1d_k1_null_state");
    checkBitExact(gotNull, gotDummy, "conv1d_k1_dummy_state_eq_null");
}

// -----------------------------------------------------------------------------
// 6. Argument validation tests
// -----------------------------------------------------------------------------
void testValidation() {
    DevBuf<float> buf(256);
    DevBuf<int8_t> codes(256);
    DevBuf<uint16_t> scales(8);
    const hipDataType badDtype = hipDataType(999);

    REQUIRE(auroraGdnCausalConv1d(buf.ptr, buf.ptr, nullptr, nullptr, nullptr, buf.ptr, badDtype, 4,
                                  16, 4, 0, gStream) == hipErrorInvalidValue);
    REQUIRE(auroraGdnCausalConv1d(buf.ptr, buf.ptr, nullptr, nullptr, nullptr, buf.ptr, HIP_R_32F,
                                  4, 16, 0, 0, gStream) == hipErrorInvalidValue);
    REQUIRE(auroraGdnCausalConv1d(buf.ptr, buf.ptr, nullptr, nullptr, nullptr, buf.ptr, HIP_R_32F,
                                  4, 16, 17, 0, gStream) == hipErrorInvalidValue);
    REQUIRE(auroraGdnCausalConv1d(nullptr, buf.ptr, nullptr, nullptr, nullptr, buf.ptr, HIP_R_32F,
                                  4, 16, 4, 0, gStream) == hipErrorInvalidValue);
    // Partial state overlap rejected; exact aliasing allowed.
    REQUIRE(auroraGdnCausalConv1d(buf.ptr, buf.ptr, nullptr, buf.ptr, buf.ptr + 1, buf.ptr,
                                  HIP_R_32F, 4, 16, 4, 0, gStream) == hipErrorInvalidValue);

    REQUIRE(auroraGdnGatedRmsNorm(buf.ptr, buf.ptr, buf.ptr, buf.ptr, HIP_R_32F, 4, 16, -1.0f,
                                  gStream) == hipErrorInvalidValue);
    REQUIRE(auroraGdnGatedRmsNorm(buf.ptr, buf.ptr, buf.ptr, buf.ptr, badDtype, 4, 16, 1e-6f,
                                  gStream) == hipErrorInvalidValue);

    REQUIRE(auroraGdnStep(buf.ptr, buf.ptr, buf.ptr, buf.ptr, buf.ptr, buf.ptr, buf.ptr, HIP_R_32F,
                          3, 8, 64, 64, 0.0f, 1, gStream) == hipErrorInvalidValue);
    REQUIRE(auroraGdnPrefill(buf.ptr, buf.ptr, buf.ptr, buf.ptr, buf.ptr, buf.ptr, buf.ptr,
                             HIP_R_32F, 2, 0, 4, 64, 64, 0.0f, 0, gStream) == hipErrorInvalidValue);

    REQUIRE(auroraStateCodecEncode(buf.ptr, codes.ptr, scales.ptr, 2, 33, gStream) ==
            hipErrorInvalidValue);
    REQUIRE(auroraStateCodecDecode(codes.ptr, scales.ptr, buf.ptr, 2, 16, gStream) ==
            hipErrorInvalidValue);

    REQUIRE(auroraLoraAdd(buf.ptr, buf.ptr, buf.ptr, buf.ptr, HIP_R_32F, 2, 8, 8, 4, 10, 4, 1.0f,
                          nullptr, gStream) == hipErrorInvalidValue);
    REQUIRE(auroraLoraAdd(buf.ptr, buf.ptr, buf.ptr, buf.ptr, badDtype, 2, 8, 8, 4, 8, 0, 1.0f,
                          nullptr, gStream) == hipErrorInvalidValue);
    ++gChecks;
}

} // namespace

int main() {
    OK(hipInit(0));
    OK(hipStreamCreate(&gStream));

    testValidation();

    testCausalConv1d<float>();
    testCausalConv1d<F16>();
    testCausalConv1d<BF>();

    testGatedRmsNorm<float>();
    testGatedRmsNorm<F16>();
    testGatedRmsNorm<BF>();

    testGdnStepAndPrefill<float>();
    testGdnStepAndPrefill<F16>();
    testGdnStepAndPrefill<BF>();

    testStateCodec();

    testLoraAdd<float>();
    testLoraAdd<F16>();
    testLoraAdd<BF>();
    testLoraTwoStreamConcurrent();
    testConv1dKernelSize1StatePointers();

    OK(hipStreamSynchronize(gStream));
    OK(hipStreamDestroy(gStream));
    std::printf("libaurora_gdn: %zu checks passed\n", gChecks);
    return 0;
}
