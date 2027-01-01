// Run in separate processes with and without AURORA_HIP_DISABLE_COOPMAT=1.
// For interleaved measurements alternate --bench and flash_attn2_fp16.
// The input distribution, work count and synchronized timing match that example.
#include <aurora/flash_attn.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <thread>
#include <vector>

namespace {
#define CHECK(call) do { auto rc = (call); if (rc != hipSuccess) { \
    std::fprintf(stderr, "%s failed: %s\n", #call, hipGetErrorString(rc)); \
    std::exit(1); } } while (0)

struct EnvGuard {
    const char* name;
    bool had{};
    std::string prev;
    explicit EnvGuard(const char* n) : name(n) {
        if (const char* v = std::getenv(n)) {
            had = true;
            prev = v;
        }
    }
    void set(const char* v) const {
        if (v) setenv(name, v, 1);
        else unsetenv(name);
    }
    ~EnvGuard() { set(had ? prev.c_str() : nullptr); }
};

constexpr unsigned heads = 16, kvHeads = 4;
using Vector = std::vector<__half>;

struct Device {
    __half* ptr{};
    explicit Device(size_t count) { CHECK(hipMalloc(&ptr, count * sizeof(__half))); }
    ~Device() { CHECK(hipFree(ptr)); }
    Device(const Device&) = delete;
    Device& operator=(const Device&) = delete;
};

// Independent FP64 softmax over a full row. Convert once per head to avoid
// binary16 conversions inside the quadratic part of the reference.
double verify(unsigned batch, unsigned hCount, unsigned kvCount, unsigned nq, unsigned nk,
              unsigned d, bool causal, float scale, const Vector& q, const Vector& k,
              const Vector& v, const Vector& out, bool sample) {
    const unsigned qStride = nq * d, kStride = nk * d;
    const double factor = scale > 0 ? scale : 1.0 / std::sqrt(double(d));
    std::vector<double> errors(batch * hCount);
    std::atomic<unsigned> next{0};
    auto worker = [&] {
        std::vector<double> keys(kStride), values(kStride), scores(nk), query(d), sum(d);
        for (;;) {
            unsigned h = next++;
            if (h >= batch * hCount) break;
            unsigned base = h / (hCount / kvCount) * kStride;
            std::copy_n(k.begin() + base, kStride, keys.begin());
            std::copy_n(v.begin() + base, kStride, values.begin());
            for (unsigned r = 0; r < nq; ++r) {
                if (sample && r != 0 && r != 31 && r != 32 && r != nq/2 && r != nq-1) continue;
                unsigned count = causal ? std::min(nk, r + 1) : nk;
                unsigned offset = h * qStride + r * d;
                std::copy_n(q.begin() + offset, d, query.begin());
                for (unsigned j = 0; j < count; ++j) {
                    double partial[8]{};
                    for (unsigned x = 0; x < d; x += 8)
                        for (unsigned i = 0; i < 8; ++i)
                            partial[i] += query[x+i] * keys[j*d+x+i];
                    double dot = 0;
                    for (double p : partial) dot += p;
                    scores[j] = dot * factor;
                }
                double peak = count ? *std::max_element(scores.begin(), scores.begin() + count) : 0;
                double mass = 0;
                std::fill(sum.begin(), sum.end(), 0.0);
                for (unsigned j = 0; j < count; ++j) {
                    double w = std::exp(scores[j] - peak);
                    mass += w;
                    for (unsigned x = 0; x < d; ++x)
                        sum[x] += w * values[j*d+x];
                }
                for (unsigned x = 0; x < d; ++x) {
                    double expected = mass > 0 ? sum[x] / mass : 0.0, got = out[offset+x];
                    double error = std::abs(got - expected);
                    // FP16 rounding of unnormalized P precedes FP32 P*V.
                    // Cancellation in the numerator needs an absolute term.
                    if (!(error <= 6e-4 + 5e-4 * std::abs(expected))) {
                        std::fprintf(stderr, "B=%u H=%u KV=%u Q=%u K=%u D=%u causal=%d head=%u row=%u x=%u "
                                     "got %.9g expected %.12g\n",
                                     batch, hCount, kvCount, nq, nk, d, causal, h, r, x, got, expected);
                        std::exit(1);
                    }
                    errors[h] = std::max(errors[h], error);
                }
            }
        }
    };
    std::array<std::thread, 6> pool;
    for (auto& t : pool) t = std::thread(worker);
    for (auto& t : pool) t.join();
    return *std::max_element(errors.begin(), errors.end());
}

void run(unsigned batch, unsigned n, unsigned d, bool causal, bool bench, hipStream_t stream, unsigned off = 0) {
    Vector q(batch * heads * n * d), k(batch * kvHeads * n * d), v(k.size()), out(q.size());
    std::mt19937 rng(1234);
    std::uniform_real_distribution<float> random(-1.75f, 1.75f);
    for (auto* data : {&q, &k, &v})
        for (auto& x : *data) x = __float2half_rn(random(rng));
    const float scale = n == 137 ? 0.235f : n == 17 ? -1.0f : 0.0f;
    Device dq(q.size()+off), dk(k.size()+off), dv(v.size()+off), dest(out.size()+off);
    auto upload = [&](Device& device, const Vector& data) {
        CHECK(hipMemcpyAsync(device.ptr+off, data.data(), data.size()*sizeof(__half),
                             hipMemcpyHostToDevice, stream));
    };
    upload(dq, q);
    upload(dk, k);
    upload(dv, v);
    CHECK(hipMemsetAsync(dest.ptr, 0xff, (out.size()+off)*sizeof(__half), stream));
    auto launch = [&] {
        CHECK(auroraFlashAttentionFP16(dq.ptr+off, dk.ptr+off, dv.ptr+off, dest.ptr+off,
                                       batch, heads, kvHeads, n, d, scale, causal, stream));
    };
    double us = 0;
    if (!bench && n == 137) {
        hipGraph_t graph{};
        hipGraphExec_t exec{};
        CHECK(hipStreamBeginCapture(stream, hipStreamCaptureModeGlobal));
        launch();
        CHECK(hipStreamEndCapture(stream, &graph));
        CHECK(hipGraphInstantiate(&exec, graph));
        CHECK(hipGraphDestroy(graph));
        const int repeats = (d == 128 && causal) ? 5 : 2;
        Vector firstOut(out.size());
        for (int iter = 0; iter < repeats; ++iter) {
            CHECK(hipMemsetAsync(dest.ptr, 0xff, (out.size()+off)*sizeof(__half), stream));
            CHECK(hipGraphLaunch(exec, stream));
            CHECK(hipStreamSynchronize(stream));
            CHECK(hipMemcpy(out.data(), dest.ptr+off, out.size()*sizeof(__half),
                            hipMemcpyDeviceToHost));
            if (iter == 0) {
                firstOut = out;
            } else if (std::memcmp(firstOut.data(), out.data(), out.size()*sizeof(__half)) != 0) {
                std::fprintf(stderr, "Non-deterministic FA2 forward replay B=%u S=%u D=%u causal=%d iter=%d\n",
                             batch, n, d, causal, iter);
                std::exit(1);
            }
        }
        CHECK(hipGraphExecDestroy(exec));
    } else {
        launch();
        CHECK(hipStreamSynchronize(stream));
    }
    if (bench) {
        using Clock = std::chrono::steady_clock;
        auto start = Clock::now();
        do {
            launch();
            CHECK(hipStreamSynchronize(stream));
        } while (Clock::now() - start < std::chrono::milliseconds(50));
        std::array<double, 7> times;
        for (double& t : times) {
            start = Clock::now();
            launch();
            CHECK(hipStreamSynchronize(stream));
            t = std::chrono::duration<double, std::micro>(Clock::now() - start).count();
        }
        std::sort(times.begin(), times.end());
        us = times[3];
    }
    CHECK(hipMemcpy(out.data(), dest.ptr+off, out.size()*sizeof(__half), hipMemcpyDeviceToHost));
    double error = verify(batch, heads, kvHeads, n, n, d, causal, scale, q, k, v, out, bench);
    std::printf("B=%u H=%u KV=%u S=%u D=%u %s  %s max abs error %.6g", batch, heads, kvHeads,
                n, d, causal ? "causal" : "non-causal", bench ? "sampled" : "full", error);
    if (bench) {
        double pairs = causal ? double(n)*(n+1)/2 : double(n)*n;
        std::printf("  %.2f us  %.4f TFLOP/s", us, 4*d*heads*pairs / (us*1e6));
    }
    std::puts("");
    std::fflush(stdout);
}

void verifyFwdOptParity(hipStream_t stream) {
    EnvGuard guard("AURORA_HIP_FA2_FWD_OPT");
    struct Case {
        unsigned h, kv, nq, nk, d;
        bool causal;
        std::vector<const char*> modes;
    };
    const std::vector<Case> cases{
        {16, 4, 256, 256, 64, true, {"0", "16x32", "32x32", "64x64"}},
        {16, 4, 256, 96, 64, false, {"0", "32x32", "64x64"}},
        {16, 4, 80, 128, 128, true, {"0", "16x32", "64x32", "32x64"}},
        {16, 4, 256, 256, 128, true, {"0", "16x32", "64x32", "32x64"}},
        {16, 4, 256, 96, 128, false, {"0", "64x32", "32x64"}},
        {32, 8, 256, 256, 128, true, {"0", "64x32", "32x64"}},
        {32, 8, 512, 512, 128, false, {"0", "64x32", "32x64"}},
        {16, 4, 80, 128, 256, true, {"0", "16x32", "32x32"}},
        {32, 8, 256, 256, 256, true, {"0", "16x32", "32x32"}},
        {32, 8, 256, 256, 256, false, {"0", "16x32", "32x32"}},
    };
    for (const auto& c : cases) {
        Vector q(c.h * c.nq * c.d), k(c.kv * c.nk * c.d), v(k.size()), refOut(q.size()), out(q.size());
        std::mt19937 rng(4321 + c.d + c.nq);
        std::uniform_real_distribution<float> random(-1.5f, 1.5f);
        for (auto* data : {&q, &k, &v})
            for (auto& x : *data) x = __float2half_rn(random(rng));
        Device dq(q.size()), dk(k.size()), dv(v.size()), dest(out.size());
        CHECK(hipMemcpy(dq.ptr, q.data(), q.size() * sizeof(__half), hipMemcpyHostToDevice));
        CHECK(hipMemcpy(dk.ptr, k.data(), k.size() * sizeof(__half), hipMemcpyHostToDevice));
        CHECK(hipMemcpy(dv.ptr, v.data(), v.size() * sizeof(__half), hipMemcpyHostToDevice));
        double worst = 0;
        for (size_t mi = 0; mi < c.modes.size(); ++mi) {
            guard.set(c.modes[mi]);
            CHECK(hipMemsetAsync(dest.ptr, 0xff, out.size() * sizeof(__half), stream));
            CHECK(auroraFlashAttentionForward(dq.ptr, dk.ptr, dv.ptr, dest.ptr, nullptr,
                                              HIP_R_16F, 1, int(c.h), int(c.kv), int(c.nq),
                                              int(c.nk), int(c.d), 0.0f, c.causal, stream));
            CHECK(hipStreamSynchronize(stream));
            CHECK(hipMemcpy(out.data(), dest.ptr, out.size() * sizeof(__half), hipMemcpyDeviceToHost));
            worst = std::max(worst, verify(1, c.h, c.kv, c.nq, c.nk, c.d, c.causal, 0.0f,
                                           q, k, v, out, false));
            if (mi == 0) {
                refOut = out;
            } else {
                for (size_t i = 0; i < out.size(); ++i) {
                    double a = refOut[i], b = out[i];
                    double diff = std::abs(a - b);
                    if (!(diff <= 1e-3 + 1e-3 * std::abs(a))) {
                        std::fprintf(stderr, "FWD_OPT=%s mismatch vs 0 on H=%u KV=%u Q=%u K=%u D=%u causal=%d idx=%zu got %.9g ref %.9g\n",
                                     c.modes[mi], c.h, c.kv, c.nq, c.nk, c.d, c.causal, i, b, a);
                        std::exit(1);
                    }
                }
            }
        }
        std::printf("FWD_OPT parity H=%u KV=%u Q=%u K=%u D=%u %s  max abs error %.6g\n",
                    c.h, c.kv, c.nq, c.nk, c.d, c.causal ? "causal" : "non-causal", worst);
    }
}
} // namespace

int main(int argc, char** argv) {
    const bool bench = argc == 2 && !std::strcmp(argv[1], "--bench");
    if (argc > 1 && !bench) return 2;
    hipDeviceProp_t props{};
    CHECK(hipGetDeviceProperties(&props, 0));
    if (!props.hasHalf) return 77;
    const auto caps = aurora::coopMatrixCaps();
    if (std::getenv("AURORA_HIP_DISABLE_COOPMAT") && (caps.mask & ~aurora::SubgroupArithmetic)) {
        std::fprintf(stderr, "Cooperative matrices still enabled\n");
        return 1;
    }
    std::printf("%s coopMask=0x%x subgroup=%u shuffle=%d%s\n", props.name, caps.mask,
                caps.subgroupSize, props.hasShuffle, bench ? " median of 7 synchronized launches" : "");
    hipStream_t stream{};
    CHECK(hipStreamCreate(&stream));
    for (unsigned n : {1u, 17u, 64u, 80u, 137u, 256u, 512u, 513u, 1024u, 2048u})
        for (unsigned d : {64u, 128u})
            for (bool causal : {true, false})
                for (unsigned b : {1u, 2u}) {
                    if (bench && (b != 1 || n < 512 || n == 513)) continue;
                    run(b, n, d, causal, bench, stream);
                }
    if (!bench) {
        verifyFwdOptParity(stream);
        // A one-half offset requires the scalar descriptor path even on
        // devices with matrix support.
        run(2, 17, 128, true, false, stream, 1);
        Device buf(256);
        auto expectError = [&](int h, int kv, int d, int causal, __half* dst, hipError_t want) {
            auto rc = auroraFlashAttentionFP16(buf.ptr, buf.ptr, buf.ptr, dst,
                                                1, h, kv, 1, d, 0, causal, stream);
            if (rc != want) {
                std::fprintf(stderr, "Expected %s, got %s\n", hipGetErrorString(want),
                             hipGetErrorString(rc));
                std::exit(1);
            }
        };
        expectError(3, 2, 64, 0, buf.ptr + 192, hipErrorInvalidValue);
        expectError(1, 1, 32, 0, buf.ptr + 128, hipErrorInvalidValue);
        expectError(1, 1, 64, 2, buf.ptr + 128, hipErrorInvalidValue);
        expectError(1, 1, 64, 0, buf.ptr + 32, hipErrorInvalidValue);
        expectError(1, 1, 64, 0, buf.ptr + 193, hipErrorInvalidDevicePointer);
    }
    CHECK(hipStreamDestroy(stream));
    return 0;
}
