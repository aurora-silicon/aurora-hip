// Run once normally and once with AURORA_HIP_DISABLE_COOPMAT=1.
// --bench reports median synchronized forward and backward latency.
// --bench-ab alternates staged and default kernels for supported matrix types.
// --bench-packed-ab compares packed kernels with and without a sliding window.
// --bench-packed interleaves packed and padded forward + backward pairs.
#include <aurora/flash_attn.h>
#include <hip/hip_bfloat16.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <random>
#include <string>
#include <thread>
#include <type_traits>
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

template<class T> struct Tensor {
    std::vector<T> host;
    T* alloc{};
    T* ptr;
    Tensor(size_t n, int offset) : host(n) {
        CHECK(hipMalloc(&alloc, (n + offset) * sizeof(T)));
        ptr = alloc + offset;
    }
    Tensor(const Tensor&) = delete;
    Tensor& operator=(const Tensor&) = delete;
    ~Tensor() { CHECK(hipFree(alloc)); }
    void upload() {
        CHECK(hipMemcpy(ptr, host.data(), host.size()*sizeof(T), hipMemcpyHostToDevice));
    }
    void poison(hipStream_t stream) {
        CHECK(hipMemsetAsync(ptr, 0xff, host.size()*sizeof(T), stream));
    }
    void download(bool replay) {
        auto previous = replay ? host : std::vector<T>{};
        CHECK(hipMemcpy(host.data(), ptr, host.size()*sizeof(T), hipMemcpyDeviceToHost));
        if (replay && std::memcmp(previous.data(), host.data(), host.size()*sizeof(T))) {
            std::fprintf(stderr, "Non-deterministic graph replay\n");
            std::exit(1);
        }
    }
};

using Errors = std::array<double, 5>;
constexpr const char* names[] = {"O", "LSE", "dQ", "dK", "dV"};
void merge(Errors& dst, const Errors& src) {
    for (size_t i = 0; i < dst.size(); ++i) dst[i] = std::max(dst[i], src[i]);
}

struct Shape {
    int batch, heads, kv, nq, nk, d;
    bool causal;
    float scale;
};

struct Packing {
    std::vector<int32_t> q, k;
    int window = -1;
};

// One worker owns a complete KV head and all its query heads. Form D as
// sum(P*dP) in double, independent of the GPU's saved LSE and rounded O.
template<class T>
Errors verify(Shape s, const Tensor<T>& q, const Tensor<T>& k, const Tensor<T>& v,
              const Tensor<T>& out, const Tensor<float>& lse, const Tensor<T>& dout,
              const Tensor<T>& dq, const Tensor<T>& dk, const Tensor<T>& dv, const Packing* pack) {
    const int batch = s.batch, heads = s.heads, kv = s.kv, d = s.d;
    const bool causal = s.causal;
    const float scale = s.scale;
    const double factor = scale > 0 ? scale : 1.0/std::sqrt(double(d));
    const int group = heads / kv;
    std::vector<Errors> errors(batch * kv);
    auto worker = [&](int h) {
        const int b = h / kv;
        const int nq = pack ? pack->q[b+1] - pack->q[b] : s.nq;
        const int nk = pack ? pack->k[b+1] - pack->k[b] : s.nk;
        const int window = pack ? pack->window : -1;
        auto keyOffset = [&](int j) {
            return (pack ? (pack->k[b]+j)*kv + h%kv : h*nk+j) * d;
        };
        auto check = [&](int field, int index, double got, double expected) {
            const double diff = std::abs(got - expected);
            // Allow for rounding both the saved output and the matrix
            // operands. Cancellation in dP-D needs an absolute tolerance.
            constexpr bool bf = std::is_same_v<T, hip_bfloat16>;
            double tol = field == 1 ? 1e-5 : (bf ? 0.003 : 0.0004) +
                         (bf ? 0.009 : 0.0012) * std::abs(expected);
            // GQA sums independently rounded probabilities from all
            // query heads, most visibly for early causal dV rows.
            if (field == 4) tol += (bf ? 0.001 : 0.00025) * group;
            if (!(diff <= tol)) {
                std::fprintf(stderr, "%s H=%d KV=%d Q=%d K=%d D=%d causal=%d %s[%d] "
                             "got %.9g expected %.12g error %.6g\n", bf ? "BF16" : "FP16",
                             heads, kv, nq, nk, d, causal, names[field], index, got, expected, diff);
                std::exit(1);
            }
            errors[h][field] = std::max(errors[h][field], diff);
        };
        std::vector<double> key(nk*d), value(nk*d), gk(nk*d), gv(nk*d);
        for (int j = 0; j < nk; ++j) {
            std::copy_n(k.host.data()+keyOffset(j), d, key.data()+j*d);
            std::copy_n(v.host.data()+keyOffset(j), d, value.data()+j*d);
        }
        std::vector<double> query(d), go(d), p(nk), dp(nk), o(d), gq(d);
        for (int a = h*group; a < (h+1)*group; ++a) {
            for (int r = 0; r < nq; ++r) {
                int row = pack ? (pack->q[b]+r)*heads + a%heads : a*nq+r;
                int offset = row*d, end = causal ? std::min(nk, r+1) : nk;
                int begin = window < 0 ? 0 : std::max(0, r-window);
                if (window >= 0) end = std::min(end, r+window+1);
                std::copy_n(q.host.data()+offset, d, query.data());
                std::copy_n(dout.host.data()+offset, d, go.data());
                for (int j = begin; j < end; ++j) {
                    double score[8]{}, prod[8]{};
                    for (int c = 0; c < d; c += 8)
                        for (int i = 0; i < 8; ++i) {
                            score[i] += query[c+i]*key[j*d+c+i];
                            prod[i] += go[c+i]*value[j*d+c+i];
                        }
                    p[j] = dp[j] = 0;
                    for (int i = 0; i < 8; ++i) {
                        p[j] += score[i];
                        dp[j] += prod[i];
                    }
                    p[j] *= factor;
                }
                double peak = begin < end ? *std::max_element(p.begin()+begin, p.begin()+end) : 0;
                double mass = 0, delta = 0;
                for (int j = begin; j < end; ++j) {
                    p[j] = std::exp(p[j]-peak);
                    mass += p[j];
                    delta += p[j]*dp[j];
                }
                check(1, row, lse.host[row], mass ? peak+std::log(mass) : 0);
                if (mass) delta /= mass;
                std::fill(o.begin(), o.end(), 0);
                std::fill(gq.begin(), gq.end(), 0);
                for (int j = begin; j < end; ++j) {
                    double w = p[j]/mass, ds = factor*w*(dp[j]-delta);
                    for (int c = 0; c < d; ++c) {
                        o[c] += w*value[j*d+c];
                        gq[c] += ds*key[j*d+c];
                        gk[j*d+c] += ds*query[c];
                        gv[j*d+c] += w*go[c];
                    }
                }
                for (int c = 0; c < d; ++c) {
                    check(0, offset+c, out.host[offset+c], o[c]);
                    check(2, offset+c, dq.host[offset+c], gq[c]);
                }
            }
        }
        for (int i = 0; i < nk*d; ++i) {
            int pos = keyOffset(i/d) + i%d;
            check(3, pos, dk.host[pos], gk[i]);
            check(4, pos, dv.host[pos], gv[i]);
        }
    };
    std::vector<std::thread> pool;
    for (int i = 0; i < batch*kv; ++i) pool.emplace_back(worker, i);
    for (auto& thread : pool) thread.join();
    Errors result{};
    for (auto& e : errors) merge(result, e);
    return result;
}

template<class T>
Errors run(Shape s, hipStream_t stream, bool bench = false, int off = 0,
           const Packing* pack = nullptr, bool compare = false) {
    const int batch = s.batch, heads = s.heads, kv = s.kv, nq = s.nq, nk = s.nk, d = s.d;
    const bool causal = s.causal;
    const float scale = s.scale;
    constexpr bool bf = std::is_same_v<T, hip_bfloat16>;
    const auto dtype = bf ? HIP_R_16BF : HIP_R_16F;
    const int n = (pack && !bench ? pack->q.back() : batch*nq)*heads*d;
    const int m = (pack && !bench ? pack->k.back() : batch*nk)*kv*d;
    std::unique_ptr<Tensor<int32_t>> cq, ck;
    if (pack) {
        cq = std::make_unique<Tensor<int32_t>>(batch+1, 1);
        ck = std::make_unique<Tensor<int32_t>>(batch+1, 2);
        cq->host = pack->q;
        ck->host = pack->k;
        cq->upload();
        ck->upload();
    }
    Tensor<T> q(n,off), k(m,off), v(m,off), out(n,off), dout(n,off),
              dq(n,off), dk(m,off), dv(m,off);
    Tensor<float> lse(n/d, 1);
    std::mt19937 rng(1234);
    std::uniform_real_distribution<float> random(-1.0f, 1.0f);
    for (auto* input : {&q, &k, &v, &dout}) {
        for (auto& x : input->host) x = T(random(rng));
        input->upload();
    }
    bool packed = pack != nullptr;
    auto forward = [&](bool save = true) {
        auto* norm = save ? lse.ptr : nullptr;
        if (packed) {
            CHECK(auroraFlashAttentionVarlenForward(q.ptr, k.ptr, v.ptr, out.ptr, norm,
                  cq->ptr, ck->ptr, dtype, batch, heads, kv, nq, nk, d, scale, causal,
                  pack->window, stream));
            return;
        }
        CHECK(auroraFlashAttentionForward(q.ptr, k.ptr, v.ptr, out.ptr, norm, dtype,
                                          batch, heads, kv, nq, nk, d, scale, causal, stream));
    };
    auto backward = [&] {
        if (packed) {
            CHECK(auroraFlashAttentionVarlenBackward(q.ptr, k.ptr, v.ptr, out.ptr, dout.ptr,
                  lse.ptr, cq->ptr, ck->ptr, dq.ptr, dk.ptr, dv.ptr, dtype, batch, heads, kv,
                  nq, nk, d, scale, causal, pack->window, stream));
            return;
        }
        CHECK(auroraFlashAttentionBackward(q.ptr, k.ptr, v.ptr, out.ptr, dout.ptr, lse.ptr,
                                           dq.ptr, dk.ptr, dv.ptr, dtype, batch, heads, kv,
                                           nq, nk, d, scale, causal, stream));
    };
    if (compare) {
        // Keep input data and allocations fixed. Both paths get independent
        // warm-ups and use their own forward result for the backward pass.
        using Clock = std::chrono::steady_clock;
        constexpr int samples = 7;
        std::array<double, samples> times[2][2]{};
        for (int i = -2; i < samples; ++i) {
            for (int j = 0; j < 2; ++j) {
                int path = (i+j+2) % 2;
                if (setenv("AURORA_FA2_LEGACY_COOP", path ? "0" : "1", 1))
                    std::exit(1);
                auto start = Clock::now();
                forward();
                CHECK(hipStreamSynchronize(stream));
                auto mid = Clock::now();
                backward();
                CHECK(hipStreamSynchronize(stream));
                auto end = Clock::now();
                if (i >= 0) {
                    times[0][path][i] = std::chrono::duration<double, std::milli>(mid-start).count();
                    times[1][path][i] = std::chrono::duration<double, std::milli>(end-mid).count();
                }
            }
        }
        std::printf("%s B=%d H=%d KV=%d S=%d D=%d causal", bf ? "BF16" : "FP16",
                    batch, heads, kv, nq, d);
        if (pack) std::printf(" packed window=%d", pack->window);
        for (int op = 0; op < 2; ++op) {
            auto& pair = times[op];
            std::printf(" %s", op ? "bwd" : "fwd");
            for (auto& t : pair) {
                std::sort(t.begin(), t.end());
                std::printf(" %.3f [%.3f,%.3f]", t[samples/2], t.front(), t.back());
            }
            std::printf(" ms %.3fx", pair[0][samples/2]/pair[1][samples/2]);
        }
        std::puts("");
        return {};
    }
    if (bench && pack) {
        // Same allocations and synchronization. Alternate order each pair
        // so warm-up and clock drift do not systematically favor either path.
        using Clock = std::chrono::steady_clock;
        std::array<double, 11> paddedTimes{}, packedTimes{};
        for (int i = -4; i < 11; ++i) {
            for (int j = 0; j < 2; ++j) {
                packed = (i+j) % 2 != 0;
                auto start = Clock::now();
                forward();
                backward();
                CHECK(hipStreamSynchronize(stream));
                double ms = std::chrono::duration<double, std::milli>(Clock::now()-start).count();
                if (i >= 0) (packed ? packedTimes : paddedTimes)[i] = ms;
            }
        }
        std::sort(paddedTimes.begin(), paddedTimes.end());
        std::sort(packedTimes.begin(), packedTimes.end());
        std::printf("%s causal H=%d KV=%d D=%d padded 4x1024 %.3f ms packed "
                    "[64,128,256,1024] %.3f ms fwd+bwd %.2fx\n", bf ? "BF16" : "FP16",
                    heads, kv, d, paddedTimes[5], packedTimes[5], paddedTimes[5]/packedTimes[5]);
        return {};
    }
    if (bench) {
        auto measure = [&](auto launch, int work) {
            using Clock = std::chrono::steady_clock;
            std::array<double, 7> times;
            auto warm = Clock::now();
            do {
                launch();
                CHECK(hipStreamSynchronize(stream));
            } while (Clock::now() - warm < std::chrono::milliseconds(50));
            for (auto& ms : times) {
                auto start = Clock::now();
                launch();
                CHECK(hipStreamSynchronize(stream));
                ms = std::chrono::duration<double, std::milli>(Clock::now()-start).count();
            }
            std::sort(times.begin(), times.end());
            // Count only the unmasked pairs, including the causal diagonal.
            const double rows = std::min(nq, nk);
            const double pairs = causal ? rows*(rows+1)*0.5 + (nq-rows)*nk : double(nq)*nk;
            std::printf(" %.3f ms [%.3f,%.3f] %.3f TFLOP/s", times[3], times[0], times[6],
                        double(work)*batch*heads*pairs*d/(times[3]*1e9));
        };
        std::printf("%s B=%d H=%d KV=%d S=%d D=%d %s fwd", bf ? "BF16" : "FP16",
                    batch, heads, kv, nq, d, causal ? "causal" : "noncausal");
        measure(forward, 4);
        std::printf(" bwd");
        measure(backward, 10); // Conventional logical backward FLOPs, including one QK recompute.
        std::printf(" combined");
        measure([&] { forward(); backward(); }, 14);
        std::puts("");
        return {};
    }
    auto poison = [&] {
        for (auto* t : {&out, &dq, &dk, &dv}) t->poison(stream);
        lse.poison(stream);
    };
    auto download = [&](bool replay) {
        CHECK(hipStreamSynchronize(stream));
        for (auto* t : {&out, &dq, &dk, &dv}) t->download(replay);
        lse.download(replay);
    };
    poison();
    if (packed || nq == 137 || nq == 4096 || (nq == 96 && nk == 96 && causal)) {
        hipGraph_t graph{};
        hipGraphExec_t exec{};
        CHECK(hipStreamBeginCapture(stream, hipStreamCaptureModeGlobal));
        forward();
        backward();
        CHECK(hipStreamEndCapture(stream, &graph));
        // Even at S=4096 the only nodes are the forward and two
        // gradient dispatches. No scratch allocations or transfers.
        size_t count{};
        CHECK(hipGraphGetNodes(graph, nullptr, &count));
        if (count != 3) {
            std::fprintf(stderr, "Unexpected attention graph size %zu\n", count);
            std::exit(1);
        }
        hipGraphNode_t nodes[3];
        CHECK(hipGraphGetNodes(graph, nodes, &count));
        for (auto node : nodes) {
            hipGraphNodeType type{};
            CHECK(hipGraphNodeGetType(node, &type));
            if (type != hipGraphNodeTypeKernel) {
                std::fprintf(stderr, "Unexpected non-kernel attention graph node\n");
                std::exit(1);
            }
        }
        CHECK(hipGraphInstantiate(&exec, graph));
        CHECK(hipGraphDestroy(graph));
        CHECK(hipGraphLaunch(exec, stream));
        download(false);
        // Repeat graph replay 5 total iterations on D=128 (S=137 causal and
        // packed) to catch any M4 G16G non-determinism recurrence.
        const int extraReplays = ((d == 128 && nq == 137 && causal) || (packed && d == 128)) ? 4 : 1;
        for (int r = 0; r < extraReplays; ++r) {
            poison();
            CHECK(hipGraphLaunch(exec, stream));
            download(true);
        }
        CHECK(hipGraphExecDestroy(exec));
    } else {
        forward();
        backward();
        download(false);
    }
    if (nq == 17 || packed) {
        out.poison(stream);
        forward(false);
        CHECK(hipStreamSynchronize(stream));
        out.download(true);
    }
    return verify(s, q, k, v, out, lse, dout, dq, dk, dv, pack);
}

template<class T> void test(hipStream_t stream, bool bench) {
    if (bench) {
        for (int d : {128, 256})
            for (bool causal : {false,true})
                run<T>({2,16,4,1024,1024,d,causal,0}, stream, true);
        run<T>({2,32,8,2048,2048,128,true,0}, stream, true);
        for (int n : {4096,8192})
            run<T>({1,32,8,n,n,128,true,0}, stream, true);
        return;
    }
    Errors worst{};
    const std::vector<int32_t> offsets{0,17,530,530,659,1683};
    for (bool causal : {false,true}) {
        for (int d : {64,128,256}) {
            for (int window : {-1,32,64,128}) {
                const Packing pack{offsets, offsets, window};
                merge(worst, run<T>({5,2,1,1024,1024,d,causal,0}, stream, false, 0, &pack));
            }
        }
        // Separate prefixes, empty Q-only and KV-only sequences, multiple KV
        // heads, and fully masked query rows beyond the last available key.
        for (int window : {-1,0,13}) {
            const Packing pack{{0,0,33,120,137}, {0,37,37,56,123}, window};
            merge(worst, run<T>({4,4,2,87,67,128,causal,0}, stream, false, 8, &pack));
        }
    }
    for (int n : {137, 257, 512, 1024})
        for (int d : {64,128,256})
            for (bool causal : {false,true})
                for (int kv : {2,4})
                    merge(worst, run<T>({1,kv == 2 ? 8 : 4,kv,n,n,d,causal,
                                         n == 137 ? 1.25f/std::sqrt(float(d)) : 0}, stream));
    for (bool causal : {false,true}) {
        merge(worst, run<T>({2,8,2,17,37,128,causal,0}, stream));
        // Exactly one 16-column fragment remains in the last forward tile.
        merge(worst, run<T>({1,4,2,64,48,128,causal,0}, stream, false, 8));
        // Vector-aligned subviews, a partial final tile and unequal lengths.
        merge(worst, run<T>({2,8,2,137,51,256,causal,0}, stream, false, 8));
        merge(worst, run<T>({2,4,4,33,9,256,causal,0}, stream, false, 1));
    }
    merge(worst, run<T>({1,1,1,1,1,64,true,0}, stream));
    for (int d : {64,128,256}) {
        merge(worst, run<T>({1,1,1,4096,4096,d,d != 64,0}, stream));
        // An unaligned left edge and last fragment with a GQA head pair.
        const Packing pack{{0,4096}, {0,4095}, 127};
        merge(worst, run<T>({1,2,1,4096,4095,d,true,0}, stream, false, 0, &pack));
    }
    // M5 fwd_m5 coverage: D=64/128/256, GQA (H=16/KV=4 and H=32/KV=8),
    // non-multiple-of-64 S (80, 96), nq != nk (including nk % 64 == 32 tail),
    // and sliding window GQA.
    for (int d : {64, 128, 256}) {
        for (bool causal : {false, true}) {
            merge(worst, run<T>({1, 16, 4, 80, 80, d, causal, 0}, stream));
            merge(worst, run<T>({1, 16, 4, 256, 256, d, causal, 0}, stream));
            merge(worst, run<T>({1, 32, 8, 256, 256, d, causal, 0}, stream));
            merge(worst, run<T>({1, 16, 4, 256, 96, d, causal, 0}, stream));
            merge(worst, run<T>({1, 16, 4, 96, 256, d, causal, 0}, stream));
        }
    }
    merge(worst, run<T>({1, 32, 8, 512, 512, 128, true, 0}, stream));
    merge(worst, run<T>({2, 8, 2, 128, 128, 256, true, 0}, stream));
    {
        const Packing swaPack{{0, 64, 201, 337}, {0, 64, 201, 337}, 64};
        merge(worst, run<T>({3, 16, 4, 137, 137, 128, true, 0}, stream, false, 0, &swaPack));
    }
    // Exercise both BF16 GQA column splits with an odd group size, a
    // nonzero vector offset and graph replay across batch boundaries.
    if constexpr (std::is_same_v<T, hip_bfloat16>) {
        for (int d : {64, 128})
            merge(worst, run<T>({2, 12, 4, 96, 96, d, true, 0}, stream, false, 8));
    }
    // Explicit AURORA_HIP_FA2_FWD_OPT mode parity (0 vs 16x32 vs 64x32 vs 32x64 / 64x64 / 32x32).
    {
        EnvGuard guard("AURORA_HIP_FA2_FWD_OPT");
        for (const char* mode : {"0", "16x32", "64x32", "32x64"}) {
            guard.set(mode);
            for (bool causal : {false, true}) {
                merge(worst, run<T>({1, 16, 4, 256, 256, 128, causal, 0}, stream));
                merge(worst, run<T>({1, 16, 4, 80, 128, 128, causal, 0}, stream));
                merge(worst, run<T>({1, 16, 4, 256, 96, 128, causal, 0}, stream));
            }
        }
        for (const char* mode : {"0", "16x32", "32x32", "64x64"}) {
            guard.set(mode);
            merge(worst, run<T>({1, 16, 4, 256, 256, 64, true, 0}, stream));
            merge(worst, run<T>({1, 16, 4, 256, 96, 64, false, 0}, stream));
        }
        for (const char* mode : {"0", "16x32", "32x32"}) {
            guard.set(mode);
            merge(worst, run<T>({1, 16, 4, 256, 256, 256, true, 0}, stream));
            merge(worst, run<T>({1, 16, 4, 80, 128, 256, false, 0}, stream));
        }
    }
    std::printf("%s max abs error", std::is_same_v<T, hip_bfloat16> ? "BF16" : "FP16");
    for (size_t i = 0; i < worst.size(); ++i) std::printf(" %s=%.6g", names[i], worst[i]);
    std::puts("");
}

void checkEmpty(hipStream_t stream) {
    Tensor<int32_t> empty(2,0), one(2,0);
    one.host[1] = 1;
    one.upload();
    empty.upload();
    Tensor<__half> data(64,0), out(64,0), dq(64,0), dk(64,0), dv(64,0);
    Tensor<float> lse(1,0);
    data.upload();
    for (auto* t : {&out, &dq, &dk, &dv}) t->poison(stream);
    lse.poison(stream);
    CHECK(auroraFlashAttentionVarlenForward(data.ptr, nullptr, nullptr, out.ptr, lse.ptr,
          one.ptr, empty.ptr, HIP_R_16F, 1, 1, 1, 1, 0, 64, 0, 1, -1, stream));
    CHECK(auroraFlashAttentionVarlenBackward(data.ptr, nullptr, nullptr, out.ptr, data.ptr,
          lse.ptr, one.ptr, empty.ptr, dq.ptr, nullptr, nullptr, HIP_R_16F,
          1, 1, 1, 1, 0, 64, 0, 1, -1, stream));
    CHECK(auroraFlashAttentionVarlenBackward(nullptr, data.ptr, data.ptr, nullptr, nullptr,
          nullptr, empty.ptr, one.ptr, nullptr, dk.ptr, dv.ptr, HIP_R_16F,
          1, 1, 1, 0, 1, 64, 0, 0, 32, stream));
    CHECK(hipStreamSynchronize(stream));
    auto checkZero = [](auto& tensor) {
        tensor.download(false);
        for (auto x : tensor.host)
            if (float(x) != 0) {
                std::fprintf(stderr, "Expected zero for empty attention row\n");
                std::exit(1);
            }
    };
    checkZero(lse);
    for (auto* t : {&out, &dq, &dk, &dv}) checkZero(*t);
}

void checkInvalid(hipStream_t stream) {
    Tensor<__half> buf(8*64, 0);
    Tensor<float> lse(1, 0);
    auto* p = buf.ptr;
    Tensor<int32_t> cu(2,0);
    auto packed = [&](const int32_t* offsets, int maxQ, void* out) {
        return auroraFlashAttentionVarlenForward(p, p, p, out, nullptr, offsets, cu.ptr,
                    HIP_R_16F, 1, 1, 1, maxQ, 1, 64, 0, 1, -1, stream);
    };
    auto backward = [&](const float* norm, void* grad, void* value) {
        return auroraFlashAttentionBackward(p, p+64, p+128, p+192, p+256, norm,
                                            grad, p+384, value, HIP_R_16F,
                                            1, 1, 1, 1, 1, 64, 0, 0, stream);
    };
    if (packed(nullptr, 1, p+64) != hipErrorInvalidDevicePointer ||
        packed(cu.ptr+1, 1, p+64) != hipErrorInvalidDevicePointer ||
        packed(cu.ptr, -1, p+64) != hipErrorInvalidValue ||
        packed(cu.ptr, 1, p) != hipErrorInvalidValue ||
        backward(nullptr, p+320, p+448) != hipErrorInvalidDevicePointer ||
        backward(lse.ptr, p+320, p+449) != hipErrorInvalidDevicePointer ||
        backward(lse.ptr, p+255, p+448) != hipErrorInvalidValue ||
        backward(lse.ptr, p+320, p+447) != hipErrorInvalidValue ||
        auroraFlashAttentionForward(p, p, p, p+64, lse.ptr, HIP_R_32F,
                                    1, 1, 1, 1, 1, 64, 0, 0, stream) != hipErrorInvalidValue ||
        auroraFlashAttentionForward(p, p, p, p+64, reinterpret_cast<float*>(p+64),
                                    HIP_R_16F, 1, 1, 1, 1, 1, 64, 0, 0, stream) != hipErrorInvalidValue) {
        std::fprintf(stderr, "Unexpected attention argument validation result\n");
        std::exit(1);
    }
}
} // namespace

int main(int argc, char** argv) {
    const bool bench = argc == 2 && !std::strcmp(argv[1], "--bench");
    const bool packingBench = argc == 2 && !std::strcmp(argv[1], "--bench-packed");
    const bool comparePacked = argc == 2 && !std::strcmp(argv[1], "--bench-packed-ab");
    const bool compare = comparePacked || (argc == 2 && !std::strcmp(argv[1], "--bench-ab"));
    if (argc > 1 && !bench && !packingBench && !compare) return 2;
    hipDeviceProp_t props{};
    CHECK(hipGetDeviceProperties(&props, 0));
    if (!props.hasHalf) return 77;
    auto caps = aurora::coopMatrixCaps();
    std::printf("%s coopMask=0x%x subgroup=%u maxInvocations=%u\n", props.name,
                caps.mask, caps.subgroupSize, caps.maxInvocations);
    if (std::getenv("AURORA_HIP_DISABLE_COOPMAT") && (caps.mask & ~aurora::SubgroupArithmetic)) return 1;
    if (compare && (!props.hasShuffle || (caps.subgroupSize != 32 && caps.subgroupSize != 64) ||
        !(caps.mask & (aurora::CoopMatFP16_16x16x16_F32 | aurora::CoopMatBF16_16x16x16_F32))))
        return 77;
    hipStream_t stream{};
    CHECK(hipStreamCreate(&stream));
    if (compare) {
        std::puts("Legacy then default, median [min,max] of seven synchronized samples");
        auto sweep = [&](int n, const Packing* pack) {
            for (int d : {64,128,256}) {
                const Shape shape{1,32,8,n,n,d,true,0};
                if (caps.mask & aurora::CoopMatFP16_16x16x16_F32)
                    run<__half>(shape, stream, true, 0, pack, true);
                if (caps.mask & aurora::CoopMatBF16_16x16x16_F32)
                    run<hip_bfloat16>(shape, stream, true, 0, pack, true);
            }
        };
        if (comparePacked) {
            for (int window : {-1,128}) {
                const Packing pack{{0,4096}, {0,4096}, window};
                sweep(4096, &pack);
            }
        } else {
            for (int n : {1024,2048,4096,8192}) sweep(n, nullptr);
        }
    } else if (packingBench) {
        const std::vector<int32_t> offsets{0,64,192,448,1472};
        const Packing pack{offsets, offsets};
        const Shape shape{4,16,4,1024,1024,128,true,0};
        run<__half>(shape, stream, true, 0, &pack);
        run<hip_bfloat16>(shape, stream, true, 0, &pack);
    } else {
        if (!bench) {
            checkInvalid(stream);
            checkEmpty(stream);
        }
        test<__half>(stream, bench);
        test<hip_bfloat16>(stream, bench);
    }
    CHECK(hipStreamDestroy(stream));
}
