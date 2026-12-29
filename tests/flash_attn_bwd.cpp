// Run once normally and once with AURORA_HIP_DISABLE_COOPMAT=1.
// --bench reports median synchronized forward and backward latency.
#include <aurora/flash_attn.h>
#include <hip/hip_bfloat16.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <thread>
#include <type_traits>
#include <vector>

namespace {
#define CHECK(call) do { auto rc = (call); if (rc != hipSuccess) { \
    std::fprintf(stderr, "%s failed: %s\n", #call, hipGetErrorString(rc)); \
    std::exit(1); } } while (0)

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

// One worker owns a complete KV head and all its query heads. Form D as
// sum(P*dP) in double, independent of the GPU's saved LSE and rounded O.
template<class T>
Errors verify(Shape s, const Tensor<T>& q, const Tensor<T>& k, const Tensor<T>& v,
              const Tensor<T>& out, const Tensor<float>& lse, const Tensor<T>& dout,
              const Tensor<T>& dq, const Tensor<T>& dk, const Tensor<T>& dv) {
    const int batch = s.batch, heads = s.heads, kv = s.kv, nq = s.nq, nk = s.nk, d = s.d;
    const bool causal = s.causal;
    const float scale = s.scale;
    const double factor = scale > 0 ? scale : 1.0/std::sqrt(double(d));
    const int group = heads / kv;
    std::vector<Errors> errors(batch * kv);
    auto worker = [&](int h) {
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
        const int base = h*nk*d;
        std::vector<double> key(nk*d), value(nk*d), gk(nk*d), gv(nk*d);
        std::copy_n(k.host.data()+base, nk*d, key.data());
        std::copy_n(v.host.data()+base, nk*d, value.data());
        std::vector<double> query(d), go(d), p(nk), dp(nk), o(d), gq(d);
        for (int a = h*group; a < (h+1)*group; ++a) {
            for (int r = 0; r < nq; ++r) {
                int row = a*nq+r, offset = row*d, end = causal ? std::min(nk, r+1) : nk;
                std::copy_n(q.host.data()+offset, d, query.data());
                std::copy_n(dout.host.data()+offset, d, go.data());
                for (int j = 0; j < end; ++j) {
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
                double peak = *std::max_element(p.begin(), p.begin()+end), mass = 0, delta = 0;
                for (int j = 0; j < end; ++j) {
                    p[j] = std::exp(p[j]-peak);
                    mass += p[j];
                    delta += p[j]*dp[j];
                }
                check(1, row, lse.host[row], peak+std::log(mass));
                delta /= mass;
                std::fill(o.begin(), o.end(), 0);
                std::fill(gq.begin(), gq.end(), 0);
                for (int j = 0; j < end; ++j) {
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
            check(3, base+i, dk.host[base+i], gk[i]);
            check(4, base+i, dv.host[base+i], gv[i]);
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
Errors run(Shape s, hipStream_t stream, bool bench = false, int off = 0) {
    const int batch = s.batch, heads = s.heads, kv = s.kv, nq = s.nq, nk = s.nk, d = s.d;
    const bool causal = s.causal;
    const float scale = s.scale;
    constexpr bool bf = std::is_same_v<T, hip_bfloat16>;
    const auto dtype = bf ? HIP_R_16BF : HIP_R_16F;
    const int n = batch*heads*nq*d, m = batch*kv*nk*d;
    Tensor<T> q(n,off), k(m,off), v(m,off), out(n,off), dout(n,off),
              dq(n,off), dk(m,off), dv(m,off);
    Tensor<float> lse(n/d, 1);
    std::mt19937 rng(1234);
    std::uniform_real_distribution<float> random(-1.0f, 1.0f);
    for (auto* input : {&q, &k, &v, &dout}) {
        for (auto& x : input->host) x = T(random(rng));
        input->upload();
    }
    auto forward = [&] {
        CHECK(auroraFlashAttentionForward(q.ptr, k.ptr, v.ptr, out.ptr, lse.ptr, dtype,
                                          batch, heads, kv, nq, nk, d, scale, causal, stream));
    };
    auto backward = [&] {
        CHECK(auroraFlashAttentionBackward(q.ptr, k.ptr, v.ptr, out.ptr, dout.ptr, lse.ptr,
                                           dq.ptr, dk.ptr, dv.ptr, dtype, batch, heads, kv,
                                           nq, nk, d, scale, causal, stream));
    };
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
    if (nq == 137 || nq == 4096) {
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
        poison();
        CHECK(hipGraphLaunch(exec, stream));
        download(true);
        CHECK(hipGraphExecDestroy(exec));
    } else {
        forward();
        backward();
        download(false);
    }
    if (nq == 17) {
        out.poison(stream);
        CHECK(auroraFlashAttentionForward(q.ptr, k.ptr, v.ptr, out.ptr, nullptr, dtype,
                                          batch, heads, kv, nq, nk, d, scale, causal, stream));
        CHECK(hipStreamSynchronize(stream));
        out.download(true);
    }
    return verify(s, q, k, v, out, lse, dout, dq, dk, dv);
}

template<class T> void test(hipStream_t stream, bool bench) {
    if (bench) {
        for (int d : {128, 256})
            for (bool causal : {false,true})
                run<T>({2,16,4,1024,1024,d,causal,0}, stream, true);
        run<T>({2,32,8,2048,2048,128,true,0}, stream, true);
        return;
    }
    Errors worst{};
    for (int n : {137, 257, 512, 1024})
        for (int d : {64,128,256})
            for (bool causal : {false,true})
                for (int kv : {2,4})
                    merge(worst, run<T>({1,kv == 2 ? 8 : 4,kv,n,n,d,causal,
                                         n == 137 ? 1.25f/std::sqrt(float(d)) : 0}, stream));
    for (bool causal : {false,true}) {
        merge(worst, run<T>({2,8,2,17,37,128,causal,0}, stream));
        // Vector-aligned subviews, a partial final tile and unequal lengths.
        merge(worst, run<T>({2,8,2,137,51,256,causal,0}, stream, false, 8));
        merge(worst, run<T>({2,4,4,33,9,256,causal,0}, stream, false, 1));
    }
    merge(worst, run<T>({1,1,1,1,1,64,true,0}, stream));
    merge(worst, run<T>({1,1,1,4096,4096,64,false,0}, stream));
    std::printf("%s max abs error", std::is_same_v<T, hip_bfloat16> ? "BF16" : "FP16");
    for (size_t i = 0; i < worst.size(); ++i) std::printf(" %s=%.6g", names[i], worst[i]);
    std::puts("");
}
void checkInvalid(hipStream_t stream) {
    Tensor<__half> buf(8*64, 0);
    Tensor<float> lse(1, 0);
    auto* p = buf.ptr;
    auto backward = [&](const float* norm, void* grad, void* value) {
        return auroraFlashAttentionBackward(p, p+64, p+128, p+192, p+256, norm,
                                            grad, p+384, value, HIP_R_16F,
                                            1, 1, 1, 1, 1, 64, 0, 0, stream);
    };
    if (backward(nullptr, p+320, p+448) != hipErrorInvalidDevicePointer ||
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
    if (argc > 1 && !bench) return 2;
    hipDeviceProp_t props{};
    CHECK(hipGetDeviceProperties(&props, 0));
    if (!props.hasHalf) return 77;
    auto caps = aurora::coopMatrixCaps();
    std::printf("%s coopMask=0x%x subgroup=%u maxInvocations=%u\n", props.name,
                caps.mask, caps.subgroupSize, caps.maxInvocations);
    if (std::getenv("AURORA_HIP_DISABLE_COOPMAT") && caps.mask) return 1;
    hipStream_t stream{};
    CHECK(hipStreamCreate(&stream));
    if (!bench) checkInvalid(stream);
    test<__half>(stream, bench);
    test<hip_bfloat16>(stream, bench);
    CHECK(hipStreamDestroy(stream));
}
