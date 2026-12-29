// SPDX-License-Identifier: MIT
// End-to-end FP64 reference on rounded inputs. Pass --bench for the full
// 2,048-token workload, with either the grouped or legacy GEMMs.
#include <algorithm>
#include <aurora/moe.h>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <hip/hip_bfloat16.h>
#include <numeric>
#include <vector>

namespace {
using BF = hip_bfloat16;
using Half = _Float16;
using V = std::vector<double>;
hipStream_t stream;
template <class T> constexpr hipDataType dtype = HIP_R_32F;
template <> constexpr hipDataType dtype<Half> = HIP_R_16F;
template <> constexpr hipDataType dtype<BF> = HIP_R_16BF;
template <class T> const char* name() {
    return dtype<T> == HIP_R_32F ? "fp32" : dtype<T> == HIP_R_16F ? "fp16" : "bf16";
}
#define REQUIRE(x)                                                                                 \
    do {                                                                                           \
        if (!(x)) {                                                                                \
            std::fprintf(stderr, "line %d failed: %s\n", __LINE__, #x);                            \
            std::exit(1);                                                                          \
        }                                                                                          \
    } while (0)
#define OK(x)                                                                                      \
    do {                                                                                           \
        auto err = (x);                                                                            \
        if (err) {                                                                                 \
            std::fprintf(stderr, "line %d: %s: %s\n", __LINE__, #x, hipGetErrorString(err));       \
            std::exit(1);                                                                          \
        }                                                                                          \
    } while (0)

template <class T> struct Buffer {
    T* p;
    size_t n;
    explicit Buffer(size_t count) : n(count) { OK(hipMalloc(&p, n * sizeof(T))); }
    Buffer(const Buffer&) = delete;
    ~Buffer() { OK(hipFree(p)); }
    void put(const std::vector<T>& a, size_t off = 0) {
        REQUIRE(off + a.size() <= n);
        OK(hipMemcpy(p + off, a.data(), a.size() * sizeof(T), hipMemcpyHostToDevice));
    }
    std::vector<T> get(size_t off = 0, size_t count = 0) const {
        if (!count)
            count = n;
        REQUIRE(off + count <= n);
        std::vector<T> a(count);
        OK(hipMemcpy(a.data(), p + off, count * sizeof(T), hipMemcpyDeviceToHost));
        return a;
    }
    void zero() { OK(hipMemset(p, 0, n * sizeof(T))); }
};

template <class T> std::vector<T> randomData(size_t n, uint32_t seed, float amplitude = 1) {
    std::vector<T> result(n);
    for (auto& x : result) {
        seed = 1664525u * seed + 1013904223u;
        x = T((float(seed >> 8) / 8388608.f - 1.f) * amplitude);
    }
    return result;
}

template <class T> double error(const std::vector<T>& actual, const V& ref, const char* what) {
    REQUIRE(actual.size() == ref.size());
    double diff = 0, norm = 0;
    for (size_t i = 0; i < ref.size(); ++i) {
        double delta = float(actual[i]) - ref[i];
        diff += delta * delta;
        norm += ref[i] * ref[i];
    }
    double rel = std::sqrt(diff / std::max(norm, 1e-30));
    double limit = dtype<T> == HIP_R_32F ? 5e-5 : dtype<T> == HIP_R_16F ? .004 : .03;
    if (!(rel <= limit))
        std::fprintf(stderr, "%s rel L2 %.9g (limit %.9g)\n", what, rel, limit);
    REQUIRE(rel <= limit);
    return rel;
}

// Sorted CPU reference, with independent softmax denominators for both modes.
struct Routing {
    std::vector<int> ids, counts, offsets, map, inv;
    V p, w;
    template <class T>
    Routing(const std::vector<T>& x, int rows, int e, int k, bool renorm)
        : ids(rows * k), counts(e), offsets(e + 1), map(rows * k), inv(rows * k), p(rows * e),
          w(rows * k) {
        std::vector<int> order(e);
        for (int r = 0; r < rows; r++) {
            std::iota(order.begin(), order.end(), 0);
            std::stable_sort(order.begin(), order.end(), [&](int a, int b) {
                return float(x[r * e + a]) > float(x[r * e + b]);
            });
            double z = 0;
            for (int j = 0; j < e; j++) {
                int a = r * e + order[j];
                p[a] = std::exp(double(float(x[a])) - float(x[r * e + order[0]]));
                if (!renorm || j < k)
                    z += p[a];
                else
                    p[a] = 0;
            }
            for (int j = 0; j < e; j++)
                p[r * e + j] /= z;
            for (int j = 0; j < k; j++) {
                ids[r * k + j] = order[j];
                counts[order[j]]++;
                w[r * k + j] = p[r * e + order[j]];
            }
        }
        std::partial_sum(counts.begin(), counts.end(), offsets.begin() + 1);
        auto next = offsets;
        for (int s = 0; s < rows * k; s++)
            map[inv[s] = next[ids[s]]++] = s;
    }
    V backward(const V& dw, int k) const {
        V dx(p.size());
        int e = counts.size();
        for (int r = 0; r < int(p.size()) / e; r++) {
            double dot = 0;
            for (int j = r * k; j < (r + 1) * k; j++)
                dot += w[j] * dw[j];
            for (int j = 0; j < e; j++)
                dx[r * e + j] = -dot * p[r * e + j];
            for (int j = r * k; j < (r + 1) * k; j++)
                dx[r * e + ids[j]] += w[j] * dw[j];
        }
        return dx;
    }
};

void edges() {
    constexpr int r = 37, e = 256, k = 16, d = 13, s = r * k;
    Buffer<int> ids(s), counts(e), offsets(e + 1), map(s), inv(s);
    Buffer<float> logits(r * e), dw(s), w(s), dx(r * e), x(r * d), a(s * d), y(r * d);
    auto l = randomData<float>(r * e, 8), g = randomData<float>(s, 19),
         h = randomData<float>(r * d, 18);
    std::fill_n(l.begin(), e, 1.f);
    logits.put(l);
    dw.put(g);
    x.put(h);
    for (int renorm : {0, 1}) {
        Routing ref(l, r, e, k, renorm);
        OK(auroraMoeTopkSoftmaxForward(logits.p, ids.p, w.p, HIP_R_32F, r, e, k, renorm, stream));
        OK(auroraMoeTopkSoftmaxBackward(dw.p, logits.p, ids.p, w.p, dx.p, HIP_R_32F, r, e, k,
                                        renorm, stream));
        OK(auroraMoeCountAndSort(ids.p, counts.p, offsets.p, map.p, inv.p, r, k, e, stream));
        OK(auroraMoePermute(x.p, map.p, a.p, HIP_R_32F, r, k, d, stream));
        OK(auroraMoeUnpermuteWeighted(a.p, inv.p, w.p, y.p, HIP_R_32F, r, k, d, stream));
        OK(hipStreamSynchronize(stream));
        REQUIRE(ids.get() == ref.ids && counts.get() == ref.counts && offsets.get() == ref.offsets);
        REQUIRE(map.get() == ref.map && inv.get() == ref.inv);
        error(w.get(), ref.w, "router");
        error(dx.get(), ref.backward(V(g.begin(), g.end()), k), "router grad");
        V out(r * d);
        for (int i = 0; i < r * d; i++)
            for (int j = 0; j < k; j++)
                out[i] += h[i] * ref.w[(i / d) * k + j];
        error(y.get(), out, "unaligned rows");
    }
    OK(auroraMoeCountAndSort(nullptr, counts.p, offsets.p, nullptr, nullptr, 0, k, e, stream));
    OK(hipStreamSynchronize(stream));
    REQUIRE(offsets.get() == std::vector<int>(e + 1));
    REQUIRE(auroraMoeCountAndSort(ids.p, counts.p, offsets.p, map.p, inv.p, INT32_MAX, 2, e,
                                  stream) == hipErrorInvalidValue);
    OK(auroraMoeTopkSoftmaxForward(logits.p, ids.p, w.p, HIP_R_32F, 1, 2, 1, 1, stream));
    OK(auroraMoeTopkSoftmaxBackward(dw.p, logits.p, ids.p, w.p, dx.p, HIP_R_32F, 1, 2, 1, 1,
                                    stream));
    OK(hipStreamSynchronize(stream));
    REQUIRE(ids.get(0, 1)[0] == 0 && w.get(0, 1)[0] == 1.f);
    REQUIRE(dx.get(0, 2) == std::vector<float>(2));
    int off[] = {0, 1, 1, 3};
    x.put({1, 2, 3, 4, 5, 6});
    y.put({2, 4, 6});
    a.put({1, 2, 3, 4, 5, 6});
    OK(auroraMoeGroupedGemm(y.p, x.p, a.p, off, HIP_R_32F, 3, 2, 1, AURORA_MOE_BWD_W, 2, .5f,
                            stream));
    OK(hipStreamSynchronize(stream));
    error(a.get(0, 6), {4.5, 9, 1.5, 2, 86.5, 107}, "scaled dW");
}

// Capture each product once, then change the routing without recapturing.
// The two partitions move both empty planes and partial output fragments.
template <class T> void grouped(int k, int n, int pad) {
    constexpr int experts = 8, rows = 294;
    auto x = randomData<T>(rows * k, 32), dy = randomData<T>(rows * n, 33);
    auto w = randomData<T>(experts * n * k, 34);
    Buffer<T> X(x.size() + pad), DY(dy.size() + pad), W(w.size() + pad);
    X.put(x, pad);
    DY.put(dy, pad);
    W.put(w, pad);
    Buffer<int> offsets(experts + 2);
    const char* toggle = std::getenv("AURORA_MOE_GROUPED_COOP");
    const bool capture = !toggle || std::strcmp(toggle, "0");
    for (int mode : {AURORA_MOE_FWD, AURORA_MOE_BWD_X, AURORA_MOE_BWD_W}) {
        const bool fwd = mode == AURORA_MOE_FWD, dw = mode == AURORA_MOE_BWD_W;
        const int size = dw ? experts * n * k : rows * (fwd ? n : k);
        Buffer<T> out(size + pad + 1);
        auto initial = randomData<T>(out.n, 35);
        auto run = [&] {
            OK(auroraMoeGroupedGemm((fwd ? X.p : DY.p) + pad, (dw ? X.p : W.p) + pad,
                                     out.p + pad, offsets.p + 1, dtype<T>, experts, k, n, mode,
                                     .75f, -.25f, stream));
        };
        hipGraph_t graph{};
        hipGraphExec_t exec{};
        if (capture) {
            OK(hipStreamBeginCapture(stream, hipStreamCaptureModeRelaxed));
            run();
            OK(hipStreamEndCapture(stream, &graph));
            size_t nodes = 0;
            OK(hipGraphGetNodes(graph, nullptr, &nodes));
            REQUIRE(nodes == 1);
            OK(hipGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
        }
        double worst = 0;
        for (std::vector<int> off : {std::vector<int>{0, 1, 1, 8, 21, 38, 165, 294, 294},
                                     std::vector<int>{0, 0, 129, 146, 159, 166, 167, 167, 294}}) {
            offsets.put(off, 1);
            V expected(initial.size());
            for (int i = 0; i < int(initial.size()); ++i)
                expected[i] = float(initial[i]) * (i >= pad && i < size + pad ? -.25 : 1.);
            for (int e = 0; e < experts; ++e)
                for (int m = off[e]; m < off[e + 1]; ++m)
                    for (int j = 0; j < n; ++j)
                        for (int i = 0; i < k; ++i) {
                            int xi = m * k + i, yi = m * n + j, wi = (e * n + j) * k + i;
                            double a = fwd ? float(x[xi]) : float(dy[yi]);
                            double b = dw ? float(x[xi]) : float(w[wi]);
                            expected[pad + (dw ? wi : fwd ? yi : xi)] += .75 * a * b;
                        }
            auto replay = [&] {
                out.put(initial);
                if (capture) {
                    OK(hipGraphLaunch(exec, stream));
                } else {
                    run();
                }
                OK(hipStreamSynchronize(stream));
                return out.get();
            };
            auto result = replay();
            worst = std::max(worst, error(result, expected, "grouped"));
            REQUIRE(result.back() == initial.back() && (!pad || result.front() == initial.front()));
            REQUIRE(!std::memcmp(result.data(), replay().data(), out.n * sizeof(T)));
            if (dw)
                for (int e = 0; e < experts; ++e)
                    if (off[e] == off[e + 1])
                        for (int i = pad + e * n * k; i < pad + (e + 1) * n * k; ++i)
                            REQUIRE(result[i] == T(-.25f * float(initial[i])));
        }
        if (capture) {
            OK(hipGraphExecDestroy(exec));
            OK(hipGraphDestroy(graph));
        }
        std::printf("%s grouped K=%d N=%d mode=%d rel L2 %.3g\n", name<T>(), k, n, mode, worst);
    }
}

template <class F> double timeMs(F run, int repeats) {
    run();
    OK(hipStreamSynchronize(stream));
    auto start = std::chrono::steady_clock::now();
    for (int i = 0; i < repeats; i++)
        run();
    OK(hipStreamSynchronize(stream));
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start)
               .count() /
           repeats;
}

template <class T>
void layer(int rows, int e, int k, int d, int ff, int renorm, bool bench = false) {
    const int s = rows * k, plane = d * ff, size = e * plane;
    const auto type = dtype<T>;
    Buffer<int> ids(s), counts(e), offsets(e + 1), map(s), inv(s);
    Buffer<float> weights(s), dw(s), ones(s);
    Buffer<T> logits(rows * e), dl(rows * e), x(rows * d), dy(rows * d), y(rows * d), dx(rows * d);
    Buffer<T> xp(s * d), yp(s * d), dyp(s * d), dxp(s * d);
    Buffer<T> gate(s * ff), up(s * ff), act(s * ff), dg(s * ff), du(s * ff), da(s * ff);
    Buffer<T> wg(size), wu(size), wd(size), dwg(size), dwu(size), dwd(size);
    auto l = randomData<T>(rows * e, 1, 2), h = randomData<T>(rows * d, 2),
         gy = randomData<T>(rows * d, 3);
    if (!bench) {
        // Concentrate work in non-adjacent experts. Exercise both repeated
        // routes and long empty spans without shrinking the weight tensors.
        for (int i = 0; i < rows * e; i++)
            if ((i % e) * 17 % e >= k + 3)
                l[i] = T(-3.f);
    }
    Routing ref(l, rows, e, k, renorm);
    logits.put(l);
    x.put(h);
    dy.put(gy);
    ones.put(std::vector<float>(s, 1.f));
    auto matrix = [&](int expert, int j) {
        return randomData<T>(plane, 1234 + expert * 3 + j,
                             1.5f / std::sqrt(float(j == 2 ? ff : d)));
    };
    for (int a = 0; a < e; ++a) {
        if (!ref.counts[a])
            continue;
        wg.put(matrix(a, 0), a * plane);
        wu.put(matrix(a, 1), a * plane);
        wd.put(matrix(a, 2), a * plane);
    }
    if (!bench) {
        for (T* ptr : {dwg.p, dwu.p, dwd.p})
            OK(hipMemset(ptr, 0xff, size * sizeof(T)));
    }
    auto gemm = [&](int mode, T* a, T* b, T* c, int K, int N, float beta = 0) {
        OK(auroraMoeGroupedGemm(a, b, c, offsets.p, type, e, K, N, mode, 1, beta, stream));
    };
    auto forward = [&] {
        OK(auroraMoeTopkSoftmaxForward(logits.p, ids.p, weights.p, type, rows, e, k, renorm,
                                       stream));
        OK(auroraMoeCountAndSort(ids.p, counts.p, offsets.p, map.p, inv.p, rows, k, e, stream));
        OK(auroraMoePermute(x.p, map.p, xp.p, type, rows, k, d, stream));
        gemm(AURORA_MOE_FWD, xp.p, wg.p, gate.p, d, ff);
        gemm(AURORA_MOE_FWD, xp.p, wu.p, up.p, d, ff);
        OK(auroraSwigluForward(gate.p, up.p, act.p, type, s * ff, stream));
        gemm(AURORA_MOE_FWD, act.p, wd.p, yp.p, ff, d);
        OK(auroraMoeUnpermuteWeighted(yp.p, inv.p, weights.p, y.p, type, rows, k, d, stream));
    };
    auto backward = [&] {
        OK(auroraMoeUnpermuteBackward(dy.p, yp.p, inv.p, weights.p, dyp.p, dw.p, type, rows, k, d,
                                      stream));
        OK(auroraMoeTopkSoftmaxBackward(dw.p, logits.p, ids.p, weights.p, dl.p, type, rows, e, k,
                                        renorm, stream));
        gemm(AURORA_MOE_BWD_W, dyp.p, act.p, dwd.p, ff, d);
        gemm(AURORA_MOE_BWD_X, dyp.p, wd.p, da.p, ff, d);
        OK(auroraSwigluBackward(da.p, gate.p, up.p, dg.p, du.p, type, s * ff, stream));
        gemm(AURORA_MOE_BWD_W, dg.p, xp.p, dwg.p, d, ff);
        gemm(AURORA_MOE_BWD_W, du.p, xp.p, dwu.p, d, ff);
        gemm(AURORA_MOE_BWD_X, dg.p, wg.p, dxp.p, d, ff);
        gemm(AURORA_MOE_BWD_X, du.p, wu.p, dxp.p, d, ff, 1);
        OK(auroraMoeUnpermuteWeighted(dxp.p, inv.p, ones.p, dx.p, type, rows, k, d, stream));
    };
    if (bench) {
        double f = timeMs(forward, 3), b = timeMs(backward, 3);
        double total = timeMs(
            [&] {
                forward();
                backward();
            },
            3);
        REQUIRE(map.get() == ref.map && inv.get() == ref.inv);
        for (auto* buf : {&y, &dx, &dl})
            for (T value : buf->get())
                REQUIRE(std::isfinite(float(value)));
        double flops = 6. * s * d * ff;
        std::printf("Qwen %s T=%d forward %.3f ms (%.2f TF/s) backward %.3f ms (%.2f TF/s) total "
                    "%.3f ms (%.2f TF/s)\n",
                    name<T>(), rows, f, flops / f / 1e9, b, 2 * flops / b / 1e9, total,
                    3 * flops / total / 1e9);
        return;
    }
    forward();
    backward();
    OK(hipStreamSynchronize(stream));
    REQUIRE(ids.get() == ref.ids && counts.get() == ref.counts && offsets.get() == ref.offsets);
    REQUIRE(map.get() == ref.map && inv.get() == ref.inv);
    error(weights.get(), ref.w, "weights");
    V out(rows * d), dh(rows * d), dr(s);
    double eg = 0, eu = 0, ed = 0;
    for (int a = 0; a < e; a++) {
        if (!ref.counts[a]) {
            for (auto* buf : {&dwg, &dwu, &dwd}) {
                // Check the beginning and end of every empty plane.
                REQUIRE(float(buf->get(a * plane, 1)[0]) == 0);
                REQUIRE(float(buf->get((a + 1) * plane - 1, 1)[0]) == 0);
            }
            continue;
        }
        auto G = matrix(a, 0), U = matrix(a, 1), D = matrix(a, 2);
        V dG(plane), dU(plane), dD(plane);
        for (int pos = ref.offsets[a]; pos < ref.offsets[a + 1]; pos++) {
            int slot = ref.map[pos], row = slot / k;
            double w = ref.w[slot];
            V g(ff), u(ff), sig(ff), z(ff), dz(ff);
            for (int j = 0; j < ff; j++) {
                for (int i = 0; i < d; i++) {
                    double v = float(h[row * d + i]);
                    g[j] += v * float(G[j * d + i]);
                    u[j] += v * float(U[j * d + i]);
                }
                sig[j] = 1 / (1 + std::exp(-g[j]));
                z[j] = g[j] * sig[j] * u[j];
            }
            for (int i = 0; i < d; i++) {
                double value = 0, grad = float(gy[row * d + i]);
                for (int j = 0; j < ff; j++) {
                    value += z[j] * float(D[i * ff + j]);
                    dD[i * ff + j] += grad * w * z[j];
                    dz[j] += grad * w * float(D[i * ff + j]);
                }
                out[row * d + i] += w * value;
                dr[slot] += grad * value;
            }
            for (int j = 0; j < ff; j++) {
                double gu = dz[j] * g[j] * sig[j];
                double gg = dz[j] * u[j] * sig[j] * (1 + g[j] * (1 - sig[j]));
                for (int i = 0; i < d; i++) {
                    double v = float(h[row * d + i]);
                    dG[j * d + i] += gg * v;
                    dU[j * d + i] += gu * v;
                    dh[row * d + i] += gg * float(G[j * d + i]) + gu * float(U[j * d + i]);
                }
            }
        }
        eg = std::max(eg, error(dwg.get(a * plane, plane), dG, "dGate"));
        eu = std::max(eu, error(dwu.get(a * plane, plane), dU, "dUp"));
        ed = std::max(ed, error(dwd.get(a * plane, plane), dD, "dDown"));
    }
    double ey = error(y.get(), out, "out"), ex = error(dx.get(), dh, "dHidden");
    double el = error(dl.get(), ref.backward(dr, k), "dRouter");
    std::printf("%s E=%d k=%d T=%d renorm=%d rel L2 out %.3g dHidden %.3g dRouter %.3g dGate %.3g "
                "dUp %.3g dDown %.3g\n",
                name<T>(), e, k, rows, renorm, ey, ex, el, eg, eu, ed);
}

// Compare independent optimization trajectories. The MLP has 17 inputs,
// 19 tanh units and a scalar output, leaving a partially filled final block.
using F = std::vector<float>;
constexpr int inputs = 17, hidden = 19, nparam = (inputs + 1) * hidden;
float objective(const F& p, F& grad, bool mlp) {
    std::fill(grad.begin(), grad.end(), 0.f);
    float loss = 0;
    if (!mlp) {
        for (int i = 0; i < nparam; i++) {
            grad[i] = p[i] * (1 + i % 7);
            loss += .5f * p[i] * grad[i];
        }
        return loss;
    }
    static const auto data = randomData<float>(32 * inputs, 17);
    for (int b = 0; b < 32; b++) {
        float a[hidden] = {}, y = 0;
        const float* x = data.data() + b * inputs;
        for (int h = 0; h < hidden; h++) {
            for (int i = 0; i < inputs; i++)
                a[h] += p[h * inputs + i] * x[i];
            a[h] = std::tanh(a[h]);
            y += a[h] * p[inputs * hidden + h];
        }
        float diff = y - (x[0] * x[1] + x[2]);
        loss += .5f * diff * diff;
        for (int h = 0; h < hidden; h++) {
            grad[inputs * hidden + h] += diff * a[h];
            float delta = diff * p[inputs * hidden + h] * (1 - a[h] * a[h]);
            for (int i = 0; i < inputs; i++)
                grad[h * inputs + i] += delta * x[i];
        }
    }
    return loss;
}

template <class T, class G> void optimizer(bool mlp) {
    constexpr int n = nparam, blocks = (n + 255) / 256;
    Buffer<T> param(n);
    Buffer<G> grad(n);
    Buffer<float> master(n), ms(blocks), vs(blocks);
    Buffer<int8_t> mq(n);
    Buffer<uint8_t> vq(n);
    F ref = randomData<float>(n, 42, .25f), m(n), v(n), g(n), gref(n);
    std::vector<T> rounded(ref.size());
    std::transform(ref.begin(), ref.end(), rounded.begin(), [](float v) { return T(v); });
    param.put(rounded);
    master.put(ref);
    mq.zero();
    vq.zero();
    ms.zero();
    vs.zero();
    constexpr float lr = .002f, b1 = .9f, b2 = .999f, eps = 1.e-8f, decay = .01f;
    float initial = objective(ref, gref, mlp), worst = 0, loss = 0;
    // Capture once per bias correction, then replay each graph on a
    // second identical state to check deterministic updates and byte packing.
    for (int step = 1; step <= 10; step++) {
        float c1 = 1 - std::pow(b1, float(step)), c2 = 1 - std::pow(b2, float(step));
        objective(ref, gref, mlp);
        rounded = param.get();
        objective(F(rounded.begin(), rounded.end()), g, mlp);
        for (int i = 0; i < n; i++) {
            m[i] = b1 * m[i] + (1 - b1) * gref[i];
            v[i] = b2 * v[i] + (1 - b2) * gref[i] * gref[i];
            ref[i] = ref[i] * (1 - lr * decay) - (lr / c1) * m[i] / (std::sqrt(v[i] / c2) + eps);
            g[i] *= 2.f;
        }
        std::vector<G> stored(g.size());
        std::transform(g.begin(), g.end(), stored.begin(), [](float v) { return G(v); });
        grad.put(stored);
        g.assign(stored.begin(), stored.end());
        hipGraph_t graph;
        hipGraphExec_t exec;
        OK(hipStreamBeginCapture(stream, hipStreamCaptureModeRelaxed));
        OK(auroraAdamW8bitStep(param.p, grad.p, mq.p, ms.p, vq.p, vs.p,
                               dtype<T> == HIP_R_32F ? nullptr : master.p, dtype<T>, dtype<G>, n,
                               256, lr, b1, b2, eps, decay, c1, c2, .5f, stream));
        OK(hipStreamEndCapture(stream, &graph));
        OK(hipGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
        auto oldP = master.get(), oldMs = ms.get(), oldVs = vs.get();
        auto oldM = mq.get();
        auto oldV = vq.get();
        OK(hipGraphLaunch(exec, stream));
        OK(hipStreamSynchronize(stream));
        auto expected = param.get();
        auto expectedM = mq.get();
        auto expectedV = vq.get();
        param.put(rounded);
        master.put(oldP);
        mq.put(oldM);
        vq.put(oldV);
        ms.put(oldMs);
        vs.put(oldVs);
        OK(hipGraphLaunch(exec, stream));
        OK(hipStreamSynchronize(stream));
        OK(hipGraphExecDestroy(exec));
        OK(hipGraphDestroy(graph));
        rounded = param.get();
        REQUIRE(rounded == expected && expectedM == mq.get() && expectedV == vq.get());
        if (step == 1) {
            auto sm = ms.get(), sv = vs.get();
            for (int i = 0; i < n; i++) {
                REQUIRE(std::abs(float(expectedM[i]) * sm[i / 256] - (1 - b1) * g[i] * .5f) <=
                        .501f * sm[i / 256]);
                REQUIRE(std::abs(float(expectedV[i]) * sv[i / 256] -
                                 std::sqrt(1 - b2) * std::abs(g[i]) * .5f) <= .501f * sv[i / 256]);
            }
        }
        float baseline = objective(ref, gref, mlp);
        loss = objective(F(rounded.begin(), rounded.end()), g, mlp);
        REQUIRE(std::isfinite(loss));
        worst = std::max(worst, std::abs(loss / baseline - 1));
    }
    std::printf("AdamW %s %s loss %.6g -> %.6g max relative gap %.4f%%\n", name<T>(),
                mlp ? "MLP" : "quadratic", initial, loss, worst * 100);
    REQUIRE(loss < initial && worst < .01f);
}

void adamBench() {
    constexpr int n = 1 << 24, nb = n / 256;
    Buffer<float> p(n), g(n), ms(nb), vs(nb);
    Buffer<int8_t> mq(n);
    Buffer<uint8_t> vq(n);
    g.put(randomData<float>(n, 12));
    p.zero();
    mq.zero();
    vq.zero();
    ms.zero();
    vs.zero();
    double msPerStep = timeMs(
        [&] {
            OK(auroraAdamW8bitStep(p.p, g.p, mq.p, ms.p, vq.p, vs.p, nullptr, HIP_R_32F, HIP_R_32F,
                                   n, 256, .001f, .9f, .999f, 1e-8f, .01f, 1, 1, 1, stream));
        },
        30);
    // Read/write FP32 params, read FP32 grads, read/write both bytes and scales.
    std::printf("AdamW fp32 N=%d %.4f ms %.2f GB/s\n", n, msPerStep,
                (16. * n + 16. * nb) / msPerStep / 1e6);
}

template <class T> void checkAll() {
    grouped<T>(128, 64, 0);
    grouped<T>(19, 17, 1);
    for (int r : {0, 1}) {
        if (r)
            optimizer<T, T>(true);
        else
            optimizer<T, float>(false);
        layer<T>(9, 8, 2, 256, 512, r);
        layer<T>(4, 128, 8, 2048, 768, r);
    }
}
} // namespace

int main(int argc, char** argv) {
    setbuf(stdout, nullptr);
    OK(hipStreamCreate(&stream));
    if (argc == 2 && !std::strcmp(argv[1], "--bench")) {
        auto caps = aurora::coopMatrixCaps();
        hipDeviceProp_t prop{};
        OK(hipGetDeviceProperties(&prop, 0));
        std::printf("%s, subgroup %u, cooperative FP16 %d BF16 %d\n", prop.name, caps.subgroupSize,
                    !!(caps.mask & aurora::CoopMatFP16_16x16x16_F32),
                    !!(caps.mask & aurora::CoopMatBF16_16x16x16_F32));
        layer<Half>(2048, 128, 8, 2048, 768, 1, true);
        layer<BF>(2048, 128, 8, 2048, 768, 1, true);
        adamBench();
    } else if (argc == 2 && !std::strcmp(argv[1], "--mixtral")) {
        // Six full weight/gradient tensors require 10.5 GiB at FP32.
        // Keep this opt-in on smaller devices. One token routes to two
        // experts while the six empty dW planes must still be cleared.
        layer<float>(1, 8, 2, 4096, 14336, 1);
        layer<Half>(1, 8, 2, 4096, 14336, 1);
        layer<BF>(1, 8, 2, 4096, 14336, 1);
    } else {
        edges();
        checkAll<float>();
        checkAll<Half>();
        checkAll<BF>();
        std::puts("MoE + AdamW8bit passed");
    }
    OK(hipStreamDestroy(stream));
}
