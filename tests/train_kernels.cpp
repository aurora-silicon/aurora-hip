// SPDX-License-Identifier: MIT
// Double precision references operate on the actual (rounded) inputs.
// Capture each operation or dependent chain before checking device results.
#include <algorithm>
#include <aurora/train.h>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <hip/hip_bfloat16.h>
#include <vector>

namespace {
using I = int64_t;
using BF = hip_bfloat16;
using F16 = _Float16;
hipStream_t stream;
size_t checks = 0;
#define OK(expr)                                                                                   \
    do {                                                                                           \
        auto rc = (expr);                                                                          \
        if (rc != hipSuccess) {                                                                    \
            std::fprintf(stderr, "line %d: %s: %s (%d)\n", __LINE__, #expr, hipGetErrorString(rc), \
                         int(rc));                                                                 \
            std::exit(1);                                                                          \
        }                                                                                          \
    } while (0)
#define REQUIRE(expr)                                                                              \
    do {                                                                                           \
        if (!(expr)) {                                                                             \
            std::fprintf(stderr, "line %d: %s\n", __LINE__, #expr);                                \
            std::exit(1);                                                                          \
        }                                                                                          \
    } while (0)

template <class T> struct Buffer {
    T* p;
    explicit Buffer(I n) { OK(hipMallocManaged(&p, n * sizeof(T))); }
    Buffer(const Buffer&) = delete;
    ~Buffer() { OK(hipFree(p)); }
    T& operator[](I i) { return p[i]; }
    void init(I n, int seed, double bias = 0) {
        for (I i = 0; i < n; ++i)
            p[i] = T(bias + ((i * 137 + seed * 39 + i / 31) % 997 - 498) / 211.);
    }
};

template <class F> void capture(F enqueue, int repeats = 1) {
    hipGraph_t graph;
    hipGraphExec_t exec;
    OK(hipStreamBeginCapture(stream, hipStreamCaptureModeRelaxed));
    enqueue();
    OK(hipStreamEndCapture(stream, &graph));
    OK(hipGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
    for (int i = 0; i < repeats; ++i)
        OK(hipGraphLaunch(exec, stream));
    OK(hipStreamSynchronize(stream));
    OK(hipGraphExecDestroy(exec));
    OK(hipGraphDestroy(graph));
}

template <class T> constexpr hipDataType dtype = HIP_R_32F;
template <> constexpr hipDataType dtype<F16> = HIP_R_16F;
template <> constexpr hipDataType dtype<BF> = HIP_R_16BF;

template <class T>
void check(const char* label, I i, T actual, double expected, double absTol = 3e-6,
           double relTol = 2e-5) {
    double a = double(actual);
    ++checks;
    double round = dtype<T> == HIP_R_16BF ? .004 : dtype<T> == HIP_R_16F ? .00051 : 0;
    if (dtype<T> == HIP_R_16F)
        absTol += 3.1e-8;
    if (a == expected || (std::isnan(a) && std::isnan(expected)) ||
        (std::isfinite(expected) &&
         std::abs(a - expected) <= absTol + (relTol + round) * std::abs(expected)))
        return;
    std::fprintf(stderr, "%s[%ld] got %.10g expected %.10g\n", label, long(i), a, expected);
    std::exit(1);
}

template <class T> void ce(I n, bool inplace, float smoothing) {
    constexpr I rows = 4;
    auto d = dtype<T>;
    Buffer<T> x(n * rows), dx(n * rows);
    Buffer<I> ids(rows);
    Buffer<float> losses(rows), forward(rows);
    x.init(n * rows, 9);
    x[n + 5] = T(85.f);
    if (d == HIP_R_32F && smoothing) {
        for (I j = 3 * n; j < 4 * n; ++j)
            x[j] = T(double(x[j]) + 1.e6);
    }
    ids[0] = n - 1;
    ids[1] = 5;
    ids[2] = -100;
    ids[3] = 0;
    std::vector<double> ref(n * rows);
    for (I i = 0; i < n * rows; ++i)
        ref[i] = double(x[i]);
    T* grad = inplace ? x.p : dx.p;
    capture([&] {
        OK(auroraCrossEntropyForwardBackward(x.p, ids.p, forward.p, nullptr, d, rows, n, -100,
                                             smoothing, .625f, 0, stream));
        OK(auroraCrossEntropyForwardBackward(x.p, ids.p, losses.p, grad, d, rows, n, -100,
                                             smoothing, .625f, 1, stream));
    });
    for (I r = 0; r < rows; ++r) {
        double* z = ref.data() + r * n;
        double m = *std::max_element(z, z + n), mass = 0, sum = 0;
        for (I j = 0; j < n; ++j) {
            mass += std::exp(z[j] - m);
            sum += z[j];
        }
        I id = ids[r];
        double loss =
            id < 0 ? 0 : std::log(mass) + m - (1. - smoothing) * z[id] - smoothing * sum / n;
        check("loss", r, losses[r], loss, 1e-5);
        check("forward loss", r, forward[r], loss, 1e-5);
        for (I j = 0; j < n; ++j) {
            double expected = id < 0
                                  ? 0
                                  : .625 * (std::exp(z[j] - m) / mass -
                                            (id == j ? 1. - smoothing : 0) - double(smoothing) / n);
            check("CE grad", r * n + j, grad[r * n + j], expected,
                  id < 0 ? 0.0 : 2e-6, 4e-5);
        }
    }
}

template <class T> void norms(bool layer, bool affine) {
    constexpr I rows = 7, n = 513;
    constexpr float eps = 1e-5f;
    auto d = dtype<T>;
    Buffer<T> x(rows * n), w(n), b(n), dy(rows * n), y(rows * n), dx(rows * n);
    Buffer<float> mean(rows), inv(rows), dw(n), db(n);
    x.init(rows * n, 1, .5);
    w.init(n, 2);
    b.init(n, 3);
    dy.init(rows * n, 4);
    T* weight = affine ? w.p : nullptr;
    capture(
        [&] {
            if (layer) {
                OK(auroraLayerNormForward(x.p, weight, affine ? b.p : nullptr, y.p, mean.p, inv.p,
                                          d, rows, n, eps, stream));
                OK(auroraLayerNormBackward(dy.p, x.p, weight, mean.p, inv.p, dx.p, dw.p, db.p, d,
                                           rows, n, stream));
            } else {
                OK(auroraRmsNormForward(x.p, weight, y.p, inv.p, d, rows, n, eps, stream));
                OK(auroraRmsNormBackward(dy.p, x.p, weight, inv.p, dx.p, dw.p, d, rows, n, stream));
            }
        },
        2);
    std::vector<double> gw(n), gb(n);
    for (I r = 0; r < rows; ++r) {
        double mu = 0, var = 0, dot = 0, avg = 0;
        if (layer)
            for (I j = 0; j < n; ++j)
                mu += double(x[r * n + j]) / n;
        for (I j = 0; j < n; ++j)
            var += std::pow(double(x[r * n + j]) - mu, 2) / n;
        double s = 1 / std::sqrt(var + eps);
        if (layer)
            check("mean", r, mean[r], mu);
        check("rstd", r, inv[r], s);
        for (I j = 0; j < n; ++j) {
            I i = r * n + j;
            double z = (double(x[i]) - mu) * s, g = double(dy[i]), a = affine ? double(w[j]) : 1;
            check("norm", i, y[i], z * a + (layer && affine ? double(b[j]) : 0));
            gw[j] += g * z;
            gb[j] += g;
            dot += g * a * z / n;
            avg += g * a / n;
        }
        for (I j = 0; j < n; ++j) {
            I i = r * n + j;
            double g = double(dy[i]) * (affine ? double(w[j]) : 1);
            check("norm dx", i, dx[i], s * (g - (layer ? avg : 0) - (double(x[i]) - mu) * s * dot));
        }
    }
    for (I j = 0; j < n; ++j) {
        check("norm dw", j, dw[j], gw[j], 6e-6);
        if (layer)
            check("norm db", j, db[j], gb[j]);
    }
}

template <class T> void activations() {
    constexpr I n = 779;
    auto d = dtype<T>;
    Buffer<T> x(n), up(n), g(n), y(n), dx(n), du(n);
    x.init(n, 1);
    up.init(n, 3);
    g.init(n, 7);
    x[0] = T(0.f);
    for (int kind = 0; kind < 5; ++kind) {
        capture([&] {
            if (kind == 0) {
                OK(auroraSwigluForward(x.p, up.p, y.p, d, n, stream));
                OK(auroraSwigluBackward(g.p, x.p, up.p, dx.p, du.p, d, n, stream));
            } else if (kind == 1) {
                OK(auroraSiluForward(x.p, y.p, d, n, stream));
                OK(auroraSiluBackward(g.p, x.p, dx.p, d, n, stream));
            } else if (kind == 2) {
                OK(auroraReluForward(x.p, y.p, d, n, stream));
                OK(auroraReluBackward(g.p, x.p, dx.p, d, n, stream));
            } else {
                OK(auroraGeluForward(x.p, y.p, d, n, kind - 3, stream));
                OK(auroraGeluBackward(g.p, x.p, dx.p, d, n, kind - 3, stream));
            }
        });
        for (I i = 0; i < n; ++i) {
            double a = double(x[i]), u = double(up[i]), v = double(g[i]);
            auto f = [&](double z) {
                if (kind == 0 || kind == 1)
                    return z / (1. + std::exp(-z)) * (kind ? 1. : u);
                if (kind == 2)
                    return std::max(z, 0.);
                if (kind == 3)
                    return .5 * z * std::erfc(-z / std::sqrt(2.));
                return .5 * z *
                       (1. + std::tanh(std::sqrt(2. / std::acos(-1.)) * (z + .044715 * z * z * z)));
            };
            double der = (kind == 2 && !a) ? 0 : (f(a + 1e-5) - f(a - 1e-5)) / 2e-5;
            check("activation", i, y[i], f(a));
            check("activation dx", i, dx[i], der * v);
            if (!kind)
                check("swiglu dup", i, du[i], v * a / (1. + std::exp(-a)));
        }
    }
}

template <class T> void rotary() {
    constexpr I batch = 2, heads = 3, seq = 7, dim = 19, pairs = 7, rows = batch * heads * seq,
                n = rows * dim;
    auto d = dtype<T>;
    Buffer<T> x(n), y(n), dx(n), cs(seq * pairs), sn(seq * pairs);
    x.init(n, 11);
    for (I i = 0; i < seq * pairs; ++i) {
        cs[i] = T(std::cos(.31 * i));
        sn[i] = T(std::sin(.31 * i));
    }
    for (int bshd : {0, 1})
        for (int interleaved : {0, 1}) {
            capture([&] {
                OK(auroraRopeForward(x.p, cs.p, sn.p, y.p, d, batch, heads, seq, dim, 2 * pairs,
                                     interleaved, bshd, stream));
                OK(auroraRopeBackward(x.p, cs.p, sn.p, dx.p, d, batch, heads, seq, dim, 2 * pairs,
                                      interleaved, bshd, stream));
            });
            for (I r = 0; r < rows; ++r)
                for (I j = 0; j < dim; ++j) {
                    I i = r * dim + j, pos = (bshd ? r / heads : r) % seq;
                    double a = double(x[i]), b = 0;
                    if (j < 2 * pairs) {
                        I k = pos * pairs + (interleaved ? j / 2 : j % pairs);
                        bool upper = interleaved ? j % 2 : j >= pairs;
                        I other = i + (upper ? -1 : 1) * (interleaved ? 1 : pairs);
                        a *= double(cs[k]);
                        b = (upper ? 1 : -1) * double(x[other]) * double(sn[k]);
                    }
                    check("rope", i, y[i], a + b);
                    check("rope dx", i, dx[i], a - b);
                }
        }
}

template <class T> void embedding() {
    constexpr I rows = 13, dim = 67, count = 93;
    auto d = dtype<T>;
    Buffer<T> w(rows * dim), out(count * dim), g(count * dim);
    Buffer<I> ids(count);
    Buffer<float> grad(rows * dim);
    w.init(rows * dim, 2);
    g.init(count * dim, 9);
    for (I i = 0; i < count; ++i)
        ids[i] = (i * 3) % 9;
    capture(
        [&] {
            OK(auroraEmbeddingForward(w.p, ids.p, out.p, d, rows, dim, count, 3, stream));
            OK(auroraEmbeddingBackward(g.p, ids.p, grad.p, d, rows, dim, count, 3, stream));
        },
        2);
    std::vector<double> ref(rows * dim);
    for (I i = 0; i < count * dim; ++i) {
        I id = ids[i / dim], j = id * dim + i % dim;
        check("embedding", i, out[i], double(w[j]));
        if (id != 3)
            ref[j] += double(g[i]);
    }
    for (I j = 0; j < rows * dim; ++j)
        check("embedding grad", j, grad[j], ref[j], 1.e-5);
}

template <class T, class G> void optimizer(bool master) {
    constexpr I n = 1109;
    constexpr float b1 = .9f, b2 = .999f, lr = .003f, wd = .09f, eps = 1.e-7f, scale = .75f;
    constexpr float bc1 = 1.f - b1 * b1, bc2 = 1.f - b2 * b2;
    auto d = dtype<T>;
    Buffer<T> p(n), extra(n);
    Buffer<G> g(n);
    Buffer<float> m(n), v(n), fp(n), ss(1);
    p.init(n, 1);
    g.init(n, 3);
    m.init(n, 2, .1);
    v.init(n, 6, 2.5);
    fp.init(n, 13);
    extra.init(n, 9);
    std::vector<double> w(n), a(n), b(n);
    double total = 0;
    for (I i = 0; i < n; ++i) {
        w[i] = master ? fp[i] : double(p[i]);
        a[i] = m[i];
        b[i] = v[i];
        total += std::pow(double(g[i]), 2) + std::pow(double(extra[i]), 2);
    }
    capture([&] {
        OK(auroraFill(ss.p, HIP_R_32F, 1, 0, stream));
        OK(auroraGradNormSq(g.p, dtype<G>, n, ss.p, stream));
        OK(auroraGradNormSq(extra.p, d, n, ss.p, stream));
        OK(auroraScaleInplace(g.p, dtype<G>, n, ss.p, 7, stream));
        OK(auroraScaleInplace(extra.p, d, n, ss.p, 7, stream));
    });
    check("norm sq", 0, ss[0], total);
    Buffer<G> raw(n);
    raw.init(n, 3);
    Buffer<T> rawExtra(n);
    rawExtra.init(n, 9);
    double factor = 7 / (std::sqrt(total) + 1.e-6);
    for (I i = 0; i < n; ++i) {
        check("clip", i, g[i], double(raw[i]) * factor);
        check("clip extra", i, extra[i], double(rawExtra[i]) * factor);
    }
    capture([&] {
        OK(auroraAdamWStep(p.p, g.p, m.p, v.p, master ? fp.p : nullptr, d, dtype<G>, n, lr, b1, b2,
                           eps, wd, bc1, bc2, scale, stream));
    });
    for (I i = 0; i < n; ++i) {
        double z = double(g[i]) * scale;
        a[i] = b1 * a[i] + (1. - b1) * z;
        b[i] = b2 * b[i] + (1. - b2) * z * z;
        w[i] = w[i] * (1. - double(lr) * wd) - lr * a[i] / bc1 / (std::sqrt(b[i] / bc2) + eps);
        check("adam m", i, m[i], a[i]);
        check("adam v", i, v[i], b[i]);
        check("adam p", i, p[i], w[i]);
        if (master)
            check("adam master", i, fp[i], w[i]);
    }
}

template <class T> void reductions() {
    constexpr I outer = 3, dim = 521, inner = 5, rows = outer * inner, n = rows * dim;
    auto d = dtype<T>;
    Buffer<T> x(n), y(n), g(n), dx(n);
    Buffer<I> ids(rows);
    x.init(n, 3);
    g.init(n, 4);
    x[inner] = x[256 * inner] = T(5.f);
    for (int op = AURORA_SUM; op <= AURORA_ARGMAX; ++op) {
        capture([&] {
            OK(auroraReduceAxis(x.p, op == AURORA_ARGMAX ? nullptr : y.p, ids.p, d, op, outer, dim,
                                inner, stream));
        });
        for (I r = 0; r < rows; ++r) {
            I base = r / inner * inner * dim + r % inner, best = 0;
            double sum = 0;
            for (I j = 0; j < dim; ++j) {
                double z = double(x[base + j * inner]), v = double(x[base + best * inner]);
                sum += z;
                if (op == AURORA_REDUCE_MIN ? z < v : z > v)
                    best = j;
            }
            if (op >= AURORA_REDUCE_MAX)
                REQUIRE(ids[r] == best);
            if (op != AURORA_ARGMAX)
                check("reduce", r, y[r],
                      op == AURORA_SUM    ? sum
                      : op == AURORA_MEAN ? sum / dim
                                          : double(x[base + best * inner]),
                      2e-5);
        }
    }
    for (int log : {0, 1}) {
        capture([&] {
            OK(auroraSoftmaxForward(x.p, y.p, d, outer, dim, inner, log, stream));
            OK(auroraSoftmaxBackward(g.p, y.p, dx.p, d, outer, dim, inner, log, stream));
        });
        for (I r = 0; r < rows; ++r) {
            I base = r / inner * inner * dim + r % inner;
            double mass = 0, dot = 0;
            for (I j = 0; j < dim; ++j) {
                I i = base + j * inner;
                mass += std::exp(double(x[i]));
                dot += double(g[i]) * (log ? 1. : double(y[i]));
            }
            for (I j = 0; j < dim; ++j) {
                I i = base + j * inner;
                double z = double(x[i]), v = double(y[i]), grad = double(g[i]);
                check("softmax", i, y[i], log ? z - std::log(mass) : std::exp(z) / mass, 2.e-7);
                check("softmax dx", i, dx[i], log ? grad - std::exp(v) * dot : (grad - dot) * v);
            }
        }
    }
}

template <class T> void primitives() {
    constexpr I r = 17, c = 23, n = r * c;
    auto d = dtype<T>;
    Buffer<T> x(n), y(n), out(n);
    Buffer<uint8_t> mask(n);
    x.init(n, 3, 2.5);
    y.init(n, 5, 2.5);
    y[0] = x[0];
    I dims[] = {r, c}, xs[] = {c, 1}, ys[] = {1, r}, bc[] = {0, 1};
    capture([&] { OK(auroraStridedCopy(x.p, out.p, d, 2, dims, xs, ys, n, stream)); });
    for (I i = 0; i < n; ++i)
        check("transpose", i, out[(i % c) * r + i / c], double(x[i]));
    for (int op = AURORA_ADD; op <= AURORA_MIN; ++op) {
        bool pred = op >= AURORA_EQ && op <= AURORA_GE;
        void* dst = pred ? static_cast<void*>(mask.p) : static_cast<void*>(out.p);
        capture(
            [&] { OK(auroraBinaryOp(x.p, y.p, dst, d, op, .75f, 0, 2, dims, xs, bc, n, stream)); });
        for (I i = 0; i < n; ++i) {
            double a = double(x[i]), b = double(y[i % c]);
            double ref[] = {a + .75 * b,    a - .75 * b,    a * b,          a / b,
                            std::pow(a, b), double(a == b), double(a != b), double(a < b),
                            double(a <= b), double(a > b),  double(a >= b), std::max(a, b),
                            std::min(a, b)};
            if (pred)
                REQUIRE(mask[i] == ref[op]);
            else
                check("binary", i, out[i], ref[op]);
        }
    }
    capture([&] {
        OK(auroraBinaryOp(x.p, nullptr, out.p, d, AURORA_SUB, .75f, 2, 0, nullptr, nullptr, nullptr,
                          n, stream));
    });
    for (I i = 0; i < n; ++i)
        check("scalar", i, out[i], double(x[i]) - 1.5);
    capture([&] { OK(auroraUnaryOp(x.p, out.p, d, AURORA_CLAMP, 2.f, .5f, n, stream)); });
    for (I i = 0; i < n; ++i)
        check("reversed clamp", i, out[i], .5);
    for (int op = AURORA_NEG; op <= AURORA_CLAMP; ++op) {
        bool pred = op == AURORA_ISNAN || op == AURORA_ISINF;
        if (pred) {
            x[0] = T(NAN);
            x[1] = T(INFINITY);
        }
        void* dst = pred ? static_cast<void*>(mask.p) : static_cast<void*>(out.p);
        capture([&] { OK(auroraUnaryOp(x.p, dst, d, op, .5f, 2.f, n, stream)); });
        for (I i = 0; i < n; ++i) {
            double a = double(x[i]);
            if (pred) {
                REQUIRE(mask[i] == (op == AURORA_ISNAN ? std::isnan(a) : std::isinf(a)));
                continue;
            }
            double ref[] = {-a,
                            std::abs(a),
                            std::exp(a),
                            std::log(a),
                            std::sqrt(a),
                            1 / std::sqrt(a),
                            std::sin(a),
                            std::cos(a),
                            std::tanh(a),
                            1 / (1 + std::exp(-a)),
                            1 / a,
                            0,
                            0,
                            std::clamp(a, .5, 2.)};
            check("unary", i, out[i], ref[op]);
        }
        if (pred)
            x.init(n, 3, 2.5);
    }
    for (I i = 0; i < n; ++i)
        mask[i] = i % 3 == 0;
    capture([&] { OK(auroraWhere(mask.p, x.p, y.p, out.p, d, n, stream)); });
    for (I i = 0; i < n; ++i)
        check("where", i, out[i], double(mask[i] ? x[i] : y[i]));
}

void casting() {
    constexpr I n = 387;
    Buffer<I> src(n), dst(n), other(n);
    Buffer<uint8_t> mask(n);
    Buffer<int> result(n), raw(n);
    int types[] = {HIP_R_32F, HIP_R_16F,    HIP_R_16BF, HIP_R_8U,
                   HIP_R_32I, AURORA_R_64I, AURORA_BOOL};
    for (I i = 0; i < n; ++i)
        raw[i] = i % 199;
    for (int a : types)
        for (int b : types) {
            capture([&] {
                OK(auroraCast(raw.p, src.p, HIP_R_32I, a, n, stream));
                OK(auroraCast(src.p, dst.p, a, b, n, stream));
                OK(auroraCast(dst.p, result.p, b, HIP_R_32I, n, stream));
            });
            for (I i = 0; i < n; ++i)
                REQUIRE(result[i] ==
                        ((a == AURORA_BOOL || b == AURORA_BOOL) ? int(raw[i] != 0) : raw[i]));
        }
    for (I i = 0; i < n; ++i)
        mask[i] = i % 2;
    for (int a : types) {
        capture([&] {
            OK(auroraCast(raw.p, src.p, HIP_R_32I, a, n, stream));
            OK(auroraFill(other.p, a, n, 0, stream));
            OK(auroraWhere(mask.p, src.p, other.p, dst.p, a, n, stream));
            OK(auroraCast(dst.p, result.p, a, HIP_R_32I, n, stream));
        });
        for (I i = 0; i < n; ++i)
            REQUIRE(result[i] == (mask[i] ? (a == AURORA_BOOL ? int(raw[i] != 0) : raw[i]) : 0));
    }
    // Float casts must preserve fractions, signs and values below one
    // when converting to bool. Integer round trips alone would miss this.
    Buffer<float> vals(n), back(n);
    vals.init(n, 2);
    for (int a : types) {
        capture([&] {
            OK(auroraCast(vals.p, src.p, HIP_R_32F, a, n, stream));
            OK(auroraCast(src.p, back.p, a, HIP_R_32F, n, stream));
        });
        for (I i = 0; i < n; ++i) {
            float v = vals[i];
            float ref = a == HIP_R_32F     ? v
                        : a == HIP_R_16F   ? float(F16(v))
                        : a == HIP_R_16BF  ? float(BF(v))
                        : a == AURORA_BOOL ? float(v != 0)
                        : a == HIP_R_8U    ? float(uint8_t(int(v)))
                                           : float(int(v));
            check("float cast", i, back[i], ref, 0, 0);
        }
    }
    for (int a : types) {
        capture([&] {
            OK(auroraFill(src.p, a, n, -7.5, stream));
            OK(auroraCast(src.p, result.p, a, HIP_R_32I, n, stream));
        });
        for (I i = 0; i < n; ++i)
            REQUIRE(result[i] == (a == AURORA_BOOL ? 1 : a == HIP_R_8U ? 249 : -7));
    }
    I dims[8] = {1, 1, 1, 1, 1, 1, 3, 5}, from[8] = {0, 0, 0, 0, 0, 0, 0, -1},
      to[8] = {0, 0, 0, 0, 0, 0, 5, 1};
    for (I i = 0; i < n; ++i)
        src[i] = (I(1) << 46) + i;
    capture([&] {
        OK(auroraStridedCopy(src.p + 4, dst.p, AURORA_R_64I, 8, dims, from, to, 15, stream));
        OK(auroraCast(src.p, result.p, AURORA_R_64I, HIP_R_32I, n, stream));
    });
    for (I i = 0; i < 15; ++i)
        REQUIRE(dst[i] == src[4 - i % 5]);
    for (I i = 0; i < n; ++i)
        REQUIRE(result[i] == i);
    REQUIRE(auroraStridedCopy(src.p, dst.p, HIP_R_32I, 9, dims, from, to, 15, stream) ==
            hipErrorInvalidValue);
    REQUIRE(auroraStridedCopy(src.p, dst.p, HIP_R_32I, 8, dims, from, to, 17, stream) ==
            hipErrorInvalidValue);
    REQUIRE(auroraCast(src.p, dst.p, HIP_R_64F, HIP_R_32F, n, stream) == hipErrorInvalidValue);
    REQUIRE(auroraRopeForward(src.p, src.p, src.p, dst.p, HIP_R_32F, 1, 2, 3, 8, 7, 0, 1, stream) ==
            hipErrorInvalidValue);
    REQUIRE(auroraSoftmaxForward(src.p, dst.p, HIP_R_32F, INT64_MAX, 2, 3, 0, stream) ==
            hipErrorInvalidValue);
    OK(auroraFill(nullptr, HIP_R_32F, 0, 1, stream));
}

// Keep the large allocation and timing loop opt-in for parallel CI.
void wideAddress() {
    I stride = (I(1) << 32) / sizeof(float) + 1;
    float* x = nullptr;
    auto allocStatus = hipMalloc(&x, (stride + 1) * sizeof(float));
    if (allocStatus == hipErrorOutOfMemory) {
        (void)hipGetLastError();
        std::puts(
            "Skipping >4 GiB single-buffer offset (allocation unsupported or insufficient memory)");
        stride = 7;
        OK(hipMalloc(&x, (stride + 1) * sizeof(float)));
        REQUIRE(uintptr_t(x) > UINT32_MAX);
    } else
        OK(allocStatus);
    Buffer<float> out(2);
    I size = 2, one = 1;
    capture([&] {
        OK(auroraFill(x, HIP_R_32F, 2, 3, stream));
        OK(auroraFill(x + stride, HIP_R_32F, 1, 19, stream));
        OK(auroraStridedCopy(x, out.p, HIP_R_32F, 1, &size, &stride, &one, 2, stream));
    });
    REQUIRE(out[0] == 3 && out[1] == 19);
    OK(hipFree(x));
    std::puts(stride == 7 ? "BDA pointer above 4 GiB passed" : "BDA offset above 4 GiB passed");
}

template <class F> void benchmark(const char* name, int d, I n, I bytes, F enqueue) {
    using Clock = std::chrono::steady_clock;
    constexpr int loops = 10;
    double ms[7];
    for (int i = 0; i < 3; ++i)
        enqueue();
    OK(hipStreamSynchronize(stream));
    for (double& sample : ms) {
        auto begin = Clock::now();
        for (int i = 0; i < loops; ++i)
            enqueue();
        OK(hipStreamSynchronize(stream));
        sample = std::chrono::duration<double, std::milli>(Clock::now() - begin).count() / loops;
    }
    std::sort(ms, ms + 7);
    std::printf("%s dtype=%d median %.4f ms, %.2f G elements/s, %.2f effective GB/s\n", name, d,
                ms[3], n / ms[3] / 1.e6, bytes / ms[3] / 1.e6);
}

template <class T> void performance() {
    constexpr I rows = 128, vocab = 151936, n = rows * vocab;
    constexpr auto d = dtype<T>;
    // Managed staging is host-cached on a discrete GPU. Keep it out of
    // the timed dispatches and measure the device-local path.
    T *x, *dx;
    OK(hipMalloc(&x, n * sizeof(T)));
    OK(hipMalloc(&dx, n * sizeof(T)));
    {
        Buffer<T> staging(n);
        staging.init(n, 7);
        OK(hipMemcpy(x, staging.p, n * sizeof(T), hipMemcpyHostToDevice));
    }
    Buffer<I> ids(rows);
    Buffer<float> loss(rows);
    for (I i = 0; i < rows; ++i)
        ids[i] = (i * 7919) % vocab;
    std::printf(
        "CE %ld x %ld, logits and gradient %zu bytes each, avoided FP32 probabilities %zu bytes\n",
        long(rows), long(vocab), n * sizeof(T), n * sizeof(float));
    benchmark("CE fwd+bwd", d, n, 3 * n * sizeof(T), [&] {
        OK(auroraCrossEntropyForwardBackward(x, ids.p, loss.p, dx, d, rows, vocab, -100, 0, 1, 1,
                                             stream));
    });
    benchmark("SiLU", d, n, 2 * n * sizeof(T), [&] { OK(auroraSiluForward(x, dx, d, n, stream)); });
    OK(hipFree(x));
    OK(hipFree(dx));
}

template <class T> void suite() {
    std::printf("checking dtype %d\n", int(dtype<T>));
    activations<T>();
    for (bool layer : {false, true})
        for (bool affine : {false, true})
            norms<T>(layer, affine);
    ce<T>(31, false, 0);
    ce<T>(151936, true, .1f);
    ce<T>(256003, false, 0);
    rotary<T>();
    embedding<T>();
    optimizer<T, float>(true);
    optimizer<T, F16>(true);
    optimizer<T, BF>(true);
    optimizer<T, T>(false);
    reductions<T>();
    primitives<T>();
}
} // namespace
int main(int argc, char** argv) {
    std::setbuf(stdout, nullptr);
    hipDeviceProp_t prop{};
    OK(hipGetDeviceProperties(&prop, 0));
    std::printf("device %s, wave %d\n", prop.name, prop.warpSize);
    OK(hipStreamCreateWithFlags(&stream, hipStreamNonBlocking));
    suite<float>();
    suite<F16>();
    suite<BF>();
    casting();
    std::printf("%zu numerical checks passed\n", checks);
    for (int i = 1; i < argc; ++i) {
        if (!std::strcmp(argv[i], "--wide"))
            wideAddress();
        else if (!std::strcmp(argv[i], "--bench")) {
            performance<float>();
            performance<F16>();
            performance<BF>();
        } else
            return 2;
    }
    OK(hipStreamDestroy(stream));
}
