// SPDX-License-Identifier: MIT
// Host-side launch and shape checks. Pass metadata by value so a captured
// graph never refers to the caller's temporary host size/stride arrays.
#define AURORA_TRAIN_INTERNAL
#include <algorithm>
#include <aurora/dispatch_hints.h>
#include <aurora/train.h>
#include <cmath>
#include <cstring>
#include <cstdlib>
#include <hip/hip_bfloat16.h>

using namespace aurora::train;
using I = int64_t;
using D = hipDataType;
using S = hipStream_t;
using E = hipError_t;
namespace {
constexpr E invalid = hipErrorInvalidValue;
bool fp(int d) { return d == HIP_R_32F || d == HIP_R_16F || d == HIP_R_16BF; }
int width(int d) {
    switch (d) {
    case HIP_R_32F:
    case HIP_R_32I:
        return 4;
    case HIP_R_16F:
    case HIP_R_16BF:
        return 2;
    case HIP_R_8U:
    case AURORA_BOOL:
        return 1;
    case AURORA_R_64I:
        return 8;
    default:
        return 0;
    }
}

// Column reduction avoids contention on the same small dWeight vector.
// On the eight-unit Air the extra read costs more than the atomics for
// wide layers. Packed attention heads still win there. Cache for Aurora's
// single device. Borealis can advertise Mesa's Vulkan vendor ID.
bool preferColumnRmsWeight(bool head = false) {
    static const int units = [] {
        hipDeviceProp_t props{};
        constexpr char apple[] = "Apple ";
        if (hipGetDeviceProperties(&props, 0) != hipSuccess || !props.hasShuffle ||
            props.warpSize != 32 || std::strncmp(props.name, apple, sizeof(apple) - 1))
            return 0;
        return props.multiProcessorCount;
    }();
    return units > 8 || (head && units > 0);
}

bool flag(int v) { return v == 0 || v == 1; }
bool fits(I n, I factor = 1, I bytes = 8) {
    return n >= 0 && factor > 0 && bytes > 0 && n <= INT64_MAX / bytes / factor;
}
bool shape(I outer, I n, I inner) { return fits(outer, inner) && fits(outer * inner, n); }

// A grid-stride loop also covers devices limited to 65535 groups per axis.
I groups(I n) { return (n + block - 1) / block; }
I vecWidth128(int d) { return d == HIP_R_32F ? 4 : 8; }
I vecGroups(I n, I w) { return groups((n + w - 1) / w); }
size_t bytesOf(I count, int elemWidth) {
    if (count <= 0 || elemWidth <= 0)
        return 0;
    return size_t(count) * size_t(elemWidth);
}
struct HintSet {
    AuroraAccessHint items[16]{};
    size_t count = 0;
    bool overflow = false;

    void add(const void* ptr, size_t bytes, bool write) {
        if (!ptr || !bytes || overflow)
            return;
        for (size_t i = 0; i < count; ++i) {
            if (items[i].ptr == ptr && items[i].bytes == bytes) {
                if (write)
                    items[i].write = 1;
                return;
            }
        }
        if (count < 16)
            items[count++] = {ptr, bytes, uint8_t(write ? 1 : 0)};
        else
            overflow = true;
    }
    void read(const void* ptr, size_t bytes) { add(ptr, bytes, false); }
    void write(const void* ptr, size_t bytes) { add(ptr, bytes, true); }
};
template <class... A> E launch(Kernel k, int d, I count, S stream, A... args) {
    if (!count)
        return hipSuccess;
    void* params[] = {&args...};
    return hipLaunchKernel(kernel(k, d), dim3(unsigned(std::min<I>(65535, count))), dim3(block),
                           params, 0, stream);
}
template <class... A>
E launchHinted(const HintSet& hints, Kernel k, int d, I count, S stream, A... args) {
    if (!count)
        return hipSuccess;
    if (hints.count && !hints.overflow) {
        aurora::ScopedLaunchAccessHints scoped(hints.items, hints.count);
        return launch(k, d, count, stream, args...);
    }
    auroraClearNextLaunchAccessHints();
    return launch(k, d, count, stream, args...);
}

// Read the original inputs before the row launch can update them in place.
E reduceRmsWeight(Kernel k, D d, const void* dy, const void* x, const float* inv, float* dw,
                  I rows, I n, S s) {
    HintSet hints;
    hints.read(dy, bytesOf(rows * n, width(d)));
    hints.read(x, bytesOf(rows * n, k == ResidualRmsWeight ? sizeof(float) : width(d)));
    hints.read(inv, bytesOf(rows, sizeof(float)));
    hints.write(dw, bytesOf(n, sizeof(float)));
    if (k == RmsWeight && d == HIP_R_16BF && n == 64 && rows >= 4096) {
        const char* flag = std::getenv("AURORA_HIP_HEAD_WIDE");
        if (flag && std::strcmp(flag, "1") == 0)
            return launchHinted(hints, RmsWeight64, d, n, s, dy, x, inv, dw, rows, n);
    }
    return launchHinted(hints, k, d, n / 8, s, dy, x, inv, dw, rows, n);
}

bool layoutFor(Layout& l, int rank, const I* sizes, const I* a, const I* b, I n, int bytes,
               bool dest = false) {
    if (rank < 0 || rank > 8 || (rank && (!sizes || !a || (dest && !b))))
        return false;
    l.ndim = rank;
    I count = 1;
    I roomA = INT64_MAX / bytes, roomB = roomA;
    for (int i = 0; i < rank; ++i) {
        I size = sizes[i], x = a[i], y = b ? b[i] : 0;
        if (size < 0 || (size && count > INT64_MAX / size))
            return false;
        count *= size;
        if (size > 1) {
            if (x == INT64_MIN || y == INT64_MIN || (dest && !y) ||
                std::abs(x) > roomA / (size - 1) || std::abs(y) > roomB / (size - 1))
                return false;
            roomA -= std::abs(x) * (size - 1);
            roomB -= std::abs(y) * (size - 1);
        }
        l.sizes[i] = size;
        l.a[i] = x;
        l.b[i] = y;
    }
    return !rank || n == count;
}

E normForward(const void* x, const void* w, const void* b, void* y, float* mean, float* inv, D d,
              I rows, I n, float eps, S s) {
    if (!fp(d) || !fits(rows, n) || !(eps >= 0) || (rows && (!x || !y || !inv)))
        return invalid;
    if (!rows || !n)
        return hipSuccess;
    HintSet hints;
    int wd = width(d);
    hints.read(x, bytesOf(rows * n, wd));
    hints.read(w, bytesOf(n, wd));
    hints.read(b, bytesOf(n, wd));
    hints.write(y, bytesOf(rows * n, wd));
    hints.write(mean, bytesOf(rows, sizeof(float)));
    hints.write(inv, bytesOf(rows, sizeof(float)));
    if (n == 64 && d == HIP_R_16BF && w && !mean && !b &&
        !((uintptr_t(x) | uintptr_t(w) | uintptr_t(y)) & 7))
        return launchHinted(hints, RmsHead64, d, groups(rows * 16), s, x, w, y, inv, rows, eps);
    if (n == 128 && d == HIP_R_16BF && w && !mean && !b &&
        !((uintptr_t(x) | uintptr_t(w) | uintptr_t(y)) & 7))
        return launchHinted(hints, RmsHead128, d, groups(rows * 32), s, x, w, y, inv, rows, eps);
    return launchHinted(hints, Norm, d, rows, s, x, w, b, y, mean, inv, rows, n, eps);
}
E normBackward(const void* dy, const void* x, const void* w, const float* mean, const float* inv,
               void* dx, float* dw, float* db, D d, I rows, I n, S s) {
    if (!fp(d) || !fits(rows, n) || !fits(n) || (rows && (!dy || !x || !inv || !dx)))
        return invalid;
    bool head = (n == 64 || n == 128) && d == HIP_R_16BF && w && !mean && !db &&
                !((uintptr_t(dy) | uintptr_t(x) | uintptr_t(w) | uintptr_t(dx)) & 15);
    int splitWeight = 0;
    if (dw && !mean && !db && (d == HIP_R_32F || d == HIP_R_16BF) && rows >= 256 &&
        (head || n >= 256) && n % 8 == 0 && preferColumnRmsWeight(head)) {
        if (auto e = reduceRmsWeight(RmsWeight, d, dy, x, inv, dw, rows, n, s))
            return e;
        dw = nullptr;
        splitWeight = 1;
    }
    for (float* p : {dw, db})
        if (p) {
            if (auto e = auroraFill(p, HIP_R_32F, n, 0, s))
                return e;
        }
    if (!rows || !n)
        return hipSuccess;
    // Cap active workgroups when accumulating parameter gradients so each block
    // reduces multiple rows in registers before issuing one atomicAdd per col.
    I grid = (dw || db) ? std::min<I>(256, rows) : rows;
    HintSet hints;
    int wd = width(d);
    hints.read(dy, bytesOf(rows * n, wd));
    hints.read(x, bytesOf(rows * n, wd));
    hints.read(w, bytesOf(n, wd));
    hints.read(mean, bytesOf(rows, sizeof(float)));
    hints.read(inv, bytesOf(rows, sizeof(float)));
    hints.write(dx, bytesOf(rows * n, wd));
    hints.write(dw, bytesOf(n, sizeof(float)));
    hints.write(db, bytesOf(n, sizeof(float)));
    if ((n == 128 || n == 64) && d == HIP_R_32F && !w && !dw && !mean && !db &&
        !((uintptr_t(dy) | uintptr_t(x) | uintptr_t(dx)) & 15)) {
        Kernel k = n == 128 ? RmsHead128Dx : RmsHead64Dx;
        return launchHinted(hints, k, d, groups(rows * (n / 4)), s, dy, x, w, inv, dx, rows);
    }
    if (head && !dw && (n == 128 || splitWeight)) {
        Kernel k = n == 128 ? RmsHead128Dx : RmsHead64Dx;
        return launchHinted(hints, k, d, groups(rows * (n / 8)), s, dy, x, w, inv, dx, rows);
    }
    if (db)
        return launchHinted(hints, NormGradBias, d, grid, s, dy, x, w, mean, inv, dx, dw, db,
                            rows, n);
    return launchHinted(hints, NormGrad, d, grid, s, dy, x, w, mean, inv, dx, dw, db, rows, n,
                        splitWeight);
}

E act(int kind, const void* x, const void* up, const void* dy, void* out, void* dup, D d, I n,
      bool backward, S s) {
    if (!fp(d) || !fits(n) ||
        (n && (!x || !out || (backward && !dy) || (kind == SwiGLU && (!up || (backward && !dup))))))
        return invalid;
    if (!n)
        return hipSuccess;
    HintSet hints;
    size_t sz = bytesOf(n, width(d));
    hints.read(x, sz);
    hints.read(up, sz);
    hints.read(dy, sz);
    hints.write(out, sz);
    hints.write(dup, sz);
    return launchHinted(hints, Activation, d, vecGroups(n, 4), s, x, up, dy, out, dup, n, kind);
}
E rotate(const void* x, const void* c, const void* sn, void* y, D d, I batch, I heads, I seq, I dim,
         I rot, int pairs, int bshd, float sign, S s) {
    if (!fp(d) || !shape(batch, heads, seq) || !fits(batch * heads * seq, dim) || rot < 0 ||
        rot > dim || rot % 2 || !flag(pairs) || !flag(bshd) ||
        (batch && (!x || !y || (rot && (!c || !sn)))))
        return invalid;
    if (!batch || !heads || !seq || !dim)
        return hipSuccess;
    I halfRot = rot / 2;
    I n = batch * heads * seq * (dim - halfRot);
    I w = vecWidth128(d);
    I grid = (halfRot % w == 0 && dim % w == 0)   ? vecGroups(n, w)
             : (halfRot % 4 == 0 && dim % 4 == 0) ? vecGroups(n, 4)
                                                  : groups(n);
    if (!grid)
        return hipSuccess;
    HintSet hints;
    int wd = width(d);
    size_t tensorBytes = bytesOf(batch * heads * seq * dim, wd);
    hints.read(x, tensorBytes);
    hints.write(y, tensorBytes);
    if (halfRot > 0) {
        size_t tableBytes = bytesOf(seq * halfRot, wd);
        hints.read(c, tableBytes);
        hints.read(sn, tableBytes);
    }
    // In BHSD order a power-of-two sequence wraps with a mask, avoiding
    // 64-bit division for each vector in both forward and backward.
    if (d == HIP_R_16BF && !pairs && !bshd && rot == dim && (dim == 64 || dim == 128) &&
        !(seq & (seq - 1)) && !((uintptr_t(x) | uintptr_t(c) | uintptr_t(sn) | uintptr_t(y)) & 15))
        return launchHinted(hints, dim == 64 ? RopeFull64 : RopeFull128, d, grid, s, x, c, sn, y,
                            n, seq, sign);
    return launchHinted(hints, Rope, d, grid, s, x, c, sn, y, n, heads, seq, dim, halfRot, pairs,
                        bshd, sign);
}

E embedding(const void* x, const I* ids, void* out, D d, I rows, I dim, I count, I padding,
            bool backward, S s) {
    if (!fp(d) || !fits(rows, dim) || !fits(count, dim) || !rows || padding < -1 ||
        padding >= rows || (count && (!x || !ids || !out)))
        return invalid;
    if (backward) {
        if (auto e = auroraFill(out, HIP_R_32F, rows * dim, 0, s))
            return e;
    }
    if (!count || !dim)
        return hipSuccess;
    HintSet hints;
    int wd = width(d);
    if (backward) {
        hints.read(x, bytesOf(count * dim, wd));
        hints.read(ids, bytesOf(count, sizeof(I)));
        hints.write(out, bytesOf(rows * dim, sizeof(float)));
    } else {
        hints.read(x, bytesOf(rows * dim, wd));
        hints.read(ids, bytesOf(count, sizeof(I)));
        hints.write(out, bytesOf(count * dim, wd));
    }
    return launchHinted(hints, Embed, d, groups(count * dim), s, x, ids, backward ? nullptr : out,
                        backward ? out : nullptr, rows, dim, count * dim, padding);
}
E soft(const void* x, const void* dy, void* out, D d, I outer, I n, I inner, int log, S s) {
    if (!fp(d) || !shape(outer, n, inner) || !flag(log) || (outer && (!x || !out)))
        return invalid;
    if (!outer || !n || !inner)
        return hipSuccess;
    HintSet hints;
    size_t sz = bytesOf(outer * n * inner, width(d));
    hints.read(x, sz);
    hints.read(dy, sz);
    hints.write(out, sz);
    return launchHinted(hints, Softmax, d, outer * inner, s, x, dy, out, outer * inner, n, inner,
                        log);
}
} // namespace

extern "C" {
E auroraCrossEntropyForwardBackwardDevScale(const void* x, const I* ids, float* loss, void* dx,
                                            D d, I rows, I n, I ignore, float smooth, float scale,
                                            const float* scaleDev, int grad, S s) {
    if (!fp(d) || !fits(rows, n) || !(smooth >= 0 && smooth <= 1) || !flag(grad) ||
        (rows && (!x || !ids || !loss || (grad && !dx))))
        return invalid;
    if (!rows || !n)
        return hipSuccess;
    const float* activeScaleDev = grad ? scaleDev : nullptr;
    void* activeDx = grad ? dx : nullptr;
    HintSet hints;
    size_t logitsBytes = bytesOf(rows * n, width(d));
    hints.read(x, logitsBytes);
    hints.read(ids, bytesOf(rows, sizeof(I)));
    hints.write(loss, bytesOf(rows, sizeof(float)));
    hints.write(activeDx, logitsBytes);
    hints.read(activeScaleDev, sizeof(float));
    return launchHinted(hints, CE, d, rows, s, x, ids, loss, activeDx, rows, n, ignore, smooth,
                        scale, activeScaleDev);
}
E auroraCrossEntropyForwardBackward(const void* x, const I* ids, float* loss, void* dx, D d, I rows,
                                    I n, I ignore, float smooth, float scale, int grad, S s) {
    return auroraCrossEntropyForwardBackwardDevScale(x, ids, loss, dx, d, rows, n, ignore, smooth,
                                                     scale, nullptr, grad, s);
}

E auroraRmsNormForward(const void* x, const void* w, void* y, float* inv, D d, I r, I n, float eps,
                       S s) {
    return normForward(x, w, nullptr, y, nullptr, inv, d, r, n, eps, s);
}
E auroraLayerNormForward(const void* x, const void* w, const void* b, void* y, float* mu,
                         float* inv, D d, I r, I n, float eps, S s) {
    if (r && !mu)
        return invalid;
    return normForward(x, w, b, y, mu, inv, d, r, n, eps, s);
}
E auroraRmsNormBackward(const void* dy, const void* x, const void* w, const float* inv, void* dx,
                        float* dw, D d, I r, I n, S s) {
    return normBackward(dy, x, w, nullptr, inv, dx, dw, nullptr, d, r, n, s);
}
E auroraResidualRmsNormForward(const void* residual, const void* addend, const void* w,
                               void* sumOut, void* normOut, float* inv, D d, I r, I n, float eps,
                               S s) {
    if (!fp(d) || !fits(r, n) || !(eps >= 0) ||
        (r && (!n || !residual || !addend || !sumOut || !normOut || !inv)))
        return invalid;
    if (!r || !n)
        return hipSuccess;
    HintSet hints;
    int wd = width(d);
    size_t matBytes = bytesOf(r * n, wd);
    hints.read(residual, matBytes);
    hints.read(addend, matBytes);
    hints.read(w, bytesOf(n, wd));
    hints.write(sumOut, matBytes);
    hints.write(normOut, matBytes);
    hints.write(inv, bytesOf(r, sizeof(float)));
    return launchHinted(hints, ResidualRmsNorm, d, r, s, residual, addend, w, sumOut, normOut, inv,
                        r, n, eps);
}
E auroraResidualRmsNormBackward(const void* dnorm, const void* dsumNext, const void* sumIn,
                                const void* w, const float* inv, void* dsumOut, float* dw, D d, I r,
                                I n, S s) {
    if (!fp(d) || !fits(r, n) || !fits(n) || (r && (!n || !dnorm || !sumIn || !inv || !dsumOut)))
        return invalid;
    if (dw) {
        if (auto e = auroraFill(dw, HIP_R_32F, n, 0, s))
            return e;
    }
    if (!r || !n)
        return hipSuccess;
    I grid = dw ? std::min<I>(256, r) : r;
    HintSet hints;
    int wd = width(d);
    size_t matBytes = bytesOf(r * n, wd);
    hints.read(dnorm, matBytes);
    hints.read(dsumNext, matBytes);
    hints.read(sumIn, matBytes);
    hints.read(w, bytesOf(n, wd));
    hints.read(inv, bytesOf(r, sizeof(float)));
    hints.write(dsumOut, matBytes);
    hints.write(dw, bytesOf(n, sizeof(float)));
    return launchHinted(hints, ResidualRmsNormGrad, d, grid, s, dnorm, dsumNext, sumIn, w, inv,
                        dsumOut, dw, r, n);
}
E auroraResidualRmsNormForwardMixed(const void* residual, const void* addend, const void* weight,
                                    void* sumOut, void* normOut, float* rstd, D residualDtype,
                                    D addendDtype, D weightDtype, D normOutDtype, I r, I n,
                                    float eps, S s) {
    if (!fp(residualDtype) || !fp(addendDtype) || !fp(weightDtype) || !fp(normOutDtype) ||
        !fits(r, n) || !(eps >= 0) ||
        (r && (!n || !residual || !addend || !sumOut || !normOut || !rstd)))
        return invalid;
    if (!r || !n)
        return hipSuccess;
    if ((sumOut == addend && width(residualDtype) != width(addendDtype)) ||
        (normOut == sumOut && width(normOutDtype) != width(residualDtype)) ||
        (normOut == residual && width(normOutDtype) != width(residualDtype)) ||
        (normOut == addend && width(normOutDtype) != width(addendDtype)))
        return invalid;
    if (residualDtype == addendDtype && residualDtype == weightDtype &&
        residualDtype == normOutDtype) {
        return auroraResidualRmsNormForward(residual, addend, weight, sumOut, normOut, rstd,
                                            residualDtype, r, n, eps, s);
    }
    HintSet hints;
    hints.read(residual, bytesOf(r * n, width(residualDtype)));
    hints.read(addend, bytesOf(r * n, width(addendDtype)));
    hints.read(weight, bytesOf(n, width(weightDtype)));
    hints.write(sumOut, bytesOf(r * n, width(residualDtype)));
    hints.write(normOut, bytesOf(r * n, width(normOutDtype)));
    hints.write(rstd, bytesOf(r, sizeof(float)));
    if (residualDtype == HIP_R_32F &&
        (addendDtype == HIP_R_16BF || addendDtype == HIP_R_16F) && normOutDtype == addendDtype) {
        return launchHinted(hints, ResidualRmsNormF32Low, addendDtype, r, s, residual, addend,
                            weight, sumOut, normOut, rstd, int(weightDtype), r, n, eps);
    }
    return launchHinted(hints, ResidualRmsNormMixed, HIP_R_32F, r, s, residual, addend, weight,
                        sumOut, normOut, rstd, int(residualDtype), int(addendDtype),
                        int(weightDtype), int(normOutDtype), r, n, eps);
}
E auroraResidualRmsNormBackwardMixed(const void* dNorm, const void* dSumNext, const void* sumIn,
                                     const void* weight, const float* rstd, void* dSumOut,
                                     void* dAddendOut, float* dWeight, D residualDtype,
                                     D addendDtype, D weightDtype, D dNormDtype, I r, I n, S s) {
    if (!fp(residualDtype) || !fp(addendDtype) || !fp(weightDtype) || !fp(dNormDtype) ||
        !fits(r, n) || !fits(n) || (r && (!n || !dNorm || !sumIn || !rstd || !dSumOut)))
        return invalid;
    if (r && n &&
        ((dAddendOut && dAddendOut == dNorm && width(addendDtype) != width(dNormDtype)) ||
         (dAddendOut && dAddendOut == dSumOut && width(addendDtype) != width(residualDtype)) ||
         (dAddendOut && dSumNext && dAddendOut == dSumNext &&
          width(addendDtype) != width(residualDtype)) ||
         (dAddendOut && dAddendOut == sumIn && width(addendDtype) != width(residualDtype)) ||
         (dSumOut == dNorm && width(residualDtype) != width(dNormDtype))))
        return invalid;
    if (residualDtype == weightDtype && residualDtype == dNormDtype && !dAddendOut) {
        return auroraResidualRmsNormBackward(dNorm, dSumNext, sumIn, weight, rstd, dSumOut,
                                             dWeight, residualDtype, r, n, s);
    }
    int splitWeight = 0;
    // Read both inputs before the row kernel can overwrite them through
    // an aliased output. In particular, dAddendOut may be dNorm.
    if (dWeight && residualDtype == HIP_R_32F && dNormDtype == HIP_R_16BF &&
        (!dAddendOut || addendDtype == dNormDtype) && r >= 256 && n >= 256 && n % 8 == 0 &&
        preferColumnRmsWeight()) {
        if (auto e = reduceRmsWeight(ResidualRmsWeight, dNormDtype, dNorm, sumIn, rstd, dWeight,
                                     r, n, s))
            return e;
        dWeight = nullptr;
        splitWeight = 1;
    }
    if (dWeight) {
        if (auto e = auroraFill(dWeight, HIP_R_32F, n, 0, s))
            return e;
    }
    if (!r || !n)
        return hipSuccess;
    I grid = dWeight ? std::min<I>(256, r) : r;
    HintSet hints;
    hints.read(dNorm, bytesOf(r * n, width(dNormDtype)));
    hints.read(dSumNext, bytesOf(r * n, width(residualDtype)));
    hints.read(sumIn, bytesOf(r * n, width(residualDtype)));
    hints.read(weight, bytesOf(n, width(weightDtype)));
    hints.read(rstd, bytesOf(r, sizeof(float)));
    hints.write(dSumOut, bytesOf(r * n, width(residualDtype)));
    hints.write(dAddendOut, bytesOf(r * n, width(addendDtype)));
    hints.write(dWeight, bytesOf(n, sizeof(float)));
    if (residualDtype == HIP_R_32F &&
        (dNormDtype == HIP_R_16BF || dNormDtype == HIP_R_16F) &&
        (!dAddendOut || addendDtype == dNormDtype)) {
        return launchHinted(hints, ResidualRmsNormGradF32Low, dNormDtype, grid, s, dNorm, dSumNext,
                            sumIn, weight, rstd, dSumOut, dAddendOut, dWeight, int(weightDtype), r,
                            n, splitWeight);
    }
    return launchHinted(hints, ResidualRmsNormGradMixed, HIP_R_32F, grid, s, dNorm, dSumNext,
                        sumIn, weight, rstd, dSumOut, dAddendOut, dWeight, int(residualDtype),
                        int(addendDtype), int(weightDtype), int(dNormDtype), r, n);
}
E auroraLayerNormBackward(const void* dy, const void* x, const void* w, const float* mu,
                          const float* inv, void* dx, float* dw, float* db, D d, I r, I n, S s) {
    if (r && !mu)
        return invalid;
    return normBackward(dy, x, w, mu, inv, dx, dw, db, d, r, n, s);
}

E auroraSwigluForward(const void* x, const void* up, void* y, D d, I n, S s) {
    return act(SwiGLU, x, up, nullptr, y, nullptr, d, n, false, s);
}
E auroraSwigluBackward(const void* dy, const void* x, const void* up, void* dx, void* dup, D d, I n,
                       S s) {
    return act(SwiGLU, x, up, dy, dx, dup, d, n, true, s);
}
E auroraSiluForward(const void* x, void* y, D d, I n, S s) {
    return act(SiLU, x, nullptr, nullptr, y, nullptr, d, n, false, s);
}
E auroraSiluBackward(const void* dy, const void* x, void* dx, D d, I n, S s) {
    return act(SiLU, x, nullptr, dy, dx, nullptr, d, n, true, s);
}
E auroraReluForward(const void* x, void* y, D d, I n, S s) {
    return act(ReLU, x, nullptr, nullptr, y, nullptr, d, n, false, s);
}
E auroraReluBackward(const void* dy, const void* x, void* dx, D d, I n, S s) {
    return act(ReLU, x, nullptr, dy, dx, nullptr, d, n, true, s);
}
E auroraGeluForward(const void* x, void* y, D d, I n, int approx, S s) {
    if (!flag(approx))
        return invalid;
    return act(approx ? GeluTanh : Gelu, x, nullptr, nullptr, y, nullptr, d, n, false, s);
}
E auroraGeluBackward(const void* dy, const void* x, void* dx, D d, I n, int approx, S s) {
    if (!flag(approx))
        return invalid;
    return act(approx ? GeluTanh : Gelu, x, nullptr, dy, dx, nullptr, d, n, true, s);
}
E auroraRopeForward(const void* x, const void* c, const void* sn, void* y, D d, I batch, I heads,
                    I seq, I dim, I rot, int pairs, int bshd, S s) {
    return rotate(x, c, sn, y, d, batch, heads, seq, dim, rot, pairs, bshd, 1.f, s);
}
E auroraRopeBackward(const void* dy, const void* c, const void* sn, void* dx, D d, I batch, I heads,
                     I seq, I dim, I rot, int pairs, int bshd, S s) {
    return rotate(dy, c, sn, dx, d, batch, heads, seq, dim, rot, pairs, bshd, -1.f, s);
}
E auroraEmbeddingForward(const void* w, const I* ids, void* out, D d, I r, I dim, I n, I pad, S s) {
    return embedding(w, ids, out, d, r, dim, n, pad, false, s);
}
E auroraEmbeddingBackward(const void* g, const I* ids, void* out, D d, I r, I dim, I n, I pad,
                          S s) {
    return embedding(g, ids, out, d, r, dim, n, pad, true, s);
}

E auroraAdamWStep(void* p, const void* g, float* m, float* v, float* master, D d, D gt, I n,
                  float lr, float b1, float b2, float eps, float wd, float bc1, float bc2,
                  float scale, S s) {
    if (!fp(d) || !fp(gt) || !fits(n) || (n && (!p || !g || !m || !v)) ||
        !(lr >= 0 && b1 >= 0 && b1 < 1 && b2 >= 0 && b2 < 1 && eps >= 0 && wd >= 0 && bc1 > 0 &&
          bc2 > 0))
        return invalid;
    if (!n)
        return hipSuccess;
    HintSet hints;
    hints.write(p, bytesOf(n, width(d)));
    hints.read(g, bytesOf(n, width(gt)));
    hints.write(m, bytesOf(n, sizeof(float)));
    hints.write(v, bytesOf(n, sizeof(float)));
    hints.write(master, bytesOf(n, sizeof(float)));
    return launchHinted(hints, Adam, d, vecGroups(n, 4), s, p, g, m, v, master, int(gt), n, lr, b1,
                        b2, eps, wd, bc1, bc2, scale);
}
E auroraAdamWMultiTensorStep(const AuroraAdamWTensorDesc* tensors, int count, D d, D gt, float lr,
                             const float* lrDevice, float b1, float b2, float eps, float wd,
                             float fallbackStep, float scale, S s) {
    return auroraAdamWMultiTensorStepScaled(tensors, count, d, gt, lr, lrDevice, b1, b2, eps,
                                             wd, fallbackStep, scale, nullptr, s);
}
E auroraAdamWMultiTensorStepScaled(const AuroraAdamWTensorDesc* tensors, int count, D d, D gt, float lr,
                             const float* lrDevice, float b1, float b2, float eps, float wd,
                             float fallbackStep, float scale, const float* scaleDevice, S s) {
    if (!fp(d) || !fp(gt) || count < 0 || count > AURORA_ADAMW_BATCH_MAX ||
        (count && !tensors) ||
        !((lrDevice || lr >= 0) && b1 >= 0 && b1 < 1 && b2 >= 0 && b2 < 1 && eps >= 0 && wd >= 0))
        return invalid;
    if (!count)
        return hipSuccess;
    AdamWBatch batch{};
    I totalElems = 0;
    for (int i = 0; i < count; ++i) {
        const auto& t = tensors[i];
        if (!fits(t.n))
            return invalid;
        if (!t.n)
            continue;
        if (!t.param || !t.grad || !t.expAvg || !t.expAvgSq || (!t.step && !(fallbackStep > 0)))
            return invalid;
        batch.items[batch.count++] = t;
        if (totalElems <= INT64_MAX - t.n)
            totalElems += t.n;
        else
            totalElems = INT64_MAX;
    }
    if (!batch.count)
        return hipSuccess;
    I chunkElems = 4 * I(block); // 1024 elements/chunk (multiple of 4 for Vec4 alignment).
    while (totalElems / chunkElems > 16384 && chunkElems < 65536)
        chunkElems *= 2;
    batch.chunkElems = chunkElems;
    I acc = 0;
    for (int i = 0; i < batch.count; ++i) {
        acc += (batch.items[i].n + chunkElems - 1) / chunkElems;
        batch.chunkEnd[i] = acc;
    }
    return launch(AdamMulti, d, acc, s, batch, int(gt), lr, lrDevice, b1, b2, eps, wd, fallbackStep,
                  scale, scaleDevice);
}
E auroraMultiTensorNormSq(const AuroraMultiTensorItem* items, int count, D d, float* outSquares,
                          S s) {
    if (!fp(d) || count < 0 || count > AURORA_MULTI_TENSOR_MAX || (count && (!items || !outSquares)))
        return invalid;
    if (!count)
        return hipSuccess;
    MultiTensorBatch batch{};
    I w = vecWidth128(d);
    I baseChunk = I(block) * w;
    I acc = 0;
    for (int i = 0; i < count; ++i) {
        const auto& it = items[i];
        if (!fits(it.n) || it.outIndex < 0)
            return invalid;
        if (!it.n)
            continue;
        if (!it.ptr)
            return invalid;
        I chunks = (it.n + baseChunk - 1) / baseChunk;
        I cElems = baseChunk;
        // FP32 adapter gradients through rank 16 x 16384 fit in two
        // groups. With zero-initialized foreach outputs, adding two
        // nonnegative partials gives the same result in either order.
        // More atomics can move the clip scale by an ulp and change
        // later BF16 updates. Keep large dense reductions parallel.
        const I limit = d == HIP_R_32F && it.n <= 256 * 1024 ? 2 : 128;
        if (chunks > limit) {
            cElems = ((it.n + limit - 1) / limit + w - 1) / w * w;
            chunks = (it.n + cElems - 1) / cElems;
        }
        int idx = batch.count++;
        batch.items[idx] = it;
        batch.chunkElems[idx] = cElems;
        acc += chunks;
        batch.chunkEnd[idx] = acc;
    }
    if (!batch.count)
        return hipSuccess;
    return launch(MultiNormSq, d, acc, s, batch, outSquares);
}
E auroraMultiTensorPointwise(const AuroraMultiTensorItem* items, int count, D d, int op,
                             float hostScalar, const void* deviceScalar, D scalarDtype, S s) {
    if (!fp(d) || count < 0 || count > AURORA_MULTI_TENSOR_MAX || (count && !items) ||
        op < AURORA_MT_ZERO || op > AURORA_MT_MUL_SCALAR || (deviceScalar && !fp(scalarDtype)))
        return invalid;
    if (!count)
        return hipSuccess;
    MultiTensorBatch batch{};
    I w = vecWidth128(d);
    I baseChunk = I(block) * w;
    I acc = 0;
    for (int i = 0; i < count; ++i) {
        const auto& it = items[i];
        if (!fits(it.n))
            return invalid;
        if (!it.n)
            continue;
        if (!it.ptr)
            return invalid;
        I chunks = (it.n + baseChunk - 1) / baseChunk;
        I cElems = baseChunk;
        if (chunks > 512) {
            cElems = ((it.n + 511) / 512 + w - 1) / w * w;
            chunks = (it.n + cElems - 1) / cElems;
        }
        int idx = batch.count++;
        batch.items[idx] = it;
        batch.chunkElems[idx] = cElems;
        acc += chunks;
        batch.chunkEnd[idx] = acc;
    }
    if (!batch.count)
        return hipSuccess;
    return launch(MultiPointwise, d, acc, s, batch, op, hostScalar, deviceScalar, int(scalarDtype));
}
E auroraGradNormSq(const void* x, D d, I n, float* total, S s) {
    if (!fp(d) || !fits(n) || (n && (!x || !total)))
        return invalid;
    if (!n)
        return hipSuccess;
    HintSet hints;
    hints.read(x, bytesOf(n, width(d)));
    hints.write(total, sizeof(float));
    // Cap active workgroups so every core stays saturated via the grid-stride
    // loop without turning the single-float atomicAdd into a 65k-block CAS storm.
    return launchHinted(hints, NormSq, d, std::min<I>(256, groups(n)), s, x, n, total);
}
E auroraScaleInplace(void* x, D d, I n, const float* total, float limit, S s) {
    if (!fp(d) || !fits(n) || !(limit >= 0) || (n && (!x || !total)))
        return invalid;
    if (!n)
        return hipSuccess;
    HintSet hints;
    hints.write(x, bytesOf(n, width(d)));
    hints.read(total, sizeof(float));
    return launchHinted(hints, Scale, d, vecGroups(n, vecWidth128(d)), s, x, n, total, limit);
}

E auroraCast(const void* x, void* out, int from, int to, I n, S s) {
    if (!width(from) || !width(to) || !fits(n) || (n && (!x || !out)))
        return invalid;
    if (!n)
        return hipSuccess;
    if (from == to)
        return auroraStridedCopy(x, out, from, 0, nullptr, nullptr, nullptr, n, s);
    HintSet hints;
    hints.read(x, bytesOf(n, width(from)));
    hints.write(out, bytesOf(n, width(to)));
    return launchHinted(hints, Convert, from, groups(n), s, x, out, from, to, n);
}
E auroraStridedCopy(const void* x, void* out, int d, int rank, const I* sizes, const I* a,
                    const I* b, I n, S s) {
    Layout l{};
    if (!width(d) || !fits(n) || (n && (!x || !out)) ||
        !layoutFor(l, rank, sizes, a, b, n, width(d), true))
        return invalid;
    if (!n)
        return hipSuccess;
    HintSet hints;
    if (rank == 0) {
        size_t sz = bytesOf(n, width(d));
        hints.read(x, sz);
        hints.write(out, sz);
    }
    return launchHinted(hints, Copy, d, groups(n), s, x, out, l, n);
}
E auroraFill(void* out, int d, I n, double scalar, S s) {
    if (!width(d) || !fits(n) || (n && !out))
        return invalid;
    // Narrow the scalar once on the CPU. The shader only copies bits, so
    // accepting a double here does not require FP64 device capabilities.
    uint64_t bits = 0;
    auto encode = [&](auto value) { std::memcpy(&bits, &value, sizeof(value)); };
    switch (d) {
    case HIP_R_32F:
        encode(float(scalar));
        break;
    case HIP_R_16F:
        encode(_Float16(scalar));
        break;
    case HIP_R_16BF:
        encode(hip_bfloat16(scalar));
        break;
    case AURORA_BOOL:
        bits = scalar != 0;
        break;
    default:
        if (!(scalar >= -0x1p63 && scalar < 0x1p63))
            return invalid;
        bits = uint64_t(I(scalar));
    }
    if (!n)
        return hipSuccess;
    HintSet hints;
    hints.write(out, bytesOf(n, width(d)));
    return launchHinted(hints, Fill, d, groups(n), s, out, n, bits);
}
E auroraBinaryOp(const void* x, const void* y, void* out, D d, int op, float alpha, float scalar,
                 int rank, const I* sizes, const I* a, const I* b, I n, S s) {
    Layout l{};
    if (!fp(d) || !fits(n) || op < AURORA_ADD || op > AURORA_MIN || (n && (!x || !out)) ||
        (rank && y && !b) || !layoutFor(l, rank, sizes, a, b, n, width(d)))
        return invalid;
    if (!n)
        return hipSuccess;
    HintSet hints;
    if (rank == 0) {
        size_t inSz = bytesOf(n, width(d));
        int outWd = (op >= AURORA_EQ && op <= AURORA_GE) ? 1 : width(d);
        hints.read(x, inSz);
        hints.read(y, inSz);
        hints.write(out, bytesOf(n, outWd));
    }
    return launchHinted(hints, Binary, d, groups(n), s, x, y, out, op, alpha, scalar, l, n);
}
E auroraUnaryOp(const void* x, void* out, D d, int op, float lo, float hi, I n, S s) {
    if (!fp(d) || !fits(n) || op < AURORA_NEG || op > AURORA_CLAMP || (n && (!x || !out)))
        return invalid;
    if (!n)
        return hipSuccess;
    HintSet hints;
    int outWd = (op == AURORA_ISNAN || op == AURORA_ISINF) ? 1 : width(d);
    hints.read(x, bytesOf(n, width(d)));
    hints.write(out, bytesOf(n, outWd));
    return launchHinted(hints, Unary, d, groups(n), s, x, out, op, lo, hi, n);
}
E auroraWhere(const uint8_t* c, const void* x, const void* y, void* out, int d, I n, S s) {
    if (!width(d) || !fits(n) || (n && (!c || !x || !y || !out)))
        return invalid;
    if (!n)
        return hipSuccess;
    HintSet hints;
    size_t sz = bytesOf(n, width(d));
    hints.read(c, bytesOf(n, sizeof(uint8_t)));
    hints.read(x, sz);
    hints.read(y, sz);
    hints.write(out, sz);
    return launchHinted(hints, Where, d, groups(n), s, c, x, y, out, n);
}
E auroraReduceAxis(const void* x, void* out, I* ids, D d, int op, I outer, I n, I inner, S s) {
    if (!fp(d) || !shape(outer, n, inner) || op < AURORA_SUM || op > AURORA_ARGMAX ||
        (outer && (!x || (op == AURORA_ARGMAX ? !ids : !out))))
        return invalid;
    if (!outer || !n || !inner)
        return hipSuccess;
    HintSet hints;
    int wd = width(d);
    hints.read(x, bytesOf(outer * n * inner, wd));
    hints.write(out, bytesOf(outer * inner, wd));
    if (op >= AURORA_REDUCE_MAX)
        hints.write(ids, bytesOf(outer * inner, sizeof(I)));
    return launchHinted(hints, Reduce, d, outer * inner, s, x, out, ids, op, outer * inner, n,
                        inner);
}
E auroraSoftmaxForward(const void* x, void* y, D d, I outer, I n, I inner, int log, S s) {
    return soft(x, nullptr, y, d, outer, n, inner, log, s);
}
E auroraSoftmaxBackward(const void* dy, const void* y, void* dx, D d, I outer, I n, I inner,
                        int log, S s) {
    if (outer && !dy)
        return invalid;
    return soft(y, dy, dx, d, outer, n, inner, log, s);
}
} // extern "C"
