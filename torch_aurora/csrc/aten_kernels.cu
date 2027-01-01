// Shared launch ABI. Only hipcc sees the device code below.
#include <hip/hip_runtime.h>
namespace ta {
using I = long long;
enum Type { F32, F16, BF16, I32, I64, BOOL, BYTE };
enum Op {
    Copy,
    Fill,
    Add,
    Sub,
    Mul,
    Div,
    Pow,
    BitAnd,
    BitOr,
    LogicalAnd,
    LogicalOr,
    NanToNum,
    IsNan,
    IsInf,
    IsFinite,
    Maximum,
    Minimum,
    Floor,
    Ceil,
    Round,
    Trunc,
    FloorDiv,
    Fmod,
    Remainder,
    Neg,
    Abs,
    Exp,
    Expm1,
    Softplus,
    DSoftplus,
    Log,
    Sqrt,
    Rsqrt,
    Sin,
    Cos,
    Clamp,
    Mask,
    Where,
    Eq,
    Ne,
    Lt,
    Le,
    Gt,
    Ge,
    BitNot,
    LogicalNot,
    Addcmul,
    Addcdiv,
    Lerp,
    Silu,
    DSilu,
    Gelu,
    DGelu,
    Relu,
    Threshold,
    Tanh,
    DTanh,
    Sigmoid,
    DSigmoid,
    Arange,
    Triu,
    Tril,
    Uniform,
    Normal,
    Bernoulli,
    All,
    Any,
    Sum,
    Mean,
    Max,
    Min,
    Norm,
    Softmax,
    LogSoftmax,
    DSoftmax,
    DLogSoftmax
};
struct View {
    I size[8], stride[8];
    int rank;
};
struct Args {
    I n, width, inner;
    int op, out, a, b, c;
    float x, y, z;
    unsigned long long seed, offset;
};
void point(hipStream_t, Args, void *, const void *, const void *, const void *);
void strided(hipStream_t, Args, void *, const void *, View, View);
bool mul_columns(hipStream_t, const void *, const float *, float *, int, unsigned, unsigned,
                 unsigned, unsigned, unsigned);
void sum_columns(hipStream_t, const void *, void *, unsigned, unsigned, unsigned, int, int);
void reduce(hipStream_t, Args, void *, const void *, const void *, void *);
void scan(hipStream_t, Args, void *, const void *);
void histc_int(hipStream_t, I, const int *, int *, I, I, I);
struct IndexPlan {
    View base;
    I size[4], stride[4];
    int count;
};
struct Conv {
    I batch, channels, h, w, kh, kw, oh, ow, sh, sw, ph, pw, dh, dw;
    I d, kd, od, sd, pd, dd;
};
struct Resize {
    I n, h, w, oh, ow, d, od;
    float sy, sx, sz, offset;
    int type, linear;
};
void interpolate(hipStream_t, Resize, void *, const void *, bool, bool);
struct EagerAdamBF16 {
    I n;
    float decay, sign, delta1, beta2, delta2, correction, eps, step;
};
void eager_adam_bf16(hipStream_t, EagerAdamBF16, void *, const void *, void *, void *);
struct Adam {
    I n;
    int param, grad, moment;
    float lr, beta1, beta2, decay, eps, sign;
};
void indexed(hipStream_t, Args, IndexPlan, void *, const void *, const void *const *);
void compact_mask(hipStream_t, Args, View, void *, const void *, const void *, const void *);
void order(hipStream_t, Args, void *, const void *, void *, void *);
void sample(hipStream_t, Args, void *, void *);
void membership(hipStream_t, Args, void *, const void *, const void *);
void columns(hipStream_t, Args, Conv, void *, const void *);
void unscale(hipStream_t, Args, void *, void *, const void *);
void update_scale(hipStream_t, Args, void *, void *, const void *);
void scaled_adam(hipStream_t, Adam, void *, void *, void *, void *, const void *, const void *,
                 const void *);
void scale_cast(hipStream_t, I, void *, const void *, int);
void gather(hipStream_t, Args, void *, const void *, const void *, I, I, bool);
void loss(hipStream_t, Args, void *, const void *, const void *, const void *, void *, const void *, I);
#ifndef TORCH_AURORA_DECLARATIONS
#include <aurora/dispatch_hints.h>
#include <cstdint>
__device__ inline float load(const void *p, int type, I i) {
    switch (type) {
    case F32:
        return ((const float *)p)[i];
    case F16:
        return ((const _Float16 *)p)[i];
    case BF16:
        return __uint_as_float((unsigned)((const unsigned short *)p)[i] << 16);
    case I32:
        return ((const int *)p)[i];
    case I64:
        return ((const I *)p)[i];
    default:
        return ((const unsigned char *)p)[i];
    }
}
__device__ inline unsigned short bf16_bits(float v) {
    unsigned u = __float_as_uint(v);
    return (u & 0x7fffffff) > 0x7f800000 ? 0x7fc0 : (u + 32767 + ((u >> 16) & 1)) >> 16;
}
__device__ inline void store(void *p, int type, I i, float v) {
    switch (type) {
    case F32:
        ((float *)p)[i] = v;
        break;
    case F16:
        ((_Float16 *)p)[i] = v;
        break;
    case BF16: {
        ((unsigned short *)p)[i] = bf16_bits(v);
        break;
    }
    case I32:
        ((int *)p)[i] = (int)v;
        break;
    case I64:
        ((I *)p)[i] = (I)v;
        break;
    default:
        ((unsigned char *)p)[i] = type == BOOL ? v != 0 : (unsigned char)v;
    }
}
__device__ inline I index(const void *p, int type, I i) {
    return type == I64 ? ((const I *)p)[i] : ((const int *)p)[i];
}
__device__ inline void transfer(void *dst, int out, I i, const void *src, int in, I j) {
    if (out == in && (in == BF16 || in == F16))
        ((unsigned short *)dst)[i] = ((const unsigned short *)src)[j];
    else if ((in == I64 || in == I32) && out == I64)
        ((I *)dst)[i] = index(src, in, j);
    else if ((in == I64 || in == I32) && out == I32)
        ((int *)dst)[i] = (int)index(src, in, j);
    else
        store(dst, out, i, load(src, in, j));
}
__device__ inline I address(const View &v, I i) {
    I pos = 0;
    for (int d = v.rank - 1; d >= 0; --d) {
        pos += i % v.size[d] * v.stride[d];
        i /= v.size[d];
    }
    return v.rank ? pos : i;
}
__device__ inline float random01(unsigned long long seed, unsigned long long i) {
    unsigned long long x = seed + 0x9e3779b97f4a7c15ULL * (i + 1);
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return ((unsigned)((x ^ (x >> 31)) >> 41) + 0.5f) * 0x1p-23f;
}
#define EACH(nitems)                                                                                   \
    for (I i = I(blockIdx.x) * blockDim.x + threadIdx.x; i < (nitems); i += I(gridDim.x) * blockDim.x)
// The common strided copy fits in 128 bytes of Vulkan push constants.
// Keeping this metadata inline avoids allocating argument rings as the
// queue depth varies across training iterations.
struct Compact {
    unsigned size[8], src[8], dst[8];
    int rank, in, out;
};
__global__ void compact_kernel(void *dst, const void *src, unsigned n, Compact v) {
    EACH(n) {
        unsigned k = (unsigned)i;
        I in = 0, out = 0;
        for (int d = v.rank - 1; d >= 0; --d) {
            unsigned p = k % v.size[d];
            k /= v.size[d];
            in += I(p) * v.src[d];
            out += I(p) * v.dst[d];
        }
        transfer(dst, v.out, out, src, v.in, in);
    }
}
__global__ void copy_kernel(Args t, void *dst, const void *src, View out, View in) {
    EACH(t.n) transfer(dst, t.out, address(out, i), src, t.a, address(in, i));
}
// Vector loads are legal only for aligned, dense operands. Keep offsets wide
// even when the vector count fits in a 32-bit grid.
// Native Clang vectors explicitly request a single aligned SPIR-V load/store.
using Float4 = float __attribute__((ext_vector_type(4)));
using Uint4 = unsigned __attribute__((ext_vector_type(4)));
using Uint2 = unsigned __attribute__((ext_vector_type(2)));
__global__ void compact_vec16_kernel(Uint4 *dst, const Uint4 *src, unsigned n, Compact v) {
    EACH(n) {
        unsigned k = (unsigned)i;
        I in = 0, out = 0;
        for (int d = v.rank - 1; d >= 0; --d) {
            unsigned p = k % v.size[d];
            k /= v.size[d];
            in += I(p) * v.src[d];
            out += I(p) * v.dst[d];
        }
        dst[out] = src[in];
    }
}
__global__ void transpose_tile16_u16_kernel(unsigned short *dst, const unsigned short *src,
                                            unsigned rows, unsigned cols, unsigned dst_ld,
                                            unsigned src_ld) {
    __shared__ unsigned short tile[16][17];
    unsigned c0 = blockIdx.x * 16, r0 = blockIdx.y * 16;
    unsigned tx = threadIdx.x, ty = threadIdx.y;
    if (r0 + tx < rows && c0 + ty < cols)
        tile[tx][ty] = src[I(c0 + ty) * src_ld + (r0 + tx)];
    __syncthreads();
    if (r0 + ty < rows && c0 + tx < cols)
        dst[I(r0 + ty) * dst_ld + (c0 + tx)] = tile[ty][tx];
}
__global__ void transpose_tile16_u32_kernel(unsigned *dst, const unsigned *src, unsigned rows,
                                            unsigned cols, unsigned dst_ld, unsigned src_ld) {
    __shared__ unsigned tile[16][17];
    unsigned c0 = blockIdx.x * 16, r0 = blockIdx.y * 16;
    unsigned tx = threadIdx.x, ty = threadIdx.y;
    if (r0 + tx < rows && c0 + ty < cols)
        tile[tx][ty] = src[I(c0 + ty) * src_ld + (r0 + tx)];
    __syncthreads();
    if (r0 + ty < rows && c0 + tx < cols)
        dst[I(r0 + ty) * dst_ld + (c0 + tx)] = tile[ty][tx];
}
__device__ inline float unpack(unsigned short x, int type) {
    return type == F16 ? float(__builtin_bit_cast(_Float16, x)) : __uint_as_float(unsigned(x) << 16);
}
__device__ inline unsigned short pack(float x, int type) {
    return type == F16 ? __builtin_bit_cast(unsigned short, _Float16(x)) : bf16_bits(x);
}
struct Float8 {
    Float4 lo, hi;
};
__device__ inline Float4 read4(const void *p, int type, I i, float scalar = 0) {
    if (type < 0)
        return Float4{scalar, scalar, scalar, scalar};
    if (type == F32)
        return ((const Float4 *)p)[i];
    Uint2 v = ((const Uint2 *)p)[i];
    return Float4{unpack(v.x, type), unpack(v.x >> 16, type), unpack(v.y, type),
                  unpack(v.y >> 16, type)};
}
__device__ inline void write4(void *p, int type, I i, Float4 v) {
    if (type == F32)
        ((Float4 *)p)[i] = v;
    else
        ((Uint2 *)p)[i] = Uint2{pack(v.x, type) | (unsigned(pack(v.y, type)) << 16),
                                pack(v.z, type) | (unsigned(pack(v.w, type)) << 16)};
}
__device__ inline Float8 read8_16(const void *p, int type, I i, float scalar = 0) {
    if (type < 0)
        return {Float4{scalar, scalar, scalar, scalar}, Float4{scalar, scalar, scalar, scalar}};
    Uint4 v = ((const Uint4 *)p)[i];
    return {Float4{unpack(v.x, type), unpack(v.x >> 16, type), unpack(v.y, type),
                   unpack(v.y >> 16, type)},
            Float4{unpack(v.z, type), unpack(v.z >> 16, type), unpack(v.w, type),
                   unpack(v.w >> 16, type)}};
}
__device__ inline void write8_16(void *p, int type, I i, Float8 v) {
    ((Uint4 *)p)[i] = Uint4{pack(v.lo.x, type) | (unsigned(pack(v.lo.y, type)) << 16),
                            pack(v.lo.z, type) | (unsigned(pack(v.lo.w, type)) << 16),
                            pack(v.hi.x, type) | (unsigned(pack(v.hi.y, type)) << 16),
                            pack(v.hi.z, type) | (unsigned(pack(v.hi.w, type)) << 16)};
}
__global__ void copy16_kernel(Uint4 *dst, const Uint4 *src, I n) {
    EACH(n) dst[i] = src[i];
}
__global__ void cast8_kernel(void *dst, const void *src, I n, int out, int in) {
    EACH(n) {
        Float8 v;
        if (in == F32) {
            v.lo = ((const Float4 *)src)[2 * i];
            v.hi = ((const Float4 *)src)[2 * i + 1];
        } else {
            v = read8_16(src, in, i);
        }
        if (out == F32) {
            ((Float4 *)dst)[2 * i] = v.lo;
            ((Float4 *)dst)[2 * i + 1] = v.hi;
        } else {
            write8_16(dst, out, i, v);
        }
    }
}
__global__ void mul_columns_kernel(const void *x, const Float4 *w, Float4 *dst, int type,
                                   unsigned count, unsigned width, unsigned heads,
                                   unsigned seq, unsigned dim) {
    EACH(count) {
        unsigned j = unsigned(i);
        if (heads) {
            // Logical BHSD, physical BSHD. All offsets count groups of four.
            unsigned row = j / dim;
            unsigned h = row / seq;
            j = (((h / heads) * seq + row % seq) * heads + h % heads) * dim + j % dim;
        }
        dst[i] = read4(x, type, j) * w[unsigned(i) % width];
    }
}
__global__ void cast4_kernel(void *dst, const void *src, I n, int out, int in) {
    EACH(n) write4(dst, out, i, read4(src, in, i));
}
__global__ void cast_kernel(void *dst, const void *src, I n, int out, int in, I start) {
    EACH(n) transfer(dst, out, start + i, src, in, start + i);
}
__device__ inline float hot_op(const Args &t, float a, float b, float c) {
    float v = a;
    switch (t.op) {
    case Fill:
        v = t.x;
        break;
    case Add:
        v = a + b * t.z;
        break;
    case Sub:
        v = a - b * t.z;
        break;
    case Mul:
        v = a * b;
        break;
    case Div:
        v = a / b;
        break;
    case Neg:
        v = -a;
        break;
    case Addcmul:
        v = a + t.x * b * c;
        break;
    case Addcdiv:
        v = a + t.x * b / c;
        break;
    case Lerp:
        v = a + t.z * (b - a);
        break;
    case Silu:
        v = a / (1 + expf(-a));
        break;
    case DSilu: {
        float s = 1 / (1 + expf(-b));
        v = a * s * (1 + b * (1 - s));
        break;
    }
    case Gelu:
    case DGelu: {
        float u = t.op == Gelu ? a : b;
        float h = t.z ? tanhf(0.79788456f * (u + 0.044715f * u * u * u)) : erff(0.70710678f * u);
        float d = t.z ? 0.79788456f * (1 + 0.134145f * u * u) * (1 - h * h)
                      : 0.79788456f * expf(-0.5f * u * u);
        v = 0.5f * a * (1 + h + (t.op == DGelu ? u * d : 0));
        break;
    }
    case Relu:
        v = fmaxf(a, 0.f);
        break;
    }
    return v;
}
// Residuals and their gradients combine equally sized dense tensors.
// Promote BF16 lanes in registers and keep the result in FP32.
__global__ void binary4_f32_kernel(Float4 *dst, const void *a, const void *b, int at, int bt,
                                   I n, int add) {
    EACH(n) {
        auto x = read4(a, at, i);
        auto y = read4(b, bt, i);
        dst[i] = add ? x + y : x * y;
    }
}
// Rotary embeddings negate one half of each head. Its slice backward
// also zero-fills a full head before copying the gradient into place.
__global__ void neg4_kernel(Float4 *dst, const Float4 *src, I n) {
    EACH(n) dst[i] = -src[i];
}
__global__ void fill4_kernel(Float4 *dst, float value, I n) {
    EACH(n) dst[i] = Float4{value, value, value, value};
}
// Use the same BF16 conversion as the ordinary pointwise path so
// negating a NaN preserves the backend's canonical NaN encoding.
__global__ void neg8_bf16_kernel(void *dst, const void *src, I n) {
    EACH(n) {
        auto a = read8_16(src, BF16, i);
        write8_16(dst, BF16, i, Float8{-a.lo, -a.hi});
    }
}
__global__ void fill8_bf16_kernel(Uint4 *dst, float value, I n) {
    unsigned bits = bf16_bits(value);
    unsigned pair = bits | (bits << 16);
    EACH(n) dst[i] = Uint4{pair, pair, pair, pair};
}
__global__ void point4_kernel(Args t, void *dst, const void *pa, const void *pb, const void *pc) {
    float bs = (t.b >= 0 && t.width == 1) ? load(pb, t.b, 0) : t.y;
    int bt = (t.width == 1) ? -1 : t.b;
    EACH(t.n / 4) {
        auto a = read4(pa, t.a, i, t.x);
        auto b = read4(pb, bt, i, bs);
        auto c = read4(pc, t.c, i, t.z);
        write4(dst, t.out, i, Float4{hot_op(t, a.x, b.x, c.x), hot_op(t, a.y, b.y, c.y),
                                     hot_op(t, a.z, b.z, c.z), hot_op(t, a.w, b.w, c.w)});
    }
}
// Residual and gradient sums need just two BF16 vector loads. Keep the
// accumulation and round-to-nearest-even conversion identical to hot_op.
__global__ void add8_bf16_kernel(void *dst, const void *pa, const void *pb, I n) {
    EACH(n) {
        auto a = read8_16(pa, BF16, i);
        auto b = read8_16(pb, BF16, i);
        write8_16(dst, BF16, i,
                  Float8{Float4{a.lo.x + b.lo.x, a.lo.y + b.lo.y,
                                a.lo.z + b.lo.z, a.lo.w + b.lo.w},
                         Float4{a.hi.x + b.hi.x, a.hi.y + b.hi.y,
                                a.hi.z + b.hi.z, a.hi.w + b.hi.w}});
    }
}
// Gated activations use the same BF16 load and store rounding as point8.
__global__ void mul8_bf16_kernel(void *dst, const void *pa, const void *pb, I n) {
    EACH(n) {
        auto a = read8_16(pa, BF16, i);
        auto b = read8_16(pb, BF16, i);
        write8_16(dst, BF16, i, Float8{a.lo * b.lo, a.hi * b.hi});
    }
}
// Affine normalization repeats its weight over contiguous rows. Each
// vector stays within one row when the width is a multiple of eight.
__global__ void mul_rows_bf16_kernel(void *dst, const void *pa, const void *pb,
                                     unsigned n, unsigned width) {
    EACH(n) {
        auto a = read8_16(pa, BF16, i);
        auto b = read8_16(pb, BF16, unsigned(i) % width);
        write8_16(dst, BF16, i, Float8{a.lo * b.lo, a.hi * b.hi});
    }
}
// Keep eager SiLU's FP32 division and BF16 rounding before the gated
// product. A constant operation lets the compiler drop unused operands.
__global__ void silu8_bf16_kernel(void *dst, const void *src, I n) {
    Args t{};
    t.op = Silu;
    EACH(n) {
        auto a = read8_16(src, BF16, i);
        write8_16(dst, BF16, i,
                  Float8{Float4{hot_op(t, a.lo.x, 0, 0), hot_op(t, a.lo.y, 0, 0),
                                hot_op(t, a.lo.z, 0, 0), hot_op(t, a.lo.w, 0, 0)},
                         Float4{hot_op(t, a.hi.x, 0, 0), hot_op(t, a.hi.y, 0, 0),
                                hot_op(t, a.hi.z, 0, 0), hot_op(t, a.hi.w, 0, 0)}});
    }
}
__global__ void point8_kernel(Args t, void *dst, const void *pa, const void *pb, const void *pc) {
    float bs = (t.b >= 0 && t.width == 1) ? load(pb, t.b, 0) : t.y;
    int bt = (t.width == 1) ? -1 : t.b;
    EACH(t.n / 8) {
        auto a = read8_16(pa, t.a, i, t.x);
        auto b = read8_16(pb, bt, i, bs);
        auto c = read8_16(pc, t.c, i, t.z);
        write8_16(dst, t.out, i,
                  Float8{Float4{hot_op(t, a.lo.x, b.lo.x, c.lo.x),
                                hot_op(t, a.lo.y, b.lo.y, c.lo.y),
                                hot_op(t, a.lo.z, b.lo.z, c.lo.z),
                                hot_op(t, a.lo.w, b.lo.w, c.lo.w)},
                         Float4{hot_op(t, a.hi.x, b.hi.x, c.hi.x),
                                hot_op(t, a.hi.y, b.hi.y, c.hi.y),
                                hot_op(t, a.hi.z, b.hi.z, c.hi.z),
                                hot_op(t, a.hi.w, b.hi.w, c.hi.w)}});
    }
}
// Keep integer division and the transcendental approximations separate
// from the main pointwise switch to limit scalar register pressure on RADV.
__global__ void math_kernel(Args t, void *dst, const void *pa, const void *pb) {
    EACH(t.n) {
        if (t.out >= I32) {
            I x = t.a == I64 || t.a == I32 ? index(pa, t.a, i) : I(load(pa, t.a, i));
            I j = t.width ? i % t.width : i;
            I y = t.b < 0 ? I(t.seed) : t.b == I64 || t.b == I32 ? index(pb, t.b, j)
                                                                  : I(load(pb, t.b, j));
            I value;
            if (t.op == BitAnd || t.op == BitOr)
                value = t.op == BitAnd ? x & y : x | y;
            else if (t.op == Maximum || t.op == Minimum)
                value = (x > y) == (t.op == Maximum) ? x : y;
            else if (t.op == FloorDiv)
                value = !y ? 0 : y == -1 ? I(0ull - (unsigned long long)x)
                                           : x / y - ((x < 0) != (y < 0) && x % y != 0);
            else {
                value = y && y != -1 ? x % y : 0;
                if (t.op == Remainder && value && (value < 0) != (y < 0))
                    value += y;
            }
            if (t.out == I64)
                ((I *)dst)[i] = value;
            else if (t.out == I32)
                ((int *)dst)[i] = int(value);
            else
                store(dst, t.out, i, value);
            continue;
        }
        float a = t.a < 0 ? t.x : load(pa, t.a, i);
        float b = t.b < 0 ? t.y : load(pb, t.b, t.width ? i % t.width : i);
        float v = a;
        switch (t.op) {
        case FloorDiv: {
            // Derive floor(a / b) with an FMA residual check so rounded or
            // fast-reciprocal quotients (e.g. 1.0f // 0.1f == 9.0f) stay exact.
            float q = floorf(a / b);
            if (isfinite(q) && fabsf(q) < 16777216.f && b != 0.f) {
                float r = fmaf(q, b, -a);
                if (b > 0.f ? r > 0.f : r < 0.f)
                    q -= 1.f;
                else {
                    float rn = fmaf(q + 1.f, b, -a);
                    if (b > 0.f ? rn <= 0.f : rn >= 0.f)
                        q += 1.f;
                }
            }
            v = q;
            break;
        }
        case Maximum:
        case Minimum:
            v = isnan(a) || isnan(b) ? a + b : (t.op == Maximum ? fmaxf(a,b) : fminf(a,b));
            break;
        case Fmod:
        case Remainder:
            v = fmodf(a, b);
            if (t.op == Remainder && v != 0 && (v < 0) != (b < 0))
                v += b;
            break;
        case Expm1:
            v = expm1f(a);
            break;
        case Softplus: {
            float z = a * t.x;
            v = z > t.z ? a : (fmaxf(z, 0.f) + log1pf(expf(-fabsf(z)))) / t.x;
            break;
        }
        case DSoftplus:
            v = b * t.x > t.z ? a : a / (1.f + expf(-b * t.x));
            break;
        }
        store(dst, t.out, i, v);
    }
}
__global__ void point_kernel(Args t, void *dst, const void *pa, const void *pb, const void *pc) {
    EACH(t.n) {
        if ((t.op == Fill || t.op == Arange) && (t.out == I64 || t.out == I32)) {
            I value = (I)(t.seed + t.offset * i);
            if (t.out == I64)
                ((I *)dst)[i] = value;
            else
                ((int *)dst)[i] = int(value);
            continue;
        }
        if (t.a >= I32 && t.op >= Floor && t.op <= Trunc) {
            transfer(dst, t.out, i, pa, t.a, i);
            continue;
        }
        float a = t.a < 0 ? t.x : load(pa, t.a, i);
        float b = t.y;
        if (t.b >= 0) {
            I j = t.op == Mul && t.inner ? i / t.inner : t.width ? i % t.width : i;
            b = load(pb, t.b, j);
        }
        float c = t.c < 0 ? t.z : load(pc, t.c, i);
        float v = a;
        switch (t.op) {
        case NanToNum:
            v = isnan(a) ? t.x : isinf(a) ? (a > 0 ? t.y : t.z) : a;
            break;
        case IsNan:
            v = isnan(a);
            break;
        case IsInf:
            v = isinf(a);
            break;
        case IsFinite:
            v = isfinite(a);
            break;
        case Floor:
            v = floorf(a);
            break;
        case Ceil:
            v = ceilf(a);
            break;
        case Trunc:
            v = truncf(a);
            break;
        case Round:
            v = nearbyintf(a);
            break;
        case LogicalAnd:
            v = a && b;
            break;
        case LogicalOr:
            v = a || b;
            break;
        case Pow:
            v = b == 2 ? a * a
                       : powf(fabsf(a), b) * (a < 0 ? (b != floorf(b) ? __uint_as_float(0x7fc00000u)
                                                                      : ((int)b & 1 ? -1.f : 1.f))
                                                    : 1.f);
            break;
        case Abs:
            v = fabsf(a);
            break;
        case Exp:
            v = expf(a);
            break;
        case Log:
            v = logf(a);
            break;
        case Sqrt:
            v = sqrtf(a);
            break;
        case Rsqrt:
            v = rsqrtf(a);
            break;
        case Sin:
            v = sinf(a);
            break;
        case Cos:
            v = cosf(a);
            break;
        case Clamp:
            v = fminf(fmaxf(a, t.y), t.z);
            break;
        case Mask:
            v = b ? c : a;
            break;
        case Where:
            v = a ? b : c;
            break;
        case Eq:
            v = a == b;
            break;
        case Ne:
            v = a != b;
            break;
        case Lt:
            v = a < b;
            break;
        case Le:
            v = a <= b;
            break;
        case Gt:
            v = a > b;
            break;
        case Ge:
            v = a >= b;
            break;
        case BitNot:
            v = t.a == BOOL ? !a : ~(I)a;
            break;
        case LogicalNot:
            v = !a;
            break;
        case Threshold:
            v = b <= t.y ? t.z : a;
            break;
        case Tanh:
            v = tanhf(a);
            break;
        case DTanh:
            v = a * (1 - b * b);
            break;
        case Sigmoid:
            v = 1 / (1 + expf(-a));
            break;
        case DSigmoid:
            v = a * b * (1 - b);
            break;
        case Arange:
            v = t.x + i * t.y;
            break;
        case Triu:
        case Tril: {
            I d = i % t.width - (i / t.width) % t.inner;
            v = (t.op == Triu ? d >= t.x : d <= t.x) ? a : 0;
            break;
        }
        case Uniform:
        case Normal:
        case Bernoulli: {
            float r = random01(t.seed, t.offset + 2 * i);
            if (t.op == Normal)
                v = t.x + t.y * sqrtf(-2 * logf(r)) *
                              cosf(6.28318531f * random01(t.seed, t.offset + 2 * i + 1));
            else
                v = t.op == Bernoulli ? r < t.x : t.x + (t.y - t.x) * r;
            break;
        }
        default:
            v = hot_op(t, a, b, c);
        }
        store(dst, t.out, i, v);
    }
}
// During sampling, a handful of rows can each span the whole vocabulary.
// Compare (value, index) pairs so equal maxima and NaNs select the first
// occurrence even when candidates came from different lanes.
__device__ inline bool better_max(float v, unsigned j, float best, unsigned at) {
    if (isnan(v))
        return !isnan(best) || j < at;
    return v > best || (v == best && j < at);
}
__global__ void row_max_kernel(const float *src, float *dst, I *indices, unsigned width) {
    __shared__ float values[256];
    __shared__ unsigned positions[256];
    unsigned lane = threadIdx.x;
    const float *row = src + I(blockIdx.x) * width;
    unsigned at = lane;
    float best = row[lane];
    for (unsigned j = lane + 256; j < width; j += 256) {
        float v = row[j];
        if (better_max(v, j, best, at)) {
            best = v;
            at = j;
        }
    }
    values[lane] = best;
    positions[lane] = at;
    for (unsigned stride = 128; stride; stride >>= 1) {
        __syncthreads();
        if (lane < stride) {
            float v = values[lane + stride];
            unsigned j = positions[lane + stride];
            if (better_max(v, j, best, at)) {
                values[lane] = best = v;
                positions[lane] = at = j;
            }
        }
    }
    if (!lane) {
        dst[blockIdx.x] = best;
        indices[blockIdx.x] = at;
    }
}

// Each group sums 32 adjacent columns. The eight lanes for a given
// column own disjoint rows, so no atomic additions or zero fill are needed.
template <int Input, int Output>
__global__ void sum_columns_kernel(const void *x, void *out, unsigned rows, unsigned cols) {
    __shared__ float sums[256];
    unsigned t = threadIdx.x;
    unsigned c = blockIdx.x * 32 + (t & 31);
    float acc = 0.f;
    for (unsigned r = blockIdx.y * 8 + t / 32; r < rows; r += gridDim.y * 8)
        acc += load(x, Input, r * cols + c);
    sums[t] = acc;
    __syncthreads();
    if (t < 32) {
#pragma unroll
        for (unsigned i = 32; i < 256; i += 32)
            acc += sums[t + i];
        store(out, Output, blockIdx.y * cols + c, acc);
    }
}

__global__ void reduce_kernel(Args t, void *dst, const void *src, const void *grad, void *indices) {
    EACH(t.n) {
        I start = (i / t.inner) * t.width * t.inner + i % t.inner;
        // Bincount derives its allocation size from the largest index. Do
        // not round adjacent integers to the same float above 2^24.
        if ((t.a == I64 || t.a == I32) && (t.op == Max || t.op == Min)) {
            I best = 0;
            I value = index(src, t.a, start);
            for (I j = 1; j < t.width; ++j) {
                I next = index(src, t.a, start + j * t.inner);
                if (t.op == Max ? next > value : next < value) {
                    value = next;
                    best = j;
                }
            }
            if (t.y)
                ((I *)indices)[i] = best;
            transfer(dst, t.out, i, src, t.a, start + best * t.inner);
            continue;
        }
        float s = t.op == All ? 1.f : 0.f;
        I arg = 0;
        for (I j = 0; j < t.width; ++j) {
            I k = start + j * t.inner;
            if (t.op == Sum && t.offset && k >= t.offset)
                break;
            float v = load(src, t.a, k);
            if (t.op == Sum && t.z)
                v *= v;
            if (t.op == All || t.op == Any) {
                if ((v != 0) == (t.op == Any)) {
                    s = t.op == Any;
                    break;
                }
            } else if (t.op == Max || t.op == Min || t.op == Softmax || t.op == LogSoftmax) {
                // Keep the first NaN index on the serial path as well.
                if (!j || (t.op == Min ? v < s : v > s) || (isnan(v) && !isnan(s))) {
                    arg = j;
                    s = v;
                }
            } else if (t.op == Norm)
                s += t.offset ? v : (t.x == 2 ? v * v : powf(fabsf(v), t.x));
            else if (t.op == DSoftmax)
                s += v * load(grad, t.b, k);
            else
                s += v;
        }
        if (t.op >= Softmax) {
            float m = s;
            if (t.op == Softmax || t.op == LogSoftmax) {
                s = 0;
                for (I j = 0; j < t.width; ++j)
                    s += expf(load(src, t.a, start + j * t.inner) - m);
            }
            for (I j = 0; j < t.width; ++j) {
                I k = start + j * t.inner;
                float x = load(src, t.a, k);
                float y = t.op == Softmax      ? expf(x - m) / s
                          : t.op == LogSoftmax ? x - m - logf(s)
                          : t.op == DSoftmax   ? (x - s) * load(grad, t.b, k)
                                               : x - s * expf(load(grad, t.b, k));
                store(dst, t.out, k, y);
            }
        } else {
            if (t.op == Mean)
                s /= t.offset ? t.offset : t.width;
            if (t.op == Norm)
                s = t.x == 2 ? sqrtf(s) : powf(s, 1 / t.x);
            if (t.y)
                ((I *)indices)[i] = arg;
            store(dst, t.out, i, s);
        }
    }
}
// Packed-sequence masks use an integer prefix sum along the sequence axis.
__global__ void scan_kernel(Args t, void *dst, const void *src) {
    EACH(t.n) {
        I start = (i / t.inner) * t.width * t.inner + i % t.inner;
        I total = t.op;
        float sum = t.op;
        for (I j = 0; j < t.width; ++j) {
            I k = start + j * t.inner;
            if (t.out >= I32) {
                I v = t.out == I64 || t.out == I32 ? index(src, t.out, k) : I(load(src, t.out, k));
                total = t.op ? total * v : total + v;
                if (t.out == I64)
                    ((I *)dst)[k] = total;
                else if (t.out == I32)
                    ((int *)dst)[k] = int(total);
                else
                    ((unsigned char *)dst)[k] = (unsigned char)total;
            } else {
                float v = load(src, t.out, k);
                sum = t.op ? sum * v : sum + v;
                store(dst, t.out, k, sum);
            }
        }
    }
}
// Fixed integer bounds let the router count assignments without reading
// device extrema. The last bin includes the upper endpoint.
__global__ void histc_int_kernel(I n, const int *src, int *dst, I bins, I lo, I hi) {
    EACH(n) {
        I v = src[i];
        if (v >= lo && v <= hi) {
            I bin = v == hi ? bins - 1 : (v - lo) * bins / (hi - lo);
            atomicAdd(dst + bin, 1);
        }
    }
}
// The base view maps unindexed dimensions to the original contiguous
// tensor. All advanced indices share one broadcast subspace.
__global__ void indexed_kernel(Args t, IndexPlan p, void *dst, const void *src, const I *a,
                               const I *b, const I *c, const I *d) {
    EACH(t.n) {
        I j = i / t.inner % t.width;
        I k = address(p.base, i);
        bool valid = true;
        for (int r = 0; r < p.count; ++r) {
            I v = r == 0 ? a[j] : r == 1 ? b[j] : r == 2 ? c[j] : d[j];
            if (t.c && v < 0)
                v += p.size[r];
            valid &= v >= 0 && v < p.size[r];
            k += v * p.stride[r];
        }
        if (!valid) {
            if (!t.op)
                store(dst, t.out, i, 0);
            continue;
        }
        if (!t.op)
            transfer(dst, t.out, i, src, t.a, k);
        else if (t.op == 1)
            transfer(dst, t.out, k, src, t.a, i);
        else if (t.out == I64) {
            // No lane reads the result until dispatch completes. Accumulate
            // both limbs and carry separately on devices without int64 atomics.
            unsigned *words = (unsigned *)dst + 2 * k;
            unsigned long long delta = index(src, t.a, i) * t.seed;
            unsigned low = unsigned(delta);
            unsigned old = atomicAdd(words, low);
            atomicAdd(words + 1, unsigned(delta >> 32) + unsigned(old + low < old));
        } else if (t.out == I32)
            atomicAdd((int *)dst + k, int(index(src, t.a, i) * I(t.seed)));
        else
            atomicAdd((float *)dst + k, load(src, t.a, i) * t.x);
    }
}
__global__ void compact_mask_kernel(Args t, View v, void *dst, const void *src, const I *prefix,
                                    const I *offsets) {
    EACH(t.n) {
        if (prefix[i] == (i % t.width ? prefix[i - 1] : 0))
            continue;
        I j = offsets[i / t.width] + prefix[i] - 1;
        if (!t.op) {
            I k = i;
            for (int d = v.rank - 1; d >= 0; --d) {
                ((I *)dst)[j * v.rank + d] = k % v.size[d];
                k /= v.size[d];
            }
        } else if (t.op == 1)
            transfer(dst, t.a, j, src, t.a, i);
        else
            transfer(dst, t.a, i, src, t.a, j);
    }
}
// Stable merge by rank. Each lane binary-searches the opposite run, so
// long vocabularies do not serialize an entire sort on a single lane.
__device__ inline bool before(const void *src, int dt, I a, I b, int descending) {
    if (dt == I64 || dt == I32) {
        I x = index(src, dt, a), y = index(src, dt, b);
        return x == y ? a < b : descending ? x > y : x < y;
    }
    float x = load(src, dt, a), y = load(src, dt, b);
    if (isnan(x) != isnan(y))
        return descending ? isnan(x) : isnan(y);
    return x == y || isnan(x) ? a < b : descending ? x > y : x < y;
}
// Single-winner routing needs neither merge passes nor a permutation buffer.
__global__ void first_kernel(Args t, void *values, const void *src, I *ids) {
    EACH(t.n / t.width) {
        I row = i * t.width, best = 0;
        for (I j = 1; j < t.width; ++j)
            if (before(src, t.a, row + j, row + best, t.op))
                best = j;
        ids[i] = best;
        transfer(values, t.a, i, src, t.a, row + best);
    }
}
__global__ void merge_kernel(Args t, I run, const void *src, I *next, const I *prev) {
    EACH(t.n) {
        I j = i % t.width, row = i - j;
        I start = j / (2 * run) * (2 * run);
        bool right = j - start >= run;
        I other = right ? start : start + run;
        I lo = other, hi = other + run < t.width ? other + run : t.width;
        I id = run == 1 ? j : prev[i];
        while (lo < hi) {
            I mid = (lo + hi) / 2;
            I b = run == 1 ? mid : prev[row + mid];
            if (before(src, t.a, row + b, row + id, t.op))
                lo = mid + 1;
            else
                hi = mid;
        }
        next[row + start + j % run + lo - other] = id;
    }
}
__global__ void take_kernel(Args t, void *values, const void *src, I *ids, const I *sorted) {
    EACH(t.n) {
        I row = i / t.inner * t.width;
        I id = t.width == 1 ? 0 : sorted[row + i % t.inner];
        ids[i] = id;
        transfer(values, t.a, i, src, t.a, row + id);
    }
}
__global__ void sample_kernel(Args t, I *ids, float *weights) {
    EACH(t.n) {
        float *p = weights + i * t.width;
        for (I j = 0; j < t.inner; ++j) {
            float total = 0;
            for (I k = 0; k < t.width; ++k)
                total += p[k] > 0 ? p[k] : 0;
            float u = random01(t.seed, t.offset + i * t.inner + j) * total;
            float cdf = 0;
            I selected = -1;
            for (I k = 0; k < t.width; ++k) {
                cdf += p[k] > 0 ? p[k] : 0;
                if (p[k] > 0)
                    selected = k;
                if (cdf > u)
                    break;
            }
            if (selected < 0) {
                // Exhausted positive mass. Pick an unused zero-weight entry.
                selected = 0;
                while (selected + 1 < t.width && p[selected] < 0)
                    ++selected;
            }
            ids[i * t.inner + j] = selected;
            if (!t.op && j + 1 < t.inner)
                p[selected] = -1;
        }
    }
}
// Columns are [C * kH * kW, N * outH * outW]. A single grouped GEMM
// therefore reduces across the entire batch for weight gradients.
__global__ void columns_kernel(Args t, Conv p, void *dst, const void *src) {
    EACH(t.n) {
        I cols = p.batch * p.oh * p.ow;
        if (!t.op) {
            I q = i / cols, pos = i % cols;
            I y = pos / p.ow % p.oh * p.sh - p.ph + q / p.kw % p.kh * p.dh;
            I x = pos % p.ow * p.sw - p.pw + q % p.kw * p.dw;
            I nc = pos / (p.oh * p.ow) * p.channels + q / (p.kh * p.kw);
            if (y >= 0 && x >= 0 && y < p.h && x < p.w)
                transfer(dst, t.a, i, src, t.a, (nc * p.h + y) * p.w + x);
            else
                store(dst, t.a, i, 0);
        } else {
            I n = i / (p.channels * p.h * p.w), c = i / (p.h * p.w) % p.channels;
            float sum = 0;
            for (I r = 0; r < p.kh; ++r) {
                I y = i / p.w % p.h + p.ph - r * p.dh;
                if (y < 0 || y % p.sh || y / p.sh >= p.oh)
                    continue;
                for (I s = 0; s < p.kw; ++s) {
                    I x = i % p.w + p.pw - s * p.dw;
                    if (x >= 0 && !(x % p.sw) && x / p.sw < p.ow) {
                        I row = (c * p.kh + r) * p.kw + s;
                        I pos = (n * p.oh + y / p.sh) * p.ow + x / p.sw;
                        sum += load(src, t.a, row * cols + pos);
                    }
                }
            }
            store(dst, t.a, i, sum);
        }
    }
}
// Rows are [C, kD, kH, kW], columns [N, outD, outH, outW]. Keep
// consecutive lanes on consecutive output positions within the same group.
__global__ void im2col_3d(I count, int type, Conv p, void *dst, const void *src) {
    EACH(count) {
        I cols = p.batch * p.od * p.oh * p.ow;
        I row = i / cols, pos = i % cols;
        I x = pos % p.ow * p.sw - p.pw + row % p.kw * p.dw;
        I y = pos / p.ow % p.oh * p.sh - p.ph + row / p.kw % p.kh * p.dh;
        I z = pos / (p.ow * p.oh) % p.od * p.sd - p.pd + row / (p.kw * p.kh) % p.kd * p.dd;
        if (x >= 0 && x < p.w && y >= 0 && y < p.h && z >= 0 && z < p.d) {
            I nc = pos / (p.od * p.oh * p.ow) * p.channels + row / (p.kd * p.kh * p.kw);
            transfer(dst, type, i, src, type, ((nc * p.d + z) * p.h + y) * p.w + x);
        } else
            store(dst, type, i, 0);
    }
}

// Gather all overlapping patches into one FP32 accumulator per voxel.
__global__ void col2im_3d(I count, int type, Conv p, void *dst, const void *src) {
    EACH(count) {
        I nc = i / (p.d * p.h * p.w), n = nc / p.channels, c = nc % p.channels;
        I cols = p.batch * p.od * p.oh * p.ow;
        float sum = 0;
        for (I t = 0; t < p.kd; ++t) {
            I z = i / (p.w * p.h) % p.d + p.pd - t * p.dd;
            if (z < 0 || z % p.sd || z / p.sd >= p.od)
                continue;
            for (I r = 0; r < p.kh; ++r) {
                I y = i / p.w % p.h + p.ph - r * p.dh;
                if (y < 0 || y % p.sh || y / p.sh >= p.oh)
                    continue;
                for (I s = 0; s < p.kw; ++s) {
                    I x = i % p.w + p.pw - s * p.dw;
                    if (x >= 0 && !(x % p.sw) && x / p.sw < p.ow) {
                        I row = ((c * p.kd + t) * p.kh + r) * p.kw + s;
                        I pos = ((n * p.od + z / p.sd) * p.oh + y / p.sh) * p.ow + x / p.sw;
                        sum += load(src, type, row * cols + pos);
                    }
                }
            }
        }
        store(dst, type, i, sum);
    }
}
__global__ void unscale_kernel(Args t, void *grad, float *found, const float *inv) {
    EACH(t.n) {
        float x = load(grad, t.a, i);
        if (!isfinite(x))
            atomicExch(found, 1.f);
        store(grad, t.a, i, x * *inv);
    }
}
__global__ void update_kernel(Args t, float *scale, int *tracker, const float *found) {
    if (*found != 0) {
        *scale *= t.y;
        *tracker = 0;
    } else if (++*tracker == t.width) {
        float next = *scale * t.x;
        if (isfinite(next))
            *scale = next;
        *tracker = 0;
    }
}
// GradScaler explicitly uses double().reciprocal().float(). Keep FP64
// capability local to this shader, away from ordinary casts and arithmetic.
__global__ void scale_cast_kernel(I n, void *dst, const void *src, int mode) {
    EACH(n) {
        if (!mode)
            ((double *)dst)[i] = ((const float *)src)[i];
        else if (mode == 1)
            ((float *)dst)[i] = ((const double *)src)[i];
        else
            ((double *)dst)[i] = 1.0 / ((const double *)src)[i];
    }
}
// Default BF16 AdamW keeps both moments in BF16. Match the rounding
// boundaries of lerp_, mul_, addcmul_, sqrt, div_, add_ and addcdiv_
// without materializing the intermediate tensors in device memory.
__device__ inline float rounded_bf16(float x) {
    return unpack(bf16_bits(x), BF16);
}
__global__ void eager_adam_bf16_kernel(EagerAdamBF16 t, void *p, const void *g, void *m, void *v) {
    EACH(t.n) {
        float grad = load(g, BF16, i) * t.sign;
        float first = load(m, BF16, i);
        first = rounded_bf16(fmaf(t.delta1, grad - first, first));
        float second = rounded_bf16(load(v, BF16, i) * t.beta2);
        second = rounded_bf16(fmaf(t.delta2 * grad, grad, second));
        store(m, BF16, i, first);
        store(v, BF16, i, second);
        float denom = rounded_bf16(rounded_bf16(sqrtf(second)) / t.correction);
        denom = rounded_bf16(denom + t.eps);
        float x = rounded_bf16(load(p, BF16, i) * t.decay);
        store(p, BF16, i, x + t.step * first / denom);
    }
}
__global__ void adam_kernel(Adam t, void *p, void *g, void *m, void *v, const float *step,
                            const float *scale, const float *found) {
    if (*found != 0)
        return;
    float bc1 = 1 - powf(t.beta1, *step), bc2 = 1 - powf(t.beta2, *step);
    EACH(t.n) {
        float grad = load(g, t.grad, i) / *scale;
        store(g, t.grad, i, grad);
        grad *= t.sign;
        float first = t.beta1 * load(m, t.moment, i) + (1 - t.beta1) * grad;
        float second = t.beta2 * load(v, t.moment, i) + (1 - t.beta2) * grad * grad;
        store(m, t.moment, i, first);
        store(v, t.moment, i, second);
        float x = load(p, t.param, i) * (1 - t.lr * t.decay);
        store(p, t.param, i, x - t.lr * (first / bc1) / (sqrtf(second / bc2) + t.eps));
    }
}
__global__ void index_kernel(Args t, void *dst, const void *src, const void *ids, I rows, I padding,
                             int scatter) {
    EACH(t.n) {
        I j = index(ids, t.b, (i / t.inner) % t.width);
        if (j < 0 && t.x)
            j += rows;
        if (j >= 0 && j < rows) {
            I k = (i / (t.inner * t.width) * rows + j) * t.inner + i % t.inner;
            if (scatter) {
                if (j != padding)
                    atomicAdd((float *)dst + k, load(src, t.a, i));
            } else
                transfer(dst, t.out, i, src, t.a, k);
        } else if (!scatter)
            store(dst, t.out, i, 0);
    }
}
// Each row contributes to an unreduced loss and a weight. ATen reductions
// handle the mean, including the all-ignored case.
__global__ void nll_kernel(Args t, void *dst, const void *src, const void *ids, const void *wt,
                           void *total, const void *grad, I ignore) {
    EACH(t.n) {
        I j = index(ids, t.b, i);
        bool valid = j >= 0 && j < t.width && j != ignore;
        float w = valid ? (t.c < 0 ? 1.f : load(wt, t.c, j)) : 0.f;
        if (t.op == 0) {
            store(dst, t.out, i, valid ? -w * load(src, t.a, i * t.width + j) : 0.f);
            store(total, t.out, i, w);
        } else if (valid) {
            float g = load(grad, t.a, t.inner ? 0 : i);
            store(dst, t.out, i * t.width + j, -w * g / (t.inner == 1 ? load(total, t.out, 0) : 1.f));
        }
    }
}
__device__ inline float coord(I i, I size, float scale, float offset) {
    return fminf(float(size - 1), fmaxf(0.f, (float(i) + offset) * scale - offset));
}
__device__ inline float bilinear(Resize p, const void *src, I j, I dx, I dy, float a, float b) {
    float top = (1 - a) * load(src, p.type, j) + a * load(src, p.type, j + dx);
    float bottom = (1 - a) * load(src, p.type, j + dy) + a * load(src, p.type, j + dy + dx);
    return (1 - b) * top + b * bottom;
}
__global__ void resize_forward(Resize p, void *dst, const void *src) {
    EACH(p.n) {
        float x = coord(i % p.ow, p.w, p.sx, p.offset);
        float y = coord(i / p.ow % p.oh, p.h, p.sy, p.offset);
        I plane = i / (p.ow * p.oh);
        float z = coord(plane % p.od, p.d, p.sz, p.offset);
        I j = ((plane / p.od * p.d + I(z)) * p.h + I(y)) * p.w + I(x);
        if (!p.linear) {
            transfer(dst, p.type, i, src, p.type, j);
            continue;
        }
        I dx = I(x) + 1 < p.w ? 1 : 0, dy = I(y) + 1 < p.h ? p.w : 0;
        float a = x - I(x), b = y - I(y);
        float value = bilinear(p, src, j, dx, dy, a, b);
        if (I(z) + 1 < p.d) {
            float c = z - I(z);
            value = (1 - c) * value + c * bilinear(p, src, j + p.h * p.w, dx, dy, a, b);
        }
        store(dst, p.type, i, value);
    }
}
// Gather the support of each input pixel. This avoids atomics and accumulates
// half and bfloat gradients in float. Include one extra sample at each bound
// to account for rounding when inverting the forward coordinate transform.
__device__ inline I bound(I i, I size, float scale, float offset, int upper) {
    if (!scale)
        return upper ? size : 0;
    float pos = (float(i) + offset) / scale - offset + (upper ? 2.f : -1.f);
    return I(fminf(float(size), fmaxf(0.f, pos)));
}
__device__ inline float contribution(float src, I pixel, int linear) {
    return linear ? fmaxf(0.f, 1.f - fabsf(src - pixel)) : float(I(src) == pixel);
}
__global__ void resize_backward(Resize p, void *dst, const void *src) {
    EACH(p.n) {
        I x = i % p.w, y = i / p.w % p.h, plane = i / (p.w * p.h);
        I x0 = bound(x - p.linear, p.ow, p.sx, p.offset, 0);
        I y0 = bound(y - p.linear, p.oh, p.sy, p.offset, 0);
        I x1 = bound(x + 1, p.ow, p.sx, p.offset, 1);
        I y1 = bound(y + 1, p.oh, p.sy, p.offset, 1);
        I z = plane % p.d;
        I z0 = bound(z - p.linear, p.od, p.sz, p.offset, 0);
        I z1 = bound(z + 1, p.od, p.sz, p.offset, 1);
        float sum = 0;
        for (I t = z0; t < z1; ++t) {
            float wz = contribution(coord(t, p.d, p.sz, p.offset), z, p.linear);
            if (!wz)
                continue;
            for (I v = y0; v < y1; ++v) {
                float wy = contribution(coord(v, p.h, p.sy, p.offset), y, p.linear);
                if (!wy)
                    continue;
                I row = ((plane / p.d * p.od + t) * p.oh + v) * p.ow;
                for (I u = x0; u < x1; ++u) {
                    float wx = contribution(coord(u, p.w, p.sx, p.offset), x, p.linear);
                    if (wx)
                        sum += wx * wy * wz * load(src, p.type, row + u);
                }
            }
        }
        store(dst, p.type, i, sum);
    }
}
// Keys cubic convolution (a = -0.75). Clamp each tap, never the
// continuous coordinate: several taps can contribute to an edge pixel.
__device__ inline float cubic_weight(float t, int tap) {
    float x = tap <= 0 ? t : 1.f - t;
    if (tap == 0 || tap == 1)
        return ((1.25f * x - 2.25f) * x) * x + 1.f;
    x += 1.f;
    return ((-.75f * x + 3.75f) * x - 6.f) * x + 3.f;
}
__device__ inline I pixel(I i, I size) {
    return i < 0 ? 0 : i >= size ? size - 1 : i;
}
__global__ void bicubic_forward(Resize p, void *dst, const void *src) {
    EACH(p.n) {
        float x = (float(i % p.ow) + p.offset) * p.sx - p.offset;
        float y = (float(i / p.ow % p.oh) + p.offset) * p.sy - p.offset;
        I x0 = I(floorf(x)), y0 = I(floorf(y)), plane = i / (p.oh * p.ow);
        float sum = 0;
        for (int v = -1; v <= 2; ++v) {
            I row = (plane * p.h + pixel(y0 + v, p.h)) * p.w;
            float line = 0;
            for (int u = -1; u <= 2; ++u)
                line += cubic_weight(x - x0, u) * load(src, p.type, row + pixel(x0 + u, p.w));
            sum += cubic_weight(y - y0, v) * line;
        }
        store(dst, p.type, i, sum);
    }
}
__device__ inline float cubic_contribution(float pos, I i, I size) {
    I base = I(floorf(pos));
    float weight = 0;
    for (int tap = -1; tap <= 2; ++tap)
        if (pixel(base + tap, size) == i)
            weight += cubic_weight(pos - base, tap);
    return weight;
}
__global__ void bicubic_backward(Resize p, void *dst, const void *src) {
    EACH(p.n) {
        I x = i % p.w, y = i / p.w % p.h, plane = i / (p.w * p.h);
        I x0 = bound(x - 2, p.ow, p.sx, p.offset, 0);
        I y0 = bound(y - 2, p.oh, p.sy, p.offset, 0);
        I x1 = bound(x + 2, p.ow, p.sx, p.offset, 1);
        I y1 = bound(y + 2, p.oh, p.sy, p.offset, 1);
        float sum = 0;
        for (I v = y0; v < y1; ++v) {
            float wy = cubic_contribution((float(v) + p.offset) * p.sy - p.offset, y, p.h);
            if (!wy)
                continue;
            for (I u = x0; u < x1; ++u) {
                float wx = cubic_contribution((float(u) + p.offset) * p.sx - p.offset, x, p.w);
                if (wx)
                    sum += wx * wy * load(src, p.type, (plane * p.oh + v) * p.ow + u);
            }
        }
        store(dst, p.type, i, sum);
    }
}
// Generation typically tests a short list of stop IDs. Avoid materializing
// [batch, sequence, stop_ids] and preserve all bits of integer IDs.
__global__ void membership_kernel(Args t, unsigned char *out, const void *x, const void *tests) {
    EACH(t.n) {
        bool found = false;
        for (I j = 0; j < t.width && !found; ++j)
            found = t.a == I64 || t.a == I32 ? index(x, t.a, i) == index(tests, t.a, j)
                                              : load(x, t.a, i) == load(tests, t.a, j);
        out[i] = found != (t.op != 0);
    }
}
static unsigned blocks(I n) { return n > 65535 * 128 ? 65535 : (unsigned)((n + 127) / 128); }
static size_t type_bytes(int dt) {
    switch (dt) {
    case F32:
    case I32:
        return 4;
    case F16:
    case BF16:
        return 2;
    case I64:
        return 8;
    case BOOL:
    case BYTE:
        return 1;
    default:
        return 0;
    }
}
static bool mul_bytes(I n, size_t elem, size_t &out) {
    if (n <= 0 || !elem)
        return false;
    uint64_t un = static_cast<uint64_t>(n);
    if (un > SIZE_MAX / elem)
        return false;
    out = static_cast<size_t>(un * elem);
    return true;
}
static bool mul_i64(I a, I b, I &out) {
    if (a <= 0 || b <= 0)
        return false;
    uint64_t ua = static_cast<uint64_t>(a), ub = static_cast<uint64_t>(b);
    if (ua > static_cast<uint64_t>(INT64_MAX) / ub)
        return false;
    out = static_cast<I>(ua * ub);
    return true;
}
static bool view_bytes(const View &v, I n, int dt, size_t &out) {
    size_t elem = type_bytes(dt);
    if (!elem || n <= 0)
        return false;
    if (!v.rank)
        return mul_bytes(n, elem, out);
    uint64_t max_off = 0;
    for (int d = 0; d < v.rank; ++d) {
        if (v.stride[d] < 0 || v.size[d] <= 0)
            return false;
        uint64_t span = static_cast<uint64_t>(v.size[d] - 1);
        uint64_t st = static_cast<uint64_t>(v.stride[d]);
        if (span && st > (UINT64_MAX - max_off) / span)
            return false;
        max_off += span * st;
    }
    if (max_off >= UINT64_MAX || (max_off + 1) > SIZE_MAX / elem)
        return false;
    out = static_cast<size_t>((max_off + 1) * elem);
    return true;
}
struct HintList {
    AuroraAccessHint items[16];
    size_t count = 0;
    bool valid = true;
    void add(const void *p, size_t bytes, uint8_t write) {
        if (!p) {
            valid = false;
            return;
        }
        if (count >= 16) {
            valid = false;
            return;
        }
        items[count++] = {p, bytes, write};
    }
    void add_elems(const void *p, I n, int dt, uint8_t write) {
        size_t bytes = 0;
        if (!p || !mul_bytes(n, type_bytes(dt), bytes)) {
            valid = false;
            return;
        }
        add(p, bytes, write);
    }
    void add_raw(const void *p, I n, size_t elem_bytes, uint8_t write) {
        size_t bytes = 0;
        if (!p || !mul_bytes(n, elem_bytes, bytes)) {
            valid = false;
            return;
        }
        add(p, bytes, write);
    }
};
struct ArmedHints {
    explicit ArmedHints(const HintList &h) {
        if (h.valid && h.count > 0)
            auroraSetNextLaunchAccessHints(h.items, h.count);
        else
            auroraClearNextLaunchAccessHints();
    }
    ~ArmedHints() { auroraClearNextLaunchAccessHints(); }
    ArmedHints(const ArmedHints &) = delete;
    ArmedHints &operator=(const ArmedHints &) = delete;
};
static HintList point_hints(const Args &t, void *d, const void *a, const void *b, const void *c,
                            I elems) {
    HintList h;
    h.add_elems(d, elems, t.out, 1);
    if (t.a >= 0 && a)
        h.add_elems(a, elems, t.a, 0);
    if (t.b >= 0 && b) {
        I b_elems = (t.op == Mul && t.inner > 0) ? (elems + t.inner - 1) / t.inner
                    : (t.width > 0)              ? t.width
                                                 : elems;
        h.add_elems(b, b_elems, t.b, 0);
    }
    if (t.c >= 0 && c)
        h.add_elems(c, elems, t.c, 0);
    return h;
}
void interpolate(hipStream_t s, Resize p, void *dst, const void *src, bool back, bool cubic) {
    if (!p.n)
        return;
    HintList h;
    h.add_elems(dst, p.n, p.type, 1);
    I in_sp = 0, out_sp = 0, dh = 0, odoh = 0;
    if (mul_i64(p.d, p.h, dh) && mul_i64(dh, p.w, in_sp) && mul_i64(p.od, p.oh, odoh) &&
        mul_i64(odoh, p.ow, out_sp)) {
        I dst_sp = back ? in_sp : out_sp;
        I src_sp = back ? out_sp : in_sp;
        I src_n = 0;
        if (dst_sp > 0 && p.n % dst_sp == 0 && mul_i64(p.n / dst_sp, src_sp, src_n))
            h.add_elems(src, src_n, p.type, 0);
        else
            h.valid = false;
    } else {
        h.valid = false;
    }
    ArmedHints armed(h);
    if (cubic && back)
        bicubic_backward<<<blocks(p.n), 128, 0, s>>>(p, dst, src);
    else if (cubic)
        bicubic_forward<<<blocks(p.n), 128, 0, s>>>(p, dst, src);
    else if (back)
        resize_backward<<<blocks(p.n), 128, 0, s>>>(p, dst, src);
    else
        resize_forward<<<blocks(p.n), 128, 0, s>>>(p, dst, src);
}
void membership(hipStream_t s, Args t, void *dst, const void *x, const void *tests) {
    if (!t.n)
        return;
    HintList h;
    h.add_elems(dst, t.n, BOOL, 1);
    h.add_elems(x, t.n, t.a, 0);
    if (t.width > 0)
        h.add_elems(tests, t.width, t.a, 0);
    ArmedHints armed(h);
    membership_kernel<<<blocks(t.n), 128, 0, s>>>(t, (unsigned char *)dst, x, tests);
}
static unsigned groups256(I n) { return n > 65535 * 256 ? 65535 : (unsigned)((n + 255) / 256); }
static bool aligned(const void *p, int bytes) { return !(reinterpret_cast<uintptr_t>(p) % bytes); }
static bool packed(const void *p, int dt) {
    return dt <= BF16 && aligned(p, dt == F32 ? 16 : 8);
}
void point(hipStream_t s, Args t, void *d, const void *a, const void *b, const void *c) {
    if (!t.n)
        return;
    if (t.op == BitAnd || t.op == BitOr || t.op == Maximum || t.op == Minimum ||
        t.op == Remainder || t.op == Fmod || t.op == FloorDiv || t.op == Expm1 ||
        t.op == Softplus || t.op == DSoftplus) {
        ArmedHints armed(point_hints(t, d, a, b, c, t.n));
        math_kernel<<<blocks(t.n), 128, 0, s>>>(t, d, a, b);
        return;
    }
    if ((t.op == Mul || (t.op == Add && t.z == 1.f)) && !t.width && !t.inner &&
        t.out == F32 && (t.a == F32 || t.a == BF16) && (t.b == F32 || t.b == BF16) &&
        t.n >= 32768 && !(t.n % 4) && aligned(d, 16) && packed(a, t.a) && packed(b, t.b)) {
        ArmedHints armed(point_hints(t, d, a, b, c, t.n));
        binary4_f32_kernel<<<groups256(t.n / 4), 256, 0, s>>>(
            (Float4 *)d, a, b, t.a, t.b, t.n / 4, t.op == Add);
        return;
    }
    if ((t.op == Fill || (t.op == Neg && t.a == F32 && aligned(a, 16))) &&
        t.out == F32 && t.n >= 32768 && !(t.n % 4) && aligned(d, 16)) {
        ArmedHints armed(point_hints(t, d, a, b, c, t.n));
        if (t.op == Fill)
            fill4_kernel<<<groups256(t.n / 4), 256, 0, s>>>((Float4 *)d, t.x, t.n / 4);
        else
            neg4_kernel<<<groups256(t.n / 4), 256, 0, s>>>((Float4 *)d, (const Float4 *)a, t.n / 4);
        return;
    }
    if (t.op == Mul && t.out == BF16 && t.a == BF16 && t.b == BF16 &&
        t.width >= 8 && !(t.width % 8) && !t.inner && t.n >= 32768 && t.n <= 0x7fffffff &&
        t.width < t.n && !(t.n % t.width) && aligned(a, 16) && aligned(b, 16) && aligned(d, 16)) {
        ArmedHints armed(point_hints(t, d, a, b, c, t.n));
        mul_rows_bf16_kernel<<<groups256(t.n / 8), 256, 0, s>>>(d, a, b, t.n / 8, t.width / 8);
        return;
    }
    bool hot = (t.op >= Fill && t.op <= Div) || t.op == Neg || (t.op >= Addcmul && t.op <= Relu);
    bool b_ok = (t.width == 0 || t.width == 1) && !t.inner;
    if (hot && b_ok && (t.out == F16 || t.out == BF16) && t.n >= 8 && aligned(d, 16) &&
        (t.a < 0 || (t.a == t.out && aligned(a, 16))) &&
        (t.b < 0 || t.width == 1 || (t.b == t.out && aligned(b, 16))) &&
        (t.c < 0 || (t.c == t.out && aligned(c, 16)))) {
        I done = (t.n / 8) * 8;
        {
            ArmedHints armed(point_hints(t, d, a, b, c, done));
            if (t.op == Add && t.out == BF16 && t.a == BF16 && t.b == BF16 &&
                t.width == 0 && t.z == 1.f)
                add8_bf16_kernel<<<groups256(t.n / 8), 256, 0, s>>>(d, a, b, t.n / 8);
            else if (t.op == Mul && t.out == BF16 && t.a == BF16 && t.b == BF16 &&
                     t.width == 0)
                mul8_bf16_kernel<<<groups256(t.n / 8), 256, 0, s>>>(d, a, b, t.n / 8);
            else if (t.op == Fill && t.out == BF16)
                fill8_bf16_kernel<<<groups256(t.n / 8), 256, 0, s>>>((Uint4 *)d, t.x, t.n / 8);
            else if (t.op == Neg && t.out == BF16 && t.a == BF16)
                neg8_bf16_kernel<<<groups256(t.n / 8), 256, 0, s>>>(d, a, t.n / 8);
            else if (t.op == Silu && t.out == BF16 && t.a == BF16)
                silu8_bf16_kernel<<<groups256(t.n / 8), 256, 0, s>>>(d, a, t.n / 8);
            else
                point8_kernel<<<groups256(t.n / 8), 256, 0, s>>>(t, d, a, b, c);
        }
        if (done == t.n)
            return;
        t.n -= done;
        I bytes = done * 2;
        d = (char *)d + bytes;
        if (t.a >= 0)
            a = (const char *)a + bytes;
        if (t.b >= 0 && t.width != 1)
            b = (const char *)b + bytes;
        if (t.c >= 0)
            c = (const char *)c + bytes;
    } else if (hot && b_ok && t.n >= 4 && packed(d, t.out) &&
               (t.a < 0 || (t.a == t.out && packed(a, t.a))) &&
               (t.b < 0 || t.width == 1 || (t.b == t.out && packed(b, t.b))) &&
               (t.c < 0 || (t.c == t.out && packed(c, t.c)))) {
        I done = (t.n / 4) * 4;
        {
            ArmedHints armed(point_hints(t, d, a, b, c, done));
            point4_kernel<<<groups256(t.n / 4), 256, 0, s>>>(t, d, a, b, c);
        }
        if (done == t.n)
            return;
        t.n -= done;
        I bytes = done * (t.out == F32 ? 4 : 2);
        d = (char *)d + bytes;
        if (t.a >= 0)
            a = (const char *)a + bytes;
        if (t.b >= 0 && t.width != 1)
            b = (const char *)b + bytes;
        if (t.c >= 0)
            c = (const char *)c + bytes;
    }
    if (t.n) {
        ArmedHints armed(point_hints(t, d, a, b, c, t.n));
        point_kernel<<<blocks(t.n), 128, 0, s>>>(t, d, a, b, c);
    }
}
void strided(hipStream_t s, Args t, void *d, const void *a, View out, View in) {
    if (!t.n)
        return;
    if (!out.rank && !in.rank) {
        I done = 0;
        size_t elem_out = type_bytes(t.out);
        size_t elem_in = type_bytes(t.a);
        if (t.a == t.out && aligned(d, 16) && aligned(a, 16)) {
            constexpr int lanes[] = {4, 8, 8, 4, 2, 16, 16};
            I groups = t.n / lanes[t.a];
            if (groups) {
                done = groups * lanes[t.a];
                HintList h;
                h.add_elems(d, done, t.out, 1);
                h.add_elems(a, done, t.a, 0);
                ArmedHints armed(h);
                copy16_kernel<<<groups256(groups), 256, 0, s>>>((Uint4 *)d, (const Uint4 *)a, groups);
            }
        } else if (t.a != t.out && t.a <= BF16 && t.out <= BF16 && t.n >= 8 && aligned(d, 16) &&
                   aligned(a, 16)) {
            done = (t.n / 8) * 8;
            HintList h;
            h.add_elems(d, done, t.out, 1);
            h.add_elems(a, done, t.a, 0);
            ArmedHints armed(h);
            cast8_kernel<<<groups256(t.n / 8), 256, 0, s>>>(d, a, t.n / 8, t.out, t.a);
        } else if (t.a != t.out && t.n >= 4 && packed(d, t.out) && packed(a, t.a)) {
            done = (t.n / 4) * 4;
            HintList h;
            h.add_elems(d, done, t.out, 1);
            h.add_elems(a, done, t.a, 0);
            ArmedHints armed(h);
            cast4_kernel<<<groups256(t.n / 4), 256, 0, s>>>(d, a, t.n / 4, t.out, t.a);
        }
        if (done < t.n) {
            I rem = t.n - done;
            HintList h;
            size_t off_out = 0, off_in = 0;
            if (!done) {
                h.add_elems(d, rem, t.out, 1);
                h.add_elems(a, rem, t.a, 0);
            } else if (mul_bytes(done, elem_out, off_out) && mul_bytes(done, elem_in, off_in)) {
                h.add_elems((const char *)d + off_out, rem, t.out, 1);
                h.add_elems((const char *)a + off_in, rem, t.a, 0);
            } else {
                h.valid = false;
            }
            ArmedHints armed(h);
            cast_kernel<<<groups256(rem), 256, 0, s>>>(d, a, rem, t.out, t.a, done);
        }
        return;
    }
    HintList nh;
    size_t d_bytes = 0, a_bytes = 0;
    if (view_bytes(out, t.n, t.out, d_bytes) && view_bytes(in, t.n, t.a, a_bytes)) {
        nh.add(d, d_bytes, 1);
        nh.add(a, a_bytes, 0);
    } else {
        nh.valid = false;
    }
    Compact v{};
    v.rank = out.rank ? out.rank : in.rank;
    if (t.n <= 0xffffffffLL) {
        unsigned stride = 1;
        for (int i = v.rank - 1; i >= 0; --i) {
            if (in.stride[i] < 0 || out.stride[i] < 0 || out.stride[i] > 0xffffffffLL ||
                in.stride[i] > 0xffffffffLL) {
                ArmedHints armed(nh);
                copy_kernel<<<blocks(t.n), 128, 0, s>>>(t, d, a, out, in);
                return;
            }
            v.size[i] = out.rank ? out.size[i] : in.size[i];
            v.dst[i] = out.rank ? out.stride[i] : stride;
            v.src[i] = in.rank ? in.stride[i] : stride;
            stride *= v.size[i];
        }
        v.in = t.a;
        v.out = t.out;
        size_t elem_bytes = type_bytes(t.a);
        if (t.a == t.out && v.rank >= 2 && v.src[v.rank - 1] == 1 && v.dst[v.rank - 1] == 1 &&
            aligned(d, 16) && aligned(a, 16) &&
            (elem_bytes == 1 || elem_bytes == 2 || elem_bytes == 4 || elem_bytes == 8)) {
            unsigned lanes = static_cast<unsigned>(16 / elem_bytes);
            bool div = (v.size[v.rank - 1] % lanes) == 0;
            for (int k = 0; div && k < v.rank - 1; ++k)
                div = (v.src[k] % lanes == 0) && (v.dst[k] % lanes == 0);
            if (div) {
                Compact vec = v;
                vec.size[v.rank - 1] /= lanes;
                for (int k = 0; k < v.rank - 1; ++k) {
                    vec.src[k] /= lanes;
                    vec.dst[k] /= lanes;
                }
                unsigned vecN = static_cast<unsigned>(t.n / lanes);
                ArmedHints armed(nh);
                compact_vec16_kernel<<<groups256(vecN), 256, 0, s>>>((Uint4 *)d, (const Uint4 *)a,
                                                                     vecN, vec);
                return;
            }
        }
        if (t.a == t.out && t.a <= BF16 && d != a && v.rank == 2 && v.src[0] == 1 &&
            v.dst[1] == 1 && v.src[1] >= v.size[0] && v.dst[0] >= v.size[1] && v.size[0] >= 16 &&
            v.size[1] >= 16) {
            unsigned gx = (v.size[1] + 15) / 16;
            unsigned gy = (v.size[0] + 15) / 16;
            if (gx <= 65535 && gy <= 65535) {
                dim3 grid(gx, gy, 1), block(16, 16, 1);
                ArmedHints armed(nh);
                if (t.a == F32)
                    transpose_tile16_u32_kernel<<<grid, block, 0, s>>>(
                        (unsigned *)d, (const unsigned *)a, v.size[0], v.size[1], v.dst[0],
                        v.src[1]);
                else
                    transpose_tile16_u16_kernel<<<grid, block, 0, s>>>(
                        (unsigned short *)d, (const unsigned short *)a, v.size[0], v.size[1],
                        v.dst[0], v.src[1]);
                return;
            }
        }
        ArmedHints armed(nh);
        compact_kernel<<<blocks(t.n), 128, 0, s>>>(d, a, (unsigned)t.n, v);
    } else {
        ArmedHints armed(nh);
        copy_kernel<<<blocks(t.n), 128, 0, s>>>(t, d, a, out, in);
    }
}
bool mul_columns(hipStream_t s, const void *x, const float *w, float *out, int type,
                 unsigned n, unsigned width, unsigned heads, unsigned seq, unsigned dim) {
    if (!packed(x, type) || !aligned(w, 16) || !aligned(out, 16))
        return false;
    HintList h;
    h.add_elems(x, n, type, 0);
    h.add_elems(w, width, F32, 0);
    h.add_elems(out, n, F32, 1);
    ArmedHints armed(h);
    mul_columns_kernel<<<groups256(n / 4), 256, 0, s>>>(
        x, (const Float4 *)w, (Float4 *)out, type, n / 4, width / 4, heads, seq, dim / 4);
    return true;
}
void sum_columns(hipStream_t s, const void *x, void *out, unsigned rows, unsigned cols,
                 unsigned tiles, int input, int output) {
    HintList h;
    h.add_elems(x, I(rows) * cols, input, 0);
    h.add_elems(out, I(tiles) * cols, output, 1);
    ArmedHints armed(h);
    dim3 grid(cols / 32, tiles);
    if (input == BF16)
        sum_columns_kernel<BF16, F32><<<grid, 256, 0, s>>>(x, out, rows, cols);
    else if (output == BF16)
        sum_columns_kernel<F32, BF16><<<grid, 256, 0, s>>>(x, out, rows, cols);
    else
        sum_columns_kernel<F32, F32><<<grid, 256, 0, s>>>(x, out, rows, cols);
}
void reduce(hipStream_t s, Args t, void *d, const void *a, const void *b, void *idx) {
    if (!t.n)
        return;
    HintList h;
    I total = 0;
    bool have_total = t.width > 0 && mul_i64(t.n, t.width, total);
    if (t.op >= Softmax) {
        if (have_total) {
            h.add_elems(d, total, t.out, 1);
            h.add_elems(a, total, t.a, 0);
            if (t.op == DSoftmax || t.op == DLogSoftmax)
                h.add_elems(b, total, t.b, 0);
        } else {
            h.valid = false;
        }
    } else {
        h.add_elems(d, t.n, t.out, 1);
        if (t.width > 0) {
            if (have_total) {
                I src_n = (t.op == Sum && t.offset > 0 &&
                           t.offset < static_cast<unsigned long long>(total))
                              ? I(t.offset)
                              : total;
                h.add_elems(a, src_n, t.a, 0);
            } else {
                h.valid = false;
            }
        }
        if (t.y)
            h.add_elems(idx, t.n, I64, 1);
    }
    ArmedHints armed(h);
    if (t.op == Max && t.y && t.inner == 1 && t.a == F32 && t.out == F32 &&
        t.n <= 65535 && t.width >= 1024 && t.width <= 0x7fffffff) {
        row_max_kernel<<<unsigned(t.n), 256, 0, s>>>(
            static_cast<const float *>(a), static_cast<float *>(d), static_cast<I *>(idx),
            unsigned(t.width));
        return;
    }
    reduce_kernel<<<blocks(t.n), 128, 0, s>>>(t, d, a, b, idx);
}
void scan(hipStream_t s, Args t, void *dst, const void *src) {
    if (!t.n)
        return;
    HintList h;
    I total = 0;
    if (mul_i64(t.n, t.width, total)) {
        h.add_elems(dst, total, t.out, 1);
        h.add_elems(src, total, t.out, 0);
    } else {
        h.valid = false;
    }
    ArmedHints armed(h);
    scan_kernel<<<blocks(t.n), 128, 0, s>>>(t, dst, src);
}
void indexed(hipStream_t s, Args t, IndexPlan p, void *dst, const void *src,
             const void *const *ids) {
    if (!t.n)
        return;
    HintList h;
    bool nonneg = true;
    for (int d = 0; d < p.base.rank; ++d)
        if (p.base.stride[d] < 0)
            nonneg = false;
    for (int r = 0; r < p.count; ++r)
        if (p.stride[r] < 0)
            nonneg = false;
    if (nonneg) {
        if (!t.op) {
            h.add_elems(dst, t.n, t.out, 1);
            h.add(src, 0, 0);
        } else {
            h.add(dst, 0, 1);
            h.add_elems(src, t.n, t.a, 0);
        }
        for (int r = 0; r < p.count; ++r)
            h.add_elems(ids[r], t.width, I64, 0);
    } else {
        h.valid = false;
    }
    ArmedHints armed(h);
    indexed_kernel<<<blocks(t.n), 128, 0, s>>>(t, p, dst, src, (const I *)ids[0], (const I *)ids[1],
                                               (const I *)ids[2], (const I *)ids[3]);
}
void compact_mask(hipStream_t s, Args t, View v, void *dst, const void *src, const void *prefix,
                  const void *offsets) {
    if (!t.n)
        return;
    HintList h;
    h.add(dst, 0, 1);
    if (t.op == 1)
        h.add_elems(src, t.n, t.a, 0);
    else if (t.op == 2)
        h.add(src, 0, 0);
    h.add_elems(prefix, t.n, I64, 0);
    if (t.width > 0)
        h.add_elems(offsets, (t.n - 1) / t.width + 1, I64, 0);
    else
        h.valid = false;
    ArmedHints armed(h);
    compact_mask_kernel<<<blocks(t.n), 128, 0, s>>>(t, v, dst, src, (const I *)prefix,
                                                    (const I *)offsets);
}
void order(hipStream_t s, Args t, void *dst, const void *src, void *ids, void *scratch) {
    if (!t.n || !t.inner)
        return;
    if (t.inner == 1) {
        I rows = t.n / t.width;
        HintList h;
        h.add_elems(dst, rows, t.a, 1);
        h.add_elems(ids, rows, I64, 1);
        h.add_elems(src, t.n, t.a, 0);
        ArmedHints armed(h);
        first_kernel<<<blocks(rows), 128, 0, s>>>(t, dst, src, (I *)ids);
        return;
    }
    I *next = (I *)scratch, *prev = next + t.n;
    for (I run = 1; run < t.width; run *= 2) {
        HintList h;
        h.add_elems(next, t.n, I64, 1);
        h.add_elems(src, t.n, t.a, 0);
        if (run > 1)
            h.add_elems(prev, t.n, I64, 0);
        ArmedHints armed(h);
        merge_kernel<<<blocks(t.n), 128, 0, s>>>(t, run, src, next, prev);
        I *tmp = next;
        next = prev;
        prev = tmp;
    }
    I orig_n = t.n;
    t.n = t.n / t.width * t.inner;
    HintList h;
    h.add_elems(dst, t.n, t.a, 1);
    h.add_elems(ids, t.n, I64, 1);
    h.add_elems(src, orig_n, t.a, 0);
    if (t.width > 1)
        h.add_elems(prev, orig_n, I64, 0);
    ArmedHints armed(h);
    take_kernel<<<blocks(t.n), 128, 0, s>>>(t, dst, src, (I *)ids, prev);
}
void sample(hipStream_t s, Args t, void *ids, void *weights) {
    if (!t.n)
        return;
    HintList h;
    I ids_n = 0, w_n = 0;
    if (mul_i64(t.n, t.inner, ids_n) && mul_i64(t.n, t.width, w_n)) {
        h.add_elems(ids, ids_n, I64, 1);
        h.add_elems(weights, w_n, F32, (!t.op && t.inner > 1) ? 1 : 0);
    } else {
        h.valid = false;
    }
    ArmedHints armed(h);
    sample_kernel<<<blocks(t.n), 128, 0, s>>>(t, (I *)ids, (float *)weights);
}
void columns(hipStream_t s, Args t, Conv p, void *dst, const void *src) {
    if (!t.n)
        return;
    HintList h;
    h.add_elems(dst, t.n, t.a, 1);
    I src_n = 0;
    if (!t.op) {
        I a = 0, b = 0, c = 0;
        if (mul_i64(p.batch, p.channels, a) && mul_i64(a, p.d, b) && mul_i64(b, p.h, c) &&
            mul_i64(c, p.w, src_n))
            h.add_elems(src, src_n, t.a, 0);
        else
            h.valid = false;
    } else {
        I a = 0, b = 0, c = 0, e = 0, f = 0, g = 0;
        if (mul_i64(p.channels, p.kd, a) && mul_i64(a, p.kh, b) && mul_i64(b, p.kw, c) &&
            mul_i64(c, p.batch, e) && mul_i64(e, p.od, f) && mul_i64(f, p.oh, g) &&
            mul_i64(g, p.ow, src_n))
            h.add_elems(src, src_n, t.a, 0);
        else
            h.valid = false;
    }
    ArmedHints armed(h);
    if (p.d == 1 && p.kd == 1 && p.od == 1 && !p.pd)
        columns_kernel<<<blocks(t.n), 128, 0, s>>>(t, p, dst, src);
    else if (t.op)
        col2im_3d<<<blocks(t.n), 128, 0, s>>>(t.n, t.a, p, dst, src);
    else
        im2col_3d<<<blocks(t.n), 128, 0, s>>>(t.n, t.a, p, dst, src);
}
void histc_int(hipStream_t s, I n, const int *src, int *dst, I bins, I lo, I hi) {
    if (!n)
        return;
    HintList h;
    h.add_elems(dst, bins, I32, 1);
    h.add_elems(src, n, I32, 0);
    ArmedHints armed(h);
    histc_int_kernel<<<blocks(n), 128, 0, s>>>(n, src, dst, bins, lo, hi);
}
void unscale(hipStream_t s, Args t, void *grad, void *found, const void *inv) {
    if (!t.n)
        return;
    HintList h;
    h.add_elems(grad, t.n, t.a, 1);
    h.add_elems(found, 1, F32, 1);
    h.add_elems(inv, 1, F32, 0);
    ArmedHints armed(h);
    unscale_kernel<<<blocks(t.n), 128, 0, s>>>(t, grad, (float *)found, (const float *)inv);
}
void update_scale(hipStream_t s, Args t, void *scale, void *tracker, const void *found) {
    HintList h;
    h.add_elems(scale, 1, F32, 1);
    h.add_elems(tracker, 1, I32, 1);
    h.add_elems(found, 1, F32, 0);
    ArmedHints armed(h);
    update_kernel<<<1, 1, 0, s>>>(t, (float *)scale, (int *)tracker, (const float *)found);
}
void scale_cast(hipStream_t s, I n, void *dst, const void *src, int mode) {
    if (!n)
        return;
    HintList h;
    h.add_raw(dst, n, mode == 1 ? 4 : 8, 1);
    h.add_raw(src, n, mode == 0 ? 4 : 8, 0);
    ArmedHints armed(h);
    scale_cast_kernel<<<blocks(n), 128, 0, s>>>(n, dst, src, mode);
}
void eager_adam_bf16(hipStream_t s, EagerAdamBF16 t, void *p, const void *g, void *m, void *v) {
    HintList h;
    h.add_elems(p, t.n, BF16, 1);
    h.add_elems(g, t.n, BF16, 0);
    h.add_elems(m, t.n, BF16, 1);
    h.add_elems(v, t.n, BF16, 1);
    ArmedHints armed(h);
    eager_adam_bf16_kernel<<<blocks(t.n), 128, 0, s>>>(t, p, g, m, v);
}
void scaled_adam(hipStream_t s, Adam t, void *p, void *g, void *m, void *v, const void *step,
                 const void *scale, const void *found) {
    if (!t.n)
        return;
    HintList h;
    h.add_elems(p, t.n, t.param, 1);
    h.add_elems(g, t.n, t.grad, 1);
    h.add_elems(m, t.n, t.moment, 1);
    h.add_elems(v, t.n, t.moment, 1);
    h.add_elems(step, 1, F32, 0);
    h.add_elems(scale, 1, F32, 0);
    h.add_elems(found, 1, F32, 0);
    ArmedHints armed(h);
    adam_kernel<<<blocks(t.n), 128, 0, s>>>(t, p, g, m, v, (const float *)step, (const float *)scale,
                                            (const float *)found);
}
void gather(hipStream_t s, Args t, void *d, const void *a, const void *ids, I rows, I pad,
            bool scatter) {
    if (!t.n)
        return;
    HintList h;
    if (scatter) {
        I dst_n = 0;
        if (mul_i64(rows, t.inner, dst_n)) {
            h.add_elems(d, dst_n, F32, 1);
            h.add_elems(a, t.n, t.a, 0);
            h.add_elems(ids, t.width, t.b, 0);
        } else {
            h.valid = false;
        }
    } else {
        h.add_elems(d, t.n, t.out, 1);
        h.add_elems(ids, t.width, t.b, 0);
        I iw = 0, outer_rows = 0, src_n = 0;
        if (mul_i64(t.inner, t.width, iw) && t.n % iw == 0 &&
            mul_i64(t.n / iw, rows, outer_rows) && mul_i64(outer_rows, t.inner, src_n))
            h.add_elems(a, src_n, t.a, 0);
        else
            h.valid = false;
    }
    ArmedHints armed(h);
    index_kernel<<<blocks(t.n), 128, 0, s>>>(t, d, a, ids, rows, pad, scatter);
}
void loss(hipStream_t s, Args t, void *d, const void *a, const void *ids, const void *w, void *total,
          const void *grad, I ignore) {
    if (!t.n)
        return;
    HintList h;
    I mat_n = 0;
    bool have_mat = mul_i64(t.n, t.width, mat_n);
    if (!t.op) {
        h.add_elems(d, t.n, t.out, 1);
        h.add_elems(total, t.n, t.out, 1);
        if (have_mat)
            h.add_elems(a, mat_n, t.a, 0);
        else
            h.valid = false;
        h.add_elems(ids, t.n, t.b, 0);
        if (t.c >= 0 && w)
            h.add_elems(w, t.width, t.c, 0);
    } else {
        if (have_mat)
            h.add_elems(d, mat_n, t.out, 1);
        else
            h.valid = false;
        h.add_elems(ids, t.n, t.b, 0);
        if (t.c >= 0 && w)
            h.add_elems(w, t.width, t.c, 0);
        h.add_elems(grad, t.inner ? 1 : t.n, t.a, 0);
        if (t.inner == 1)
            h.add_elems(total, 1, t.out, 0);
    }
    ArmedHints armed(h);
    nll_kernel<<<blocks(t.n), 128, 0, s>>>(t, d, a, ids, w, total, grad, ignore);
}
#endif
} // namespace ta
