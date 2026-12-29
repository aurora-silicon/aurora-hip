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
    IsNan,
    IsInf,
    IsFinite,
    Maximum,
    Minimum,
    Floor,
    Ceil,
    Round,
    Trunc,
    Fmod,
    Remainder,
    Neg,
    Abs,
    Exp,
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
void reduce(hipStream_t, Args, void *, const void *, const void *, void *);
void scan(hipStream_t, Args, void *, const void *);
void pairs(hipStream_t, Args, void *, const void *, const I *, const I *);
void gather(hipStream_t, Args, void *, const void *, const void *, I, I, bool);
void loss(hipStream_t, Args, void *, const void *, const void *, const void *, void *, const void *, I);
#ifndef TORCH_AURORA_DECLARATIONS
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
__device__ inline float unpack(unsigned short x, int type) {
    return type == F16 ? float(__builtin_bit_cast(_Float16, x)) : __uint_as_float(unsigned(x) << 16);
}
__device__ inline unsigned short pack(float x, int type) {
    return type == F16 ? __builtin_bit_cast(unsigned short, _Float16(x)) : bf16_bits(x);
}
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
__global__ void copy16_kernel(Uint4 *dst, const Uint4 *src, I n) {
    EACH(n) dst[i] = src[i];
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
__global__ void point4_kernel(Args t, void *dst, const void *pa, const void *pb, const void *pc) {
    EACH(t.n / 4) {
        auto a = read4(pa, t.a, i, t.x);
        auto b = read4(pb, t.b, i, t.y);
        auto c = read4(pc, t.c, i, t.z);
        write4(dst, t.out, i, Float4{hot_op(t, a.x, b.x, c.x), hot_op(t, a.y, b.y, c.y),
                                     hot_op(t, a.z, b.z, c.z), hot_op(t, a.w, b.w, c.w)});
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
        if (t.out >= I32 && (t.op == BitAnd || t.op == BitOr || t.op == Maximum ||
                            t.op == Minimum || t.op == Remainder || t.op == Fmod)) {
            I x = t.a == I64 || t.a == I32 ? index(pa, t.a, i) : I(load(pa, t.a, i));
            I j = t.width ? i % t.width : i;
            I y = t.b < 0 ? I(t.seed) : t.b == I64 || t.b == I32 ? index(pb, t.b, j)
                                                                  : I(load(pb, t.b, j));
            I value;
            if (t.op == BitAnd || t.op == BitOr)
                value = t.op == BitAnd ? x & y : x | y;
            else if (t.op == Maximum || t.op == Minimum)
                value = (x > y) == (t.op == Maximum) ? x : y;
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
        case Maximum:
        case Minimum:
            v = isnan(a) || isnan(b) ? a + b : (t.op == Maximum ? fmaxf(a,b) : fminf(a,b));
            break;
        case LogicalAnd:
            v = a && b;
            break;
        case LogicalOr:
            v = a || b;
            break;
        case Fmod:
        case Remainder:
            v = fmodf(a, b);
            if (t.op == Remainder && v != 0 && (v < 0) != (b < 0))
                v += b;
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
__global__ void reduce_kernel(Args t, void *dst, const void *src, const void *grad, void *indices) {
    EACH(t.n) {
        I start = (i / t.inner) * t.width * t.inner + i % t.inner;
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
                if (!j || (t.op == Min ? v < s : v > s) || isnan(v)) {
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
        I total = 0;
        float sum = 0;
        for (I j = 0; j < t.width; ++j) {
            I k = start + j * t.inner;
            if (t.out >= I32) {
                total += t.out == I64 || t.out == I32 ? index(src, t.out, k) : I(load(src, t.out, k));
                if (t.out == I64)
                    ((I *)dst)[k] = total;
                else if (t.out == I32)
                    ((int *)dst)[k] = int(total);
                else
                    ((unsigned char *)dst)[k] = (unsigned char)total;
            } else {
                sum += load(src, t.out, k);
                store(dst, t.out, k, sum);
            }
        }
    }
}
__global__ void pairs_kernel(Args t, void *dst, const void *src, const I *row, const I *col) {
    EACH(t.n) {
        I r = row[i], c = col[i];
        if (r < 0)
            r += t.width;
        if (c < 0)
            c += t.inner;
        if (r >= 0 && r < t.width && c >= 0 && c < t.inner)
            transfer(dst, t.a, i, src, t.a, r * t.inner + c);
        else
            store(dst, t.a, i, 0);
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
static unsigned blocks(I n) { return n > 65535 * 128 ? 65535 : (unsigned)((n + 127) / 128); }
static unsigned groups256(I n) { return n > 65535 * 256 ? 65535 : (unsigned)((n + 255) / 256); }
static bool aligned(const void *p, int bytes) { return !(reinterpret_cast<uintptr_t>(p) % bytes); }
static bool packed(const void *p, int dt) {
    return dt <= BF16 && aligned(p, dt == F32 ? 16 : 8);
}
void point(hipStream_t s, Args t, void *d, const void *a, const void *b, const void *c) {
    bool hot = (t.op >= Fill && t.op <= Div) || t.op == Neg || (t.op >= Addcmul && t.op <= Relu);
    if (hot && t.n >= 4 && !t.width && !t.inner && packed(d, t.out) &&
        (t.a < 0 || (t.a == t.out && packed(a, t.a))) &&
        (t.b < 0 || (t.b == t.out && packed(b, t.b))) &&
        (t.c < 0 || (t.c == t.out && packed(c, t.c)))) {
        point4_kernel<<<groups256(t.n / 4), 256, 0, s>>>(t, d, a, b, c);
        I done = t.n / 4 * 4;
        if (done == t.n)
            return;
        t.n -= done;
        I bytes = done * (t.out == F32 ? 4 : 2);
        d = (char *)d + bytes;
        if (t.a >= 0)
            a = (const char *)a + bytes;
        if (t.b >= 0)
            b = (const char *)b + bytes;
        if (t.c >= 0)
            c = (const char *)c + bytes;
    }
    if (t.n)
        point_kernel<<<blocks(t.n), 128, 0, s>>>(t, d, a, b, c);
}
void strided(hipStream_t s, Args t, void *d, const void *a, View out, View in) {
    if (!t.n)
        return;
    if (!out.rank && !in.rank) {
        I done = 0;
        if (t.a == t.out && aligned(d, 16) && aligned(a, 16)) {
            constexpr int lanes[] = {4, 8, 8, 4, 2, 16, 16};
            I groups = t.n / lanes[t.a];
            if (groups)
                copy16_kernel<<<groups256(groups), 256, 0, s>>>((Uint4 *)d, (const Uint4 *)a, groups);
            done = groups * lanes[t.a];
        } else if (t.a != t.out && t.n >= 4 && packed(d, t.out) && packed(a, t.a)) {
            cast4_kernel<<<groups256(t.n / 4), 256, 0, s>>>(d, a, t.n / 4, t.out, t.a);
            done = t.n / 4 * 4;
        }
        if (done < t.n)
            cast_kernel<<<groups256(t.n - done), 256, 0, s>>>(d, a, t.n - done, t.out, t.a, done);
        return;
    }
    Compact v{};
    v.rank = out.rank ? out.rank : in.rank;
    if (t.n <= 0xffffffffLL) {
        unsigned stride = 1;
        for (int i = v.rank - 1; i >= 0; --i) {
            if (out.stride[i] > 0xffffffffLL || in.stride[i] > 0xffffffffLL) {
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
        compact_kernel<<<blocks(t.n), 128, 0, s>>>(d, a, (unsigned)t.n, v);
    } else
        copy_kernel<<<blocks(t.n), 128, 0, s>>>(t, d, a, out, in);
}
void reduce(hipStream_t s, Args t, void *d, const void *a, const void *b, void *idx) {
    if (t.n)
        reduce_kernel<<<blocks(t.n), 128, 0, s>>>(t, d, a, b, idx);
}
void scan(hipStream_t s, Args t, void *dst, const void *src) {
    if (t.n)
        scan_kernel<<<blocks(t.n), 128, 0, s>>>(t, dst, src);
}
void pairs(hipStream_t s, Args t, void *dst, const void *src, const I *r, const I *c) {
    if (t.n)
        pairs_kernel<<<blocks(t.n), 128, 0, s>>>(t, dst, src, r, c);
}
void gather(hipStream_t s, Args t, void *d, const void *a, const void *ids, I rows, I pad,
            bool scatter) {
    if (t.n)
        index_kernel<<<blocks(t.n), 128, 0, s>>>(t, d, a, ids, rows, pad, scatter);
}
void loss(hipStream_t s, Args t, void *d, const void *a, const void *ids, const void *w, void *total,
          const void *grad, I ignore) {
    if (t.n)
        nll_kernel<<<blocks(t.n), 128, 0, s>>>(t, d, a, ids, w, total, grad, ignore);
}
#endif
} // namespace ta
