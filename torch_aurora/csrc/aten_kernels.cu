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
__device__ inline void store(void *p, int type, I i, float v) {
    switch (type) {
    case F32:
        ((float *)p)[i] = v;
        break;
    case F16:
        ((_Float16 *)p)[i] = v;
        break;
    case BF16: {
        unsigned u = __float_as_uint(v);
        ((unsigned short *)p)[i] = (u + 32767 + ((u >> 16) & 1)) >> 16;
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
    if ((in == I64 || in == I32) && out == I64)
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
        float a = t.a < 0 ? t.x : load(pa, t.a, i);
        float b = t.b < 0 ? t.y : load(pb, t.b, t.width ? i % t.width : i);
        float c = t.c < 0 ? t.z : load(pc, t.c, i);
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
        case Pow:
            v = b == 2 ? a * a
                       : powf(fabsf(a), b) * (a < 0 ? (b != floorf(b) ? __uint_as_float(0x7fc00000u)
                                                                      : ((int)b & 1 ? -1.f : 1.f))
                                                    : 1.f);
            break;
        case Neg:
            v = -a;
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
        }
        store(dst, t.out, i, v);
    }
}
__global__ void reduce_kernel(Args t, void *dst, const void *src, const void *grad, void *indices) {
    EACH(t.n) {
        I start = (i / t.inner) * t.width * t.inner + i % t.inner;
        float s = 0;
        I arg = 0;
        for (I j = 0; j < t.width; ++j) {
            I k = start + j * t.inner;
            if (t.op == Sum && t.offset && k >= t.offset)
                break;
            float v = load(src, t.a, k);
            if (t.op == Sum && t.z)
                v *= v;
            if (t.op == Max || t.op == Min || t.op == Softmax || t.op == LogSoftmax) {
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
void point(hipStream_t s, Args t, void *d, const void *a, const void *b, const void *c) {
    if (t.n)
        point_kernel<<<blocks(t.n), 128, 0, s>>>(t, d, a, b, c);
}
void strided(hipStream_t s, Args t, void *d, const void *a, View out, View in) {
    if (!t.n)
        return;
    Compact v{};
    v.rank = out.rank ? out.rank : in.rank;
    if (t.n <= 0xffffffffLL) {
        if (!v.rank) {
            v.rank = 1;
            v.size[0] = (unsigned)t.n;
            v.dst[0] = v.src[0] = 1;
        } else {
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
