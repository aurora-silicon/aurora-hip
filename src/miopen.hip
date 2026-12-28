#include <miopen/miopen.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <new>
#include <type_traits>

struct miopenHandle {
    hipStream_t stream{};
};

struct miopenTensorDescriptor {
    int n{}, c{}, h{}, w{};
    int elements() const { return n * c * h * w; }
};

struct miopenPoolingDescriptor {
    miopenPoolingMode_t mode{};
    int kh{}, kw{}, ph{}, pw{}, sh{}, sw{};
    miopenPoolingWorkspaceIndexMode_t index{};
};

struct miopenActivationDescriptor {
    miopenActivationMode_t mode{};
    double a{}, b{}, gamma{};
    bool initialized{};
};

struct miopenConvolutionDescriptor {
    miopenConvolutionMode_t mode{};
    int ph{}, pw{}, sh{}, sw{}, dh{}, dw{}, groups{};
};

namespace {
template<class T> miopenStatus_t create(T** output) {
    if (!output) return miopenStatusBadParm;
    *output = new (std::nothrow) T;
    return *output ? miopenStatusSuccess : miopenStatusAllocFailed;
}

miopenStatus_t status(hipError_t error) {
    switch (error) {
    case hipSuccess: return miopenStatusSuccess;
    case hipErrorOutOfMemory: return miopenStatusAllocFailed;
    case hipErrorInvalidValue:
    case hipErrorInvalidDevicePointer:
    case hipErrorInvalidResourceHandle: return miopenStatusBadParm;
    case hipErrorNotSupported:
    case hipErrorStreamCaptureUnsupported: return miopenStatusNotImplemented;
    default: return miopenStatusInternalError;
    }
}

// Keep both shape products and intermediate shader coordinates in signed
// 32-bit range. Test before multiplying so invalid host shapes cannot wrap.
bool packed(int n, int c, int h, int w) {
    return n > 0 && c > 0 && h > 0 && w > 0 && n <= INT32_MAX / c / h / w;
}

int spatial(int input, int kernel, int pad, int stride, int dilation) {
    int64_t padded = int64_t(input) + 2LL * pad;
    int64_t effective = 1 + int64_t(kernel - 1) * dilation;
    if (padded > INT32_MAX || padded < effective) return 0;
    return int((padded - effective) / stride + 1);
}

miopenStatus_t shape(miopenConvolutionDescriptor_t conv, miopenTensorDescriptor_t x,
                     miopenTensorDescriptor_t w, miopenTensorDescriptor& out) {
    if (!conv || !x || !w) return miopenStatusBadParm;
    if (!conv->groups || !x->n || !w->n) return miopenStatusNotInitialized;
    int g = conv->groups;
    if (x->c % g || w->n % g || w->c != x->c / g ||
        (conv->mode == miopenDepthwise && g != x->c)) return miopenStatusBadParm;
    int oh = spatial(x->h, w->h, conv->ph, conv->sh, conv->dh);
    int ow = spatial(x->w, w->w, conv->pw, conv->sw, conv->dw);
    if (!packed(x->n, w->n, oh, ow)) return miopenStatusBadParm;
    out = {x->n, w->n, oh, ow};
    return miopenStatusSuccess;
}

struct Span {
    const void* ptr;
    size_t bytes;

    bool valid() const {
        void* base;
        size_t size;
        auto addr = reinterpret_cast<uintptr_t>(ptr);
        if (!ptr || addr % sizeof(float) ||
            hipMemGetAddressRange(&base, &size, const_cast<void*>(ptr)) != hipSuccess) return false;
        return bytes <= size - (addr - reinterpret_cast<uintptr_t>(base));
    }

    bool overlaps(Span other) const {
        auto a = reinterpret_cast<uintptr_t>(ptr);
        auto b = reinterpret_cast<uintptr_t>(other.ptr);
        return a <= b ? b - a < bytes : a - b < other.bytes;
    }
};

unsigned blocks(unsigned elements) { return std::min(65535u, (elements + 127u) / 128u); }

// Implicit GEMM. Each 16 x 8 group accumulates a 32 x 64 output tile
// in 4 x 4 register blocks. Use 2 x 2 for the gradients to expose more
// parallelism, especially when reducing many pixels into a small filter.
//   1. Y  = W * patches(X)
//   2. dX = transposed taps(W) * reverse patches(dY), for unit stride
//   3. dW = dY * patches(X)^T, folding the batch into the reduction.
// Keep the original tap order and never materialize a patch matrix.
template<int PassId>
__global__ void convolution_tiled(const float* a, const float* b, float* dst,
    int m, int n, int depth, int channels, int ih, int iw, int outputs, int oh, int ow,
    int kh, int kw, int ph, int pw, int sh, int sw, float alpha, float beta) {
    __shared__ float lhs[8][33];
    __shared__ float rhs[8][65];
    __shared__ int valid[8][65];
    int tx = int(threadIdx.x);
    int ty = int(threadIdx.y);
    int lane = ty * 16 + tx;
    int extent = PassId == 1 ? 4 : 2;
    int row = int(blockIdx.y) * (8 * extent);
    int cols = 16 * extent;
    int col = int(blockIdx.x) * cols;
    int batch = int(blockIdx.z);
    int plane = oh * ow;
    int taps = kh * kw;
    float4 acc0 = make_float4(0.f, 0.f, 0.f, 0.f);
    float4 acc1 = acc0;
    float4 acc2 = acc0;
    float4 acc3 = acc0;
    for (int base = 0; base < depth; base += 8) {
        // Adjacent threads fetch adjacent taps or dY pixels. For dX,
        // transpose the channel indices and reduce over (r, s, oc).
        for (int j = 0; j < 8 * extent; j += 16) {
            int i = lane / 8 + j;
            int o = row + i;
            int k = base + lane % 8;
            float v = 0.f;
            if (o < m && k < depth) {
                if (PassId == 1) v = b[o * depth + k];
                if (PassId == 2) v = b[((k % outputs) * channels + o) * taps + k / outputs];
                if (PassId == 3) v = a[((k / plane) * outputs + o) * plane + k % plane];
            }
            lhs[lane % 8][i] = v;
        }
        for (int j = 0; j < 8 * cols; j += 128) {
            // dW reads consecutive spatial positions and transposes on
            // store to shared memory. Padding avoids bank conflicts.
            int i = PassId == 3 ? (lane + j) / 8 : lane % cols;
            int t = PassId == 3 ? lane % 8 : (lane + j) / cols;
            int p = col + i;
            int k = base + t;
            float v = 0.f;
            int inside = 0;
            if (p < n && k < depth) {
                if (PassId == 2) {
                    int tap = k / outputs;
                    int y = p / iw + ph - tap / kw;
                    int x = p % iw + pw - tap % kw;
                    if (y >= 0 && y < oh && x >= 0 && x < ow) {
                        inside = 1;
                        v = a[((batch * outputs + k % outputs) * oh + y) * ow + x];
                    }
                } else {
                    int tap = PassId == 3 ? p : k;
                    int pos = PassId == 3 ? k % plane : p;
                    int image = PassId == 3 ? k / plane : batch;
                    int y = pos / ow * sh - ph + tap / kw % kh;
                    int x = pos % ow * sw - pw + tap % kw;
                    if (y >= 0 && y < ih && x >= 0 && x < iw) {
                        inside = 1;
                        int offset = ((image * channels + tap / taps) * ih + y) * iw + x;
                        v = PassId == 3 ? b[offset] : a[offset];
                    }
                }
            }
            rhs[t][i] = v;
            valid[t][i] = inside;
        }
        __syncthreads();
        for (int t = 0; t < 8; ++t) {
            // Skip padded taps even for non-finite filters or upstream
            // gradients. Multiplying infinity by a synthetic zero gives NaN.
            float4 v = make_float4(lhs[t][ty], lhs[t][ty + 8],
                                   extent == 4 ? lhs[t][ty + 16] : 0.f,
                                   extent == 4 ? lhs[t][ty + 24] : 0.f);
            if (valid[t][tx] != 0) acc0 += v * rhs[t][tx];
            if (valid[t][tx + 16] != 0) acc1 += v * rhs[t][tx + 16];
            if (extent == 4 && valid[t][tx + 32] != 0) acc2 += v * rhs[t][tx + 32];
            if (extent == 4 && valid[t][tx + 48] != 0) acc3 += v * rhs[t][tx + 48];
        }
        __syncthreads();
    }
    for (int r = 0; r < extent; ++r) {
        int o = row + ty + r * 8;
        if (o < m) {
            for (int s = 0; s < extent; ++s) {
                int p = col + tx + s * 16;
                if (p < n) {
                    int index = (batch * m + o) * n + p;
                    float4 v = s == 0 ? acc0 : (s == 1 ? acc1 : (s == 2 ? acc2 : acc3));
                    float value = alpha * (r == 0 ? v.x : (r == 1 ? v.y : (r == 2 ? v.z : v.w)));
                    if (beta != 0.f) value += beta * dst[index];
                    dst[index] = value;
                }
            }
        }
    }
}

// A lane owns one output, with contiguous lanes traversing the width first.
// All filters belonging to the same group read the same input channel range.
__global__ void convolution(const float* x, const float* weights, float* y, unsigned elements,
                            int batches, int channels, int ih, int iw, int outputs, int oh, int ow,
                            int kh, int kw, int inputsPerGroup, int outputsPerGroup,
                            int ph, int pw, int sh, int sw, int dh, int dw, float alpha, float beta) {
    for (unsigned i = blockIdx.x * blockDim.x + threadIdx.x; i < elements; i += gridDim.x * blockDim.x) {
        int index = int(i);
        int ox = index % ow;
        int oy = (index / ow) % oh;
        int oc = (index / (ow * oh)) % outputs;
        int batch = index / (ow * oh * outputs);
        int first = (oc / outputsPerGroup) * inputsPerGroup;
        int top = oy * sh - ph;
        int left = ox * sw - pw;
        float sum = 0.0f;
        if (alpha != 0.0f) {
            for (int c = 0; c < inputsPerGroup; ++c) {
                int image = (batch * channels + first + c) * ih * iw;
                int filter = (oc * inputsPerGroup + c) * kh * kw;
                for (int r = 0; r < kh; ++r) {
                    int iy = top + r * dh;
                    if (iy >= 0 && iy < ih) {
                        for (int s = 0; s < kw; ++s) {
                            int ix = left + s * dw;
                            if (ix >= 0 && ix < iw)
                                sum += x[image + iy * iw + ix] * weights[filter + r * kw + s];
                        }
                    }
                }
            }
        }
        float value = alpha * sum;
        if (beta != 0.0f) value += beta * y[i];
        y[i] = value;
    }
}

// Invert the stride for each candidate filter tap. Only integral output
// coordinates contributed to this input, including at padded boundaries.
__global__ void backward_data(const float* dy, const float* weights, float* dx, unsigned elements,
                              int batches, int channels, int ih, int iw, int outputs, int oh, int ow,
                              int kh, int kw, int inputsPerGroup, int outputsPerGroup,
                              int ph, int pw, int sh, int sw, int dh, int dw, float alpha, float beta) {
    for (unsigned i = blockIdx.x * blockDim.x + threadIdx.x; i < elements; i += gridDim.x * blockDim.x) {
        int index = int(i);
        int ix = index % iw;
        int iy = (index / iw) % ih;
        int ic = (index / (iw * ih)) % channels;
        int batch = index / (iw * ih * channels);
        int first = (ic / inputsPerGroup) * outputsPerGroup;
        float sum = 0.0f;
        if (alpha != 0.0f) {
            for (int r = 0; r < kh; ++r) {
                int row = iy + ph - r * dh;
                if (row >= 0 && row % sh == 0 && row / sh < oh) {
                    for (int s = 0; s < kw; ++s) {
                        int col = ix + pw - s * dw;
                        if (col >= 0 && col % sw == 0 && col / sw < ow) {
                            for (int oc = first; oc < first + outputsPerGroup; ++oc) {
                                int out = ((batch * outputs + oc) * oh + row / sh) * ow + col / sw;
                                int tap = ((oc * inputsPerGroup + ic % inputsPerGroup) * kh + r) * kw + s;
                                sum += dy[out] * weights[tap];
                            }
                        }
                    }
                }
            }
        }
        float value = alpha * sum;
        if (beta != 0.0f) value += beta * dx[i];
        dx[i] = value;
    }
}

// A filter tap has a unique writer. Accumulate over batches and spatial
// positions without atomic updates or a separate reduction buffer.
__global__ void backward_weights(const float* dy, const float* x, float* grad, unsigned elements,
                                 int batches, int channels, int ih, int iw, int outputs, int oh, int ow,
                                 int kh, int kw, int inputsPerGroup, int outputsPerGroup,
                                 int ph, int pw, int sh, int sw, int dh, int dw, float alpha, float beta) {
    for (unsigned i = blockIdx.x * blockDim.x + threadIdx.x; i < elements; i += gridDim.x * blockDim.x) {
        int index = int(i);
        int s = index % kw;
        int r = (index / kw) % kh;
        int oc = index / (kh * kw * inputsPerGroup);
        int ic = (oc / outputsPerGroup) * inputsPerGroup + (index / (kh * kw)) % inputsPerGroup;
        float sum = 0.0f;
        if (alpha != 0.0f) {
            for (int batch = 0; batch < batches; ++batch) {
                for (int oy = 0; oy < oh; ++oy) {
                    int iy = oy * sh - ph + r * dh;
                    if (iy >= 0 && iy < ih) {
                        for (int ox = 0; ox < ow; ++ox) {
                            int ix = ox * sw - pw + s * dw;
                            if (ix >= 0 && ix < iw) {
                                int image = ((batch * channels + ic) * ih + iy) * iw + ix;
                                int out = ((batch * outputs + oc) * oh + oy) * ow + ox;
                                sum += dy[out] * x[image];
                            }
                        }
                    }
                }
            }
        }
        float value = alpha * sum;
        if (beta != 0.0f) value += beta * grad[i];
        grad[i] = value;
    }
}

__global__ void backward_bias(const float* dy, float* db, unsigned batches, unsigned plane,
                              unsigned channels, float alpha, float beta) {
    for (unsigned c = blockIdx.x * blockDim.x + threadIdx.x; c < channels; c += gridDim.x * blockDim.x) {
        float sum = 0.0f;
        if (alpha != 0.0f) {
            for (unsigned n = 0u; n < batches; ++n)
                for (unsigned p = 0u; p < plane; ++p)
                    sum += dy[(n * channels + c) * plane + p];
        }
        float value = alpha * sum;
        if (beta != 0.0f) value += beta * db[c];
        db[c] = value;
    }
}

__global__ void add_bias(const float* bias, float* y, unsigned count, unsigned plane, unsigned channels) {
    for (unsigned i = blockIdx.x * blockDim.x + threadIdx.x; i < count; i += gridDim.x * blockDim.x)
        y[i] += bias[(i / plane) % channels];
}

// Keep the shuffle-free kernels separate: hipvk records subgroup features
// for a whole shader, even when a runtime branch would skip the shuffle.
// Eight 32-lane teams publish one value each. Every team then reduces the
// same eight values, so the broadcast needs no second workgroup barrier.
bool use_shuffle() {
    hipDeviceProp_t props{};
    return hipGetDeviceProperties(&props, 0) == hipSuccess &&
           props.hasShuffle && props.warpSize >= 32 &&
           props.maxThreadsPerBlock >= 256 && props.maxThreadsDim[0] >= 256;
}

template<class Kernel, class... Args>
hipError_t reduce_launch(Kernel shuffle, Kernel shared, unsigned grid, hipStream_t stream, Args... args) {
    if (use_shuffle()) return hipLaunchKernelGGL(shuffle, grid, 256, 0, stream, args...);
    return hipLaunchKernelGGL(shared, grid, 128, 0, stream, args...);
}

__device__ float sum8(float v) {
    v += __shfl_xor(v, 4u, 8);
    v += __shfl_xor(v, 2u, 8);
    return v + __shfl_xor(v, 1u, 8);
}

__device__ float sum32(float v) {
    v += __shfl_xor(v, 16u, 32);
    v += __shfl_xor(v, 8u, 32);
    return sum8(v);
}

__device__ float max8(float v) {
    v = fmaxf(v, __shfl_xor(v, 4u, 8));
    v = fmaxf(v, __shfl_xor(v, 2u, 8));
    return fmaxf(v, __shfl_xor(v, 1u, 8));
}

__device__ float max32(float v) {
    v = fmaxf(v, __shfl_xor(v, 16u, 32));
    v = fmaxf(v, __shfl_xor(v, 8u, 32));
    return max8(v);
}

// One workgroup owns a normalization domain. The channel mode interleaves
// neighboring spatial positions while instance mode uses a contiguous row.
__global__ void softmax_forward(const float* x, float* y, unsigned rows, unsigned width,
                                unsigned stride, unsigned logarithmic, float alpha, float beta) {
    __shared__ float partial[128];
    unsigned lane = threadIdx.x;
    for (unsigned row = blockIdx.x; row < rows; row += gridDim.x) {
        unsigned base = (row / stride) * width * stride + row % stride;
        float largest = -3.402823466e38f;
        for (unsigned j = lane; j < width; j += blockDim.x)
            largest = fmaxf(largest, x[base + j * stride]);
        partial[lane] = largest;
        __syncthreads();
        for (unsigned step = 64u; step > 0u; step >>= 1u) {
            if (lane < step) partial[lane] = fmaxf(partial[lane], partial[lane + step]);
            __syncthreads();
        }
        largest = partial[0];
        __syncthreads();
        float sum = 0.0f;
        for (unsigned j = lane; j < width; j += blockDim.x)
            sum += expf(__fsub_rn(x[base + j * stride], largest));
        partial[lane] = sum;
        __syncthreads();
        for (unsigned step = 64u; step > 0u; step >>= 1u) {
            if (lane < step) partial[lane] += partial[lane + step];
            __syncthreads();
        }
        sum = partial[0];
        float normalizer = logarithmic != 0u ? logf(sum) : 1.0f / sum;
        for (unsigned j = lane; j < width; j += blockDim.x) {
            unsigned i = base + j * stride;
            float shifted = __fsub_rn(x[i], largest);
            float value = logarithmic != 0u ? shifted - normalizer : expf(shifted) * normalizer;
            value = alpha != 0.0f ? alpha * value : 0.0f;
            if (beta != 0.0f) value += beta * y[i];
            y[i] = value;
        }
        __syncthreads();
    }
}

__global__ void softmax_forward_shuffle(const float* x, float* y, unsigned rows, unsigned width,
                                unsigned stride, unsigned logarithmic, float alpha, float beta) {
    __shared__ float peaks[8];
    __shared__ float partial[8];
    unsigned lane = threadIdx.x;
    unsigned team = lane >> 5u;
    unsigned slot = lane & 7u;
    for (unsigned row = blockIdx.x; row < rows; row += gridDim.x) {
        unsigned base = (row / stride) * width * stride + row % stride;
        float largest = -3.402823466e38f;
        for (unsigned j = lane; j < width; j += blockDim.x)
            largest = fmaxf(largest, x[base + j * stride]);
        largest = max32(largest);
        if ((lane & 31u) == 0u) peaks[team] = largest;
        __syncthreads();
        largest = max8(peaks[slot]);
        float sum = 0.0f;
        for (unsigned j = lane; j < width; j += blockDim.x)
            sum += expf(__fsub_rn(x[base + j * stride], largest));
        sum = sum32(sum);
        if ((lane & 31u) == 0u) partial[team] = sum;
        __syncthreads();
        sum = sum8(partial[slot]);
        float normalizer = logarithmic != 0u ? logf(sum) : 1.0f / sum;
        for (unsigned j = lane; j < width; j += blockDim.x) {
            unsigned i = base + j * stride;
            float shifted = __fsub_rn(x[i], largest);
            float value = logarithmic != 0u ? shifted - normalizer : expf(shifted) * normalizer;
            value = alpha != 0.0f ? alpha * value : 0.0f;
            if (beta != 0.0f) value += beta * y[i];
            y[i] = value;
        }
        if (row + gridDim.x < rows) __syncthreads();
    }
}

__global__ void softmax_backward(const float* y, const float* dy, float* dx, unsigned rows,
                                 unsigned width, unsigned stride, unsigned logarithmic,
                                 float alpha, float beta) {
    __shared__ float partial[128];
    unsigned lane = threadIdx.x;
    for (unsigned row = blockIdx.x; row < rows; row += gridDim.x) {
        unsigned base = (row / stride) * width * stride + row % stride;
        float sum = 0.0f;
        for (unsigned j = lane; j < width; j += blockDim.x) {
            unsigned i = base + j * stride;
            sum += logarithmic != 0u ? dy[i] : dy[i] * y[i];
        }
        partial[lane] = sum;
        __syncthreads();
        for (unsigned step = 64u; step > 0u; step >>= 1u) {
            if (lane < step) partial[lane] += partial[lane + step];
            __syncthreads();
        }
        sum = partial[0];
        for (unsigned j = lane; j < width; j += blockDim.x) {
            unsigned i = base + j * stride;
            float value = logarithmic != 0u ? dy[i] - expf(y[i]) * sum : y[i] * (dy[i] - sum);
            value = alpha != 0.0f ? alpha * value : 0.0f;
            if (beta != 0.0f) value += beta * dx[i];
            dx[i] = value;
        }
        __syncthreads();
    }
}

__global__ void softmax_backward_shuffle(const float* y, const float* dy, float* dx, unsigned rows,
                                 unsigned width, unsigned stride, unsigned logarithmic,
                                 float alpha, float beta) {
    __shared__ float partial[8];
    unsigned lane = threadIdx.x;
    unsigned team = lane >> 5u;
    unsigned slot = lane & 7u;
    for (unsigned row = blockIdx.x; row < rows; row += gridDim.x) {
        unsigned base = (row / stride) * width * stride + row % stride;
        float sum = 0.0f;
        for (unsigned j = lane; j < width; j += blockDim.x) {
            unsigned i = base + j * stride;
            sum += logarithmic != 0u ? dy[i] : dy[i] * y[i];
        }
        sum = sum32(sum);
        if ((lane & 31u) == 0u) partial[team] = sum;
        __syncthreads();
        sum = sum8(partial[slot]);
        for (unsigned j = lane; j < width; j += blockDim.x) {
            unsigned i = base + j * stride;
            float value = logarithmic != 0u ? dy[i] - expf(y[i]) * sum : y[i] * (dy[i] - sum);
            value = alpha != 0.0f ? alpha * value : 0.0f;
            if (beta != 0.0f) value += beta * dx[i];
            dx[i] = value;
        }
        if (row + gridDim.x < rows) __syncthreads();
    }
}

// The exponential argument stays non-positive on both branches.
__device__ float logistic(float v) {
    float e = expf(-fabsf(v));
    return v < 0.0f ? e / (1.0f + e) : 1.0f / (1.0f + e);
}

// Approximate the lower normal tail directly to avoid cancellation for x < 0.
// Abramowitz and Stegun 26.2.17, absolute CDF error below 7.5e-8 in real arithmetic.
__device__ float normal_cdf(float x) {
    float t = 1.0f / (1.0f + 0.2316419f * fabsf(x));
    float p = ((((1.330274429f * t - 1.821255978f) * t + 1.781477937f) * t
               - 0.356563782f) * t + 0.319381530f) * t;
    float tail = 0.3989422804f * expf(-0.5f * x * x) * p;
    return x < 0.0f ? tail : 1.0f - tail;
}

__device__ float gelu_gate(float x) {
    return logistic(1.5957691216f * x * (1.0f + 0.044715f * x * x));
}

// Use the public MIOpen mode numbers in device code. The frontend accepts
// primitive scalars, so descriptor enums are converted at the call site.
__global__ void activation_forward(const float* x, float* y, unsigned count, int mode,
                                   float a, float b, float alpha, float beta) {
    for (unsigned i = blockIdx.x * blockDim.x + threadIdx.x; i < count; i += gridDim.x * blockDim.x) {
        float v = x[i];
        float f = v;
        if (mode == 1001) f = v * logistic(v);
        if (mode == 1002) f = v * normal_cdf(v);
        if (mode == 1003) f = v * gelu_gate(v);
        if (mode == 1) f = logistic(v);
        if (mode == 2) {
            float t = a * v;
            float e = expf(-2.0f * fabsf(t));
            float mag = (1.0f - e) / (1.0f + e);
            f = b * (t < 0.0f ? -mag : mag);
            if (fabsf(t) < 0.01f) f = b * t * (1.0f - t * t / 3.0f);
        }
        if (mode == 3) f = v < 0.0f ? 0.0f : v;
        if (mode == 4) {
            float e = expf(-fabsf(v));
            float tail = e < 0.001f ? e * (1.0f - 0.5f * e) : logf(1.0f + e);
            f = (v > 0.0f ? v : 0.0f) + tail;
        }
        if (mode == 5) f = fabsf(v);
        if (mode == 7) f = v < 0.0f ? 0.0f : (v > a ? a : v);
        if (mode == 8 && v <= 0.0f) f = a * v;
        if (mode == 9 && v <= 0.0f) {
            f = a * (expf(v) - 1.0f);
            if (v > -0.001f) f = a * v * (1.0f + 0.5f * v);
        }
        if (mode == 10) f = v < a ? a : (v > b ? b : v);
        float value = alpha != 0.0f ? alpha * f : 0.0f;
        if (beta != 0.0f) value += beta * y[i];
        y[i] = value;
    }
}

__global__ void activation_backward(const float* y, const float* dy, const float* x, float* dx,
                                    unsigned count, int mode, float a, float b, float alpha, float beta) {
    for (unsigned i = blockIdx.x * blockDim.x + threadIdx.x; i < count; i += gridDim.x * blockDim.x) {
        float v = x[i];
        float slope = 1.0f;
        if (mode == 1001) {
            float gate = logistic(v);
            slope = gate * (1.0f + v * (1.0f - gate));
        }
        if (mode == 1002)
            slope = normal_cdf(v) + v * 0.3989422804f * expf(-0.5f * v * v);
        if (mode == 1003) {
            float gate = gelu_gate(v);
            slope = gate;
            if (fabsf(v) < 20.0f)
                slope += v * gate * (1.0f - gate) * 1.5957691216f * (1.0f + 0.134145f * v * v);
        }
        if (mode == 1) slope = y[i] * (1.0f - y[i]);
        if (mode == 2) {
            float e = expf(-2.0f * fabsf(a * v));
            slope = a * b * 4.0f * e / ((1.0f + e) * (1.0f + e));
        }
        if (mode == 3) slope = v > 0.0f ? 1.0f : 0.0f;
        if (mode == 4) slope = logistic(v);
        if (mode == 5) slope = v > 0.0f ? 1.0f : (v < 0.0f ? -1.0f : 0.0f);
        if (mode == 7) slope = v > 0.0f && v < a ? 1.0f : 0.0f;
        if (mode == 8 && v <= 0.0f) slope = a;
        if (mode == 9 && v <= 0.0f) slope = a * expf(v);
        if (mode == 10) slope = v > a && v < b ? 1.0f : 0.0f;
        float value = alpha != 0.0f ? alpha * slope * dy[i] : 0.0f;
        if (beta != 0.0f) value += beta * dx[i];
        dx[i] = value;
    }
}

// Each window writes its result and, for max training, a single argmax.
// A strict comparison preserves the first maximum in row-major order.
__global__ void pool_forward(const float* x, float* y, unsigned* mask, unsigned count,
                             int ih, int iw, int oh, int ow, int kh, int kw, int ph, int pw,
                             int sh, int sw, int mode, int save, int image, float alpha, float beta) {
    for (unsigned i = blockIdx.x * blockDim.x + threadIdx.x; i < count; i += gridDim.x * blockDim.x) {
        int plane = int(i) / (oh * ow);
        int top = (int(i) / ow) % oh * sh - ph;
        int left = int(i) % ow * sw - pw;
        int bottom = top + kh < ih ? top + kh : ih;
        int right = left + kw < iw ? left + kw : iw;
        int firstRow = top > 0 ? top : 0;
        int firstCol = left > 0 ? left : 0;
        float result = 0.0f;
        int winner = -1;
        for (int row = firstRow; row < bottom; ++row) {
            for (int col = firstCol; col < right; ++col) {
                float v = x[(plane * ih + row) * iw + col];
                if (mode == 0) {
                    if (winner < 0 || v > result || v != v) {
                        result = v;
                        winner = image != 0 ? row * iw + col : (row - top) * kw + (col - left);
                    }
                } else {
                    result += v;
                }
            }
        }
        if (mode != 0) {
            int divisor = mode == 1 ? (bottom - firstRow) * (right - firstCol) : kh * kw;
            result /= float(divisor);
        }
        if (save != 0) mask[i] = unsigned(winner);
        float value = alpha != 0.0f ? alpha * result : 0.0f;
        if (beta != 0.0f) value += beta * y[i];
        y[i] = value;
    }
}

// Invert window membership so each input gradient has one writer even
// when the stride is smaller than the pooling window.
__global__ void pool_backward(const float* dy, const unsigned* mask, float* dx, unsigned count,
                              int ih, int iw, int oh, int ow, int kh, int kw, int ph, int pw,
                              int sh, int sw, int mode, int image, float alpha, float beta) {
    for (unsigned i = blockIdx.x * blockDim.x + threadIdx.x; i < count; i += gridDim.x * blockDim.x) {
        int plane = int(i) / (ih * iw);
        int row = (int(i) / iw) % ih + ph;
        int col = int(i) % iw + pw;
        int startY = row < kh ? 0 : (row - kh) / sh + 1;
        int startX = col < kw ? 0 : (col - kw) / sw + 1;
        int lastY = row / sh < oh ? row / sh : oh - 1;
        int lastX = col / sw < ow ? col / sw : ow - 1;
        float sum = 0.0f;
        for (int oy = startY; oy <= lastY; ++oy) {
            for (int ox = startX; ox <= lastX; ++ox) {
                int j = (plane * oh + oy) * ow + ox;
                if (mode == 0) {
                    int index = image != 0 ? int(i) % (ih * iw) : (row - oy * sh) * kw + (col - ox * sw);
                    if (mask[j] == unsigned(index)) sum += dy[j];
                } else {
                    int divisor = kh * kw;
                    if (mode == 1) {
                        int top = oy * sh - ph;
                        int left = ox * sw - pw;
                        int endY = top + kh < ih ? top + kh : ih;
                        int endX = left + kw < iw ? left + kw : iw;
                        divisor = (endY - (top > 0 ? top : 0)) * (endX - (left > 0 ? left : 0));
                    }
                    sum += dy[j] / float(divisor);
                }
            }
        }
        float value = alpha != 0.0f ? alpha * sum : 0.0f;
        if (beta != 0.0f) value += beta * dx[i];
        dx[i] = value;
    }
}

// A workgroup owns one channel at a time. Sharing the statistics path
// keeps the backward recomputation consistent with the training kernel.
// Pass 0 trains, 1 infers and 2 differentiates. In the last case biasOrDy
// holds dy, and the running-statistic outputs instead receive parameter gradients.
__global__ void spatial_bn(const float* x, const float* scale, const float* biasOrDy, float* out,
                           float* means, float* variances, float* aux1, float* aux2,
                           unsigned count, unsigned channels, unsigned plane, unsigned pass,
                           unsigned stats, unsigned running, float epsilon, float factor,
                           float alpha, float beta, float alphaParam, float betaParam) {
    __shared__ float partial[128];
    __shared__ float products[128];
    unsigned lane = threadIdx.x;
    float size = float(count);
    for (unsigned c = blockIdx.x; c < channels; c += gridDim.x) {
        float mean = 0.0f;
        float inv = 0.0f;
        if (pass == 0u || stats == 0u) {
            // Center before summation to retain small differences when the
            // channel has a large common offset. Avoid E[x²] - E[x]².
            float origin = x[c * plane];
            float sum = 0.0f;
            for (unsigned j = lane; j < count; j += blockDim.x) {
                unsigned i = (j / plane * channels + c) * plane + j % plane;
                sum += __fsub_rn(x[i], origin);
            }
            partial[lane] = sum;
            __syncthreads();
            for (unsigned step = 64u; step > 0u; step >>= 1u) {
                if (lane < step) partial[lane] += partial[lane + step];
                __syncthreads();
            }
            mean = origin + partial[0] / size;
            __syncthreads();
            float squared = 0.0f;
            for (unsigned j = lane; j < count; j += blockDim.x) {
                unsigned i = (j / plane * channels + c) * plane + j % plane;
                float centered = __fsub_rn(x[i], mean);
                squared += centered * centered;
            }
            partial[lane] = squared;
            __syncthreads();
            for (unsigned step = 64u; step > 0u; step >>= 1u) {
                if (lane < step) partial[lane] += partial[lane + step];
                __syncthreads();
            }
            float variance = partial[0] / size;
            inv = 1.0f / sqrtf(variance + epsilon);
            if (lane == 0u && pass == 0u) {
                if (stats != 0u) {
                    means[c] = mean;
                    variances[c] = inv;
                }
                if (running != 0u && factor != 0.0f) {
                    float sample = count > 1u ? partial[0] / float(count - 1u) : variance;
                    float nextMean = factor * mean;
                    float nextVar = factor * sample;
                    if (factor != 1.0f) {
                        nextMean += (1.0f - factor) * aux1[c];
                        nextVar += (1.0f - factor) * aux2[c];
                    }
                    aux1[c] = nextMean;
                    aux2[c] = nextVar;
                }
            }
            __syncthreads();
        } else {
            mean = means[c];
            inv = pass == 1u ? 1.0f / sqrtf(variances[c] + epsilon) : variances[c];
        }
        float db = 0.0f;
        float dg = 0.0f;
        if (pass == 2u) {
            for (unsigned j = lane; j < count; j += blockDim.x) {
                unsigned i = (j / plane * channels + c) * plane + j % plane;
                float normalized = __fsub_rn(x[i], mean) * inv;
                db += biasOrDy[i];
                dg += biasOrDy[i] * normalized;
            }
            partial[lane] = db;
            products[lane] = dg;
            __syncthreads();
            for (unsigned step = 64u; step > 0u; step >>= 1u) {
                if (lane < step) {
                    partial[lane] += partial[lane + step];
                    products[lane] += products[lane + step];
                }
                __syncthreads();
            }
            db = partial[0];
            dg = products[0];
            if (lane == 0u) {
                float gradScale = alphaParam * dg;
                float gradBias = alphaParam * db;
                if (betaParam != 0.0f) {
                    gradScale += betaParam * aux1[c];
                    gradBias += betaParam * aux2[c];
                }
                aux1[c] = gradScale;
                aux2[c] = gradBias;
            }
        }
        for (unsigned j = lane; j < count; j += blockDim.x) {
            unsigned i = (j / plane * channels + c) * plane + j % plane;
            float normalized = __fsub_rn(x[i], mean) * inv;
            float v = 0.0f;
            if (pass == 2u)
                v = scale[c] * inv * (biasOrDy[i] - (db + normalized * dg) / size);
            else
                v = scale[c] * normalized + biasOrDy[c];
            float result = alpha * v;
            if (beta != 0.0f) result += beta * out[i];
            out[i] = result;
        }
        __syncthreads();
    }
}

__global__ void spatial_bn_shuffle(const float* x, const float* scale, const float* biasOrDy, float* out,
                           float* means, float* variances, float* aux1, float* aux2,
                           unsigned count, unsigned channels, unsigned plane, unsigned pass,
                           unsigned stats, unsigned running, float epsilon, float factor,
                           float alpha, float beta, float alphaParam, float betaParam) {
    __shared__ float offsets[8];
    __shared__ float partial[8];
    __shared__ float products[8];
    unsigned lane = threadIdx.x;
    unsigned team = lane >> 5u;
    unsigned slot = lane & 7u;
    float size = float(count);
    for (unsigned c = blockIdx.x; c < channels; c += gridDim.x) {
        float mean = 0.0f;
        float inv = 0.0f;
        if (pass == 0u || stats == 0u) {
            // Center before summation to retain small differences when the
            // channel has a large common offset. Avoid E[x²] - E[x]².
            float origin = x[c * plane];
            float sum = 0.0f;
            for (unsigned j = lane; j < count; j += blockDim.x) {
                unsigned i = (j / plane * channels + c) * plane + j % plane;
                sum += __fsub_rn(x[i], origin);
            }
            sum = sum32(sum);
            if ((lane & 31u) == 0u) offsets[team] = sum;
            __syncthreads();
            sum = sum8(offsets[slot]);
            mean = origin + sum / size;
            float squared = 0.0f;
            for (unsigned j = lane; j < count; j += blockDim.x) {
                unsigned i = (j / plane * channels + c) * plane + j % plane;
                float centered = __fsub_rn(x[i], mean);
                squared += centered * centered;
            }
            squared = sum32(squared);
            if ((lane & 31u) == 0u) partial[team] = squared;
            __syncthreads();
            squared = sum8(partial[slot]);
            float variance = squared / size;
            inv = 1.0f / sqrtf(variance + epsilon);
            if (lane == 0u && pass == 0u) {
                if (stats != 0u) {
                    means[c] = mean;
                    variances[c] = inv;
                }
                if (running != 0u && factor != 0.0f) {
                    float sample = count > 1u ? squared / float(count - 1u) : variance;
                    float nextMean = factor * mean;
                    float nextVar = factor * sample;
                    if (factor != 1.0f) {
                        nextMean += (1.0f - factor) * aux1[c];
                        nextVar += (1.0f - factor) * aux2[c];
                    }
                    aux1[c] = nextMean;
                    aux2[c] = nextVar;
                }
            }
            __syncthreads();
        } else {
            mean = means[c];
            inv = pass == 1u ? 1.0f / sqrtf(variances[c] + epsilon) : variances[c];
        }
        float db = 0.0f;
        float dg = 0.0f;
        if (pass == 2u) {
            for (unsigned j = lane; j < count; j += blockDim.x) {
                unsigned i = (j / plane * channels + c) * plane + j % plane;
                float normalized = __fsub_rn(x[i], mean) * inv;
                db += biasOrDy[i];
                dg += biasOrDy[i] * normalized;
            }
            db = sum32(db);
            dg = sum32(dg);
            if ((lane & 31u) == 0u) {
                partial[team] = db;
                products[team] = dg;
            }
            __syncthreads();
            db = sum8(partial[slot]);
            dg = sum8(products[slot]);
            if (lane == 0u) {
                float gradScale = alphaParam * dg;
                float gradBias = alphaParam * db;
                if (betaParam != 0.0f) {
                    gradScale += betaParam * aux1[c];
                    gradBias += betaParam * aux2[c];
                }
                aux1[c] = gradScale;
                aux2[c] = gradBias;
            }
        }
        for (unsigned j = lane; j < count; j += blockDim.x) {
            unsigned i = (j / plane * channels + c) * plane + j % plane;
            float normalized = __fsub_rn(x[i], mean) * inv;
            float v = 0.0f;
            if (pass == 2u)
                v = scale[c] * inv * (biasOrDy[i] - (db + normalized * dg) / size);
            else
                v = scale[c] * normalized + biasOrDy[c];
            float result = alpha * v;
            if (beta != 0.0f) result += beta * out[i];
            out[i] = result;
        }
        if (c + gridDim.x < channels) __syncthreads();
    }
}

bool matching(miopenTensorDescriptor_t a, miopenTensorDescriptor_t b) {
    return a && b && a->n && a->n == b->n && a->c == b->c && a->h == b->h && a->w == b->w;
}

struct Softmax {
    unsigned rows, width, stride, logarithmic;
    float alpha, beta;

    miopenStatus_t init(miopenHandle_t handle, const void* a, const void* b,
                        miopenTensorDescriptor_t src, const void* input,
                        miopenTensorDescriptor_t dst, void* output,
                        miopenSoftmaxAlgorithm_t algorithm, miopenSoftmaxMode_t mode) {
        if (!handle) return miopenStatusNotInitialized;
        if (!a || !b || !matching(src, dst)) return miopenStatusBadParm;
        if (algorithm != MIOPEN_SOFTMAX_FAST && algorithm != MIOPEN_SOFTMAX_ACCURATE &&
            algorithm != MIOPEN_SOFTMAX_LOG) return miopenStatusBadParm;
        if (mode != MIOPEN_SOFTMAX_MODE_INSTANCE && mode != MIOPEN_SOFTMAX_MODE_CHANNEL)
            return miopenStatusBadParm;
        Span in{input, src->elements() * sizeof(float)}, out{output, in.bytes};
        if (!in.valid() || !out.valid() || (input != output && in.overlaps(out)))
            return miopenStatusBadParm;
        stride = mode == MIOPEN_SOFTMAX_MODE_INSTANCE ? 1 : src->h * src->w;
        rows = src->n * stride;
        width = src->elements() / rows;
        logarithmic = algorithm == MIOPEN_SOFTMAX_LOG;
        alpha = *static_cast<const float*>(a);
        beta = *static_cast<const float*>(b);
        return miopenStatusSuccess;
    }
    unsigned grid() const { return std::min(rows, 65535u); }
};
} // namespace

const char* miopenGetErrorString(miopenStatus_t error) {
    switch (error) {
    case miopenStatusSuccess: return "Success";
    case miopenStatusNotInitialized: return "Handle or descriptor not initialized";
    case miopenStatusInvalidValue: return "Invalid value";
    case miopenStatusBadParm: return "Invalid parameter, shape or device range";
    case miopenStatusAllocFailed: return "Allocation failed";
    case miopenStatusInternalError: return "GPU execution failed";
    case miopenStatusNotImplemented: return "Unsupported MIOpen operation";
    default: return "Unknown MIOpen error";
    }
}

miopenStatus_t miopenCreate(miopenHandle_t* handle) { return create(handle); }
miopenStatus_t miopenCreateWithStream(miopenHandle_t* handle, miopenAcceleratorQueue_t stream) {
    auto result = create(handle);
    if (result == miopenStatusSuccess) (*handle)->stream = stream;
    return result;
}
miopenStatus_t miopenDestroy(miopenHandle_t handle) {
    if (!handle) return miopenStatusNotInitialized;
    delete handle;
    return miopenStatusSuccess;
}
miopenStatus_t miopenSetStream(miopenHandle_t handle, miopenAcceleratorQueue_t stream) {
    if (!handle) return miopenStatusNotInitialized;
    handle->stream = stream;
    return miopenStatusSuccess;
}
miopenStatus_t miopenGetStream(miopenHandle_t handle, miopenAcceleratorQueue_t* stream) {
    if (!handle) return miopenStatusNotInitialized;
    if (!stream) return miopenStatusBadParm;
    *stream = handle->stream;
    return miopenStatusSuccess;
}

miopenStatus_t miopenCreateTensorDescriptor(miopenTensorDescriptor_t* desc) { return create(desc); }
miopenStatus_t miopenDestroyTensorDescriptor(miopenTensorDescriptor_t desc) {
    if (!desc) return miopenStatusBadParm;
    delete desc;
    return miopenStatusSuccess;
}
miopenStatus_t miopenSet4dTensorDescriptor(miopenTensorDescriptor_t desc, miopenDataType_t type,
                                           int n, int c, int h, int w) {
    if (!desc || !packed(n, c, h, w)) return miopenStatusBadParm;
    if (type != miopenFloat) return miopenStatusNotImplemented;
    *desc = {n, c, h, w};
    return miopenStatusSuccess;
}
miopenStatus_t miopenSet4dTensorDescriptorEx(miopenTensorDescriptor_t desc, miopenDataType_t type,
                                             int n, int c, int h, int w, int ns, int cs, int hs, int ws) {
    if (!desc || !packed(n, c, h, w)) return miopenStatusBadParm;
    if (ns != c * h * w || cs != h * w || hs != w || ws != 1) return miopenStatusNotImplemented;
    return miopenSet4dTensorDescriptor(desc, type, n, c, h, w);
}
miopenStatus_t miopenGet4dTensorDescriptor(miopenTensorDescriptor_t desc, miopenDataType_t* type,
                                           int* n, int* c, int* h, int* w,
                                           int* ns, int* cs, int* hs, int* ws) {
    if (!desc) return miopenStatusBadParm;
    if (!desc->n) return miopenStatusNotInitialized;
    if (type) *type = miopenFloat;
    if (n) *n = desc->n;
    if (c) *c = desc->c;
    if (h) *h = desc->h;
    if (w) *w = desc->w;
    if (ns) *ns = desc->c * desc->h * desc->w;
    if (cs) *cs = desc->h * desc->w;
    if (hs) *hs = desc->w;
    if (ws) *ws = 1;
    return miopenStatusSuccess;
}
miopenStatus_t miopenSetTensorDescriptor(miopenTensorDescriptor_t desc, miopenDataType_t type,
                                         int rank, const int* d, const int* s) {
    if (!d) return miopenStatusBadParm;
    if (rank != 4) return miopenStatusNotImplemented;
    if (!s) return miopenSet4dTensorDescriptor(desc, type, d[0], d[1], d[2], d[3]);
    return miopenSet4dTensorDescriptorEx(desc, type, d[0], d[1], d[2], d[3], s[0], s[1], s[2], s[3]);
}
miopenStatus_t miopenSetTensorDescriptorV2(miopenTensorDescriptor_t desc, miopenDataType_t type,
                                           int rank, const size_t* dims, const size_t* strides) {
    if (!desc || !dims) return miopenStatusBadParm;
    if (rank != 4) return miopenStatusNotImplemented;
    // The shader uses signed 32-bit indexing. Reject large dimensions and
    // strides before narrowing, even when their low bits look packed.
    int d[4], s[4];
    for (int i = 0; i < 4; ++i) {
        if (dims[i] > INT32_MAX || (strides && strides[i] > INT32_MAX))
            return miopenStatusBadParm;
        d[i] = static_cast<int>(dims[i]);
        if (strides) s[i] = static_cast<int>(strides[i]);
    }
    return miopenSetTensorDescriptor(desc, type, rank, d, strides ? s : nullptr);
}
miopenStatus_t miopenGetTensorDescriptor(miopenTensorDescriptor_t desc, miopenDataType_t* type,
                                         int* d, int* s) {
    if (!d || !s) return miopenStatusBadParm;
    return miopenGet4dTensorDescriptor(desc, type, d, d + 1, d + 2, d + 3, s, s + 1, s + 2, s + 3);
}
miopenStatus_t miopenGetTensorDescriptorSize(miopenTensorDescriptor_t desc, int* rank) {
    if (!desc || !rank) return miopenStatusBadParm;
    if (!desc->n) return miopenStatusNotInitialized;
    *rank = 4;
    return miopenStatusSuccess;
}
miopenStatus_t miopenGetTensorNumBytes(miopenTensorDescriptor_t desc, size_t* bytes) {
    if (!desc || !bytes) return miopenStatusBadParm;
    if (!desc->n) return miopenStatusNotInitialized;
    *bytes = desc->elements() * sizeof(float);
    return miopenStatusSuccess;
}

miopenStatus_t miopenCreateConvolutionDescriptor(miopenConvolutionDescriptor_t* desc) {
    return create(desc);
}
miopenStatus_t miopenDestroyConvolutionDescriptor(miopenConvolutionDescriptor_t desc) {
    if (!desc) return miopenStatusBadParm;
    delete desc;
    return miopenStatusSuccess;
}
miopenStatus_t miopenInitConvolutionDescriptor(miopenConvolutionDescriptor_t desc,
                                              miopenConvolutionMode_t mode, int ph, int pw,
                                              int sh, int sw, int dh, int dw) {
    if (!desc || ph < 0 || pw < 0 || sh < 1 || sw < 1 || dh < 1 || dw < 1)
        return miopenStatusBadParm;
    if (mode != miopenConvolution && mode != miopenGroupConv && mode != miopenDepthwise)
        return miopenStatusNotImplemented;
    *desc = {mode, ph, pw, sh, sw, dh, dw, 1};
    return miopenStatusSuccess;
}
miopenStatus_t miopenGetConvolutionDescriptor(miopenConvolutionDescriptor_t desc,
                                             miopenConvolutionMode_t* mode, int* ph, int* pw,
                                             int* sh, int* sw, int* dh, int* dw) {
    if (!desc) return miopenStatusBadParm;
    if (!desc->groups) return miopenStatusNotInitialized;
    if (mode) *mode = desc->mode;
    if (ph) *ph = desc->ph;
    if (pw) *pw = desc->pw;
    if (sh) *sh = desc->sh;
    if (sw) *sw = desc->sw;
    if (dh) *dh = desc->dh;
    if (dw) *dw = desc->dw;
    return miopenStatusSuccess;
}
miopenStatus_t miopenSetConvolutionGroupCount(miopenConvolutionDescriptor_t desc, int groups) {
    if (!desc || groups < 1) return miopenStatusBadParm;
    if (!desc->groups) return miopenStatusNotInitialized;
    desc->groups = groups;
    return miopenStatusSuccess;
}
miopenStatus_t miopenGetConvolutionGroupCount(miopenConvolutionDescriptor_t desc, int* groups) {
    if (!desc || !groups) return miopenStatusBadParm;
    if (!desc->groups) return miopenStatusNotInitialized;
    *groups = desc->groups;
    return miopenStatusSuccess;
}
miopenStatus_t miopenGetConvolutionForwardOutputDim(miopenConvolutionDescriptor_t conv,
                                                   miopenTensorDescriptor_t x, miopenTensorDescriptor_t w,
                                                   int* n, int* c, int* h, int* width) {
    if (!n || !c || !h || !width) return miopenStatusBadParm;
    miopenTensorDescriptor out;
    auto result = shape(conv, x, w, out);
    if (result != miopenStatusSuccess) return result;
    *n = out.n; *c = out.c; *h = out.h; *width = out.w;
    return miopenStatusSuccess;
}
miopenStatus_t miopenConvolutionForwardGetWorkSpaceSize(miopenHandle_t handle,
    miopenTensorDescriptor_t w, miopenTensorDescriptor_t x, miopenConvolutionDescriptor_t conv,
    miopenTensorDescriptor_t y, size_t* bytes) {
    if (!handle) return miopenStatusNotInitialized;
    if (!y || !bytes) return miopenStatusBadParm;
    miopenTensorDescriptor out;
    auto result = shape(conv, x, w, out);
    if (result != miopenStatusSuccess) return result;
    if (out.n != y->n || out.c != y->c || out.h != y->h || out.w != y->w)
        return miopenStatusBadParm;
    *bytes = 0;
    return miopenStatusSuccess;
}

miopenStatus_t miopenConvolutionBackwardDataGetWorkSpaceSize(miopenHandle_t handle,
    miopenTensorDescriptor_t dyDesc, miopenTensorDescriptor_t wDesc,
    miopenConvolutionDescriptor_t conv, miopenTensorDescriptor_t dxDesc, size_t* bytes) {
    return miopenConvolutionForwardGetWorkSpaceSize(handle, wDesc, dxDesc, conv, dyDesc, bytes);
}
miopenStatus_t miopenConvolutionBackwardWeightsGetWorkSpaceSize(miopenHandle_t handle,
    miopenTensorDescriptor_t dyDesc, miopenTensorDescriptor_t xDesc,
    miopenConvolutionDescriptor_t conv, miopenTensorDescriptor_t dwDesc, size_t* bytes) {
    return miopenConvolutionForwardGetWorkSpaceSize(handle, dwDesc, xDesc, conv, dyDesc, bytes);
}

namespace {
enum class Pass { Forward, InputGradient, WeightGradient };

// The geometry is always described in forward order. Each pass changes
// which two tensors are read and which one receives the result.
template<class Kernel>
miopenStatus_t launch(Kernel kernel, Pass pass, miopenHandle_t handle, const void* alpha,
    const void* beta, miopenTensorDescriptor_t xDesc, miopenTensorDescriptor_t wDesc,
    miopenTensorDescriptor_t yDesc, miopenConvolutionDescriptor_t conv,
    const void* a, const void* b, void* dst) {
    if (!alpha || !beta) return miopenStatusBadParm;
    size_t workspace;
    auto result = miopenConvolutionForwardGetWorkSpaceSize(handle, wDesc, xDesc, conv, yDesc, &workspace);
    if (result != miopenStatusSuccess) return result;
    auto first = pass == Pass::Forward ? xDesc : yDesc;
    auto second = pass == Pass::WeightGradient ? xDesc : wDesc;
    auto output = pass == Pass::Forward ? yDesc : (pass == Pass::InputGradient ? xDesc : wDesc);
    Span in{a, first->elements() * sizeof(float)}, filter{b, second->elements() * sizeof(float)};
    Span out{dst, output->elements() * sizeof(float)};
    if (!in.valid() || !filter.valid() || !out.valid() || out.overlaps(in) || out.overlaps(filter))
        return miopenStatusBadParm;

    // Only tile when both output dimensions have useful parallelism
    // and the 3D grid fits the minimum Vulkan workgroup count limits.
    // The scalar path also handles zero alpha without reading either input.
    const float scale = *static_cast<const float*>(alpha);
    const float residual = *static_cast<const float*>(beta);
    const int m = pass == Pass::WeightGradient ? wDesc->n : output->c;
    const int n = pass == Pass::WeightGradient ? wDesc->elements() / m : output->h * output->w;
    const int batch = pass == Pass::WeightGradient ? 1 : output->n;
    const int depth = pass == Pass::Forward ? wDesc->elements() / wDesc->n :
                      pass == Pass::InputGradient ? wDesc->elements() / wDesc->c :
                      yDesc->elements() / yDesc->c;
    const int rows = pass == Pass::Forward ? 32 : 16;
    const int cols = 2 * rows;
    if (conv->groups == 1 && conv->dh == 1 && conv->dw == 1 && scale != 0.f &&
        (pass != Pass::InputGradient || (conv->sh == 1 && conv->sw == 1)) &&
        m >= 16 && n >= 32 && depth >= 8 &&
        m <= rows * 65535 && n <= cols * 65535 && batch <= 65535) {
        dim3 grid((n + cols - 1) / cols, (m + rows - 1) / rows, batch), block(16, 8);
        auto firstData = static_cast<const float*>(a);
        auto secondData = static_cast<const float*>(b);
        auto target = static_cast<float*>(dst);
        if (pass == Pass::Forward)
            return status(hipLaunchKernelGGL(convolution_tiled<1>, grid, block, 0, handle->stream,
                firstData, secondData, target, m, n, depth, xDesc->c, xDesc->h, xDesc->w,
                yDesc->c, yDesc->h, yDesc->w, wDesc->h, wDesc->w, conv->ph, conv->pw,
                conv->sh, conv->sw, scale, residual));
        if (pass == Pass::InputGradient)
            return status(hipLaunchKernelGGL(convolution_tiled<2>, grid, block, 0, handle->stream,
                firstData, secondData, target, m, n, depth, xDesc->c, xDesc->h, xDesc->w,
                yDesc->c, yDesc->h, yDesc->w, wDesc->h, wDesc->w, conv->ph, conv->pw,
                conv->sh, conv->sw, scale, residual));
        return status(hipLaunchKernelGGL(convolution_tiled<3>, grid, block, 0, handle->stream,
            firstData, secondData, target, m, n, depth, xDesc->c, xDesc->h, xDesc->w,
            yDesc->c, yDesc->h, yDesc->w, wDesc->h, wDesc->w, conv->ph, conv->pw,
            conv->sh, conv->sw, scale, residual));
    }
    return status(hipLaunchKernelGGL(kernel, blocks(output->elements()), 128, 0, handle->stream,
        static_cast<const float*>(a), static_cast<const float*>(b), static_cast<float*>(dst),
        output->elements(), xDesc->n, xDesc->c, xDesc->h, xDesc->w, yDesc->c, yDesc->h, yDesc->w,
        wDesc->h, wDesc->w, wDesc->c, yDesc->c / conv->groups, conv->ph, conv->pw,
        conv->sh, conv->sw, conv->dh, conv->dw, scale, residual));
}
} // namespace

miopenStatus_t miopenConvolutionForward(miopenHandle_t handle, const void* alpha,
    miopenTensorDescriptor_t xDesc, const void* x, miopenTensorDescriptor_t wDesc, const void* w,
    miopenConvolutionDescriptor_t conv, miopenConvFwdAlgorithm_t algo, const void* beta,
    miopenTensorDescriptor_t yDesc, void* y, void*, size_t) {
    if (algo != miopenConvolutionFwdAlgoDirect) return miopenStatusNotImplemented;
    return launch(convolution, Pass::Forward, handle, alpha, beta, xDesc, wDesc, yDesc, conv, x, w, y);
}

miopenStatus_t miopenConvolutionBackwardData(miopenHandle_t handle, const void* alpha,
    miopenTensorDescriptor_t dyDesc, const void* dy, miopenTensorDescriptor_t wDesc, const void* w,
    miopenConvolutionDescriptor_t conv, miopenConvBwdDataAlgorithm_t algo, const void* beta,
    miopenTensorDescriptor_t dxDesc, void* dx, void*, size_t) {
    if (algo != miopenConvolutionBwdDataAlgoDirect) return miopenStatusNotImplemented;
    return launch(backward_data, Pass::InputGradient, handle, alpha, beta, dxDesc, wDesc, dyDesc,
                  conv, dy, w, dx);
}

miopenStatus_t miopenConvolutionBackwardWeights(miopenHandle_t handle, const void* alpha,
    miopenTensorDescriptor_t dyDesc, const void* dy, miopenTensorDescriptor_t xDesc, const void* x,
    miopenConvolutionDescriptor_t conv, miopenConvBwdWeightsAlgorithm_t algo, const void* beta,
    miopenTensorDescriptor_t dwDesc, void* dw, void*, size_t) {
    if (algo != miopenConvolutionBwdWeightsAlgoDirect) return miopenStatusNotImplemented;
    return launch(backward_weights, Pass::WeightGradient, handle, alpha, beta, xDesc, dwDesc, dyDesc,
                  conv, dy, x, dw);
}

miopenStatus_t miopenConvolutionBackwardBias(miopenHandle_t handle, const void* alpha,
    miopenTensorDescriptor_t dyDesc, const void* dy, const void* beta,
    miopenTensorDescriptor_t dbDesc, void* db) {
    if (!handle) return miopenStatusNotInitialized;
    if (!alpha || !beta || !dbDesc || !dyDesc || !dyDesc->n || dbDesc->n != 1 ||
        dbDesc->c != dyDesc->c || dbDesc->h != 1 || dbDesc->w != 1) return miopenStatusBadParm;
    Span in{dy, dyDesc->elements() * sizeof(float)}, out{db, dbDesc->elements() * sizeof(float)};
    if (!in.valid() || !out.valid() || out.overlaps(in)) return miopenStatusBadParm;
    return status(hipLaunchKernelGGL(backward_bias, blocks(dyDesc->c), 128, 0, handle->stream,
        static_cast<const float*>(dy), static_cast<float*>(db), dyDesc->n, dyDesc->h * dyDesc->w,
        dyDesc->c, *static_cast<const float*>(alpha), *static_cast<const float*>(beta)));
}

namespace {
template<class Execute, class Algorithm>
miopenStatus_t find_direct(miopenHandle_t handle, miopenTensorDescriptor_t first, const void* a,
    miopenTensorDescriptor_t second, const void* b, miopenConvolutionDescriptor_t conv,
    miopenTensorDescriptor_t out, void* dst, int requested, int* returned, miopenConvAlgoPerf_t* results,
    void* workspace, size_t bytes, Execute execute, Algorithm algorithm) {
    if (!handle) return miopenStatusNotInitialized;
    if (requested < 1 || !returned || !results) return miopenStatusBadParm;
    *returned = 0;
    // There is one solver. Report wall time for a complete synchronized run,
    // including submission, so callers get a real observation on any driver.
    auto err = hipStreamSynchronize(handle->stream);
    if (err != hipSuccess) return status(err);
    const float one = 1, zero = 0;
    auto start = std::chrono::steady_clock::now();
    auto result = execute(handle, &one, first, a, second, b, conv, algorithm, &zero, out, dst,
                          workspace, bytes);
    if (result != miopenStatusSuccess) return result;
    err = hipStreamSynchronize(handle->stream);
    if (err != hipSuccess) return status(err);
    auto elapsed = std::chrono::steady_clock::now() - start;
    if constexpr (std::is_same_v<Algorithm, miopenConvFwdAlgorithm_t>)
        results[0].fwd_algo = algorithm;
    else if constexpr (std::is_same_v<Algorithm, miopenConvBwdDataAlgorithm_t>)
        results[0].bwd_data_algo = algorithm;
    else
        results[0].bwd_weights_algo = algorithm;
    results[0].time = std::chrono::duration<float, std::milli>(elapsed).count();
    results[0].memory = 0;
    *returned = 1;
    return miopenStatusSuccess;
}
} // namespace

miopenStatus_t miopenFindConvolutionForwardAlgorithm(miopenHandle_t handle,
    miopenTensorDescriptor_t xDesc, const void* x, miopenTensorDescriptor_t wDesc, const void* w,
    miopenConvolutionDescriptor_t conv, miopenTensorDescriptor_t yDesc, void* y,
    int requested, int* returned, miopenConvAlgoPerf_t* results, void* workspace,
    size_t bytes, bool) {
    return find_direct(handle, xDesc, x, wDesc, w, conv, yDesc, y, requested, returned,
                       results, workspace, bytes, miopenConvolutionForward,
                       miopenConvolutionFwdAlgoDirect);
}

miopenStatus_t miopenFindConvolutionBackwardDataAlgorithm(miopenHandle_t handle,
    miopenTensorDescriptor_t dyDesc, const void* dy, miopenTensorDescriptor_t wDesc, const void* w,
    miopenConvolutionDescriptor_t conv, miopenTensorDescriptor_t dxDesc, void* dx,
    int requested, int* returned, miopenConvAlgoPerf_t* results, void* workspace,
    size_t bytes, bool) {
    return find_direct(handle, dyDesc, dy, wDesc, w, conv, dxDesc, dx, requested, returned,
                       results, workspace, bytes, miopenConvolutionBackwardData,
                       miopenConvolutionBwdDataAlgoDirect);
}

miopenStatus_t miopenFindConvolutionBackwardWeightsAlgorithm(miopenHandle_t handle,
    miopenTensorDescriptor_t dyDesc, const void* dy, miopenTensorDescriptor_t xDesc, const void* x,
    miopenConvolutionDescriptor_t conv, miopenTensorDescriptor_t dwDesc, void* dw,
    int requested, int* returned, miopenConvAlgoPerf_t* results, void* workspace,
    size_t bytes, bool) {
    return find_direct(handle, dyDesc, dy, xDesc, x, conv, dwDesc, dw, requested, returned,
                       results, workspace, bytes, miopenConvolutionBackwardWeights,
                       miopenConvolutionBwdWeightsAlgoDirect);
}

miopenStatus_t miopenConvolutionForwardBias(miopenHandle_t handle, const void* alpha,
    miopenTensorDescriptor_t bDesc, const void* b, const void* beta,
    miopenTensorDescriptor_t yDesc, void* y) {
    if (!handle) return miopenStatusNotInitialized;
    if (!alpha || !beta || !bDesc || !yDesc || !yDesc->n || bDesc->n != 1 ||
        bDesc->c != yDesc->c || bDesc->h != 1 || bDesc->w != 1) return miopenStatusBadParm;
    if (*static_cast<const float*>(alpha) != 1 || *static_cast<const float*>(beta) != 0)
        return miopenStatusNotImplemented;
    Span bias{b, bDesc->elements() * sizeof(float)}, out{y, yDesc->elements() * sizeof(float)};
    if (!bias.valid() || !out.valid() || out.overlaps(bias)) return miopenStatusBadParm;
    return status(hipLaunchKernelGGL(add_bias, blocks(yDesc->elements()), 128, 0, handle->stream,
                                     static_cast<const float*>(b), static_cast<float*>(y),
                                     yDesc->elements(), yDesc->h * yDesc->w, yDesc->c));
}

miopenStatus_t miopenSoftmaxForward_V2(miopenHandle_t handle, const void* alpha,
    miopenTensorDescriptor_t xDesc, const void* x, const void* beta,
    miopenTensorDescriptor_t yDesc, void* y, miopenSoftmaxAlgorithm_t algorithm,
    miopenSoftmaxMode_t mode) {
    Softmax op;
    auto result = op.init(handle, alpha, beta, xDesc, x, yDesc, y, algorithm, mode);
    if (result != miopenStatusSuccess) return result;
    return status(reduce_launch(softmax_forward_shuffle, softmax_forward, op.grid(), handle->stream,
        static_cast<const float*>(x), static_cast<float*>(y), op.rows, op.width, op.stride,
        op.logarithmic, op.alpha, op.beta));
}

miopenStatus_t miopenSoftmaxBackward_V2(miopenHandle_t handle, const void* alpha,
    miopenTensorDescriptor_t yDesc, const void* y, miopenTensorDescriptor_t dyDesc, const void* dy,
    const void* beta, miopenTensorDescriptor_t dxDesc, void* dx, miopenSoftmaxAlgorithm_t algorithm,
    miopenSoftmaxMode_t mode) {
    Softmax op;
    auto result = op.init(handle, alpha, beta, yDesc, y, dxDesc, dx, algorithm, mode);
    if (result != miopenStatusSuccess) return result;
    if (!matching(yDesc, dyDesc)) return miopenStatusBadParm;
    Span in{dy, dyDesc->elements() * sizeof(float)}, out{dx, in.bytes};
    if (!in.valid() || (dy != dx && in.overlaps(out))) return miopenStatusBadParm;
    return status(reduce_launch(softmax_backward_shuffle, softmax_backward, op.grid(), handle->stream,
        static_cast<const float*>(y), static_cast<const float*>(dy), static_cast<float*>(dx),
        op.rows, op.width, op.stride, op.logarithmic, op.alpha, op.beta));
}

miopenStatus_t miopenCreateActivationDescriptor(miopenActivationDescriptor_t* desc) {
    return create(desc);
}

miopenStatus_t miopenDestroyActivationDescriptor(miopenActivationDescriptor_t desc) {
    if (!desc) return miopenStatusBadParm;
    delete desc;
    return miopenStatusSuccess;
}

miopenStatus_t miopenSetActivationDescriptor(miopenActivationDescriptor_t desc,
    miopenActivationMode_t mode, double a, double b, double gamma) {
    if (!desc || mode < miopenActivationPASTHRU || (mode > miopenActivationCLAMP &&
        (mode < auroraActivationSiLU || mode > auroraActivationGELUTanh)) ||
        (mode == miopenActivationCLIPPEDRELU && a < 0) ||
        (mode == miopenActivationCLAMP && a > b)) return miopenStatusBadParm;
    if (mode == miopenActivationPOWER) return miopenStatusNotImplemented;
    *desc = {mode, a, b, gamma, true};
    return miopenStatusSuccess;
}

miopenStatus_t miopenGetActivationDescriptor(miopenActivationDescriptor_t desc,
    miopenActivationMode_t* mode, double* a, double* b, double* gamma) {
    if (!desc || !mode || !a || !b || !gamma) return miopenStatusBadParm;
    if (!desc->initialized) return miopenStatusNotInitialized;
    *mode = desc->mode;
    *a = desc->a;
    *b = desc->b;
    *gamma = desc->gamma;
    return miopenStatusSuccess;
}

namespace {
bool elementwise_input(miopenTensorDescriptor_t desc, const void* ptr,
                      miopenTensorDescriptor_t output, Span dst) {
    if (!matching(desc, output)) return false;
    Span src{ptr, dst.bytes};
    return src.valid() && (ptr == dst.ptr || !src.overlaps(dst));
}
} // namespace

miopenStatus_t miopenActivationForward(miopenHandle_t handle, miopenActivationDescriptor_t desc,
    const void* alpha, miopenTensorDescriptor_t xDesc, const void* x, const void* beta,
    miopenTensorDescriptor_t yDesc, void* y) {
    if (!handle || !desc || !desc->initialized) return miopenStatusNotInitialized;
    if (!alpha || !beta || !yDesc) return miopenStatusBadParm;
    Span out{y, yDesc->elements() * sizeof(float)};
    if (!out.valid() || !elementwise_input(xDesc, x, yDesc, out)) return miopenStatusBadParm;
    return status(hipLaunchKernelGGL(activation_forward, blocks(yDesc->elements()), 128, 0, handle->stream,
        static_cast<const float*>(x), static_cast<float*>(y), yDesc->elements(), int(desc->mode),
        float(desc->a), float(desc->b), *static_cast<const float*>(alpha), *static_cast<const float*>(beta)));
}

miopenStatus_t miopenActivationBackward(miopenHandle_t handle, miopenActivationDescriptor_t desc,
    const void* alpha, miopenTensorDescriptor_t yDesc, const void* y,
    miopenTensorDescriptor_t dyDesc, const void* dy, miopenTensorDescriptor_t xDesc, const void* x,
    const void* beta, miopenTensorDescriptor_t dxDesc, void* dx) {
    if (!handle || !desc || !desc->initialized) return miopenStatusNotInitialized;
    if (!alpha || !beta || !dxDesc) return miopenStatusBadParm;
    Span out{dx, dxDesc->elements() * sizeof(float)};
    if (!out.valid() || !elementwise_input(yDesc, y, dxDesc, out) ||
        !elementwise_input(dyDesc, dy, dxDesc, out) || !elementwise_input(xDesc, x, dxDesc, out))
        return miopenStatusBadParm;
    return status(hipLaunchKernelGGL(activation_backward, blocks(dxDesc->elements()), 128, 0, handle->stream,
        static_cast<const float*>(y), static_cast<const float*>(dy), static_cast<const float*>(x),
        static_cast<float*>(dx), dxDesc->elements(), int(desc->mode), float(desc->a), float(desc->b),
        *static_cast<const float*>(alpha), *static_cast<const float*>(beta)));
}

miopenStatus_t miopenCreatePoolingDescriptor(miopenPoolingDescriptor_t* desc) {
    return create(desc);
}
miopenStatus_t miopenDestroyPoolingDescriptor(miopenPoolingDescriptor_t desc) {
    if (!desc) return miopenStatusBadParm;
    delete desc;
    return miopenStatusSuccess;
}

miopenStatus_t miopenSetPoolingIndexType(miopenPoolingDescriptor_t desc, miopenIndexType_t type) {
    if (!desc) return miopenStatusBadParm;
    return type == miopenIndexUint32 ? miopenStatusSuccess : miopenStatusNotImplemented;
}
miopenStatus_t miopenGetPoolingIndexType(miopenPoolingDescriptor_t desc, miopenIndexType_t* type) {
    if (!desc || !type) return miopenStatusBadParm;
    *type = miopenIndexUint32;
    return miopenStatusSuccess;
}
miopenStatus_t miopenSetPoolingWorkSpaceIndexMode(miopenPoolingDescriptor_t desc,
    miopenPoolingWorkspaceIndexMode_t mode) {
    if (!desc || (mode != miopenPoolingWorkspaceIndexMask && mode != miopenPoolingWorkspaceIndexImage))
        return miopenStatusBadParm;
    desc->index = mode;
    return miopenStatusSuccess;
}
miopenStatus_t miopenGetPoolingWorkSpaceIndexMode(miopenPoolingDescriptor_t desc,
    miopenPoolingWorkspaceIndexMode_t* mode) {
    if (!desc || !mode) return miopenStatusBadParm;
    *mode = desc->index;
    return miopenStatusSuccess;
}

miopenStatus_t miopenSet2dPoolingDescriptor(miopenPoolingDescriptor_t desc, miopenPoolingMode_t mode,
    int kh, int kw, int ph, int pw, int sh, int sw) {
    if (!desc || (mode != miopenPoolingMax && mode != miopenPoolingAverage &&
        mode != miopenPoolingAverageInclusive) || !packed(1, 1, kh, kw) ||
        ph < 0 || ph >= kh || pw < 0 || pw >= kw || sh <= 0 || sw <= 0) return miopenStatusBadParm;
    *desc = {mode, kh, kw, ph, pw, sh, sw, desc->index};
    return miopenStatusSuccess;
}
miopenStatus_t miopenGet2dPoolingDescriptor(miopenPoolingDescriptor_t desc, miopenPoolingMode_t* mode,
    int* kh, int* kw, int* ph, int* pw, int* sh, int* sw) {
    if (!desc || !mode || !kh || !kw || !ph || !pw || !sh || !sw) return miopenStatusBadParm;
    if (!desc->kh) return miopenStatusNotInitialized;
    *mode = desc->mode;
    *kh = desc->kh;
    *kw = desc->kw;
    *ph = desc->ph;
    *pw = desc->pw;
    *sh = desc->sh;
    *sw = desc->sw;
    return miopenStatusSuccess;
}
miopenStatus_t miopenGetPoolingForwardOutputDim(miopenPoolingDescriptor_t desc,
    miopenTensorDescriptor_t x, int* n, int* c, int* h, int* w) {
    if (!desc || !x || !n || !c || !h || !w) return miopenStatusBadParm;
    if (!desc->kh || !x->n) return miopenStatusNotInitialized;
    int oh = spatial(x->h, desc->kh, desc->ph, desc->sh, 1);
    int ow = spatial(x->w, desc->kw, desc->pw, desc->sw, 1);
    if (!packed(x->n, x->c, oh, ow)) return miopenStatusBadParm;
    *n = x->n;
    *c = x->c;
    *h = oh;
    *w = ow;
    return miopenStatusSuccess;
}
miopenStatus_t miopenPoolingGetWorkSpaceSize(miopenTensorDescriptor_t y, size_t* bytes) {
    if (!y || !bytes) return miopenStatusBadParm;
    if (!y->n) return miopenStatusNotInitialized;
    *bytes = y->elements() * sizeof(unsigned);
    return miopenStatusSuccess;
}
miopenStatus_t miopenPoolingGetWorkSpaceSizeV2(miopenPoolingDescriptor_t desc,
    miopenTensorDescriptor_t y, size_t* bytes) {
    if (!desc) return miopenStatusBadParm;
    if (!desc->kh) return miopenStatusNotInitialized;
    auto result = miopenPoolingGetWorkSpaceSize(y, bytes);
    if (result == miopenStatusSuccess && desc->mode != miopenPoolingMax) *bytes = 0;
    return result;
}

namespace {
miopenStatus_t pool_shape(miopenHandle_t handle, miopenPoolingDescriptor_t desc,
    miopenTensorDescriptor_t x, miopenTensorDescriptor_t y, const void* alpha, const void* beta) {
    if (!handle) return miopenStatusNotInitialized;
    if (!alpha || !beta) return miopenStatusBadParm;
    miopenTensorDescriptor expected;
    auto result = miopenGetPoolingForwardOutputDim(desc, x, &expected.n, &expected.c, &expected.h, &expected.w);
    if (result != miopenStatusSuccess) return result;
    return matching(y, &expected) ? miopenStatusSuccess : miopenStatusBadParm;
}
} // namespace

miopenStatus_t miopenPoolingForward(miopenHandle_t handle, miopenPoolingDescriptor_t desc,
    const void* alpha, miopenTensorDescriptor_t xDesc, const void* x, const void* beta,
    miopenTensorDescriptor_t yDesc, void* y, bool do_backward, void* workspace, size_t bytes) {
    auto result = pool_shape(handle, desc, xDesc, yDesc, alpha, beta);
    if (result != miopenStatusSuccess) return result;
    Span in{x, xDesc->elements() * sizeof(float)}, out{y, yDesc->elements() * sizeof(float)};
    if (!in.valid() || !out.valid() || out.overlaps(in)) return miopenStatusBadParm;
    bool save = do_backward && desc->mode == miopenPoolingMax;
    if (save) {
        Span mask{workspace, yDesc->elements() * sizeof(unsigned)};
        if (bytes < mask.bytes || !mask.valid() || mask.overlaps(in) || mask.overlaps(out))
            return miopenStatusBadParm;
    }
    // All kernel pointers must be bound. With mask writes disabled the
    // existing output allocation supplies a valid, unused descriptor.
    return status(hipLaunchKernelGGL(pool_forward, blocks(yDesc->elements()), 128, 0, handle->stream,
        static_cast<const float*>(x), static_cast<float*>(y), static_cast<unsigned*>(save ? workspace : y),
        yDesc->elements(), xDesc->h, xDesc->w, yDesc->h, yDesc->w, desc->kh, desc->kw,
        desc->ph, desc->pw, desc->sh, desc->sw, int(desc->mode), int(save), int(desc->index),
        *static_cast<const float*>(alpha), *static_cast<const float*>(beta)));
}

miopenStatus_t miopenPoolingBackward(miopenHandle_t handle, miopenPoolingDescriptor_t desc,
    const void* alpha, miopenTensorDescriptor_t yDesc, const void* y,
    miopenTensorDescriptor_t dyDesc, const void* dy, miopenTensorDescriptor_t xDesc, const void* x,
    const void* beta, miopenTensorDescriptor_t dxDesc, void* dx, void* workspace) {
    auto result = pool_shape(handle, desc, xDesc, yDesc, alpha, beta);
    if (result != miopenStatusSuccess) return result;
    if (!matching(yDesc, dyDesc) || !matching(xDesc, dxDesc)) return miopenStatusBadParm;
    Span in{x, xDesc->elements() * sizeof(float)}, out{y, yDesc->elements() * sizeof(float)};
    Span src{dy, out.bytes}, dst{dx, in.bytes};
    if (!in.valid() || !out.valid() || !src.valid() || !dst.valid() ||
        dst.overlaps(in) || dst.overlaps(out) || dst.overlaps(src)) return miopenStatusBadParm;
    bool maxPool = desc->mode == miopenPoolingMax;
    if (maxPool) {
        Span mask{workspace, yDesc->elements() * sizeof(unsigned)};
        if (!mask.valid() || mask.overlaps(in) || mask.overlaps(out) || mask.overlaps(src) ||
            mask.overlaps(dst)) return miopenStatusBadParm;
    }
    return status(hipLaunchKernelGGL(pool_backward, blocks(dxDesc->elements()), 128, 0, handle->stream,
        static_cast<const float*>(dy), static_cast<const unsigned*>(maxPool ? workspace : dy),
        static_cast<float*>(dx), dxDesc->elements(), xDesc->h, xDesc->w, yDesc->h, yDesc->w,
        desc->kh, desc->kw, desc->ph, desc->pw, desc->sh, desc->sw, int(desc->mode), int(desc->index),
        *static_cast<const float*>(alpha), *static_cast<const float*>(beta)));
}

miopenStatus_t miopenDeriveBNTensorDescriptor(miopenTensorDescriptor_t derived,
    miopenTensorDescriptor_t x, miopenBatchNormMode_t mode) {
    if (!derived || !x) return miopenStatusBadParm;
    if (!x->n) return miopenStatusNotInitialized;
    if (mode != miopenBNSpatial) return miopenStatusNotImplemented;
    return miopenSet4dTensorDescriptor(derived, miopenFloat, 1, x->c, 1, 1);
}

namespace {
enum class BatchNormPass : unsigned { Training, Inference, Backward };

miopenStatus_t batch_norm(miopenHandle_t handle, miopenBatchNormMode_t mode, BatchNormPass pass,
    const void* alpha, const void* beta, miopenTensorDescriptor_t xDesc, const void* x,
    miopenTensorDescriptor_t outDesc, void* out, miopenTensorDescriptor_t params, const void* scale,
    const void* biasOrDy, double epsilon, const void* mean, const void* variance,
    double factor, void* aux1, void* aux2, const void* alphaParam, const void* betaParam) {
    if (!handle) return miopenStatusNotInitialized;
    if (mode != miopenBNSpatial) return miopenStatusNotImplemented;
    if (!alpha || !beta || !matching(xDesc, outDesc) || !params || params->n != 1 ||
        params->c != xDesc->c || params->h != 1 || params->w != 1 ||
        !std::isfinite(float(epsilon)) || !(float(epsilon) > 0)) return miopenStatusBadParm;
    bool backward = pass == BatchNormPass::Backward;
    bool stats = mean && variance;
    bool running = pass == BatchNormPass::Training && aux1 && aux2;
    if (running && !(factor >= 0 && factor <= 1)) return miopenStatusBadParm;
    if (backward && (!alphaParam || !betaParam || !aux1 || !aux2)) return miopenStatusBadParm;
    size_t dataBytes = xDesc->elements() * sizeof(float);
    size_t channelBytes = xDesc->c * sizeof(float);
    // Read-only inputs may alias each other. Keep outputs separate because
    // reductions revisit x and dy and may span several workgroups.
    const Span spans[] = {
        {x, dataBytes}, {scale, channelBytes}, {biasOrDy, backward ? dataBytes : channelBytes},
        {mean, channelBytes}, {variance, channelBytes}, {out, dataBytes},
        {aux1, channelBytes}, {aux2, channelBytes}
    };
    const bool use[] = {true, true, true, stats, stats, true, running || backward, running || backward};
    const unsigned firstOutput = pass == BatchNormPass::Training ? 3 : 5;
    for (unsigned i = 0; i < 8; ++i) {
        if (!use[i]) continue;
        if (!spans[i].valid()) return miopenStatusBadParm;
        if (i >= firstOutput)
            for (unsigned j = 0; j < i; ++j)
                if (use[j] && spans[i].overlaps(spans[j])) return miopenStatusBadParm;
    }
    // Supply a valid descriptor for each inactive optional pair. Uniform
    // flags keep these bindings unused during dispatch and graph replay.
    auto data = static_cast<float*>(out);
    auto savedMean = stats ? static_cast<float*>(const_cast<void*>(mean)) : data;
    auto savedVar = stats ? static_cast<float*>(const_cast<void*>(variance)) : data;
    int plane = xDesc->h * xDesc->w;
    return status(reduce_launch(spatial_bn_shuffle, spatial_bn, std::min(xDesc->c, 65535), handle->stream,
        static_cast<const float*>(x), static_cast<const float*>(scale), static_cast<const float*>(biasOrDy),
        data, savedMean, savedVar, use[6] ? static_cast<float*>(aux1) : data,
        use[7] ? static_cast<float*>(aux2) : data, xDesc->n * plane, xDesc->c, plane,
        unsigned(pass), unsigned(stats), unsigned(running), float(epsilon), float(factor),
        *static_cast<const float*>(alpha), *static_cast<const float*>(beta),
        backward ? *static_cast<const float*>(alphaParam) : 0.f,
        backward ? *static_cast<const float*>(betaParam) : 0.f));
}
} // namespace

miopenStatus_t miopenBatchNormalizationForwardTraining(miopenHandle_t handle, miopenBatchNormMode_t mode,
    void* alpha, void* beta, miopenTensorDescriptor_t xDesc, const void* x,
    miopenTensorDescriptor_t yDesc, void* y, miopenTensorDescriptor_t bnDesc, void* scale, void* bias,
    double factor, void* runningMean, void* runningVariance, double epsilon,
    void* savedMean, void* savedInvVariance) {
    return batch_norm(handle, mode, BatchNormPass::Training, alpha, beta, xDesc, x, yDesc, y,
                      bnDesc, scale, bias, epsilon, savedMean, savedInvVariance, factor,
                      runningMean, runningVariance, nullptr, nullptr);
}

miopenStatus_t miopenBatchNormalizationForwardInference(miopenHandle_t handle, miopenBatchNormMode_t mode,
    void* alpha, void* beta, miopenTensorDescriptor_t xDesc, const void* x,
    miopenTensorDescriptor_t yDesc, void* y, miopenTensorDescriptor_t bnDesc, void* scale, void* bias,
    void* estimatedMean, void* estimatedVariance, double epsilon) {
    return batch_norm(handle, mode, BatchNormPass::Inference, alpha, beta, xDesc, x, yDesc, y,
                      bnDesc, scale, bias, epsilon, estimatedMean, estimatedVariance, 0,
                      nullptr, nullptr, nullptr, nullptr);
}

miopenStatus_t miopenBatchNormalizationBackward(miopenHandle_t handle, miopenBatchNormMode_t mode,
    const void* alphaData, const void* betaData, const void* alphaParam, const void* betaParam,
    miopenTensorDescriptor_t xDesc, const void* x, miopenTensorDescriptor_t dyDesc, const void* dy,
    miopenTensorDescriptor_t dxDesc, void* dx, miopenTensorDescriptor_t bnDesc, const void* scale,
    void* dScale, void* dBias, double epsilon, const void* savedMean, const void* savedInvVariance) {
    if (!matching(xDesc, dyDesc)) return miopenStatusBadParm;
    return batch_norm(handle, mode, BatchNormPass::Backward, alphaData, betaData, xDesc, x,
                      dxDesc, dx, bnDesc, scale, dy, epsilon, savedMean, savedInvVariance, 0,
                      dScale, dBias, alphaParam, betaParam);
}

namespace {
// Each workgroup reduces a contiguous suffix. Subtract the first value
// before summation to retain small differences around a large common offset.
__global__ void layer_norm_forward(const float* x, const float* weight, const float* bias,
    float* y, float* means, float* rstd, unsigned rows, unsigned width, float eps, unsigned mode) {
    __shared__ float partial[128];
    unsigned lane = threadIdx.x;
    for (unsigned row = blockIdx.x; row < rows; row += gridDim.x) {
        unsigned start = row * width;
        float mean = 0.0f;
        if (mode < 4u) {
            float origin = x[start];
            float sum = 0.0f;
            for (unsigned i = lane; i < width; i += blockDim.x)
                sum += __fsub_rn(x[start + i], origin);
            partial[lane] = sum;
            __syncthreads();
            for (unsigned step = 64u; step > 0u; step >>= 1u) {
                if (lane < step) partial[lane] += partial[lane + step];
                __syncthreads();
            }
            mean = origin + partial[0] / float(width);
            __syncthreads();
        }
        float squares = 0.0f;
        for (unsigned i = lane; i < width; i += blockDim.x) {
            float centered = __fsub_rn(x[start + i], mean);
            squares += centered * centered;
        }
        partial[lane] = squares;
        __syncthreads();
        for (unsigned step = 64u; step > 0u; step >>= 1u) {
            if (lane < step) partial[lane] += partial[lane + step];
            __syncthreads();
        }
        float inv = 1.0f / sqrtf(partial[0] / float(width) + eps);
        if (lane == 0u) {
            if (mode < 4u) means[row] = mean;
            rstd[row] = inv;
        }
        for (unsigned i = lane; i < width; i += blockDim.x) {
            float z = __fsub_rn(x[start + i], mean) * inv;
            if ((mode & 1u) != 0u) z *= weight[i];
            if (mode == 1u) z += bias[i];
            y[start + i] = z;
        }
        __syncthreads();
    }
}

__global__ void layer_norm_forward_shuffle(const float* x, const float* weight, const float* bias,
    float* y, float* means, float* rstd, unsigned rows, unsigned width, float eps, unsigned mode) {
    __shared__ float offsets[8];
    __shared__ float partial[8];
    unsigned lane = threadIdx.x;
    unsigned team = lane >> 5u;
    unsigned slot = lane & 7u;
    for (unsigned row = blockIdx.x; row < rows; row += gridDim.x) {
        unsigned start = row * width;
        float mean = 0.0f;
        if (mode < 4u) {
            float origin = x[start];
            float sum = 0.0f;
            for (unsigned i = lane; i < width; i += blockDim.x)
                sum += __fsub_rn(x[start + i], origin);
            sum = sum32(sum);
            if ((lane & 31u) == 0u) offsets[team] = sum;
            __syncthreads();
            sum = sum8(offsets[slot]);
            mean = origin + sum / float(width);
        }
        float squares = 0.0f;
        for (unsigned i = lane; i < width; i += blockDim.x) {
            float centered = __fsub_rn(x[start + i], mean);
            squares += centered * centered;
        }
        squares = sum32(squares);
        if ((lane & 31u) == 0u) partial[team] = squares;
        __syncthreads();
        squares = sum8(partial[slot]);
        float inv = 1.0f / sqrtf(squares / float(width) + eps);
        if (lane == 0u) {
            if (mode < 4u) means[row] = mean;
            rstd[row] = inv;
        }
        for (unsigned i = lane; i < width; i += blockDim.x) {
            float z = __fsub_rn(x[start + i], mean) * inv;
            if ((mode & 1u) != 0u) z *= weight[i];
            if (mode == 1u) z += bias[i];
            y[start + i] = z;
        }
        if (row + gridDim.x < rows) __syncthreads();
    }
}

__global__ void layer_norm_dx(const float* dy, const float* x, const float* weight,
    const float* means, const float* rstd, float* dx, unsigned rows, unsigned width, unsigned mode) {
    __shared__ float sums[128];
    __shared__ float products[128];
    unsigned lane = threadIdx.x;
    for (unsigned row = blockIdx.x; row < rows; row += gridDim.x) {
        unsigned start = row * width;
        float mean = mode < 4u ? means[row] : 0.0f;
        float inv = rstd[row];
        float sum = 0.0f;
        float product = 0.0f;
        for (unsigned i = lane; i < width; i += blockDim.x) {
            float g = dy[start + i];
            if ((mode & 1u) != 0u) g *= weight[i];
            sum += g;
            product += g * (__fsub_rn(x[start + i], mean) * inv);
        }
        sums[lane] = sum;
        products[lane] = product;
        __syncthreads();
        for (unsigned step = 64u; step > 0u; step >>= 1u) {
            if (lane < step) {
                sums[lane] += sums[lane + step];
                products[lane] += products[lane + step];
            }
            __syncthreads();
        }
        float avg = mode < 4u ? sums[0] / float(width) : 0.0f;
        float projection = products[0] / float(width);
        for (unsigned i = lane; i < width; i += blockDim.x) {
            float z = __fsub_rn(x[start + i], mean) * inv;
            float g = dy[start + i];
            if ((mode & 1u) != 0u) g *= weight[i];
            dx[start + i] = inv * (g - avg - z * projection);
        }
        __syncthreads();
    }
}

__global__ void layer_norm_dx_shuffle(const float* dy, const float* x, const float* weight,
    const float* means, const float* rstd, float* dx, unsigned rows, unsigned width, unsigned mode) {
    __shared__ float sums[8];
    __shared__ float products[8];
    unsigned lane = threadIdx.x;
    unsigned team = lane >> 5u;
    unsigned slot = lane & 7u;
    for (unsigned row = blockIdx.x; row < rows; row += gridDim.x) {
        unsigned start = row * width;
        float mean = mode < 4u ? means[row] : 0.0f;
        float inv = rstd[row];
        float sum = 0.0f;
        float product = 0.0f;
        for (unsigned i = lane; i < width; i += blockDim.x) {
            float g = dy[start + i];
            if ((mode & 1u) != 0u) g *= weight[i];
            sum += g;
            product += g * (__fsub_rn(x[start + i], mean) * inv);
        }
        sum = sum32(sum);
        product = sum32(product);
        if ((lane & 31u) == 0u) {
            sums[team] = sum;
            products[team] = product;
        }
        __syncthreads();
        sum = sum8(sums[slot]);
        product = sum8(products[slot]);
        float avg = mode < 4u ? sum / float(width) : 0.0f;
        float projection = product / float(width);
        for (unsigned i = lane; i < width; i += blockDim.x) {
            float z = __fsub_rn(x[start + i], mean) * inv;
            float g = dy[start + i];
            if ((mode & 1u) != 0u) g *= weight[i];
            dx[start + i] = inv * (g - avg - z * projection);
        }
        if (row + gridDim.x < rows) __syncthreads();
    }
}

// Each lane owns one parameter, avoiding atomic updates or temporary storage.
__global__ void layer_norm_params(const float* dy, const float* x, const float* means,
    const float* rstd, float* dw, float* db, unsigned rows, unsigned width, unsigned mode) {
    for (unsigned i = blockIdx.x * blockDim.x + threadIdx.x; i < width; i += gridDim.x * blockDim.x) {
        float sum = 0.0f;
        float product = 0.0f;
        for (unsigned row = 0u; row < rows; ++row) {
            unsigned pos = row * width + i;
            sum += dy[pos];
            float mean = mode < 4u ? means[row] : 0.0f;
            product += dy[pos] * (__fsub_rn(x[pos], mean) * rstd[row]);
        }
        dw[i] = product;
        if (mode < 4u) db[i] = sum;
    }
}

miopenStatus_t layer_shape(miopenHandle_t handle, miopenNormMode_t mode, miopenTensorDescriptor_t x,
    miopenTensorDescriptor_t weight, miopenTensorDescriptor_t bias, miopenTensorDescriptor_t mean,
    miopenTensorDescriptor_t rstd, int32_t axis, miopenTensorDescriptor_t out) {
    if (!handle) return miopenStatusNotInitialized;
    if (mode != MIOPEN_WEIGHT_BIAS && mode != MIOPEN_ELEMENTWISE_AFFINE)
        return miopenStatusNotImplemented;
    if (!matching(x, out) || !weight || !bias || !mean || !rstd || axis < 0 || axis > 3)
        return miopenStatusBadParm;
    const int dims[] = {x->n, x->c, x->h, x->w};
    int width = 1;
    for (int i = axis; i < 4; ++i) width *= dims[i];
    const int rows = x->elements() / width;
    if (weight->elements() != width || bias->elements() != width ||
        mean->elements() != rows || rstd->elements() != rows) return miopenStatusBadParm;
    return miopenStatusSuccess;
}

template<size_t Outputs = 3, size_t N> bool layer_buffers(const Span (&spans)[N]) {
    // All outputs follow the read-only inputs.
    for (size_t i = 0; i < N; ++i) {
        if (!spans[i].valid()) return false;
        if (i >= N - Outputs)
            for (size_t j = 0; j < i; ++j)
                if (spans[i].overlaps(spans[j])) return false;
    }
    return true;
}
} // namespace

miopenStatus_t miopenLayerNormForward(miopenHandle_t handle, miopenNormMode_t mode,
    miopenTensorDescriptor_t xDesc, const void* x, miopenTensorDescriptor_t weightDesc,
    const void* weight, miopenTensorDescriptor_t biasDesc, const void* bias, float epsilon,
    int32_t normalized_dim, miopenTensorDescriptor_t yDesc, void* y,
    miopenTensorDescriptor_t meanDesc, void* mean, miopenTensorDescriptor_t rstdDesc, void* rstd) {
    auto rc = layer_shape(handle, mode, xDesc, weightDesc, biasDesc, meanDesc, rstdDesc,
                          normalized_dim, yDesc);
    if (rc != miopenStatusSuccess) return rc;
    if (!(epsilon > 0) || !std::isfinite(epsilon)) return miopenStatusBadParm;
    const size_t data = xDesc->elements() * sizeof(float);
    const size_t params = weightDesc->elements() * sizeof(float);
    const size_t stats = meanDesc->elements() * sizeof(float);
    const Span spans[] = {{x, data}, {weight, params}, {bias, params}, {y, data}, {mean, stats}, {rstd, stats}};
    if (!layer_buffers(spans)) return miopenStatusBadParm;
    return status(reduce_launch(layer_norm_forward_shuffle, layer_norm_forward,
        std::min(65535, meanDesc->elements()), handle->stream,
        static_cast<const float*>(x), static_cast<const float*>(weight),
        static_cast<const float*>(bias), static_cast<float*>(y), static_cast<float*>(mean),
        static_cast<float*>(rstd), meanDesc->elements(), weightDesc->elements(), epsilon, unsigned(mode)));
}

miopenStatus_t miopenGetLayerNormBackwardWorkspaceSize(miopenHandle_t handle, miopenNormMode_t mode,
    miopenTensorDescriptor_t dyDesc, miopenTensorDescriptor_t xDesc, miopenTensorDescriptor_t weightDesc,
    miopenTensorDescriptor_t meanDesc, miopenTensorDescriptor_t rstdDesc, int32_t normalized_dim,
    miopenTensorDescriptor_t dxDesc, miopenTensorDescriptor_t dwDesc, miopenTensorDescriptor_t dbDesc,
    size_t* sizeInBytes) {
    auto rc = layer_shape(handle, mode, xDesc, weightDesc, dbDesc, meanDesc, rstdDesc,
                          normalized_dim, dxDesc);
    if (rc != miopenStatusSuccess) return rc;
    if (!matching(dyDesc, xDesc) || !dwDesc || dwDesc->elements() != weightDesc->elements() ||
        !sizeInBytes) return miopenStatusBadParm;
    *sizeInBytes = 0;
    return miopenStatusSuccess;
}

miopenStatus_t miopenLayerNormBackward(miopenHandle_t handle, miopenNormMode_t mode,
    void*, size_t, miopenTensorDescriptor_t dyDesc, const void* dy,
    miopenTensorDescriptor_t xDesc, const void* x, miopenTensorDescriptor_t weightDesc, const void* weight,
    miopenTensorDescriptor_t meanDesc, const void* mean, miopenTensorDescriptor_t rstdDesc, const void* rstd,
    int32_t normalized_dim, miopenTensorDescriptor_t dxDesc, void* dx,
    miopenTensorDescriptor_t dwDesc, void* dw, miopenTensorDescriptor_t dbDesc, void* db) {
    size_t bytes;
    auto rc = miopenGetLayerNormBackwardWorkspaceSize(handle, mode, dyDesc, xDesc, weightDesc,
        meanDesc, rstdDesc, normalized_dim, dxDesc, dwDesc, dbDesc, &bytes);
    if (rc != miopenStatusSuccess) return rc;
    const unsigned rows = meanDesc->elements(), width = weightDesc->elements();
    const size_t data = xDesc->elements() * sizeof(float);
    const size_t params = width * sizeof(float), stats = rows * sizeof(float);
    const Span spans[] = {{dy, data}, {x, data}, {weight, params}, {mean, stats}, {rstd, stats},
                          {dx, data}, {dw, params}, {db, params}};
    if (!layer_buffers(spans)) return miopenStatusBadParm;
    auto err = reduce_launch(layer_norm_dx_shuffle, layer_norm_dx, std::min(65535u, rows), handle->stream,
        static_cast<const float*>(dy), static_cast<const float*>(x), static_cast<const float*>(weight),
        static_cast<const float*>(mean), static_cast<const float*>(rstd), static_cast<float*>(dx),
        rows, width, unsigned(mode));
    if (err != hipSuccess) return status(err);
    return status(hipLaunchKernelGGL(layer_norm_params, blocks(width), 128, 0, handle->stream,
        static_cast<const float*>(dy), static_cast<const float*>(x), static_cast<const float*>(mean),
        static_cast<const float*>(rstd), static_cast<float*>(dw), static_cast<float*>(db), rows, width, unsigned(mode)));
}

namespace {
miopenStatus_t t5_shape(miopenHandle_t handle, miopenNormMode_t mode, miopenTensorDescriptor_t x,
    miopenTensorDescriptor_t weight, miopenTensorDescriptor_t rstd, miopenTensorDescriptor_t out) {
    if (!handle) return miopenStatusNotInitialized;
    if (mode != MIOPEN_ELEMENTWISE_AFFINE_T5 && mode != MIOPEN_WEIGHT_BIAS_T5)
        return miopenStatusNotImplemented;
    if (!matching(x, out) || !weight || !rstd || weight->elements() != x->w ||
        rstd->elements() != x->elements() / x->w) return miopenStatusBadParm;
    return miopenStatusSuccess;
}
} // namespace

// T5 normalizes the last dimension without centering. Bind existing buffers
// to unused slots so the same kernels can run with no temporary allocations.
miopenStatus_t miopenT5LayerNormForward(miopenHandle_t handle, miopenNormMode_t mode,
    miopenTensorDescriptor_t xDesc, const void* x, miopenTensorDescriptor_t weightDesc,
    const void* weight, float epsilon, miopenTensorDescriptor_t yDesc, void* y,
    miopenTensorDescriptor_t rstdDesc, void* rstd) {
    auto rc = t5_shape(handle, mode, xDesc, weightDesc, rstdDesc, yDesc);
    if (rc != miopenStatusSuccess) return rc;
    if (!(epsilon > 0) || !std::isfinite(epsilon)) return miopenStatusBadParm;
    const size_t data = xDesc->elements() * sizeof(float);
    const Span spans[] = {{x, data}, {weight, xDesc->w * sizeof(float)}, {y, data},
                          {rstd, rstdDesc->elements() * sizeof(float)}};
    if (!layer_buffers<2>(spans)) return miopenStatusBadParm;
    auto w = static_cast<const float*>(weight);
    auto r = static_cast<float*>(rstd);
    return status(reduce_launch(layer_norm_forward_shuffle, layer_norm_forward,
        std::min(65535, rstdDesc->elements()), handle->stream,
        static_cast<const float*>(x), w, w, static_cast<float*>(y), r, r,
        rstdDesc->elements(), xDesc->w, epsilon, unsigned(mode)));
}

miopenStatus_t miopenGetT5LayerNormBackwardWorkspaceSize(miopenHandle_t handle, miopenNormMode_t mode,
    miopenTensorDescriptor_t dyDesc, miopenTensorDescriptor_t xDesc, miopenTensorDescriptor_t weightDesc,
    miopenTensorDescriptor_t rstdDesc, miopenTensorDescriptor_t dxDesc, miopenTensorDescriptor_t dwDesc,
    size_t* sizeInBytes) {
    auto rc = t5_shape(handle, mode, xDesc, weightDesc, rstdDesc, dxDesc);
    if (rc != miopenStatusSuccess) return rc;
    if (!matching(dyDesc, xDesc) || !dwDesc || dwDesc->elements() != xDesc->w || !sizeInBytes)
        return miopenStatusBadParm;
    *sizeInBytes = 0;
    return miopenStatusSuccess;
}

miopenStatus_t miopenT5LayerNormBackward(miopenHandle_t handle, miopenNormMode_t mode,
    void*, size_t, miopenTensorDescriptor_t dyDesc, const void* dy,
    miopenTensorDescriptor_t xDesc, const void* x, miopenTensorDescriptor_t weightDesc, const void* weight,
    miopenTensorDescriptor_t rstdDesc, const void* rstd, miopenTensorDescriptor_t dxDesc, void* dx,
    miopenTensorDescriptor_t dwDesc, void* dw) {
    size_t bytes;
    auto rc = miopenGetT5LayerNormBackwardWorkspaceSize(handle, mode, dyDesc, xDesc, weightDesc,
                                                       rstdDesc, dxDesc, dwDesc, &bytes);
    if (rc != miopenStatusSuccess) return rc;
    const unsigned rows = rstdDesc->elements(), width = xDesc->w;
    const size_t data = xDesc->elements() * sizeof(float), params = width * sizeof(float);
    const Span spans[] = {{dy, data}, {x, data}, {weight, params}, {rstd, rows * sizeof(float)},
                          {dx, data}, {dw, params}};
    if (!layer_buffers<2>(spans)) return miopenStatusBadParm;
    auto r = static_cast<const float*>(rstd);
    auto grad = static_cast<float*>(dw);
    auto err = reduce_launch(layer_norm_dx_shuffle, layer_norm_dx, std::min(65535u, rows), handle->stream,
        static_cast<const float*>(dy), static_cast<const float*>(x), static_cast<const float*>(weight),
        r, r, static_cast<float*>(dx), rows, width, unsigned(mode));
    if (err != hipSuccess) return status(err);
    return status(hipLaunchKernelGGL(layer_norm_params, blocks(width), 128, 0, handle->stream,
        static_cast<const float*>(dy), static_cast<const float*>(x), r, r, grad, grad,
        rows, width, unsigned(mode)));
}

namespace {
// Zero strides implement singleton-axis broadcasting. Identical layouts
// use the linear output index directly, avoiding coordinate divisions.
__global__ void tensor_op(const float* a, const float* b, float* c, unsigned count,
    unsigned channels, unsigned height, unsigned width, unsigned bn, unsigned bc,
    unsigned bh, unsigned bw, unsigned broadcast, unsigned op, float alpha1, float alpha2, float beta) {
    for (unsigned i = blockIdx.x * blockDim.x + threadIdx.x; i < count; i += gridDim.x * blockDim.x) {
        unsigned j = i;
        if (broadcast != 0u) {
            unsigned row = i / width;
            unsigned plane = row / height;
            j = (plane / channels) * bn + (plane % channels) * bc + (row % height) * bh + (i % width) * bw;
        }
        float left = alpha1 * a[i];
        float right = alpha2 * b[j];
        float value = 0.0f;
        if (op == 0u) value = left + right;
        else if (op == 1u) value = left * right;
        else if (op == 2u) value = fminf(left, right);
        else value = fmaxf(left, right);
        if (beta != 0.0f) value += beta * c[i];
        c[i] = value;
    }
}

__global__ void tensor_transform(const float* x, float* y, unsigned count, float alpha, float beta) {
    for (unsigned i = blockIdx.x * blockDim.x + threadIdx.x; i < count; i += gridDim.x * blockDim.x) {
        float value = alpha * x[i];
        if (beta != 0.0f) value += beta * y[i];
        y[i] = value;
    }
}
} // namespace

miopenStatus_t miopenOpTensor(miopenHandle_t handle, miopenTensorOp_t op,
    const void* alpha1, miopenTensorDescriptor_t aDesc, const void* a,
    const void* alpha2, miopenTensorDescriptor_t bDesc, const void* b,
    const void* beta, miopenTensorDescriptor_t cDesc, void* c) {
    if (!handle) return miopenStatusNotInitialized;
    if (op != miopenTensorOpAdd && op != miopenTensorOpMul &&
        op != miopenTensorOpMin && op != miopenTensorOpMax) return miopenStatusNotImplemented;
    if (!alpha1 || !alpha2 || !beta || !bDesc || !cDesc ||
        (bDesc->n != 1 && bDesc->n != cDesc->n) || (bDesc->c != 1 && bDesc->c != cDesc->c) ||
        (bDesc->h != 1 && bDesc->h != cDesc->h) || (bDesc->w != 1 && bDesc->w != cDesc->w))
        return miopenStatusBadParm;
    Span dst{c, cDesc->elements() * sizeof(float)};
    Span rhs{b, bDesc->elements() * sizeof(float)};
    const bool broadcast = !matching(bDesc, cDesc);
    if (!dst.valid() || !elementwise_input(aDesc, a, cDesc, dst) || !rhs.valid() ||
        (rhs.overlaps(dst) && (broadcast || b != c))) return miopenStatusBadParm;
    const unsigned bn = bDesc->n == 1 ? 0 : bDesc->c * bDesc->h * bDesc->w;
    const unsigned bc = bDesc->c == 1 ? 0 : bDesc->h * bDesc->w;
    const unsigned bh = bDesc->h == 1 ? 0 : bDesc->w;
    const unsigned bw = bDesc->w == 1 ? 0 : 1;
    return status(hipLaunchKernelGGL(tensor_op, blocks(cDesc->elements()), 128, 0, handle->stream,
        static_cast<const float*>(a), static_cast<const float*>(b), static_cast<float*>(c),
        cDesc->elements(), cDesc->c, cDesc->h, cDesc->w, bn, bc, bh, bw, unsigned(broadcast),
        unsigned(op), *static_cast<const float*>(alpha1), *static_cast<const float*>(alpha2),
        *static_cast<const float*>(beta)));
}

miopenStatus_t miopenTransformTensor(miopenHandle_t handle, const void* alpha,
    miopenTensorDescriptor_t xDesc, const void* x, const void* beta,
    miopenTensorDescriptor_t yDesc, void* y) {
    if (!handle) return miopenStatusNotInitialized;
    if (!alpha || !beta || !yDesc) return miopenStatusBadParm;
    Span dst{y, yDesc->elements() * sizeof(float)};
    if (!dst.valid() || !elementwise_input(xDesc, x, yDesc, dst)) return miopenStatusBadParm;
    const float scale = *static_cast<const float*>(alpha);
    const float accum = *static_cast<const float*>(beta);
    // A pure copy between disjoint ranges can preserve every FP32 bit,
    // including subnormals and NaN payloads, via a device copy.
    if (x != y && scale == 1.0f && accum == 0.0f)
        return status(hipMemcpyAsync(y, x, dst.bytes, hipMemcpyDeviceToDevice, handle->stream));
    return status(hipLaunchKernelGGL(tensor_transform, blocks(yDesc->elements()), 128, 0, handle->stream,
        static_cast<const float*>(x), static_cast<float*>(y), yDesc->elements(), scale, accum));
}

namespace {
// Split [tokens, heads * width] to [heads, tokens, width], optionally
// rotating adjacent feature pairs. Merge implements the transpose map,
// including the inverse rotation required for backpropagation.
__global__ void permute_heads(const float* src, float* dst, const float* angles,
    unsigned count, unsigned tokens, unsigned heads, unsigned width, unsigned pairs, unsigned merge) {
    for (unsigned i = blockIdx.x * blockDim.x + threadIdx.x; i < count; i += gridDim.x * blockDim.x) {
        unsigned feature = i % width;
        unsigned token = (i / width) % tokens;
        unsigned head = i / width / tokens;
        unsigned packed = (token * heads + head) * width + feature;
        unsigned input = merge != 0u ? i : packed;
        unsigned output = merge != 0u ? packed : i;
        if (feature < 2u * pairs) {
            if ((feature & 1u) == 0u) {
                float s, c;
                sincosf(angles[token * pairs + feature / 2u], &s, &c);
                if (merge != 0u) s = -s;
                float a = src[input];
                float b = src[input + 1u];
                dst[output] = a * c - b * s;
                dst[output + 1u] = a * s + b * c;
            }
        } else {
            dst[output] = src[input];
        }
    }
}
} // namespace

extern "C" miopenStatus_t auroraPermuteHeads(miopenHandle_t handle, const float* src, float* dst,
    const float* angles, int tokens, int heads, int width, int pairs, int merge) {
    if (!handle) return miopenStatusNotInitialized;
    if (!packed(1, tokens, heads, width) || pairs < 0 || pairs > width / 2 ||
        (merge != 0 && merge != 1)) return miopenStatusBadParm;
    unsigned count = tokens * heads * width;
    Span input{src, count * sizeof(float)}, output{dst, count * sizeof(float)};
    Span table{angles, size_t(tokens) * pairs * sizeof(float)};
    if (!input.valid() || !output.valid() || input.overlaps(output) ||
        (pairs && (!table.valid() || table.overlaps(output)))) return miopenStatusBadParm;
    return status(hipLaunchKernelGGL(permute_heads, blocks(count), 128, 0, handle->stream,
        src, dst, pairs ? angles : src, count, tokens, heads, width, pairs, merge));
}

namespace {
// A fill must overwrite even uninitialized or NaN storage without reading it.
__global__ void tensor_fill(float* y, unsigned count, float value) {
    for (unsigned i = blockIdx.x * blockDim.x + threadIdx.x; i < count; i += gridDim.x * blockDim.x)
        y[i] = value;
}
} // namespace

miopenStatus_t miopenSetTensor(miopenHandle_t handle, const miopenTensorDescriptor_t yDesc,
    void* y, const void* alpha) {
    if (!handle) return miopenStatusNotInitialized;
    if (!yDesc || !alpha) return miopenStatusBadParm;
    if (!yDesc->n) return miopenStatusNotInitialized;
    const unsigned count = yDesc->elements();
    Span dst{y, count * sizeof(float)};
    if (!dst.valid()) return miopenStatusBadParm;
    return status(hipLaunchKernelGGL(tensor_fill, blocks(count), 128, 0, handle->stream,
        static_cast<float*>(y), count, *static_cast<const float*>(alpha)));
}

miopenStatus_t miopenScaleTensor(miopenHandle_t handle, const miopenTensorDescriptor_t yDesc,
    void* y, const void* alpha) {
    if (!handle) return miopenStatusNotInitialized;
    if (!yDesc || !alpha) return miopenStatusBadParm;
    if (!yDesc->n) return miopenStatusNotInitialized;
    constexpr float zero = 0.0f;
    return miopenTransformTensor(handle, alpha, yDesc, y, &zero, yDesc, y);
}

struct miopenLRNDescriptor {
    unsigned window{};
    double alpha{}, beta{}, k{};
};

miopenStatus_t miopenCreateLRNDescriptor(miopenLRNDescriptor_t* desc) { return create(desc); }

miopenStatus_t miopenDestroyLRNDescriptor(miopenLRNDescriptor_t desc) {
    if (!desc) return miopenStatusBadParm;
    delete desc;
    return miopenStatusSuccess;
}

miopenStatus_t miopenSetLRNDescriptor(miopenLRNDescriptor_t desc, miopenLRNMode_t mode,
    unsigned window, double alpha, double beta, double k) {
    if (!desc || !(window & 1u) || !(alpha >= 0) || !(beta >= 0) || !(float(k) > 0) ||
        !std::isfinite(float(alpha)) || !std::isfinite(float(beta)) || !std::isfinite(float(k)))
        return miopenStatusBadParm;
    if (mode != miopenLRNCrossChannel) return miopenStatusNotImplemented;
    *desc = {window, alpha, beta, k};
    return miopenStatusSuccess;
}

miopenStatus_t miopenGetLRNDescriptor(miopenLRNDescriptor_t desc, miopenLRNMode_t* mode,
    unsigned* window, double* alpha, double* beta, double* k) {
    if (!desc || !mode || !window || !alpha || !beta || !k) return miopenStatusBadParm;
    if (!desc->window) return miopenStatusNotInitialized;
    *mode = miopenLRNCrossChannel;
    *window = desc->window;
    *alpha = desc->alpha;
    *beta = desc->beta;
    *k = desc->k;
    return miopenStatusSuccess;
}

miopenStatus_t miopenLRNGetWorkSpaceSize(miopenTensorDescriptor_t yDesc, size_t* bytes) {
    return miopenGetTensorNumBytes(yDesc, bytes);
}

namespace {
// Fixed spatial coordinates, advancing one channel plane per step. Padded
// channels contribute zero without changing the configured window divisor.
__global__ void lrn_forward(const float* x, float* y, float* saved, unsigned count,
    unsigned channels, unsigned plane, unsigned radius, float coeff, float power, float k,
    float alpha, float beta, unsigned save) {
    for (unsigned i = blockIdx.x * blockDim.x + threadIdx.x; i < count; i += gridDim.x * blockDim.x) {
        unsigned channel = i / plane % channels;
        unsigned start = i - channel * plane;
        unsigned lo = channel > radius ? channel - radius : 0u;
        unsigned hi = channel + radius < channels ? channel + radius + 1u : channels;
        float sum = 0.0f;
        for (unsigned j = lo; j < hi; ++j) {
            float v = x[start + j * plane];
            sum += v * v;
        }
        float denom = k + coeff * sum;
        if (save != 0u) saved[i] = denom;
        float value = alpha * x[i] * powf(denom, -power);
        if (beta != 0.0f) value += beta * y[i];
        y[i] = value;
    }
}

// Gather the contributions of neighboring output channels. Reconstruct
// unscaled activations from x and the saved denominators because the user's
// forward destination may also contain an accumulated residual.
__global__ void lrn_backward(const float* x, const float* dy, const float* saved, float* dx,
    unsigned count, unsigned channels, unsigned plane, unsigned radius, float coeff, float power,
    float alpha, float beta) {
    for (unsigned i = blockIdx.x * blockDim.x + threadIdx.x; i < count; i += gridDim.x * blockDim.x) {
        unsigned channel = i / plane % channels;
        unsigned start = i - channel * plane;
        unsigned lo = channel > radius ? channel - radius : 0u;
        unsigned hi = channel + radius < channels ? channel + radius + 1u : channels;
        float sum = 0.0f;
        for (unsigned j = lo; j < hi; ++j) {
            unsigned pos = start + j * plane;
            float d = saved[pos];
            sum += dy[pos] * x[pos] * powf(d, -power) / d;
        }
        float value = alpha * (dy[i] * powf(saved[i], -power) - 2.0f * coeff * power * x[i] * sum);
        if (beta != 0.0f) value += beta * dx[i];
        dx[i] = value;
    }
}
} // namespace

miopenStatus_t miopenLRNForward(miopenHandle_t handle, miopenLRNDescriptor_t desc,
    const void* alpha, miopenTensorDescriptor_t xDesc, const void* x, const void* beta,
    miopenTensorDescriptor_t yDesc, void* y, bool do_backward, void* workspace) {
    if (!handle || !desc || !desc->window) return miopenStatusNotInitialized;
    if (!alpha || !beta || !matching(xDesc, yDesc)) return miopenStatusBadParm;
    const size_t bytes = xDesc->elements() * sizeof(float);
    const Span spans[] = {{x, bytes}, {y, bytes}, {workspace, bytes}};
    if (do_backward) {
        if (!layer_buffers<2>(spans)) return miopenStatusBadParm;
    } else if (!spans[0].valid() || !spans[1].valid() || spans[0].overlaps(spans[1])) {
        return miopenStatusBadParm;
    }
    return status(hipLaunchKernelGGL(lrn_forward, blocks(xDesc->elements()), 128, 0, handle->stream,
        static_cast<const float*>(x), static_cast<float*>(y), static_cast<float*>(do_backward ? workspace : y),
        xDesc->elements(), xDesc->c, xDesc->h * xDesc->w, desc->window / 2, float(desc->alpha / desc->window),
        float(desc->beta), float(desc->k), *static_cast<const float*>(alpha),
        *static_cast<const float*>(beta), unsigned(do_backward)));
}

miopenStatus_t miopenLRNBackward(miopenHandle_t handle, miopenLRNDescriptor_t desc,
    const void* alpha, miopenTensorDescriptor_t yDesc, const void* y,
    miopenTensorDescriptor_t dyDesc, const void* dy, miopenTensorDescriptor_t xDesc, const void* x,
    const void* beta, miopenTensorDescriptor_t dxDesc, void* dx, const void* workspace) {
    if (!handle || !desc || !desc->window) return miopenStatusNotInitialized;
    if (!alpha || !beta || !matching(xDesc, yDesc) || !matching(xDesc, dyDesc) ||
        !matching(xDesc, dxDesc)) return miopenStatusBadParm;
    const size_t bytes = xDesc->elements() * sizeof(float);
    const Span spans[] = {{x, bytes}, {y, bytes}, {dy, bytes}, {workspace, bytes}, {dx, bytes}};
    if (!layer_buffers<2>(spans)) return miopenStatusBadParm;
    return status(hipLaunchKernelGGL(lrn_backward, blocks(xDesc->elements()), 128, 0, handle->stream,
        static_cast<const float*>(x), static_cast<const float*>(dy), static_cast<const float*>(workspace),
        static_cast<float*>(dx), xDesc->elements(), xDesc->c, xDesc->h * xDesc->w, desc->window / 2,
        float(desc->alpha / desc->window), float(desc->beta), *static_cast<const float*>(alpha),
        *static_cast<const float*>(beta)));
}
