R"(
extern "C" __global__ void __launch_bounds__(64) affine(float scale, const float* x, float bias, float* y) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    y[i] = scale * x[i] + bias;
}
extern "C" __global__ void twice(float* x) {
    extern __shared__ float tile[];
    tile[threadIdx.x] = x[threadIdx.x];
    __syncthreads();
    x[threadIdx.x] = 2.0f * tile[63u - threadIdx.x];
}
extern "C" __global__ void expand(const __half* src, float* dst, __half* rounded) {
    unsigned i = threadIdx.x;
    dst[i] = __half2float(src[i]);
    rounded[i] = __float2half_rn(dst[i] + 0.5f);
}
extern "C" __global__ void broadcast(unsigned* out) {
    unsigned i = threadIdx.x;
    out[i] = __shfl(i, 0);
}
extern "C" __global__ void pack(const float2* pairs, unsigned n, float4* out) {
    unsigned i = threadIdx.x;
    if (i < n) {
        float2 a = pairs[i];
        out[i] = make_float4(a.x, a.y, a.x + a.y, a.x - a.y);
    }
}
template<unsigned Bins> __global__ void bucket(unsigned seed, int* counts) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned random = seed + 2654435769u * i;
    unsigned bin = __umulhi(random, Bins);
    for (unsigned j = 0u; j < Bins; ++j) {
        int hits = __syncthreads_count(bin == j);
        if (threadIdx.x == 0u) counts[blockIdx.x * Bins + j] = hits;
    }
}
)"
