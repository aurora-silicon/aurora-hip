R"(
extern "C" __global__ void affine(float scale, const float* x, float bias, float* y) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    y[i] = scale * x[i] + bias;
}
extern "C" __global__ void twice(float* x) {
    extern __shared__ float tile[];
    tile[threadIdx.x] = x[threadIdx.x];
    __syncthreads();
    x[threadIdx.x] = 2.0f * tile[63u - threadIdx.x];
}
)"
