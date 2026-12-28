#pragma once

#if !defined(ROW_THREADS) || ROW_THREADS < 1 || (ROW_THREADS & (ROW_THREADS - 1)) != 0
#error ROW_THREADS must be a positive power of two
#endif

// Every thread participates, including lanes beyond the last element.
__global__ void rmsnorm(const float* input, const float* weight, float* output, unsigned cols,
                        float epsilon) {
    __shared__ float sums[ROW_THREADS];
    unsigned lane = threadIdx.x;
    unsigned start = blockIdx.x * cols;
    float sum = 0.0f;
    for (unsigned c = lane; c < cols; c += unsigned(ROW_THREADS)) {
        float x = input[start + c];
        sum += x * x;
    }
    sums[lane] = sum;
    __syncthreads();
    for (unsigned step = unsigned(ROW_THREADS) / 2u; step > 0u; step >>= 1u) {
        if (lane < step)
            sums[lane] += sums[lane + step];
        __syncthreads();
    }
    float scale = rsqrtf(sums[0] / float(cols) + epsilon);
    for (unsigned c = lane; c < cols; c += unsigned(ROW_THREADS))
        output[start + c] = input[start + c] * scale * weight[c];
}
