// Exercise the same typed launches on Aurora Vulkan and native AMD HIP.
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <hip/hip_runtime.h>

struct Sample {
    float value;
    int tag;
    float2 pair;
};

__device__ float load_scaled(const float* p, size_t index, float scale) { return p[index] * scale; }

__device__ void add_at(float* dst, unsigned index, float value) { dst[index] += value; }

__device__ Sample gather(const float* row, const float* other, unsigned col, int bias) {
    Sample item = {load_scaled(row, col, 2.0f), int(col) + bias,
                   make_float2(row[col], load_scaled(other, col, 3.0f))};
    return item;
}

__device__ float combine(Sample item) {
    return item.value + float(item.tag) + item.pair.y - item.pair.x;
}

__global__ void rows(const float* a, const float* b, float* c, size_t lda, uint64_t ldc,
                     int64_t bias) {
    __shared__ Sample tile[32];
    unsigned col = threadIdx.x;
    size_t r = (size_t)blockIdx.x * 2u;
    const float* row = a + r * lda;
    float* out_row = c + r * ldc;
    Sample local = {1.0f, 2, make_float2(0.0f, 0.0f)};
    for (unsigned pass = 0; pass < 2u; ++pass) {
        uint64_t offset = static_cast<uint64_t>(r + pass) * lda;
        Sample sampled = gather(row, b + offset, col, int(bias));
        local.value += sampled.value;
        local.tag += sampled.tag;
        local.pair = sampled.pair;
        if (pass == 0u)
            row += lda;
    }
    row = a + r * lda;
    tile[col] = local;
    __syncthreads();
    unsigned mirror = 31u - col;
    out_row[col] = row[col] * 2.0f;
    add_at(out_row, col, combine(tile[mirror]));
    add_at(out_row + ldc, col, tile[mirror].pair.x);
}

// A partial final block with the same helper bound to two different subviews.
__global__ void triad(const float* a, const float* b, float* c, size_t n, float scale) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        long long j = (long long)i;
        unsigned long long k = static_cast<unsigned long long>(j);
        int64_t index = (int64_t)k;
        c[index] = load_scaled(a, i, 1.0f) + load_scaled(b, k, scale);
    }
}

#define CHECK(condition)                                                                           \
    do {                                                                                           \
        if (!(condition)) {                                                                        \
            std::fprintf(stderr, "line %d failed %s\n", __LINE__, #condition);                     \
            return 1;                                                                              \
        }                                                                                          \
    } while (0)

int main() {
    constexpr size_t count = 320, lda = 37, ldc = 41, n = 219;
    constexpr int64_t bias = -9;
    float *x, *y, *z;
    CHECK(hipMallocManaged(&x, count * sizeof(float)) == hipSuccess);
    CHECK(hipMallocManaged(&y, count * sizeof(float)) == hipSuccess);
    CHECK(hipMallocManaged(&z, count * sizeof(float)) == hipSuccess);
    for (size_t i = 0; i < count; ++i) {
        x[i] = float(int(i) - 127);
        y[i] = float(3 * int(i) + 7);
        z[i] = -11.0f;
    }
    float *a = x + 3, *b = y + 5, *c = z + 7;
    rows<<<3, 32>>>(a, b, c, lda, ldc, bias);
    CHECK(hipGetLastError() == hipSuccess);
    CHECK(hipDeviceSynchronize() == hipSuccess);
    for (size_t i = 0; i < count; ++i) {
        float expected = -11.0f;
        if (i >= 7 && i < 7 + 6 * ldc) {
            size_t r = (i - 7) / ldc, col = (i - 7) % ldc;
            if (col < 32) {
                size_t mirror = 31 - col, j = r * lda + mirror;
                if (r % 2 == 0) {
                    expected = 2 * a[r * lda + col] + 1 + 2 * a[j] + a[j + lda] + 2 +
                               2 * (int(mirror) + bias) + 3 * b[j + lda];
                } else {
                    expected += a[j];
                }
            }
        }
        CHECK(z[i] == expected);
        z[i] = -11.0f;
    }
    triad<<<4, 64>>>(a, b, c, n, 4.0f);
    CHECK(hipGetLastError() == hipSuccess);
    CHECK(hipDeviceSynchronize() == hipSuccess);
    for (size_t i = 0; i < count; ++i) {
        float expected = (i >= 7 && i < 7 + n) ? a[i - 7] + 4 * b[i - 7] : -11.0f;
        CHECK(z[i] == expected);
    }
#ifndef __HIP_PLATFORM_AMD__
    // Typed wrappers reject unrepresentable arguments before dispatch.
    triad<<<1, 1>>>(a, b, c, size_t(1) << 32, 1.0f);
    CHECK(hipGetLastError() == hipErrorInvalidValue);
    rows<<<1, 32>>>(a, b, c, lda, ldc, INT64_C(-2147483649));
    CHECK(hipGetLastError() == hipErrorInvalidValue);
    rows<<<1, 32>>>(a, b, c, lda, ldc, INT64_C(2147483648));
    CHECK(hipGetLastError() == hipErrorInvalidValue);
#endif
    CHECK(hipFree(z) == hipSuccess);
    CHECK(hipFree(y) == hipSuccess);
    CHECK(hipFree(x) == hipSuccess);
    std::puts("POD tiles, pointer helpers, row aliases and wide indices passed");
}
