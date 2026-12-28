// Eight lanes contend on each element of a padded shared tile. Check all
// returned tickets independently of the order chosen by the scheduler.
#include <hip/hip_runtime.h>
#include <cstdio>

__global__ void tile_atomics(float* out) {
    __shared__ float tile[2][5];
    unsigned lane = threadIdx.x;
    unsigned bin = lane % 8u;
    unsigned row = bin / 4u;
    unsigned col = bin % 4u;
    unsigned base = 88u * blockIdx.x;
    if (lane < 8u) tile[row][col] = float(blockIdx.x * 8u + bin) + 0.5f;
    __syncthreads();
    unsigned r = row;
    unsigned c = col;
    float ticket = atomicAdd(&tile[r++][c++], 1.0f);
    out[base + lane] = (r == row + 1u && c == col + 1u) ? ticket : -1.0f;
    __syncthreads();
    if (lane < 8u) {
        r = row;
        c = col;
        float old = atomicExch(&tile[r++][c++], -float(bin) - 0.25f);
        out[base + 64u + bin] = (r == row + 1u && c == col + 1u) ? old : -1.0f;
    }
    __syncthreads();
    if (lane < 8u) {
        out[base + 72u + bin] = tile[row][col];
        tile[row][col] = tile[row][col] + 2.0f;
        out[base + 80u + bin] = tile[row][col];
    }
}

#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "line %d failed %s\n", __LINE__, #x); return 1; } } while (false)

int main() {
    constexpr unsigned blocks = 3;
    float host[blocks * 88], *out{};
    CHECK(hipMalloc(&out, sizeof(host)) == hipSuccess);
    tile_atomics<<<blocks, 64>>>(out);
    CHECK(hipGetLastError() == hipSuccess);
    CHECK(hipMemcpy(host, out, sizeof(host), hipMemcpyDeviceToHost) == hipSuccess);
    for (unsigned block = 0; block < blocks; ++block) {
        const float* result = host + block * 88;
        for (unsigned bin = 0; bin < 8; ++bin) {
            float initial = float(block * 8 + bin) + 0.5f;
            unsigned seen = 0;
            for (unsigned lane = bin; lane < 64; lane += 8) {
                float delta = result[lane] - initial;
                CHECK(delta >= 0 && delta < 8 && delta == float(unsigned(delta)));
                seen |= 1u << unsigned(delta);
            }
            CHECK(seen == 255u);
            CHECK(result[64 + bin] == initial + 8.0f);
            CHECK(result[72 + bin] == -float(bin) - 0.25f);
            CHECK(result[80 + bin] == -float(bin) + 1.75f);
        }
    }
    CHECK(hipFree(out) == hipSuccess);
    std::puts("HIP FP32 shared tile addition, exchange and ordinary access passed");
}
