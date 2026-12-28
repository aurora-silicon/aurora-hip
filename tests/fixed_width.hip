// Use negative signed values and high-bit unsigned words in the same tile.
#include <cstdint>
#include <cstdio>
#include <hip/hip_runtime.h>

__device__ std::int32_t shift_value(int32_t value, std::uint32_t lane, std::int32_t bias) {
    return value + bias - (int32_t)lane;
}

__global__ void fixed_width(const std::int32_t* input, const uint32_t flags[], int32_t* output,
                            std::uint32_t* words, int32_t bias, std::uint32_t mask) {
    constexpr std::int32_t Width = 32;
    __shared__ int32_t values[Width];
    __shared__ std::uint32_t tags[Width];
    std::uint32_t lane = threadIdx.x;
    uint32_t i = blockIdx.x * blockDim.x + lane;
    values[lane] = shift_value(input[i], lane, bias);
    tags[lane] = flags[i] ^ mask;
    __syncthreads();
    std::uint32_t mirror = static_cast<std::uint32_t>(Width - 1) - lane;
    std::int32_t pair[2] = {values[lane], values[mirror]};
    int32_t delta = pair[0] - pair[1];
    output[i] = delta < 0 ? delta : std::int32_t(tags[lane] >> 28u);
    words[i] = tags[mirror] ^ (std::uint32_t)pair[0];
}

#define CHECK(expr)                                                                                \
    do {                                                                                           \
        if (!(expr)) {                                                                             \
            std::fprintf(stderr, "line %d failed %s\n", __LINE__, #expr);                          \
            return 1;                                                                              \
        }                                                                                          \
    } while (0)

int main() {
    constexpr std::uint32_t n = 96, mask = 0x98a7b6c5u;
    constexpr std::int32_t bias = -17;
    std::int32_t *input, *output;
    std::uint32_t *flags, *words;
    CHECK(hipMallocManaged(&input, n * sizeof(*input)) == hipSuccess);
    CHECK(hipMallocManaged(&output, n * sizeof(*output)) == hipSuccess);
    CHECK(hipMallocManaged(&flags, n * sizeof(*flags)) == hipSuccess);
    CHECK(hipMallocManaged(&words, n * sizeof(*words)) == hipSuccess);
    for (std::uint32_t i = 0; i < n; ++i) {
        input[i] = std::int32_t(i * i) - 3000;
        flags[i] = i * 0x9e3779b9u;
    }
    fixed_width<<<3, 32>>>(input, flags, output, words, bias, mask);
    CHECK(hipGetLastError() == hipSuccess);
    CHECK(hipDeviceSynchronize() == hipSuccess);
    for (std::uint32_t i = 0; i < n; ++i) {
        std::uint32_t j = i ^ 31u;
        auto a = input[i] + bias - std::int32_t(i % 32);
        auto b = input[j] + bias - std::int32_t(j % 32);
        auto expected = a < b ? a - b : std::int32_t((flags[i] ^ mask) >> 28);
        CHECK(output[i] == expected);
        CHECK(words[i] == ((flags[j] ^ mask) ^ std::uint32_t(a)));
    }
    CHECK(hipFree(words) == hipSuccess);
    CHECK(hipFree(flags) == hipSuccess);
    CHECK(hipFree(output) == hipSuccess);
    CHECK(hipFree(input) == hipSuccess);
    std::puts("Fixed-width signed and unsigned tiles and conversions passed");
}
