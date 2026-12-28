// Cross both signed and unsigned boundaries and exercise all selector nibbles.
#include <hip/hip_runtime.h>
#include <cstdint>
#include <cstdio>
#include <cstring>

__global__ void integer_math(const unsigned* words, unsigned* out, unsigned n) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n * n) return;
    unsigned a = words[i / n];
    unsigned b = words[i % n];
    unsigned c = (i * 0x1111u) ^ 0xa5a5f013u;
    unsigned j = 7u * i;
    out[j] = unsigned(__hadd(int(a), int(b)));
    out[j + 1u] = unsigned(__rhadd(int(a), int(b)));
    out[j + 2u] = __uhadd(a, b);
    out[j + 3u] = __urhadd(a, b);
    out[j + 4u] = __sad(int(a), int(b), c);
    out[j + 5u] = __usad(a, b, c);
    out[j + 6u] = __byte_perm(a, b, c);
}

#define CHECK(call) do { if ((call) != hipSuccess) return 1; } while (false)

int main() {
    constexpr unsigned words[] = {0u, 1u, 2u, 3u, 0xffffffffu, 0xfffffffeu, 0xfffffffdu,
        0x80000000u, 0x80000001u, 0x7fffffffu, 0x7ffffffeu, 0x01234567u, 0x89abcdefu,
        0xdeadbeefu, 0x76543210u, 0xfedcba98u};
    constexpr unsigned n = sizeof(words) / sizeof(words[0]);
    unsigned *input, *out;
    CHECK(hipMallocManaged(&input, sizeof(words)));
    CHECK(hipMallocManaged(&out, n * n * 7 * sizeof(unsigned)));
    std::memcpy(input, words, sizeof(words));
    integer_math<<<(n * n + 63) / 64, 64>>>(input, out, n);
    CHECK(hipGetLastError());
    CHECK(hipDeviceSynchronize());
    for (unsigned i = 0; i < n * n; ++i) {
        unsigned a = words[i / n], b = words[i % n], c = (i * 0x1111u) ^ 0xa5a5f013u;
        std::int64_t x = std::int32_t(a), y = std::int32_t(b), sum = x + y;
        std::uint64_t usum = std::uint64_t(a) + b;
        std::uint64_t bytes = (std::uint64_t(b) << 32) | a;
        unsigned perm = 0;
        for (unsigned k = 0; k < 4; ++k) {
            unsigned index = (c >> (4 * k)) & 7;
            perm |= unsigned((bytes >> (8 * index)) & 255) << (8 * k);
        }
        unsigned expected[] = {
            unsigned(sum / 2 - (sum % 2 < 0)), unsigned(sum / 2 + (sum % 2 > 0)),
            unsigned(usum / 2), unsigned((usum + 1) / 2),
            unsigned(x > y ? x - y : y - x) + c, (a > b ? a - b : b - a) + c, perm
        };
        for (unsigned j = 0; j < 7; ++j) {
            if (out[7 * i + j] != expected[j]) {
                std::fprintf(stderr, "op %u (%08x,%08x,%08x) got %08x expected %08x\n",
                             j, a, b, c, out[7 * i + j], expected[j]);
                return 1;
            }
        }
    }
    CHECK(hipFree(out));
    CHECK(hipFree(input));
    std::puts("HIP integer averages, absolute differences and byte permutations passed");
}
