// Check signed and unsigned packed byte and short dots against wide CPU arithmetic.
#include <hip/hip_runtime.h>
#include <climits>
#include <cstdint>
#include <cstdio>
#include <vector>

__global__ void vector_dot(const unsigned* words, unsigned* out, unsigned n) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n * n * n) return;
    unsigned a = words[i % n];
    unsigned b = words[(i / n) % n];
    unsigned c = words[i / (n * n)];
    char4 x = make_char4(int(a), int(a >> 8u), int(a >> 16u), int(a >> 24u));
    char4 y = make_char4(int(b), int(b >> 8u), int(b >> 16u), int(b >> 24u));
    uchar4 u = make_uchar4(a, a >> 8u, a >> 16u, a >> 24u);
    uchar4 v = make_uchar4(b, b >> 8u, b >> 16u, b >> 24u);
    out[8u * i] = unsigned(amd_mixed_dot(x, y, int(c), false));
    out[8u * i + 1u] = unsigned(amd_mixed_dot(x, y, int(c), true));
    out[8u * i + 2u] = amd_mixed_dot(u, v, c, false);
    out[8u * i + 3u] = amd_mixed_dot(u, v, c, true);
    short2 sx = make_short2(int(a), int(a >> 16u));
    short2 sy = make_short2(int(b), int(b >> 16u));
    ushort2 ux = make_ushort2(a, a >> 16u);
    ushort2 uy = make_ushort2(b, b >> 16u);
    out[8u * i + 4u] = unsigned(amd_mixed_dot(sx, sy, int(c), false));
    out[8u * i + 5u] = unsigned(amd_mixed_dot(sx, sy, int(c), true));
    out[8u * i + 6u] = amd_mixed_dot(ux, uy, c, false);
    out[8u * i + 7u] = amd_mixed_dot(ux, uy, c, true);
}

#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "line %d failed %s\n", __LINE__, #x); return 1; } } while (false)
int main() {
    constexpr unsigned words[] = {0u, 1u, 0xffffffffu, 0x80000000u, 0x7fffffffu,
        0x80808080u, 0x7f7f7f7fu, 0x01010101u, 0xff01807fu, 0x12345678u,
        0x80000007u, 0xfffffff0u, 0x7ffffff0u, 0x7fff7fffu, 0x80017fffu};
    constexpr unsigned n = sizeof(words) / sizeof(words[0]), cases = n * n * n;
    std::vector<unsigned> host(8 * cases);
    unsigned *input{}, *out{};
    CHECK(hipMalloc(&input, sizeof(words)) == hipSuccess);
    CHECK(hipMalloc(&out, host.size() * sizeof(unsigned)) == hipSuccess);
    CHECK(hipMemcpy(input, words, sizeof(words), hipMemcpyHostToDevice) == hipSuccess);
    vector_dot<<<(cases + 63) / 64, 64>>>(input, out, n);
    CHECK(hipGetLastError() == hipSuccess);
    CHECK(hipMemcpy(host.data(), out, host.size() * sizeof(unsigned), hipMemcpyDeviceToHost) == hipSuccess);
    CHECK(hipFree(input) == hipSuccess);
    CHECK(hipFree(out) == hipSuccess);
    for (unsigned i = 0; i < cases; ++i) {
        unsigned a = words[i % n], b = words[i / n % n], acc = words[i / n / n];
        for (unsigned bits : {8u, 16u}) {
            unsigned radix = 1u << bits;
            std::int64_t signed_dot = 0;
            std::uint64_t unsigned_dot = 0;
            for (unsigned shift = 0; shift < 32; shift += bits) {
                unsigned x = (a >> shift) % radix, y = (b >> shift) % radix;
                unsigned_dot += std::uint64_t(x) * y;
                int sx = x < radix / 2 ? int(x) : int(x) - int(radix);
                int sy = y < radix / 2 ? int(y) : int(y) - int(radix);
                signed_dot += std::int64_t(sx) * sy;
            }
            // The installed gfx11 OCKL fallback truncates the partial
            // unsigned dot before saturation. Keep signed partials in range.
            CHECK(signed_dot >= INT_MIN && signed_dot <= INT_MAX);
            std::int64_t s = signed_dot + (acc > INT_MAX ? std::int64_t(acc) - (1LL << 32) : acc);
            std::uint64_t u = std::uint64_t(unsigned(unsigned_dot)) + acc;
            unsigned expected[] = {unsigned(s), unsigned(s > INT_MAX ? INT_MAX : s < INT_MIN ? INT_MIN : s),
                                   unsigned(u), u > UINT_MAX ? UINT_MAX : unsigned(u)};
            for (unsigned op = 0; op < 4; ++op) {
                unsigned got = host[8 * i + (bits == 8 ? 0 : 4) + op];
                if (got != expected[op]) {
                    std::fprintf(stderr, "%u-bit dot %08x %08x acc %08x op %u got %08x expected %08x\n",
                                 bits, a, b, acc, op, got, expected[op]);
                    return 1;
                }
            }
        }
    }
    std::puts("HIP signed and unsigned byte and short dot products passed");
}
