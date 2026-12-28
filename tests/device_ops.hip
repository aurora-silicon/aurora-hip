// Check signed and unsigned packed byte dots against wide CPU arithmetic.
#include <hip/hip_runtime.h>
#include <climits>
#include <cstdint>
#include <cstdio>
#include <vector>

__global__ void byte_dot(const unsigned* words, unsigned* out, unsigned n) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n * n * n) return;
    unsigned a = words[i % n];
    unsigned b = words[(i / n) % n];
    unsigned c = words[i / (n * n)];
    char4 x = make_char4(int(a), int(a >> 8u), int(a >> 16u), int(a >> 24u));
    char4 y = make_char4(int(b), int(b >> 8u), int(b >> 16u), int(b >> 24u));
    uchar4 u = make_uchar4(a, a >> 8u, a >> 16u, a >> 24u);
    uchar4 v = make_uchar4(b, b >> 8u, b >> 16u, b >> 24u);
    out[4u * i] = unsigned(amd_mixed_dot(x, y, int(c), false));
    out[4u * i + 1u] = unsigned(amd_mixed_dot(x, y, int(c), true));
    out[4u * i + 2u] = amd_mixed_dot(u, v, c, false);
    out[4u * i + 3u] = amd_mixed_dot(u, v, c, true);
}

#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "line %d failed %s\n", __LINE__, #x); return 1; } } while (false)
int main() {
    constexpr unsigned words[] = {0u, 1u, 0xffffffffu, 0x80000000u, 0x7fffffffu,
        0x80808080u, 0x7f7f7f7fu, 0x01010101u, 0xff01807fu, 0x12345678u,
        0x80000007u, 0xfffffff0u, 0x7ffffff0u};
    constexpr unsigned n = sizeof(words) / sizeof(words[0]), cases = n * n * n;
    std::vector<unsigned> host(4 * cases);
    unsigned *input{}, *out{};
    CHECK(hipMalloc(&input, sizeof(words)) == hipSuccess);
    CHECK(hipMalloc(&out, host.size() * sizeof(unsigned)) == hipSuccess);
    CHECK(hipMemcpy(input, words, sizeof(words), hipMemcpyHostToDevice) == hipSuccess);
    byte_dot<<<(cases + 63) / 64, 64>>>(input, out, n);
    CHECK(hipGetLastError() == hipSuccess);
    CHECK(hipMemcpy(host.data(), out, host.size() * sizeof(unsigned), hipMemcpyDeviceToHost) == hipSuccess);
    CHECK(hipFree(input) == hipSuccess);
    CHECK(hipFree(out) == hipSuccess);
    for (unsigned i = 0; i < cases; ++i) {
        unsigned a = words[i % n], b = words[i / n % n], acc = words[i / n / n];
        std::int64_t s = acc > INT_MAX ? std::int64_t(acc) - (1LL << 32) : acc;
        std::uint64_t u = acc;
        for (unsigned lane = 0; lane < 4; ++lane) {
            int x = a % 256, y = b % 256;
            u += x * y;
            s += (x < 128 ? x : x - 256) * (y < 128 ? y : y - 256);
            a /= 256;
            b /= 256;
        }
        unsigned expected[] = {unsigned(s), unsigned(s > INT_MAX ? INT_MAX : s < INT_MIN ? INT_MIN : s),
                               unsigned(u), u > UINT_MAX ? UINT_MAX : unsigned(u)};
        for (unsigned op = 0; op < 4; ++op) {
            if (host[4 * i + op] != expected[op]) {
                std::fprintf(stderr, "byte dot case %u op %u got %08x expected %08x\n",
                             i, op, host[4 * i + op], expected[op]);
                return 1;
            }
        }
    }
    std::puts("HIP signed and unsigned byte dot products passed");
}
