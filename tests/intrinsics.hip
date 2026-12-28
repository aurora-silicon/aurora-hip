// Compare the HIP scalar packed-dot overloads against a wide CPU sum.
#include <hip/hip_runtime.h>
#include <climits>
#include <cstdint>
#include <cstdio>
#include <vector>

__global__ void packed_dot(const unsigned* words, unsigned* out, unsigned n) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n * n * n) return;
    unsigned a = words[i % n];
    unsigned b = words[(i / n) % n];
    unsigned acc = words[i / (n * n)];
    out[4u * i] = unsigned(amd_mixed_dot(int(a), int(b), int(acc), false));
    out[4u * i + 1u] = unsigned(amd_mixed_dot(int(a), int(b), int(acc), true));
    out[4u * i + 2u] = amd_mixed_dot(a, b, acc, false);
    out[4u * i + 3u] = amd_mixed_dot(a, b, acc, true);
}

#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "line %d failed %s\n", __LINE__, #x); return 1; } } while (false)
int main() {
    constexpr unsigned words[] = {0u, 1u, 0xffffffffu, 0x80000000u, 0x7fffffffu,
        0x88888888u, 0x77777777u, 0x11111111u, 0x89abcdefu, 0x01234567u,
        0x80000007u, 0xfffffff0u, 0x7ffffff0u};
    constexpr unsigned n = sizeof(words) / sizeof(words[0]), cases = n * n * n;
    std::vector<unsigned> host(4 * cases);
    unsigned *input{}, *out{};
    CHECK(hipMalloc(&input, sizeof(words)) == hipSuccess);
    CHECK(hipMalloc(&out, host.size() * sizeof(unsigned)) == hipSuccess);
    CHECK(hipMemcpy(input, words, sizeof(words), hipMemcpyHostToDevice) == hipSuccess);
    packed_dot<<<(cases + 63) / 64, 64>>>(input, out, n);
    CHECK(hipGetLastError() == hipSuccess);
    CHECK(hipMemcpy(host.data(), out, host.size() * sizeof(unsigned), hipMemcpyDeviceToHost) == hipSuccess);
    CHECK(hipFree(input) == hipSuccess);
    CHECK(hipFree(out) == hipSuccess);
    for (unsigned i = 0; i < cases; ++i) {
        unsigned a = words[i % n], b = words[i / n % n], acc = words[i / n / n];
        std::int64_t s = acc > INT_MAX ? std::int64_t(acc) - (1LL << 32) : acc;
        std::uint64_t u = acc;
        for (unsigned lane = 0; lane < 8; ++lane) {
            int x = a % 16, y = b % 16;
            u += x * y;
            s += (x < 8 ? x : x - 16) * (y < 8 ? y : y - 16);
            a /= 16;
            b /= 16;
        }
        unsigned expected[] = {unsigned(s), unsigned(s > INT_MAX ? INT_MAX : s < INT_MIN ? INT_MIN : s),
                               unsigned(u), u > UINT_MAX ? UINT_MAX : unsigned(u)};
        for (unsigned op = 0; op < 4; ++op) {
            if (host[4 * i + op] != expected[op]) {
                std::fprintf(stderr, "packed dot case %u op %u got %08x expected %08x\n",
                             i, op, host[4 * i + op], expected[op]);
                return 1;
            }
        }
    }
    std::puts("HIP packed signed and unsigned four-bit dot products passed");
}
