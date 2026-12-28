// Compare 32-bit funnel shifts with an independent 64-bit host reference.
#include <hip/hip_runtime.h>
#include <cstdint>
#include <cstdio>
#include <cstring>

__global__ void funnel(const unsigned* words, const unsigned* shifts, unsigned* out,
                       unsigned n, unsigned counts) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n * n * counts) return;
    unsigned pair = i / counts;
    unsigned lo = words[pair % n];
    unsigned hi = words[pair / n];
    unsigned shift = shifts[i % counts];
    unsigned j = 4u * i;
    out[j] = __funnelshift_l(lo, hi, shift);
    out[j + 1u] = __funnelshift_lc(lo, hi, shift);
    out[j + 2u] = __funnelshift_r(lo, hi, shift);
    out[j + 3u] = __funnelshift_rc(lo, hi, shift);
}

#define CHECK(call) do { if ((call) != hipSuccess) return 1; } while (false)

int main() {
    constexpr unsigned inputs[] = {0u, 1u, 0x80000000u, 0xffffffffu, 0x01234567u, 0x89abcdefu};
    constexpr unsigned n = sizeof(inputs) / sizeof(inputs[0]);
    constexpr unsigned counts = 68;
    constexpr unsigned cases = n * n * counts;
    unsigned *words, *shifts, *out;
    CHECK(hipMallocManaged(&words, sizeof(inputs)));
    CHECK(hipMallocManaged(&shifts, counts * sizeof(unsigned)));
    CHECK(hipMallocManaged(&out, cases * 4 * sizeof(unsigned)));
    std::memcpy(words, inputs, sizeof(inputs));
    for (unsigned i = 0; i <= 65; ++i) shifts[i] = i;
    shifts[66] = 0x80000001u;
    shifts[67] = 0xffffffffu;
    funnel<<<(cases + 63) / 64, 64>>>(words, shifts, out, n, counts);
    CHECK(hipGetLastError());
    CHECK(hipDeviceSynchronize());

    for (unsigned i = 0; i < cases; ++i) {
        unsigned lo = inputs[(i / counts) % n], hi = inputs[i / counts / n];
        std::uint64_t value = (std::uint64_t(hi) << 32) | lo;
        unsigned shift = shifts[i % counts];
        unsigned wrapped = shift % 32, clamped = shift < 32 ? shift : 32;
        unsigned expected[] = {
            unsigned((value << wrapped) >> 32), unsigned((value << clamped) >> 32),
            unsigned(value >> wrapped), unsigned(value >> clamped)
        };
        for (unsigned op = 0; op < 4; ++op) {
            if (out[4 * i + op] != expected[op]) {
                std::fprintf(stderr, "op %u lo %08x hi %08x shift %u got %08x expected %08x\n",
                             op, lo, hi, shift, out[4 * i + op], expected[op]);
                return 1;
            }
        }
    }
    CHECK(hipFree(words));
    CHECK(hipFree(shifts));
    CHECK(hipFree(out));
    std::puts("HIP wrapping and clamping funnel shifts passed");
}
