// Verify the HIP conventions for zero, negative inputs and one-based bit positions.
#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstring>

__global__ void bits(const unsigned* input, unsigned* out, unsigned n) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        unsigned x = input[i];
        unsigned base = i * 6u;
        out[base] = __popc(x);
        out[base + 1u] = unsigned(__clz(int(x)));
        out[base + 2u] = unsigned(__ffs(x));
        out[base + 3u] = __brev(x);
        out[base + 4u] = __float_as_uint(-__uint_as_float(x));
        out[base + 5u] = unsigned(__float_as_int(__int_as_float(int(x)) * 0.5f));
    }
}

#define CHECK(call) do { if ((call) != hipSuccess) return 1; } while (false)

int main() {
    constexpr unsigned n = 1027;
    unsigned *input, *output;
    CHECK(hipMallocManaged(&input, n * sizeof(unsigned)));
    CHECK(hipMallocManaged(&output, n * 6 * sizeof(unsigned)));
    for (unsigned i = 0; i < n; ++i) {
        unsigned x = i * 2654435761u;
        // Keep the exponent in the normal range through multiplication.
        input[i] = i < 2 ? i << 31 : (x & 0x807fffffu) | ((2 + i % 253) << 23);
    }
    bits<<<17, 64>>>(input, output, n);
    CHECK(hipGetLastError());
    CHECK(hipDeviceSynchronize());
    for (unsigned i = 0; i < n; ++i) {
        const unsigned x = input[i];
        unsigned count = 0, leading = 32, first = 0, reversed = 0;
        for (unsigned bit = 0; bit < 32; ++bit) {
            if (x & (1u << bit)) {
                ++count;
                leading = 31 - bit;
                if (!first) first = bit + 1;
                reversed |= 1u << (31 - bit);
            }
        }
        float f;
        std::memcpy(&f, &x, sizeof(f));
        f *= 0.5f;
        unsigned half_bits;
        std::memcpy(&half_bits, &f, sizeof(f));
        unsigned expected[] = {count, leading, first, reversed, x ^ 0x80000000u, half_bits};
        for (unsigned j = 0; j < 6; ++j) {
            if (output[i * 6 + j] != expected[j]) {
                std::fprintf(stderr, "word %08x op %u got %08x expected %08x\n", x, j,
                             output[i * 6 + j], expected[j]);
                return 1;
            }
        }
    }
    CHECK(hipFree(input));
    CHECK(hipFree(output));
    std::puts("HIP bit counts, searches, reversal and float reinterpretation passed");
}
