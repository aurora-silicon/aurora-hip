// Verify the HIP conventions for zero, negative inputs and one-based bit positions.
#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstdint>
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

__global__ void products(const unsigned* words, unsigned* out, unsigned count) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count * count) return;
    unsigned a = words[i / count];
    unsigned b = words[i % count];
    unsigned base = 4u * i;
    out[base] = unsigned(__mulhi(int(a), int(b)));
    out[base + 1u] = __umulhi(a, b);
    out[base + 2u] = unsigned(__mul24(int(a), int(b)));
    out[base + 3u] = unsigned(__umul24(a, b));
}

// Use wide signed subtraction on the CPU to avoid relying on arithmetic
// right shifts of negatives or overflow in a signed 32-bit multiplication.
static std::int64_t sign_extend(unsigned x, unsigned width) {
    std::int64_t sign = std::int64_t(1) << (width - 1);
    return ((x & (2 * sign - 1)) ^ sign) - sign;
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
    // Cross both sign boundaries. The high byte of a 24-bit operand
    // deliberately disagrees with bit 23 in several of these words.
    const unsigned words[] = {0u, 1u, 2u, 3u, 0x007fffffu, 0x00800000u, 0x00800001u,
                              0x00ffffffu, 0x01000000u, 0x7fffffffu, 0x80000000u,
                              0xff800000u, 0xffffffffu, 0xdeadbeefu, 0xff000003u};
    constexpr unsigned count = sizeof(words) / sizeof(words[0]);
    static_assert(count <= n && 4 * count * count <= 6 * n);
    std::memcpy(input, words, sizeof(words));
    products<<<(count * count + 63) / 64, 64>>>(input, output, count);
    CHECK(hipGetLastError());
    CHECK(hipDeviceSynchronize());
    for (unsigned i = 0; i < count * count; ++i) {
        unsigned a = words[i / count], b = words[i % count];
        unsigned expected[] = {
            unsigned(std::uint64_t(sign_extend(a, 32) * sign_extend(b, 32)) >> 32),
            unsigned((std::uint64_t(a) * b) >> 32),
            unsigned(sign_extend(a, 24) * sign_extend(b, 24)),
            (a & 0xffffffu) * (b & 0xffffffu),
        };
        for (unsigned j = 0; j < 4; ++j) {
            if (output[i * 4 + j] != expected[j]) {
                std::fprintf(stderr, "multiply %08x by %08x op %u got %08x expected %08x\n",
                             a, b, j, output[i * 4 + j], expected[j]);
                return 1;
            }
        }
    }
    CHECK(hipFree(input));
    CHECK(hipFree(output));
    std::puts("HIP bit counts, searches, reversal, float reinterpretation and integer products passed");
}
