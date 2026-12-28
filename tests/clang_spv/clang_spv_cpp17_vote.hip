// Run the same CPU checks on gfx1151 and Vulkan. Physical lane order and
// subgroup width can differ, so compare mask populations and membership.
#include <hip/hip_runtime.h>
#include <cstdint>
#include <cstdio>

using U = std::uint64_t;
using S = std::int64_t;

__device__ __constant__ const unsigned factors[] = {13, 5, 17, 41, 3, 19, 2};
__device__ const unsigned offsets[] = {23, 7, 61, 43, 29};

struct Transform {
    unsigned scale;
    __device__ unsigned operator()(unsigned x) const { return x * scale + 11; }
};

enum class Mode : unsigned { Add, Scale, Mix, Sub, Other };

struct Result {
    U even, odd, active, left, right, quotient, remainder;
    S shifted, div, mod;
    unsigned votes, value, shape, cmp;
};

__global__ void evaluate(Result* output, U seed) {
    unsigned lane = threadIdx.x + blockDim.x * (threadIdx.y + blockDim.y * threadIdx.z);
    unsigned group = blockIdx.x + gridDim.x * (blockIdx.y + gridDim.y * blockIdx.z);
    unsigned i = group * (blockDim.x * blockDim.y * blockDim.z) + lane;
    Result& r = output[i];
    r.shape = gridDim.x + 10 * gridDim.y + 100 * gridDim.z + 1000 * blockDim.x +
              10000 * blockDim.y + 100000 * blockDim.z;
    r.votes = __any(lane == 5) + 2 * __all(lane < 32) + 4 * __all(lane != 17) + 8 * __any(0);
    r.active = __activemask();
    r.even = __ballot(!(lane & 1));
    r.odd = __ballot(lane & 1);

    constexpr unsigned table[] = {8, 4, 15, 16, 23, 42};
    auto apply = [bias = table[i % 6]](auto x) { return x + bias; };
    Transform op{factors[i % 7]};
    unsigned x = apply(op(i));
    switch (Mode(i % 5)) {
    case Mode::Add: x += offsets[i / 5 % 5]; break;
    case Mode::Scale: x *= i + 3; break;
    case Mode::Mix: x ^= i * 17; break;
    case Mode::Sub: x -= i; break;
    default: x = 3 * x - 7;
    }
    r.value = x;
    U a = seed * (i + 1);
    U b = (U(i + 1) << (group % 3 * 27)) | 3;
    S d = (i & 2) ? -S(b) : S(b);
    r.left = a << (i & 63);
    r.right = a >> (i & 63);
    r.shifted = S(a) >> (i & 63);
    r.cmp = (a >= b) + 2 * (S(a) < d) + 4 * (a != b);
    r.quotient = a / b;
    // Distinct divisors keep LLVM from rewriting remainder as a - q * b.
    r.remainder = a % (b + 2);
    r.div = S(a) / d;
    r.mod = S(a) % (d | 5);
}

__global__ void narrow(std::int8_t* a, std::uint8_t* b, std::int16_t* c, std::uint16_t* d) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    a[i] = a[i] * 3 - 7;
    b[i] = b[i] / 3 + 29;
    c[i] = c[i] / 7 + a[i];
    d[i] = d[i] / 5 + b[i];
}

#define CHECK(expr) do { if (!(expr)) { \
    std::fprintf(stderr, "line %d failed %s\n", __LINE__, #expr); return 1; \
} } while (0)

int main() {
    constexpr unsigned n = 3 * 2 * 4 * 32;
    constexpr U seed = 0xfedcba9876543211ull;
    Result* results;
    CHECK(hipMallocManaged(&results, n * sizeof(Result)) == hipSuccess);
    evaluate<<<dim3(3, 2, 4), dim3(4, 4, 2)>>>(results, seed);
    CHECK(hipGetLastError() == hipSuccess);
    CHECK(hipDeviceSynchronize() == hipSuccess);
    for (unsigned i = 0; i < n; ++i) {
        const auto& r = results[i];
        CHECK(r.shape == 244423 && r.votes == 3);
        CHECK((r.even | r.odd) == r.active && !(r.even & r.odd));
        CHECK(__builtin_popcountll(r.even) == 16 && __builtin_popcountll(r.odd) == 16);
        constexpr unsigned scale[] = {13, 5, 17, 41, 3, 19, 2};
        constexpr unsigned bias[] = {8, 4, 15, 16, 23, 42};
        unsigned x = i * scale[i % 7] + 11 + bias[i % 6];
        constexpr unsigned extra[] = {23, 7, 61, 43, 29};
        unsigned expected[] = {x + extra[i / 5 % 5], x * (i + 3), x ^ (i * 17), x - i, 3 * x - 7};
        CHECK(r.value == expected[i % 5]);
        U a = seed * (i + 1);
        U b = (U(i + 1) << (i / 32 % 3 * 27)) | 3;
        S d = (i & 2) ? -S(b) : S(b);
        CHECK(r.left == (a << (i % 64)) && r.right == (a >> (i % 64)));
        CHECK(r.shifted == (S(a) >> (i % 64)));
        CHECK(r.cmp == unsigned((a >= b) + 2 * (S(a) < d) + 4 * (a != b)));
        CHECK(r.quotient == a / b && r.remainder == a % (b + 2));
        CHECK(r.div == S(a) / d && r.mod == S(a) % (d | 5));
    }
    CHECK(hipFree(results) == hipSuccess);

    std::int8_t* a;
    std::uint8_t* b;
    std::int16_t* c;
    std::uint16_t* d;
    CHECK(hipMallocManaged(&a, n) == hipSuccess);
    CHECK(hipMallocManaged(&b, n) == hipSuccess);
    CHECK(hipMallocManaged(&c, n * 2) == hipSuccess);
    CHECK(hipMallocManaged(&d, n * 2) == hipSuccess);
    for (unsigned i = 0; i < n; ++i) {
        a[i] = i;
        b[i] = i;
        c[i] = i * 129;
        d[i] = i * 257;
    }
    narrow<<<n / 64, 64>>>(a, b, c, d);
    CHECK(hipGetLastError() == hipSuccess);
    CHECK(hipDeviceSynchronize() == hipSuccess);
    for (unsigned i = 0; i < n; ++i) {
        CHECK(a[i] == std::int8_t(std::int8_t(i) * 3 - 7));
        CHECK(b[i] == std::uint8_t(i) / 3 + 29);
        CHECK(c[i] == std::int16_t(i * 129) / 7 + a[i]);
        CHECK(d[i] == std::uint16_t(i * 257) / 5 + b[i]);
    }
    CHECK(hipFree(a) == hipSuccess && hipFree(b) == hipSuccess);
    CHECK(hipFree(c) == hipSuccess && hipFree(d) == hipSuccess);
    std::puts("C++17 dispatch, 3D coordinates, votes, packed integers and 64-bit arithmetic passed");
}
