// Only convert finite FP32 values whose rounded results fit the destination.
#include <hip/hip_runtime.h>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

__global__ void conversions(const float* input, int* signed_out, unsigned* unsigned_out, unsigned n) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float x = input[i];
    float y = input[n + i];
    unsigned j = 4u * i;
    signed_out[j] = __float2int_rn(x);
    signed_out[j + 1u] = __float2int_rd(x);
    signed_out[j + 2u] = __float2int_ru(x);
    signed_out[j + 3u] = __float2int_rz(x);
    unsigned_out[j] = __float2uint_rn(y);
    unsigned_out[j + 1u] = __float2uint_rd(y);
    unsigned_out[j + 2u] = __float2uint_ru(y);
    unsigned_out[j + 3u] = __float2uint_rz(y);
}

__global__ void integer_to_float(const unsigned* words, float* out, unsigned n) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    unsigned u = words[i];
    int s = int(u);
    unsigned j = 8u * i;
    out[j] = __int2float_rn(s);
    out[j + 1u] = __int2float_rd(s);
    out[j + 2u] = __int2float_ru(s);
    out[j + 3u] = __int2float_rz(s);
    out[j + 4u] = __uint2float_rn(u);
    out[j + 5u] = __uint2float_rd(u);
    out[j + 6u] = __uint2float_ru(u);
    out[j + 7u] = __uint2float_rz(u);
}

// FP64 represents each input exactly. Bracket it with adjacent FP32
// values, then use the low significand bit to resolve halfway cases.
static bool check_float(double x, const float* got) {
    float f = float(x);
    float lo = f > x ? std::nextafter(f, -INFINITY) : f;
    float hi = f < x ? std::nextafter(f, INFINITY) : f;
    unsigned bits;
    std::memcpy(&bits, &lo, sizeof(bits));
    double down = x - lo, up = hi - x;
    float nearest = down < up || (down == up && !(bits & 1u)) ? lo : hi;
    float expected[] = {nearest, lo, hi, x < 0 ? hi : lo};
    for (unsigned mode = 0; mode < 4; ++mode) {
        if (std::memcmp(got + mode, expected + mode, sizeof(float)) != 0) {
            std::fprintf(stderr, "integer %.0f mode %u got %a expected %a\n",
                         x, mode, double(got[mode]), double(expected[mode]));
            return false;
        }
    }
    return true;
}

// Compute nearest-even explicitly without relying on the host rounding mode.
template<class T>
static bool check(float input, const T* got) {
    double x = input, low = std::floor(x), fraction = x - low;
    bool up = fraction > 0.5 || (fraction == 0.5 && std::fmod(low, 2.0) != 0.0);
    T expected[] = {T(low + up), T(low), T(std::ceil(x)), T(x)};
    for (unsigned mode = 0; mode < 4; ++mode) {
        if (got[mode] != expected[mode]) {
            std::fprintf(stderr, "input %.9g mode %u got %.0f expected %.0f\n",
                         x, mode, double(got[mode]), double(expected[mode]));
            return false;
        }
    }
    return true;
}

#define CHECK(call) do { if ((call) != hipSuccess) return 1; } while (false)
int main() {
    constexpr float s[] = {-2147483648.f, -8388607.5f, -3.5f, -2.5f, -1.5f, -0.75f, -0.5f,
                           -0.25f, -0.f, 0.f, 0.5f, 1.5f, 2.5f, 3.5f, 8388607.5f, 2147483520.f};
    constexpr float u[] = {-0.f, 0.f, 0.25f, 0x1.fffffep-2f, 0.5f, 0x1.000002p-1f, 0.75f,
                           1.5f, 2.5f, 3.5f, 8388607.5f, 8388608.f, 16777216.f,
                           2147483520.f, 2147483648.f, 4294967040.f};
    constexpr unsigned n = sizeof(s) / sizeof(s[0]);
    static_assert(sizeof(s) == sizeof(u));
    float* input;
    int* signed_out;
    unsigned* unsigned_out;
    CHECK(hipMallocManaged(&input, sizeof(s) + sizeof(u)));
    CHECK(hipMallocManaged(&signed_out, 4 * n * sizeof(int)));
    CHECK(hipMallocManaged(&unsigned_out, 4 * n * sizeof(unsigned)));
    std::memcpy(input, s, sizeof(s));
    std::memcpy(input + n, u, sizeof(u));
    conversions<<<1, 32>>>(input, signed_out, unsigned_out, n);
    CHECK(hipGetLastError());
    CHECK(hipDeviceSynchronize());
    for (unsigned i = 0; i < n; ++i) {
        if (!check(s[i], signed_out + 4 * i) || !check(u[i], unsigned_out + 4 * i)) return 1;
    }
    CHECK(hipFree(input));
    CHECK(hipFree(signed_out));
    CHECK(hipFree(unsigned_out));

    // Test every residue across two consecutive FP32 intervals at each
    // precision transition. Negation supplies the matching signed cases.
    std::vector<unsigned> words = {0u, 1u, 0xffffffffu, 0x80000000u, 0x7fffffffu};
    for (unsigned exponent = 24; exponent <= 31; ++exponent) {
        const unsigned base = 1u << exponent;
        const unsigned spacing = 1u << (exponent - 23);
        for (unsigned d = 0; d <= 2 * spacing; ++d) {
            words.push_back(base + d);
            words.push_back(0u - (base + d));
            words.push_back(base - d);
            words.push_back(0u - (base - d));
        }
    }
    // Include the final halfway case before rounding up to 2^32.
    for (unsigned d = 1; d <= 512; ++d) words.push_back(0u - d);
    const unsigned count = unsigned(words.size());
    unsigned* device_words;
    float* results;
    CHECK(hipMallocManaged(&device_words, count * sizeof(unsigned)));
    CHECK(hipMallocManaged(&results, 8 * count * sizeof(float)));
    std::memcpy(device_words, words.data(), count * sizeof(unsigned));
    integer_to_float<<<(count + 63) / 64, 64>>>(device_words, results, count);
    CHECK(hipGetLastError());
    CHECK(hipDeviceSynchronize());
    for (unsigned i = 0; i < count; ++i) {
        double word = words[i];
        double signed_word = word >= 0x1p31 ? word - 0x1p32 : word;
        if (!check_float(signed_word, results + 8 * i) ||
            !check_float(word, results + 8 * i + 4)) return 1;
    }
    CHECK(hipFree(results));
    CHECK(hipFree(device_words));
    std::puts("HIP conversions between FP32 and 32-bit integers passed");
}
