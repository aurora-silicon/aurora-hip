#include <hiprand/hiprand.h>

#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

#define CHECK(expr)                                                                                \
    do {                                                                                           \
        if (!(expr)) {                                                                             \
            std::fprintf(stderr, "line %d: %s failed\n", __LINE__, #expr);                         \
            std::exit(1);                                                                          \
        }                                                                                          \
    } while (0)

// The CPU uses full 64-bit products instead of the shader's limb arithmetic.
std::array<uint32_t, 4> philox(uint64_t seed, uint64_t block) {
    std::array<uint32_t, 4> c{uint32_t(block), uint32_t(block >> 32), 0, 0};
    for (unsigned r = 0; r < 10; ++r) {
        const auto a = 0xd2511f53ull * c[0];
        const auto b = 0xcd9e8d57ull * c[2];
        const auto k0 = uint32_t(seed) + r * 0x9e3779b9u;
        const auto k1 = uint32_t(seed >> 32) + r * 0xbb67ae85u;
        c = {uint32_t(b >> 32) ^ c[1] ^ k0, uint32_t(b), uint32_t(a >> 32) ^ c[3] ^ k1,
             uint32_t(a)};
    }
    return c;
}

uint32_t word(uint64_t seed, uint64_t position) { return philox(seed, position / 4)[position % 4]; }

double uniform(uint64_t seed, uint64_t position) {
    return std::ldexp(double((word(seed, position) >> 8) + 1), -24);
}

int main() {
    constexpr std::array<uint32_t, 4> known{0x6627e8d5u, 0xe169c58du, 0xbc57ac4cu, 0x9b00dbd8u};
    CHECK(philox(0, 0) == known);
    hiprandGenerator_t g{};
    hipStream_t stream{};
    CHECK(hipStreamCreate(&stream) == hipSuccess);
    CHECK(hiprandCreateGenerator(&g, HIPRAND_RNG_PSEUDO_PHILOX4_32_10) == HIPRAND_STATUS_SUCCESS);
    CHECK(hiprandSetStream(g, stream) == HIPRAND_STATUS_SUCCESS);

    constexpr size_t count = 4098;
    constexpr size_t bytes = (count + 2) * sizeof(unsigned);
    unsigned* raw{};
    CHECK(hipMalloc(&raw, bytes) == hipSuccess);
    CHECK(hiprandGenerate(g, raw, 4) == HIPRAND_STATUS_SUCCESS);
    std::vector<uint32_t> actual(count + 2);
    CHECK(hipMemcpy(actual.data(), raw, bytes, hipMemcpyDeviceToHost) == hipSuccess);
    for (size_t i = 0; i < known.size(); ++i)
        CHECK(actual[i] == known[i]);

    // The first block is partially consumed, then the low
    // counter word carries into the high one. Split at non-block boundaries.
    constexpr uint64_t seed = 0xdeadc0de12345678ull;
    constexpr uint64_t offset = (1ull << 34) - 5;
    CHECK(hiprandSetGeneratorOffset(g, offset) == HIPRAND_STATUS_SUCCESS);
    CHECK(hiprandSetPseudoRandomGeneratorSeed(g, seed) == HIPRAND_STATUS_SUCCESS);
    CHECK(hipMemset(raw, 0x33, bytes) == hipSuccess);
    CHECK(hiprandGenerate(g, raw + 1, 3) == HIPRAND_STATUS_SUCCESS);
    CHECK(hiprandGenerate(g, raw + 4, count - 3) == HIPRAND_STATUS_SUCCESS);
    CHECK(hipStreamSynchronize(stream) == hipSuccess);
    CHECK(hipMemcpy(actual.data(), raw, bytes, hipMemcpyDeviceToHost) == hipSuccess);
    CHECK(actual.front() == 0x33333333u && actual.back() == 0x33333333u);
    for (size_t i = 0; i < count; ++i)
        CHECK(actual[i + 1] == word(seed, offset + i));

    // Invalid ranges and zero-length calls leave the stream position alone.
    auto out = reinterpret_cast<float*>(raw);
    CHECK(hiprandGenerate(g, raw + 3, count) == HIPRAND_STATUS_OUT_OF_RANGE);
    CHECK(hiprandGenerateUniform(g, nullptr, 0) == HIPRAND_STATUS_SUCCESS);
    CHECK(hiprandGenerateNormal(g, out, 3, 0, 1) == HIPRAND_STATUS_LENGTH_NOT_MULTIPLE);
    CHECK(hiprandGenerateNormal(g, out + 1, 2, 0, 1) == HIPRAND_STATUS_LENGTH_NOT_MULTIPLE);
    CHECK(hiprandGenerateNormal(g, out, 2, 0, -1) == HIPRAND_STATUS_OUT_OF_RANGE);
    CHECK(hiprandGenerateUniform(g, out + 1, count) == HIPRAND_STATUS_SUCCESS);
    std::vector<float> fp(count);
    CHECK(hipMemcpy(fp.data(), out + 1, count * sizeof(float), hipMemcpyDeviceToHost) ==
          hipSuccess);
    for (size_t i = 0; i < count; ++i)
        CHECK(fp[i] == uniform(seed, offset + count + i) && fp[i] > 0 && fp[i] <= 1);

    // Reseeding preserves the configured offset and restarts its sequence.
    CHECK(hiprandSetPseudoRandomGeneratorSeed(g, seed) == HIPRAND_STATUS_SUCCESS);
    CHECK(hiprandGenerateNormal(g, out + 2, count, -0.5f, 2.0f) == HIPRAND_STATUS_SUCCESS);
    CHECK(hipMemcpy(fp.data(), out + 2, count * sizeof(float), hipMemcpyDeviceToHost) ==
          hipSuccess);
    for (size_t i = 0; i < count; i += 2) {
        const double r = 2 * std::sqrt(-2 * std::log(uniform(seed, offset + i)));
        const double theta = 2 * std::acos(-1.0) * uniform(seed, offset + i + 1);
        CHECK(std::abs(fp[i] - (r * std::cos(theta) - 0.5)) < 5e-5);
        CHECK(std::abs(fp[i + 1] - (r * std::sin(theta) - 0.5)) < 5e-5);
    }

    CHECK(hiprandSetGeneratorOffset(g, UINT64_MAX) == HIPRAND_STATUS_SUCCESS);
    CHECK(hiprandGenerate(g, raw, 2) == HIPRAND_STATUS_OUT_OF_RANGE);
    CHECK(hiprandGenerate(g, raw, 1) == HIPRAND_STATUS_SUCCESS);
    CHECK(hiprandGenerate(g, raw, 1) == HIPRAND_STATUS_OUT_OF_RANGE);
    CHECK(hiprandDestroyGenerator(g) == HIPRAND_STATUS_SUCCESS);
    CHECK(hipMemcpy(actual.data(), raw, sizeof(unsigned), hipMemcpyDeviceToHost) == hipSuccess);
    CHECK(actual.front() == word(seed, UINT64_MAX));
    CHECK(hipFree(raw) == hipSuccess);
    CHECK(hipStreamDestroy(stream) == hipSuccess);
    std::puts("Philox raw, uniform and normal outputs matched CPU references");
}
