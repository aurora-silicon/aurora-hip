#include <rocrand/rocrand.h>

#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>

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

#define OK(call) CHECK((call) == ROCRAND_STATUS_SUCCESS)

int main() {
    rocrand_generator g{};
    CHECK(rocrand_initialize_generator(nullptr) == ROCRAND_STATUS_NOT_CREATED);
    CHECK(rocrand_create_generator(&g, ROCRAND_RNG_PSEUDO_MRG31K3P) == ROCRAND_STATUS_TYPE_ERROR);
    OK(rocrand_create_generator(&g, ROCRAND_RNG_PSEUDO_PHILOX4_32_10));
    hipStream_t stream{};
    CHECK(hipStreamCreate(&stream) == hipSuccess);
    OK(rocrand_set_stream(g, stream));
    constexpr size_t n = 1026;
    constexpr uint64_t seed = 0xdead357a12341234ull, offset = (1ull << 34) - 3;
    constexpr float mu = -0.375f, sigma = 0.75f;
    OK(rocrand_set_seed(g, seed));
    OK(rocrand_set_offset(g, offset));
    OK(rocrand_initialize_generator(g));
    float* samples{};
    unsigned* raw{};
    CHECK(hipMallocManaged(&samples, (n + 4) * sizeof(float)) == hipSuccess);
    CHECK(hipMallocManaged(&raw, 4 * sizeof(unsigned)) == hipSuccess);
    float* out = samples + 2;
    samples[1] = samples[n + 2] = -17;
    CHECK(rocrand_generate_log_normal(g, out, 3, mu, sigma) == ROCRAND_STATUS_LENGTH_NOT_MULTIPLE);
    CHECK(rocrand_generate_log_normal(g, out + 1, 2, mu, sigma) ==
          ROCRAND_STATUS_LENGTH_NOT_MULTIPLE);
    CHECK(rocrand_generate_log_normal(g, out, n, mu, -1) == ROCRAND_STATUS_OUT_OF_RANGE);
    CHECK(rocrand_generate_log_normal(g, out, n, std::numeric_limits<float>::infinity(), sigma) ==
          ROCRAND_STATUS_OUT_OF_RANGE);
    OK(rocrand_generate_log_normal(g, nullptr, 0, mu, sigma));

    auto verify = [&](bool logNormal) {
        for (size_t i = 0; i < n; i += 2) {
            double r = sigma * std::sqrt(-2 * std::log(uniform(seed, offset + i)));
            double theta = 2 * std::acos(-1.0) * uniform(seed, offset + i + 1);
            for (int lane = 0; lane < 2; ++lane) {
                const double gaussian = mu + r * (lane ? std::sin(theta) : std::cos(theta));
                if (logNormal)
                    CHECK(std::abs(out[i + lane] / std::exp(gaussian) - 1) < 5e-5);
                else
                    CHECK(std::abs(out[i + lane] - gaussian) < 5e-5);
            }
        }
        CHECK(samples[1] == -17 && samples[n + 2] == -17);
    };
    hipGraph_t graph{};
    hipGraphExec_t exec{};
    CHECK(hipStreamBeginCapture(stream, hipStreamCaptureModeGlobal) == hipSuccess);
    OK(rocrand_generate_log_normal(g, out, n, mu, sigma));
    CHECK(hipStreamEndCapture(stream, &graph) == hipSuccess);
    CHECK(hipGraphInstantiate(&exec, graph, nullptr, nullptr, 0) == hipSuccess);
    CHECK(hipGraphDestroy(graph) == hipSuccess);
    for (int pass = 0; pass < 2; ++pass) {
        for (size_t i = 0; i < n; ++i)
            out[i] = -1;
        CHECK(hipGraphLaunch(exec, stream) == hipSuccess);
        CHECK(hipStreamSynchronize(stream) == hipSuccess);
        verify(true);
    }
    // Capture reserves the interval once. Replay does not advance the host cursor.
    OK(rocrand_generate(g, raw, 4));
    OK(rocrand_generate_uniform(g, out, n));
    CHECK(hipStreamSynchronize(stream) == hipSuccess);
    for (size_t i = 0; i < 4; ++i)
        CHECK(raw[i] == word(seed, offset + n + i));
    for (size_t i = 0; i < n; ++i)
        CHECK(out[i] == uniform(seed, offset + n + 4 + i));
    OK(rocrand_set_seed(g, seed));
    OK(rocrand_generate_normal(g, out, n, mu, sigma));
    CHECK(hipStreamSynchronize(stream) == hipSuccess);
    verify(false);
    OK(rocrand_destroy_generator(g));
    OK(rocrand_create_generator(&g, ROCRAND_RNG_PSEUDO_DEFAULT));
    OK(rocrand_set_stream(g, stream));
    OK(rocrand_generate_log_normal(g, out, n, 0, 0));
    OK(rocrand_destroy_generator(g));
    CHECK(hipStreamSynchronize(stream) == hipSuccess);
    for (size_t i = 0; i < n; ++i)
        CHECK(out[i] == 1);
    CHECK(hipGraphExecDestroy(exec) == hipSuccess);
    CHECK(hipFree(raw) == hipSuccess);
    CHECK(hipFree(samples) == hipSuccess);
    CHECK(hipStreamDestroy(stream) == hipSuccess);
}
