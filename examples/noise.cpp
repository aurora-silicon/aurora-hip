// Model multiplicative sensor gain. Generator order differs across backends,
// so compare moments to the distribution and replay to the same generator.
#include "device_buffer.hpp"
#include <rocrand/rocrand.h>
#include <cmath>

int main() {
    constexpr int count = 131072;
    constexpr float sigma = .35f, mu = -.5f * sigma * sigma;
    rocrand_generator gen{};
    hipStream_t stream{};
    CHECK(hipStreamCreate(&stream));
    CHECK(rocrand_create_generator(&gen, ROCRAND_RNG_PSEUDO_PHILOX4_32_10));
    CHECK(rocrand_set_stream(gen, stream));
    CHECK(rocrand_set_seed(gen, 0xdeadbeef01234567ULL));
    Buffer<float> gain(count);
    auto draw = [&] {
        CHECK(rocrand_set_offset(gen, 2048));
        CHECK(rocrand_generate_log_normal(gen, gain.ptr, count, mu, sigma));
        CHECK(hipStreamSynchronize(stream));
        std::vector<float> values(count);
        CHECK(hipMemcpy(values.data(), gain.ptr, count * sizeof(float), hipMemcpyDeviceToHost));
        return values;
    };
    auto first = draw();
    if (first != draw()) return 1;
    CHECK(rocrand_destroy_generator(gen));
    CHECK(hipStreamDestroy(stream));
    double mean = 0, variance = 0, logMean = 0, logVariance = 0;
    for (double x : first) {
        if (!(x > 0) || !std::isfinite(x)) return 1;
        mean += x / count;
        variance += (x - 1) * (x - 1) / count;
        double z = std::log(x);
        logMean += z / count;
        logVariance += (z - mu) * (z - mu) / count;
    }
    std::printf("rocRAND replayed %d gains, mean %.6f, second moment about one %.6f\n",
                count, mean, variance);
    return std::abs(mean - 1) > .008 || std::abs(variance - std::expm1(double(sigma) * sigma)) > .006 ||
           std::abs(logMean - mu) > .008 || std::abs(logVariance - sigma * sigma) > .004;
}
