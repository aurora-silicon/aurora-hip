// Counter-based initialization. A generator stores only its host-side cursor,
// so queued work remains valid after reseeding or destroying the generator.
#include <hiprand/hiprand.h>

#include <algorithm>
#include <cmath>
#include <new>

struct AuroraRandomGenerator {
    uint64_t seed = 0;
    uint64_t offset = 0;
    uint64_t position = 0;
    bool exhausted = false;
    hipStream_t stream = nullptr;
};

namespace {
static_assert(sizeof(float) == 4 && sizeof(unsigned) == 4);

// Counter words x,y hold the block index. Each invocation emits up to four
// words, trimming both edges when a requested interval cuts through a block.
__global__ void philox(unsigned* out, unsigned start, unsigned n, unsigned blocks, unsigned skip,
                       unsigned low, unsigned high, unsigned seedLo, unsigned seedHi) {
    for (unsigned i = blockIdx.x * blockDim.x + threadIdx.x; i < blocks;
         i += blockDim.x * gridDim.x) {
        unsigned x = low + i;
        unsigned y = high + (x < low ? 1u : 0u);
        unsigned z = 0u;
        unsigned w = 0u;
        unsigned key0 = seedLo;
        unsigned key1 = seedHi;
        for (unsigned round = 0u; round < 10u; ++round) {
            // Recover both high halves by carrying across 16-bit limbs.
            // This avoids a shaderInt64 requirement on the Vulkan device.
            unsigned xl = x & 65535u;
            unsigned xh = x >> 16u;
            unsigned zl = z & 65535u;
            unsigned zh = z >> 16u;
            unsigned tx = xh * 0x1F53u + ((xl * 0x1F53u) >> 16u);
            unsigned tz = zh * 0x8D57u + ((zl * 0x8D57u) >> 16u);
            unsigned hx = xh * 0xD251u + (tx >> 16u) + (((tx & 65535u) + xl * 0xD251u) >> 16u);
            unsigned hz = zh * 0xCD9Eu + (tz >> 16u) + (((tz & 65535u) + zl * 0xCD9Eu) >> 16u);
            unsigned lx = x * 0xD2511F53u;
            unsigned lz = z * 0xCD9E8D57u;
            x = hz ^ y ^ key0;
            y = lz;
            z = hx ^ w ^ key1;
            w = lx;
            key0 += 0x9E3779B9u;
            key1 += 0xBB67AE85u;
        }
        for (unsigned lane = 0u; lane < 4u; ++lane) {
            unsigned index = 4u * i + lane - skip;
            if (index < n)
                out[start + index] = lane == 0u ? x : (lane == 1u ? y : (lane == 2u ? z : w));
        }
    }
}

// Convert in the destination allocation. The upper 24 bits select exactly
// representable points in (0,1], so Box–Muller never takes the log of zero.
__global__ void convert(const unsigned* words, float* out, unsigned start, unsigned count,
                        unsigned transform, float mean, float deviation) {
    for (unsigned i = blockIdx.x * blockDim.x + threadIdx.x; i < count;
         i += blockDim.x * gridDim.x) {
        unsigned j = start + (transform != 0u ? 2u * i : i);
        float u = float((words[j] >> 8u) + 1u) / 16777216.0f;
        if (transform != 0u) {
            float v = float((words[j + 1u] >> 8u) + 1u) / 16777216.0f;
            float radius = deviation * sqrtf(-2.0f * logf(u));
            float angle = 6.283185307179586f * v;
            float first = mean + radius * cosf(angle);
            float second = mean + radius * sinf(angle);
            out[j] = transform == 2u ? expf(first) : first;
            out[j + 1u] = transform == 2u ? expf(second) : second;
        } else {
            out[j] = u;
        }
    }
}

enum class Distribution { raw, uniform, normal, logNormal };

unsigned groups(unsigned n) { return std::min(65535u, (n + 127u) / 128u); }

hiprandStatus_t status(hipError_t error) {
    switch (error) {
    case hipErrorOutOfMemory:
        return HIPRAND_STATUS_ALLOCATION_FAILED;
    case hipErrorNotSupported:
        return HIPRAND_STATUS_NOT_IMPLEMENTED;
    default:
        return HIPRAND_STATUS_LAUNCH_FAILURE;
    }
}

hiprandStatus_t generate(hiprandGenerator_t g, void* output, size_t n, Distribution mode,
                         float mean = 0, float deviation = 1) {
    if (!g)
        return HIPRAND_STATUS_NOT_INITIALIZED;
    if (!n)
        return HIPRAND_STATUS_SUCCESS;
    const bool normal = mode == Distribution::normal || mode == Distribution::logNormal;
    if (normal && ((n % 2) || reinterpret_cast<uintptr_t>(output) % 8))
        return HIPRAND_STATUS_LENGTH_NOT_MULTIPLE;
    if (!std::isfinite(mean) || !std::isfinite(deviation) || deviation < 0 || g->exhausted ||
        n - 1 > UINT64_MAX - g->position || n > UINT32_MAX / 2u)
        return HIPRAND_STATUS_OUT_OF_RANGE;

    // Bind the full allocation and pass the offset in words. Subviews can
    // have weaker alignment than Vulkan storage buffer descriptors.
    void* base;
    size_t bytes;
    if (!output || hipMemGetAddressRange(&base, &bytes, output) != hipSuccess)
        return HIPRAND_STATUS_OUT_OF_RANGE;
    const auto delta = reinterpret_cast<uintptr_t>(output) - reinterpret_cast<uintptr_t>(base);
    if (delta % 4 || delta / 4 + n > bytes / 4 || delta / 4 + n > UINT32_MAX)
        return HIPRAND_STATUS_OUT_OF_RANGE;

    const unsigned start = delta / 4;
    const unsigned skip = g->position % 4;
    const uint64_t block = g->position / 4;
    const unsigned blocks = (skip + n + 3) / 4;
    auto words = static_cast<unsigned*>(base);
    auto err = hipLaunchKernelGGL(philox, groups(blocks), 128, 0, g->stream, words, start,
                                  unsigned(n), blocks, skip, unsigned(block), unsigned(block >> 32),
                                  unsigned(g->seed), unsigned(g->seed >> 32));
    if (err != hipSuccess)
        return status(err);
    if (mode != Distribution::raw) {
        const unsigned count = normal ? n / 2 : n;
        const unsigned transform = mode == Distribution::logNormal ? 2u : unsigned(normal);
        err = hipLaunchKernelGGL(convert, groups(count), 128, 0, g->stream, words,
                                 static_cast<float*>(base), start, count, transform, mean, deviation);
        if (err != hipSuccess)
            return status(err);
    }
    g->position += n;
    g->exhausted = g->position == 0;
    return HIPRAND_STATUS_SUCCESS;
}
} // namespace

hiprandStatus_t hiprandCreateGenerator(hiprandGenerator_t* generator, hiprandRngType_t type) {
    if (!generator)
        return HIPRAND_STATUS_OUT_OF_RANGE;
    if (type != HIPRAND_RNG_PSEUDO_DEFAULT && type != HIPRAND_RNG_PSEUDO_PHILOX4_32_10)
        return HIPRAND_STATUS_TYPE_ERROR;
    *generator = new (std::nothrow) AuroraRandomGenerator;
    return *generator ? HIPRAND_STATUS_SUCCESS : HIPRAND_STATUS_ALLOCATION_FAILED;
}

hiprandStatus_t hiprandDestroyGenerator(hiprandGenerator_t generator) {
    if (!generator)
        return HIPRAND_STATUS_NOT_INITIALIZED;
    delete generator;
    return HIPRAND_STATUS_SUCCESS;
}

hiprandStatus_t hiprandSetStream(hiprandGenerator_t generator, hipStream_t stream) {
    if (!generator)
        return HIPRAND_STATUS_NOT_INITIALIZED;
    generator->stream = stream;
    return HIPRAND_STATUS_SUCCESS;
}

hiprandStatus_t hiprandSetGeneratorOffset(hiprandGenerator_t generator, unsigned long long offset) {
    if (!generator)
        return HIPRAND_STATUS_NOT_INITIALIZED;
    generator->offset = offset;
    generator->position = offset;
    generator->exhausted = false;
    return HIPRAND_STATUS_SUCCESS;
}

hiprandStatus_t hiprandSetPseudoRandomGeneratorSeed(hiprandGenerator_t generator,
                                                    unsigned long long seed) {
    if (!generator)
        return HIPRAND_STATUS_NOT_INITIALIZED;
    generator->seed = seed;
    return hiprandSetGeneratorOffset(generator, generator->offset);
}

hiprandStatus_t hiprandGenerate(hiprandGenerator_t generator, unsigned* output, size_t n) {
    return generate(generator, output, n, Distribution::raw);
}

hiprandStatus_t hiprandGenerateUniform(hiprandGenerator_t generator, float* output, size_t n) {
    return generate(generator, output, n, Distribution::uniform);
}

hiprandStatus_t hiprandGenerateNormal(hiprandGenerator_t generator, float* output, size_t n,
                                      float mean, float stddev) {
    return generate(generator, output, n, Distribution::normal, mean, stddev);
}

hiprandStatus_t hiprandGenerateLogNormal(hiprandGenerator_t generator, float* output, size_t n,
                                         float mean, float stddev) {
    return generate(generator, output, n, Distribution::logNormal, mean, stddev);
}
