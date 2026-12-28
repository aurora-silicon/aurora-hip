// Run the same kernels and host oracle through ROCm and Aurora.
#include <cstdint>
#include <cstdio>
#include <hip/hip_runtime.h>
#include <initializer_list>

struct Sample {
    unsigned value, bias;

    __host__ __device__ unsigned mix(unsigned i) const { return value * (i + 1) + bias; }
};

template <unsigned Scale>
__global__ void accumulate(const Sample* samples, uint64_t* output, unsigned count,
                           unsigned rounds) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count)
        return;
    const Sample* sample = samples + i;
    uint64_t hash = 0x100000003ull + i;
    for (unsigned r = 0; r < rounds; ++r) {
        if ((sample->value + r) % 7 == 0)
            continue;
        for (unsigned j = 0; j < rounds + r; ++j) {
            unsigned x = sample->mix(j) + r;
            if (x % 11 == 0)
                break;
            if ((x & 3) == 1)
                continue;
            hash = hash * Scale + x;
            if (x == 98) {
                output[i] = hash ^ 0x123456789abcdef0ull;
                return;
            }
        }
    }
    output[i] = hash ^ (hash >> 37);
}

struct Counters {
    int sum;
    unsigned count;
    float weight;
    int maximum;
    unsigned flag;
};

__device__ __forceinline__ void update(Counters* p, int x) {
    atomicAdd(&p->sum, x);
    atomicAdd(&p->count, 1u);
    atomicAdd(&p->weight, 0.25f);
    atomicMax(&p->maximum, x);
    atomicCAS(&p->flag, 0u, 123u);
}

__global__ void reduce(Counters* results, unsigned* lanes) {
    extern __shared__ unsigned scratch[];
    __shared__ Counters local;
    unsigned t = threadIdx.x;
    unsigned i = blockIdx.x * blockDim.x + t;
    if (t == 0) {
        local.sum = 0;
        local.count = 0;
        local.weight = 0.0f;
        local.maximum = -1000;
        local.flag = 0;
    }
    scratch[t] = i;
    __syncthreads();
    update(&local, int(i) - 50);
    update(results, int(i) - 50);
    for (unsigned step = blockDim.x / 2; step; step >>= 1) {
        if (t < step)
            scratch[t] += scratch[t + step];
        __syncthreads();
    }
    if (t == 0) {
        Counters* dst = results + blockIdx.x + 1;
        dst->sum = local.sum;
        dst->count = local.count;
        dst->weight = local.weight;
        dst->maximum = local.maximum;
        dst->flag = local.flag;
    }
    unsigned total = i;
    for (unsigned mask = 1; mask < 32; mask <<= 1)
        total += __shfl_xor(total, mask, 32);
    lanes[5 * i] = total;
    lanes[5 * i + 1] = scratch[0];
    lanes[5 * i + 2] = __shfl(i, 2, 8);
    lanes[5 * i + 3] = __shfl_up(i, 1, 8);
    lanes[5 * i + 4] = __shfl_down(i, 1, 8);
}

static uint64_t reference(Sample sample, unsigned i, unsigned rounds) {
    uint64_t hash = 0x100000003ull + i;
    for (unsigned r = 0; r < rounds; ++r) {
        if ((sample.value + r) % 7 != 0) {
            for (unsigned j = 0; j < rounds + r; ++j) {
                unsigned x = sample.value * (j + 1) + sample.bias + r;
                if (x % 11 == 0)
                    break;
                if (x % 4 != 1) {
                    hash = hash * 17 + x;
                    if (x == 98)
                        return hash ^ 0x123456789abcdef0ull;
                }
            }
        }
    }
    return hash ^ (hash >> 37);
}

#define CHECK(expr)                                                                                \
    do {                                                                                           \
        if (!(expr)) {                                                                             \
            std::fprintf(stderr, "line %d failed %s\n", __LINE__, #expr);                          \
            return 1;                                                                              \
        }                                                                                          \
    } while (0)

int main() {
    constexpr unsigned threads = 64, blocks = 5, n = threads * blocks;
    Sample* samples;
    uint64_t* hashes;
    Counters* results;
    unsigned* lanes;
    hipDeviceProp_t device{};
    CHECK(hipGetDeviceProperties(&device, 0) == hipSuccess);
    CHECK(hipMallocManaged(&samples, n * sizeof(Sample)) == hipSuccess);
    CHECK(hipMallocManaged(&hashes, n * sizeof(uint64_t)) == hipSuccess);
    CHECK(hipMallocManaged(&results, (blocks + 1) * sizeof(Counters)) == hipSuccess);
    CHECK(hipMallocManaged(&lanes, 5 * n * sizeof(unsigned)) == hipSuccess);
    for (unsigned i = 0; i < n; ++i) {
        samples[i] = {i % 23 + 1, i % 13};
        hashes[i] = 42;
    }
    results[0] = {0, 0, 0, -1000, 0};
    for (unsigned rounds : {0u, 1u, 13u}) {
        accumulate<17><<<blocks, threads>>>(samples, hashes, n - 3, rounds);
        CHECK(hipGetLastError() == hipSuccess);
        CHECK(hipDeviceSynchronize() == hipSuccess);
        for (unsigned i = 0; i < n; ++i)
            CHECK(hashes[i] == (i < n - 3 ? reference(samples[i], i, rounds) : 42));
    }

    reduce<<<blocks, threads, threads * sizeof(unsigned)>>>(results, lanes);
    CHECK(hipGetLastError() == hipSuccess);
    CHECK(hipDeviceSynchronize() == hipSuccess);
    for (unsigned b = 0; b <= blocks; ++b) {
        const auto& c = results[b];
        int first = b ? int((b - 1) * threads) - 50 : -50;
        int count = b ? threads : n;
        CHECK(c.sum == count * (2 * first + count - 1) / 2);
        CHECK(c.count == unsigned(count) && c.weight == count * 0.25f);
        CHECK(c.maximum == first + count - 1 && c.flag == 123);
    }
    for (unsigned i = 0; i < n; ++i) {
        CHECK(lanes[5 * i] == 32 * (i & ~31u) + 496);
        CHECK(lanes[5 * i + 1] == 64 * (i & ~63u) + 2016);
        CHECK(lanes[5 * i + 2] == (i & ~7u) + 2);
        CHECK(lanes[5 * i + 3] == i - (i % 8 > 0));
        CHECK(lanes[5 * i + 4] == i + (i % 8 < 7));
    }
    CHECK(hipFree(samples) == hipSuccess);
    CHECK(hipFree(hashes) == hipSuccess);
    CHECK(hipFree(results) == hipSuccess);
    CHECK(hipFree(lanes) == hipSuccess);
    std::printf("Loops, shuffles, reductions and atomics passed on %s\n", device.name);
}
