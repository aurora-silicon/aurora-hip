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

// Regression: LLVM jump-threads non-zero lanes from an early-continue path
// (`if (!lane) work(); continue;`) past `if (lane == 0) atomicAdd(...)` straight
// into `__shfl_sync(..., 0)` even when the rest of the loop body is large and
// contains additional subgroup operations. Merging the jump-threaded inner
// convergent header into the outer loop keeps all 32 lanes reconverged.
__global__ void warp_early_continue(const unsigned* flags, unsigned* next_job, unsigned* out,
                                    unsigned num_jobs) {
    unsigned lane = threadIdx.x & 31u;
    // Each 32-lane partition claims a separate job, including on wave64.
    unsigned long long mask = 0xffffffffull << ((threadIdx.x % warpSize) & 32u);
    while (true) {
        unsigned slot = 0u;
        if (lane == 0u) slot = atomicAdd(next_job, 1u);
        slot = __shfl_sync(mask, slot, 0, 32);
        if (slot >= num_jobs) break;
        unsigned f = flags[slot];
        unsigned my_bits = (lane == (slot & 31u)) ? (f >> 1) : 0u;
        if (__any_sync(mask, (f & 1u) != 0u)) {
            if (__any_sync(mask, my_bits != 0u)) {
                unsigned acc = my_bits;
                for (int d = 16; d > 0; d >>= 1)
                    acc |= __shfl_down_sync(mask, acc, d, 32);
                if (lane == 0u) {
                    unsigned v = acc;
                    for (unsigned k = 0; k < 4; ++k) v = v * 3u + k;
                    out[slot] = v;
                }
            }
            continue;
        }
        unsigned sum = lane + slot;
        for (unsigned k = 0; k < (f >> 1); ++k) sum ^= (sum << 1) + k;
        for (int off = 16; off > 0; off >>= 1)
            sum += __shfl_xor_sync(mask, sum, off, 32);
        if (lane == 0u) out[slot] = sum;
    }
}

// Regression: an ordinary nested loop whose outer header prefix defines live
// induction/accumulator values used after an inner convergent do-while loop
// must NOT be flattened into the outer loop (which would undef outer values on
// subsequent inner iterations).
__global__ void nested_conv_live_outer(const int* in, int* log, int* out, int n, int inner_iters) {
    int lane = threadIdx.x & 31;
    int acc = 0;
#pragma nounroll
    for (int i = 0; i < n; ++i) {
        int x = in[i * 32 + lane];
        if (x > 0) log[i * 32 + lane] = x * 3;
        int inner = x;
        int iters = 0;
#pragma nounroll
        do {
            inner = (__shfl_xor_sync(0xffffffffu, inner, 1) & 15) + 1;
            ++iters;
        } while (iters < inner_iters);
        __syncthreads();
        acc += inner + i;
        if (lane == 0) out[i] = acc;
    }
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

    unsigned *wflags, *wnext, *wout;
    constexpr unsigned njobs = 16;
    CHECK(hipMallocManaged(&wflags, njobs * sizeof(unsigned)) == hipSuccess);
    CHECK(hipMallocManaged(&wnext, sizeof(unsigned)) == hipSuccess);
    CHECK(hipMallocManaged(&wout, njobs * sizeof(unsigned)) == hipSuccess);
    *wnext = 0;
    for (unsigned j = 0; j < njobs; ++j) {
        wflags[j] = (j & 1u) ? (((j + 1u) << 1) | 1u) : ((3u << 1) | 0u);
        wout[j] = 0xdeadbeefu;
    }
    warp_early_continue<<<1, 64>>>(wflags, wnext, wout, njobs);
    CHECK(hipGetLastError() == hipSuccess);
    CHECK(hipDeviceSynchronize() == hipSuccess);
    for (unsigned j = 0; j < njobs; ++j) {
        if (j & 1u) {
            unsigned v = j + 1u;
            for (unsigned k = 0; k < 4; ++k) v = v * 3u + k;
            CHECK(wout[j] == v);
        } else {
            unsigned expected = 0;
            for (unsigned l = 0; l < 32; ++l) {
                unsigned s = l + j;
                for (unsigned k = 0; k < 3; ++k) s ^= (s << 1) + k;
                expected += s;
            }
            CHECK(wout[j] == expected);
        }
    }
    CHECK(hipFree(wout) == hipSuccess);
    CHECK(hipFree(wnext) == hipSuccess);
    CHECK(hipFree(wflags) == hipSuccess);

    int *nin, *nlog, *nout;
    constexpr int nouter = 6;
    CHECK(hipMallocManaged(&nin, nouter * 32 * sizeof(int)) == hipSuccess);
    CHECK(hipMallocManaged(&nlog, nouter * 32 * sizeof(int)) == hipSuccess);
    CHECK(hipMallocManaged(&nout, nouter * sizeof(int)) == hipSuccess);
    for (int i = 0; i < nouter * 32; ++i) {
        nin[i] = (i % 7) - 2;
        nlog[i] = -999;
    }
    for (int i = 0; i < nouter; ++i) nout[i] = -1;
    nested_conv_live_outer<<<1, 32>>>(nin, nlog, nout, nouter, 4);
    CHECK(hipGetLastError() == hipSuccess);
    CHECK(hipDeviceSynchronize() == hipSuccess);
    int expect_acc = 0;
    for (int i = 0; i < nouter; ++i) {
        int cur[32];
        for (int l = 0; l < 32; ++l) {
            int x = nin[i * 32 + l];
            CHECK(nlog[i * 32 + l] == (x > 0 ? x * 3 : -999));
            cur[l] = x;
        }
        for (int it = 0; it < 4; ++it) {
            int nxt[32];
            for (int l = 0; l < 32; ++l) nxt[l] = (cur[l ^ 1] & 15) + 1;
            for (int l = 0; l < 32; ++l) cur[l] = nxt[l];
        }
        expect_acc += cur[0] + i;
        CHECK(nout[i] == expect_acc);
    }
    CHECK(hipFree(nout) == hipSuccess);
    CHECK(hipFree(nlog) == hipSuccess);
    CHECK(hipFree(nin) == hipSuccess);
    std::printf("Loops, shuffles, reductions and atomics passed on %s\n", device.name);
}
