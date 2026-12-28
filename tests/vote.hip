// Test vote and ballot independently. Recover physical lane bits using
// one-hot ballots instead of assuming that threadIdx.x is a subgroup lane.
#include <cstdint>
#include <cstdio>
#include <hip/hip_runtime.h>
#include <vector>

__global__ void votes(int* results) {
    unsigned i = threadIdx.x;
    unsigned row = 6u * i;
    results[row] = __any(i == 0u);
    results[row + 1u] = __all(i == 0u);
    results[row + 2u] = __any(0);
    results[row + 3u] = __all(1);
    results[row + 4u] = __any(i);
    results[row + 5u] = __all(i < unsigned(warpSize));
}

__global__ void ballots(unsigned* results) {
    unsigned i = threadIdx.x;
    unsigned row = 8u * i;
    for (unsigned j = 0u; j < unsigned(warpSize); ++j) {
        const uint64_t own = __ballot(i == j);
        if (j == i) {
            results[row] = unsigned(own);
            results[row + 1u] = unsigned(own >> 32);
        }
    }
    unsigned long long even = __ballot((i & 1u) == 0u);
    results[row + 2u] = unsigned(even);
    results[row + 3u] = unsigned(even >> 32);
    results[row + 4u] = unsigned(__ballot(1));
    results[row + 5u] = unsigned(__ballot(1) >> 32);
    const auto none = __ballot(0);
    results[row + 6u] = uint32_t(none);
    results[row + 7u] = uint32_t(none >> 32u);
}

#define CHECK(expr)                                                                                \
    do {                                                                                           \
        if (!(expr)) {                                                                             \
            std::fprintf(stderr, "line %d failed %s\n", __LINE__, #expr);                          \
            return 1;                                                                              \
        }                                                                                          \
    } while (0)

static uint64_t join(const unsigned* pair) { return uint64_t(pair[0]) | (uint64_t(pair[1]) << 32); }

int main() {
    hipDeviceProp_t props{};
    CHECK(hipGetDeviceProperties(&props, 0) == hipSuccess);
    const int width = props.warpSize;
    if (!props.hasVote && !props.hasBallot) {
        std::puts("Skipping warp votes because neither operation is available");
        return 77;
    }
    CHECK(width > 0 && width <= 128);
    int* truth = nullptr;
    unsigned* masks = nullptr;
    CHECK(hipMalloc(&truth, width * 6 * sizeof(int)) == hipSuccess);
    CHECK(hipMalloc(&masks, width * 8 * sizeof(unsigned)) == hipSuccess);
    const auto vote_status = hipLaunchKernelGGL(votes, 1, width, 0, nullptr, truth);
    if (props.hasVote) {
        CHECK(vote_status == hipSuccess);
        std::vector<int> result(width * 6);
        CHECK(hipMemcpy(result.data(), truth, result.size() * sizeof(int), hipMemcpyDeviceToHost) ==
              hipSuccess);
        for (int i = 0; i < width; ++i) {
            const int* row = result.data() + i * 6;
            CHECK(row[0] == 1 && row[1] == (width == 1));
            CHECK(row[2] == 0 && row[3] == 1);
            CHECK(row[4] == (width > 1) && row[5] == 1);
        }
    } else {
        CHECK(vote_status == hipErrorNotSupported);
        CHECK(hipGetLastError() == hipErrorNotSupported);
    }
    const auto ballot_status = hipLaunchKernelGGL(ballots, 1, width, 0, nullptr, masks);
    if (props.hasBallot) {
        CHECK(ballot_status == hipSuccess && width <= 64);
        std::vector<unsigned> result(width * 8);
        CHECK(hipMemcpy(result.data(), masks, result.size() * sizeof(unsigned),
                        hipMemcpyDeviceToHost) == hipSuccess);
        uint64_t all = UINT64_MAX >> (64 - width);
        uint64_t seen = 0, even = 0;
        for (int i = 0; i < width; ++i) {
            const uint64_t bit = join(result.data() + 8 * i);
            CHECK(bit && !(bit & (bit - 1)) && !(bit & seen));
            seen |= bit;
            if (i % 2 == 0)
                even |= bit;
        }
        CHECK(seen == all);
        for (int i = 0; i < width; ++i) {
            const unsigned* row = result.data() + 8 * i;
            CHECK(join(row + 2) == even);
            CHECK(join(row + 4) == all);
            CHECK(join(row + 6) == 0);
        }
    } else {
        CHECK(ballot_status == hipErrorNotSupported);
        CHECK(hipGetLastError() == hipErrorNotSupported);
    }
    CHECK(hipFree(truth) == hipSuccess);
    CHECK(hipFree(masks) == hipSuccess);
    std::printf("warpSize %d, vote %d, ballot %d passed\n", width, props.hasVote, props.hasBallot);
}
