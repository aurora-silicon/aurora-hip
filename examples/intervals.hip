// Turn a sampled state trace into intervals. Reconstruct each sample by
// binary search on the GPU and count mismatches with a workgroup vote.
#include "device_buffer.hpp"
#include <rocprim/device/device_run_length_encode.hpp>
#include <rocprim/device/device_scan.hpp>
#include <algorithm>

__global__ void compare_trace(const int* samples, const unsigned* offsets, const int* states,
                              unsigned runs, unsigned n, int* errors) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    int mismatch = 0;
    if (i < n) {
        unsigned lo = 0u;
        unsigned hi = runs;
        while (lo + 1u < hi) {
            unsigned mid = (lo + hi) / 2u;
            if (offsets[mid] <= i) lo = mid;
            else hi = mid;
        }
        mismatch = states[lo] == samples[i] ? 0 : 1;
    }
    int votes = __syncthreads_count(mismatch);
    if (threadIdx.x == 0u) errors[blockIdx.x] = votes;
}

int main() {
    constexpr unsigned n = 100003, groups = (n + 127) / 128;
    std::vector<int> input(n);
    unsigned expected = 0;
    for (unsigned i = 0; i < n; ++i) {
        input[i] = int((i / 37 + i / 241 + i / 11) % 7) - 3;
        expected += !i || input[i] != input[i - 1];
    }
    Buffer<int> samples(input), states(n), errors(groups);
    Buffer<unsigned> lengths(n), offsets(n), total(1);
    size_t encoding = 0, scan = 0;
    CHECK(rocprim::run_length_encode(nullptr, encoding, samples.ptr, n,
                                     states.ptr, lengths.ptr, total.ptr));
    Buffer<unsigned char> scratch(encoding);
    CHECK(rocprim::run_length_encode(scratch.ptr, encoding, samples.ptr, n,
                                     states.ptr, lengths.ptr, total.ptr));
    unsigned runs;
    CHECK(hipMemcpy(&runs, total.ptr, sizeof(runs), hipMemcpyDeviceToHost));
    if (runs != expected) return 1;
    CHECK(rocprim::exclusive_scan(nullptr, scan, lengths.ptr, offsets.ptr, 0u, runs));
    Buffer<unsigned char> scanScratch(scan);
    CHECK(rocprim::exclusive_scan(scanScratch.ptr, scan, lengths.ptr, offsets.ptr, 0u, runs));
    std::vector<int> counts(groups);
    auto check = [&](unsigned expectedErrors) {
        compare_trace<<<groups, 128>>>(samples.ptr, offsets.ptr, states.ptr, runs, n, errors.ptr);
        CHECK(hipGetLastError());
        CHECK(hipMemcpy(counts.data(), errors.ptr, groups * sizeof(int), hipMemcpyDeviceToHost));
        unsigned sum = 0;
        for (int value : counts) sum += value;
        if (sum != expectedErrors) std::exit(1);
    };
    check(0);
    // Deliberately modify one interval and check the vote counts its full length.
    int invalid = 99;
    CHECK(hipMemcpy(states.ptr, &invalid, sizeof(int), hipMemcpyHostToDevice));
    check(11);
    std::printf("Intervals, %u samples, %u runs, detected 11 changed samples\n", n, runs);
}
