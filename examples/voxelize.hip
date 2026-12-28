// Group point samples into a 3D grid. Compare stable key/value sorting
// and run-length counts with independent FP32 atomic accumulation.
#include "device_buffer.hpp"
#include <rocprim/device/device_radix_sort.hpp>
#include <rocprim/device/device_run_length_encode.hpp>

#include <algorithm>
#include <numeric>

__global__ void accumulate(const unsigned* keys, const float* weights, float* sums, unsigned n) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) atomicAdd(&sums[keys[i]], weights[i]);
}

int main() {
    constexpr unsigned n = 8197, bins = 512;
    std::vector<unsigned> keys(n), order(n), reference(n), counts(bins);
    std::vector<float> weights(n), sums(bins), expected(bins);
    for (unsigned i = 0; i < n; ++i) {
        unsigned x = (i * 13 + i / 11) % 8;
        unsigned y = (i * 17 + i / 19) % 8;
        unsigned z = (i * 31 + i / 29) % 8;
        unsigned key = x + 8 * (y + 8 * z);
        keys[i] = i % 5 ? key : 0; // Include a high-contention voxel.
        // All possible sums are exactly representable, regardless of order.
        weights[i] = (int(i % 113) - 56) * .0625f;
        expected[keys[i]] += weights[i];
        ++counts[keys[i]];
        order[i] = i;
    }
    reference = order;
    std::stable_sort(reference.begin(), reference.end(),
                     [&](unsigned i, unsigned j) { return keys[i] < keys[j]; });
    Buffer<unsigned> input(keys), indices(order), sorted(n), permutation(n);
    Buffer<unsigned> occupied(n), lengths(n), total(1);
    Buffer<float> values(weights), output(sums);
    size_t sortBytes = 0, runBytes = 0;
    CHECK(rocprim::radix_sort_pairs(nullptr, sortBytes, input.ptr, sorted.ptr, indices.ptr,
                                    permutation.ptr, n, 0, 9));
    CHECK(rocprim::run_length_encode(nullptr, runBytes, sorted.ptr, n,
                                     occupied.ptr, lengths.ptr, total.ptr));
    Buffer<unsigned char> scratch(std::max(sortBytes, runBytes));
    CHECK(rocprim::radix_sort_pairs(scratch.ptr, sortBytes, input.ptr, sorted.ptr, indices.ptr,
                                    permutation.ptr, n, 0, 9));
    CHECK(rocprim::run_length_encode(scratch.ptr, runBytes, sorted.ptr, n,
                                     occupied.ptr, lengths.ptr, total.ptr));
    accumulate<<<(n + 127) / 128, 128>>>(input.ptr, values.ptr, output.ptr, n);
    CHECK(hipGetLastError());
    CHECK(hipMemcpy(sums.data(), output.ptr, bins * sizeof(float), hipMemcpyDeviceToHost));
    CHECK(hipMemcpy(order.data(), permutation.ptr, n * sizeof(unsigned), hipMemcpyDeviceToHost));
    unsigned runs;
    CHECK(hipMemcpy(&runs, total.ptr, sizeof(runs), hipMemcpyDeviceToHost));
    if (sums != expected || order != reference || !runs || runs > bins) return 1;
    std::vector<unsigned> ids(runs), sizes(runs);
    CHECK(hipMemcpy(ids.data(), occupied.ptr, runs * sizeof(unsigned), hipMemcpyDeviceToHost));
    CHECK(hipMemcpy(sizes.data(), lengths.ptr, runs * sizeof(unsigned), hipMemcpyDeviceToHost));
    unsigned r = 0;
    for (unsigned i = 0; i < bins; ++i) {
        if (!counts[i]) continue;
        if (r >= runs || ids[r] != i || sizes[r] != counts[i]) return 1;
        ++r;
    }
    if (runs != r) return 1;
    std::printf("Voxel grid, %u points, %u occupied cells, stable order and exact sums verified\n",
                n, runs);
}
