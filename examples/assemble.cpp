// Assemble a sparse weighted graph Laplacian from unsorted edge contributions.
// A diagonal entry receives one contribution for every incident edge.
#include "device_buffer.hpp"
#include <rocprim/device/device_radix_sort.hpp>
#include <rocprim/device/device_reduce_by_key.hpp>
#include <algorithm>
#include <map>

int main() {
    constexpr unsigned nodes = 769, edges = 9217;
    std::vector<unsigned> coordinates;
    std::vector<float> contributions;
    std::map<unsigned, double> reference;
    auto add = [&](unsigned row, unsigned col, float value) {
        unsigned key = row * nodes + col;
        coordinates.push_back(key);
        contributions.push_back(value);
        reference[key] += value;
    };
    for (unsigned i = 0; i < edges; ++i) {
        unsigned a = i % 7 ? i * 47 % nodes : 0;
        unsigned b = (a + 1 + (i / 31) % 23) % nodes;
        float w = float(1 + i % 37) / 16;
        add(a, a, w);
        add(a, b, -w);
        add(b, a, -w);
        add(b, b, w);
    }
    const auto n = coordinates.size();
    Buffer<unsigned> indices(coordinates), ordered(n), unique(n), total(1);
    Buffer<float> values(contributions), sorted(n), sums(n);
    size_t sort_size = 0, reduce_size = 0;
    auto sort = [&](void* scratch) {
        return rocprim::radix_sort_pairs(scratch, sort_size, indices.ptr, ordered.ptr,
                                         values.ptr, sorted.ptr, n, 0, 20);
    };
    auto reduce = [&](void* scratch) {
        return rocprim::reduce_by_key(scratch, reduce_size, ordered.ptr, sorted.ptr, n,
                                      unique.ptr, sums.ptr, total.ptr);
    };
    CHECK(sort(nullptr));
    CHECK(reduce(nullptr));
    Buffer<unsigned char> scratch(std::max(sort_size, reduce_size));
    CHECK(sort(scratch.ptr));
    CHECK(reduce(scratch.ptr));
    unsigned count = 0;
    CHECK(hipMemcpy(&count, total.ptr, sizeof(count), hipMemcpyDeviceToHost));
    if (count != reference.size()) return 1;
    CHECK(hipMemcpy(coordinates.data(), unique.ptr, count * sizeof(unsigned), hipMemcpyDeviceToHost));
    CHECK(hipMemcpy(contributions.data(), sums.ptr, count * sizeof(float), hipMemcpyDeviceToHost));
    unsigned i = 0;
    std::vector<double> row_sums(nodes);
    for (auto [key, value] : reference) {
        if (coordinates[i] != key || contributions[i] != value) return 1;
        row_sums[key / nodes] += contributions[i++];
    }
    for (double x : row_sums) if (x != 0) return 1;
    std::printf("Laplacian assembly matched %zu contributions, %u entries and %u row sums\n",
                n, count, nodes);
}
