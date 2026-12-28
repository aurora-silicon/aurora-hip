// Keep the same consumer usable with AMD hipCUB and Aurora's rocPRIM adapter.
#include <hip/hip_runtime.h>
#include <hipcub/device/device_radix_sort.hpp>
#include <hipcub/device/device_reduce.hpp>
#include <hipcub/device/device_run_length_encode.hpp>
#include <hipcub/device/device_scan.hpp>
#include <hipcub/device/device_select.hpp>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <numeric>
#include <vector>

#define CHECK(expr) do { if (!(expr)) { \
    std::fprintf(stderr, "line %d: %s failed\n", __LINE__, #expr); std::exit(1); \
} } while (false)
#define HIP(call) CHECK((call) == hipSuccess)

namespace {
using Values = std::vector<int>;

struct Device {
    int* ptr{};
    explicit Device(int count) { HIP(hipMalloc(&ptr, count * sizeof(int))); }
    void write(const Values& v) { HIP(hipMemcpy(ptr, v.data(), v.size() * sizeof(int), hipMemcpyHostToDevice)); }
    void check(const Values& expected) {
        Values actual(expected.size());
        HIP(hipMemcpy(actual.data(), ptr, actual.size() * sizeof(int), hipMemcpyDeviceToHost));
        CHECK(actual == expected);
    }
    Device(const Device&) = delete;
    Device& operator=(const Device&) = delete;
    ~Device() { HIP(hipFree(ptr)); }
};

template<class Operation>
void execute(hipStream_t stream, Operation op) {
    size_t bytes = 0;
    HIP(op(nullptr, bytes));
    void* scratch{};
    HIP(hipMalloc(&scratch, std::max<size_t>(bytes, 1)));
    HIP(op(scratch, bytes));
    HIP(hipStreamSynchronize(stream));
    HIP(hipFree(scratch));
}
} // namespace

int main() {
    hipStream_t stream{};
    HIP(hipStreamCreate(&stream));
    constexpr int count = 1031;
    Values keys(count), flags(count), sequence(count), selected;
    std::iota(sequence.begin(), sequence.end(), 0);
    for (int i = 0; i < count; ++i) {
        keys[i] = (i * 17 + i / 7) % 43 - 21;
        flags[i] = i % 5 == 0 || i % 7 == 2;
        if (flags[i]) selected.push_back(keys[i]);
    }
    Device input(count), output(count), positions(count), values(count), mask(count), total(1);
    input.write(keys);
    positions.write(sequence);
    mask.write(flags);
    Values prefix(count);
    std::partial_sum(keys.begin(), keys.end(), prefix.begin());
    execute(stream, [&](void* temp, size_t& bytes) {
        return hipcub::DeviceScan::InclusiveSum(temp, bytes, input.ptr, output.ptr, count, stream);
    });
    output.check(prefix);
    std::exclusive_scan(keys.begin(), keys.end(), prefix.begin(), 0);
    execute(stream, [&](void* temp, size_t& bytes) {
        return hipcub::DeviceScan::ExclusiveSum(temp, bytes, input.ptr, output.ptr, count, stream);
    });
    output.check(prefix);

    execute(stream, [&](void* temp, size_t& bytes) {
        return hipcub::DeviceSelect::Flagged(temp, bytes, input.ptr, mask.ptr, output.ptr,
                                              total.ptr, count, stream);
    });
    total.check({int(selected.size())});
    output.check(selected);

    // Sorted positions must preserve input order among equal keys.
    std::stable_sort(sequence.begin(), sequence.end(), [&](int i, int j) { return keys[i] < keys[j]; });
    Values sorted, unique, lengths;
    for (int i : sequence) {
        sorted.push_back(keys[i]);
        if (unique.empty() || unique.back() != keys[i]) {
            unique.push_back(keys[i]);
            lengths.push_back(0);
        }
        ++lengths.back();
    }
    execute(stream, [&](void* temp, size_t& bytes) {
        return hipcub::DeviceRadixSort::SortPairs(temp, bytes, input.ptr, output.ptr,
                                                  positions.ptr, values.ptr, count, 0, 32, stream);
    });
    output.check(sorted);
    values.check(sequence);
    output.write(keys);
    execute(stream, [&](void* temp, size_t& bytes) {
        return hipcub::DeviceRadixSort::SortKeys(temp, bytes, input.ptr, output.ptr, count, 0, 32, stream);
    });
    output.check(sorted);
    input.check(keys);
    execute(stream, [&](void* temp, size_t& bytes) {
        return hipcub::DeviceRunLengthEncode::Encode(temp, bytes, output.ptr, positions.ptr,
                                                       values.ptr, total.ptr, count, stream);
    });
    total.check({int(unique.size())});
    positions.check(unique);
    values.check(lengths);
    execute(stream, [&](void* temp, size_t& bytes) {
        return hipcub::DeviceSelect::Unique(temp, bytes, output.ptr, values.ptr, total.ptr, count, stream);
    });
    total.check({int(unique.size())});
    values.check(unique);
    std::iota(sequence.begin(), sequence.end(), 0);
    positions.write(sequence);
    std::stable_sort(sequence.begin(), sequence.end(), [&](int i, int j) { return keys[i] > keys[j]; });
    std::reverse(sorted.begin(), sorted.end());
    execute(stream, [&](void* temp, size_t& bytes) {
        return hipcub::DeviceRadixSort::SortPairsDescending(temp, bytes, input.ptr, output.ptr,
                                                            positions.ptr, values.ptr, count, 0, 32, stream);
    });
    output.check(sorted);
    values.check(sequence);
    output.write(keys);
    execute(stream, [&](void* temp, size_t& bytes) {
        return hipcub::DeviceRadixSort::SortKeysDescending(temp, bytes, input.ptr, output.ptr,
                                                           count, 0, 32, stream);
    });
    output.check(sorted);
    // Reused keys after a boundary start new segments. One long run
    // crosses multiple workgroups and the final element is a singleton.
    Values segments(count), inclusive(count), exclusive(count), shifted(count);
    int carry = 0;
    for (int i = 0; i < count; ++i) {
        segments[i] = i < 700 ? -1 : (i == count - 1 ? -2 : i / 13 % 5 - 1);
        if (i && segments[i] != segments[i - 1]) carry = 0;
        exclusive[i] = carry;
        shifted[i] = carry - 7;
        inclusive[i] = carry += keys[i];
    }
    mask.write(segments);
    using Scan = hipcub::DeviceScan;
    execute(stream, [&](void* temp, size_t& bytes) {
        return Scan::InclusiveSumByKey(temp, bytes, mask.ptr, input.ptr, output.ptr,
                                       count, hipcub::Equality{}, stream);
    });
    output.check(inclusive);
    execute(stream, [&](void* temp, size_t& bytes) {
        return Scan::ExclusiveSumByKey(temp, bytes, mask.ptr, input.ptr, output.ptr,
                                       count, hipcub::Equality{}, stream);
    });
    output.check(exclusive);
    execute(stream, [&](void* temp, size_t& bytes) {
        return Scan::InclusiveScanByKey(temp, bytes, mask.ptr, input.ptr, output.ptr,
                                        hipcub::Sum{}, count, hipcub::Equality{}, stream);
    });
    output.check(inclusive);
    execute(stream, [&](void* temp, size_t& bytes) {
        return Scan::ExclusiveScanByKey(temp, bytes, mask.ptr, input.ptr, output.ptr,
                                        hipcub::Sum{}, -7, count, hipcub::Equality{}, stream);
    });
    output.check(shifted);
    Values runs, sums;
    for (int i = 0; i < count; ++i) {
        if (!i || segments[i] != segments[i - 1]) {
            runs.push_back(segments[i]);
            sums.push_back(0);
        }
        sums.back() += keys[i];
    }
    execute(stream, [&](void* temp, size_t& bytes) {
        return hipcub::DeviceReduce::ReduceByKey(temp, bytes, mask.ptr, positions.ptr,
                input.ptr, output.ptr, total.ptr, hipcub::Sum{}, count, stream);
    });
    total.check({int(runs.size())});
    positions.check(runs);
    output.check(sums);
    HIP(hipStreamDestroy(stream));
    std::puts("hipCUB scan, segmented sums, selection, stable radix sort and run-length checks passed");
}
