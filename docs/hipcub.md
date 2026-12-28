# hipCUB device algorithms

Include `<hipcub/hipcub.hpp>` or the individual headers below. This C++17
source adapter forwards to Aurora's [rocPRIM implementation](scan.md).
Link `AuroraHIP::rocprim` from the installed CMake package,
`aurora_rocprim` in the source tree, or pass `-lhipcub` or `-lrocprim` to Aurora's
`hipcc`.

| Header under `hipcub/device/` | hipCUB entry points | Supported data |
| --- | --- | --- |
| `device_scan.hpp` | `DeviceScan::InclusiveSum`, `DeviceScan::ExclusiveSum` | Matching 32-bit signed or unsigned integers |
| `device_scan.hpp` | `DeviceScan::InclusiveSumByKey`, `ExclusiveSumByKey`, `InclusiveScanByKey`, `ExclusiveScanByKey` | Integer keys, FP32 or 32-bit integer values |
| `device_reduce.hpp` | `DeviceReduce::ReduceByKey` | Same types as scans by key |
| `device_radix_sort.hpp` | `DeviceRadixSort::SortKeys`, `DeviceRadixSort::SortPairs` and both `Descending` variants | 32-bit signed or unsigned integers and FP32 keys or values |
| `device_select.hpp` | `DeviceSelect::Flagged` | 32-bit integer or FP32 data with 32-bit integer flags |
| `device_select.hpp` | `DeviceSelect::Unique` | Consecutive equal 32-bit integer keys |
| `device_run_length_encode.hpp` | `DeviceRunLengthEncode::Encode` | 32-bit signed or unsigned integer keys |

Use plain device pointers. The final stream argument defaults to the HIP
default stream. Each operation accepts a caller-owned scratch buffer and
a byte count passed by reference. First pass a null buffer to query the
required bytes. Allocate the scratch region on the device and repeat the
same call with the buffer to enqueue work.

```cpp
#include <hipcub/device/device_scan.hpp>

hipError_t prefixes(const int* input, int* output, int count, hipStream_t stream) {
    size_t bytes = 0;
    auto err = hipcub::DeviceScan::InclusiveSum(nullptr, bytes, input, output, count, stream);
    if (err != hipSuccess) return err;
    void* scratch = nullptr;
    err = hipMalloc(&scratch, bytes);
    if (err != hipSuccess) return err;
    err = hipcub::DeviceScan::InclusiveSum(scratch, bytes, input, output, count, stream);
    if (err == hipSuccess) err = hipStreamSynchronize(stream);
    auto release = hipFree(scratch);
    return err == hipSuccess ? release : err;
}
```

- Plain integer scans support exact in-place operation. Exclusive sum starts at zero.
  Both implement addition modulo 2³².
- Scans and reductions by key use `hipcub::Sum` and `hipcub::Equality`.
  Sums restart whenever adjacent keys differ. Exclusive scans take a
  starting value, while exclusive sums start at zero. ReduceByKey writes
  one sum per run in encounter order and a device-side run count.
- Radix sorts are stable in either direction. Integer keys accept a nonempty
  bit interval `[begin_bit, end_bit)` within 32 bits. FP32 keys use the
  full 32-bit range. Provide separate input and output buffers.
- Flagged selection preserves input order and copies each element whose
  flag is nonzero. Encoding emits one key and length per consecutive run.
  Allocate output capacity for the full input count. Store lengths and
  output counts in writable 32-bit or 64-bit integer device buffers.
- Keep scratch storage disjoint from all arrays. It can be reused by
  successive operations in one stream after checking each size query.
  Keep allocations alive until queued operations finish.

[The portable consumer](../tests/hipcub.cpp) compares all fourteen entry points
with CPU results for 1,031 signed keys containing duplicates. It includes
the same five individual headers on Aurora and AMD hipCUB.
