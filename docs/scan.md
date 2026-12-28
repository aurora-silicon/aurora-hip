# Device-wide prefix sums

The Aurora rocPRIM subset provides `rocprim::inclusive_scan` and
`rocprim::exclusive_scan` for addition over 32-bit `int` and `unsigned`
device arrays. Include `<rocprim/rocprim.hpp>` or
`<rocprim/device/device_scan.hpp>`. Link `aurora_rocprim` in the source
tree, `AuroraHIP::rocprim` from an installed CMake package, or pass
`-lrocprim` to Aurora's `hipcc`.

An inclusive scan of `[3, 1, 4, 1]` produces `[3, 4, 8, 9]`. An exclusive
scan with initial value 5 produces `[5, 8, 9, 13]`. The GPU adds unsigned
words modulo 2³², preserving the bit representation of signed inputs.

## Query storage before execution

The following function takes two device pointers and a stream. The first
call obtains the temporary storage size in bytes without accessing the
input or output. The second call submits GPU work.

```cpp
#include <rocprim/rocprim.hpp>

hipError_t prefixes(const int* input, int* output, size_t count, hipStream_t stream) {
    size_t bytes = 0;
    auto err = rocprim::exclusive_scan(nullptr, bytes, input, output, 5, count);
    if (err != hipSuccess)
        return err;
    void* scratch = nullptr;
    err = hipMalloc(&scratch, bytes);
    if (err != hipSuccess)
        return err;
    err = rocprim::exclusive_scan(scratch, bytes, input, output, 5, count,
                                  rocprim::plus<int>{}, stream);
    if (err == hipSuccess)
        err = hipStreamSynchronize(stream);
    auto release = hipFree(scratch);
    return err == hipSuccess ? release : err;
}
```

For repeated calls, allocate the workspace once. The two scans need the
same size for the same count. The empty range has a four-byte query result
and submits no work. Both scans support identical input and output pointers.
Other overlaps are rejected, and the required scratch region must be
disjoint from both arrays. All three pointers must be four-byte aligned.

## Execution and capture

Each 128-thread workgroup scans up to 256 elements. Lanes form local pair
sums, then a shared-memory tree computes the prefixes of the pairs and
the block total. Further workgroups recursively scan the block totals in
place. A final pass at each level adds the preceding block totals to the
local prefixes. The temporary array holds one 32-bit total per block at
each level. For 65,537 inputs the levels need 257, 2 and 1 words, or 1040
bytes in total.

With the default `debug_synchronous=false`, execution performs no host
readback or device allocation. To capture a scan, query and allocate first,
then pass the capturing stream to the scan. Keep all three allocations
alive through the last replay. One workspace can serve successive scans on
the same stream. Enabling `debug_synchronous` waits after every kernel and
is unsuitable for capture.

This subset supports `rocprim::default_config`, plain pointers of matching
element type and `rocprim::plus<T>` or `rocprim::plus<>`. Other operators,
iterator adaptors, custom accumulators and custom configurations are
outside the subset. The maximum count is 1,073,741,823 and the device's
storage-buffer range can impose a smaller limit.

[The test](../tests/scan.cpp) compares results against CPU prefixes and
replays two captured scans with three different inputs. Run it with
`ctest --test-dir build -R '^scan$' --output-on-failure`.
