# Device-wide prefix sums and reductions

For prefix sums, the Aurora rocPRIM subset provides `rocprim::inclusive_scan` and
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

The scans support `rocprim::default_config`, plain pointers of matching
element type and `rocprim::plus<T>` or `rocprim::plus<>`. Other operators,
iterator adaptors, custom accumulators and custom configurations are
outside the subset. The maximum count is 1,073,741,823 and the device's
storage-buffer range can impose a smaller limit.

[The test](../tests/scan.cpp) compares results against CPU prefixes and
replays two captured scans with three different inputs. Run it with
`ctest --test-dir build -R '^scan$' --output-on-failure`.

## Reduce an array to one value

Include `<rocprim/device/device_reduce.hpp>` or `<rocprim/rocprim.hpp>`.
`rocprim::reduce` accepts matching `float`, `int` or `unsigned` input and
output pointers. The output holds one element. Choose `rocprim::plus`
(the default), `rocprim::minimum` or `rocprim::maximum`, with either the
element type or empty template arguments.

For example, to reduce a device array of floats to its minimum, query the
storage size and then submit the reduction. Here `result` points to one
device float and `scratch` is a device allocation of at least `bytes` bytes.

```cpp
size_t bytes = 0;
void* scratch = nullptr;
auto op = rocprim::minimum<float>{};
hipError_t status = rocprim::reduce(nullptr, bytes, input, result, count, op);
if (status == hipSuccess)
    status = hipMalloc(&scratch, bytes);
if (status == hipSuccess)
    status = rocprim::reduce(scratch, bytes, input, result, count, op, stream);
```

Keep the allocations alive until the stream finishes. To include a starting
value, insert it before the count. For instance,
`rocprim::reduce(scratch, bytes, input, result, 10.0f, count, op, stream)`
computes the minimum of 10 and the input values. The starting value
participates once, in the final workgroup. An empty input writes the starting
value or zero if omitted. The input pointer may be null for an empty range.

Each workgroup reduces up to 256 values using a shared-memory tree. The
next dispatch reads one partial per workgroup. Only intermediate levels
use scratch, so 65,537 elements require (257 + 2) × 4 = 1036 bytes.
Queries return at least four bytes even when only one dispatch is needed.
Scratch, input and output must be disjoint and four-byte aligned. The scan
count limit and stream capture rules above also apply to reductions.

Integer sums use modulo 2³² arithmetic. FP32 sums follow the GPU tree
order, so rounding can differ from a sequential fold. Use finite inputs
for floating-point comparisons. [The reduction tests](../tests/primitive_reduce.cpp)
check all three operations against CPU folds and replay captured work
with new input values.
