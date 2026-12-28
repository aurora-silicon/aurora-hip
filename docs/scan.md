# Device-wide rocPRIM operations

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

## Stable selection with flags

`rocprim::select` copies the input elements whose corresponding flags are
nonzero, preserving their original order. For example, input
`[3, 1, 4, 1, 5]` and flags `[0, -7, 0, 1, 2]` produce `[1, 1, 5]` and a
device count of 3. Include `<rocprim/device/device_select.hpp>` or
`<rocprim/rocprim.hpp>`.

```cpp
// input, flags and output are device int pointers. selected is a device
// size_t pointer. Allocate output for count elements if the result size
// is unknown.
size_t bytes = 0;
void* scratch = nullptr;
hipError_t status = rocprim::select(nullptr, bytes, input, flags, output,
                                    selected, count);
if (status == hipSuccess)
    status = hipMalloc(&scratch, bytes);
if (status == hipSuccess)
    status = rocprim::select(scratch, bytes, input, flags, output,
                             selected, count, stream);
```

Input and output use matching `int`, `unsigned` or `float` elements. Flags
must be 32-bit `int` or `unsigned`. Byte flags and predicate overloads are
unsupported. The selected count is a naturally aligned 32-bit or 64-bit
integer. For a nonempty input, supply a separate output allocation with
room for at least one element and for every item that will pass the filter.
The kernel leaves the unused tail untouched. An empty range writes zero
to the count and accepts null input, flags and output pointers.

The GPU converts each flag to zero or one and scans those values in place.
A change in the inclusive prefix identifies a selected item, and the
previous prefix gives its output index. The last prefix is the result
count. Scratch holds one 32-bit prefix per input plus the scan workspace.
Keep it disjoint from the data and count. The scan limits and capture
rules above apply. Replaying a graph reads current flags and values
from device memory. [The selection tests](../tests/select.cpp) compare
results and counts against stable CPU filtering.

## Run-length encoding

`rocprim::run_length_encode` groups consecutive equal keys in input order.
For example, `[7, 7, -1, 7, 7, 7]` produces keys `[7, -1, 7]`, lengths
`[2, 1, 3]` and a device run count of 3. Equal keys separated by a
different key belong to different runs.

Include `<rocprim/device/device_run_length_encode.hpp>` or
`<rocprim/rocprim.hpp>`. The size argument is an `unsigned int` and
precedes the three output pointers.

```cpp
// input and keys point to int arrays. lengths and runs point to unsigned
// arrays with space for size entries and one entry, respectively.
size_t bytes = 0;
void* scratch = nullptr;
auto status = rocprim::run_length_encode(nullptr, bytes, input, size,
                                         keys, lengths, runs);
if (status == hipSuccess)
    status = hipMalloc(&scratch, bytes);
if (status == hipSuccess)
    status = rocprim::run_length_encode(scratch, bytes, input, size,
                                        keys, lengths, runs, stream);
```

Input and output keys must have the same type, either `int` or `unsigned`.
The lengths and total can independently use signed or unsigned 32-bit or
64-bit integers. Supply naturally aligned, disjoint device ranges. Both
output arrays need room for every run. Allocate `size` elements each if
the number of runs is unknown. The GPU leaves the unused tail untouched.
For zero input, it writes zero to the run count. The key and length
arrays may then be null.

The GPU marks each run start and scans those markers in place. Each
start writes its key and a temporary input offset to the corresponding
length slot. Each run end replaces that offset with the final length.
The workspace uses one 32-bit rank per input key plus the scan workspace.
The scan count limit and capture rules above apply. Graph replay reads
the current input and recomputes the number of runs without a host wait.

[The run-length tests](../tests/run_length.cpp) compare against sequential
CPU encoding. They check long runs, alternating keys, empty inputs and
replay with compact output buffers across scan boundaries.

## Remove consecutive duplicates

Use `rocprim::unique` to obtain only the run keys and their total count.
For example, `[7, 7, -1, 7, 7, 7]` becomes `[7, -1, 7]`. The output
preserves input order, including repeated keys from separate runs. Include
`<rocprim/device/device_select.hpp>` or `<rocprim/rocprim.hpp>`.

```cpp
// input and output are separate device int arrays. total points to a
// device size_t. Supply room for size output keys in the worst case.
size_t bytes = 0;
void* scratch = nullptr;
auto status = rocprim::unique(nullptr, bytes, input, output, total, size);
if (status == hipSuccess)
    status = hipMalloc(&scratch, bytes);
if (status == hipSuccess)
    status = rocprim::unique(scratch, bytes, input, output, total, size,
                             rocprim::equal_to<int>{}, stream);
```

The size argument has type `size_t` and follows the count pointer.
The same integer key types, count widths, storage limits and stream
rules apply as for run-length encoding. The equality operator defaults
to `rocprim::equal_to<Key>`. Explicit `rocprim::equal_to<>` is also
supported. Each run start writes its key to the output position given
by the scan. This operation skips the length calculation and needs no
length array. [The tests](../tests/run_length.cpp) compare against
`std::unique_copy` and replay both operations with shared scratch.

## Stable radix sorting

`rocprim::radix_sort_keys` sorts 32-bit `int`, `unsigned` or `float` keys in
ascending order. `rocprim::radix_sort_pairs` moves each associated
32-bit `int`, `unsigned` or `float` value with its key. For descending order,
use `rocprim::radix_sort_keys_desc` or `rocprim::radix_sort_pairs_desc`
with the same arguments. Equal keys retain their original relative order
in either direction. Include
`<rocprim/device/device_radix_sort.hpp>` or `<rocprim/rocprim.hpp>`.

For example, the keys `[5, -2, 5, 1]` and values `[0, 1, 2, 3]` produce
`[-2, 1, 5, 5]` and `[1, 3, 0, 2]`. The two values associated with 5
stay in order.

```cpp
// keys and sorted_keys point to int arrays. values and sorted_values
// point to float arrays. Each array has count elements.
size_t bytes = 0;
void* scratch = nullptr;
auto status = rocprim::radix_sort_pairs(nullptr, bytes, keys, sorted_keys,
                                        values, sorted_values, count);
if (status == hipSuccess)
    status = hipMalloc(&scratch, bytes);
if (status == hipSuccess)
    status = rocprim::radix_sort_pairs(scratch, bytes, keys, sorted_keys,
                                       values, sorted_values, count, 0, 32, stream);
```

For keys alone, omit both value pointers and query the workspace with
`rocprim::radix_sort_keys`. Use disjoint four-byte-aligned device ranges
for all arrays and scratch. The inputs remain unchanged. The supported
overloads use plain pointers and the default configuration.

For integer keys, `begin_bit` is inclusive and `end_bit` is exclusive. Choose
`0 <= begin_bit < end_bit <= 32`. Bits are numbered from the least
significant bit. Signed keys are compared as if their sign bit were
flipped before selecting the bit range. For instance, sorting
`[9, 1, 4, 0]` by bits `[0, 3)` gives `[0, 9, 1, 4]`. The keys 9 and 1
share the same low three bits, so 9 stays first.

For FP32 keys, use the full bit range `[0, 32)`. Partial float ranges
return `hipErrorInvalidValue`. The sort compares negative and positive
infinities in numeric order. Positive and negative zeros compare equal,
so their original sign bits and relative order survive. For example,
descending order turns `[-0.0, 2.0, +0.0, -1.0]` into
`[2.0, -0.0, +0.0, -1.0]`. The GPU compares transformed integer bits,
preserving subnormals. NaNs follow the transformed bit order. There is
no separate NaN placement option.

Each pass partitions by one bit. The GPU scans flags marking the first
bucket, then scatters both buckets in order. Full-width sorting takes
32 passes for two or more elements. Scratch holds one rank per item
and the scan workspace. Multiple passes also require one temporary key
array and, for pairs, one temporary value array. Passes alternate between
scratch and output so the last pass always writes the supplied destination.
The scan count limit, device storage-buffer limits and capture rules apply.

[The radix tests](../tests/radix.cpp) compare against `std::stable_sort`
using original positions as payloads. They cover both directions, signed
extrema, duplicate keys, partial integer ranges, FP32 signed zeros and
infinities, and graph replay on 65,537 items.

## Inclusive and exclusive scans by key

`rocprim::inclusive_scan_by_key` and `rocprim::exclusive_scan_by_key`
restart their running sum whenever adjacent keys differ. For keys
`[3, 3, 1, 3, 3]` and values `[2, 4, 8, 1, 5]`, the inclusive result is
`[2, 6, 8, 1, 6]`. An exclusive scan with initial value 10 produces
`[10, 12, 10, 10, 11]`. A later run of key 3 starts a fresh sum.

Include `<rocprim/device/device_scan_by_key.hpp>` or
`<rocprim/rocprim.hpp>`. Keys are 32-bit `int` or `unsigned`. Values,
outputs and accumulators use matching `float`, `int` or `unsigned` types.
The supported operators are `rocprim::plus` and `rocprim::equal_to`,
with explicit element types or empty template arguments.

```cpp
// keys is an unsigned device array. input and output hold FP32 values.
size_t bytes = 0;
void* scratch = nullptr;
auto status = rocprim::exclusive_scan_by_key(nullptr, bytes, keys, input,
                                            output, 10.0f, count);
if (status == hipSuccess)
    status = hipMalloc(&scratch, bytes);
if (status == hipSuccess)
    status = rocprim::exclusive_scan_by_key(scratch, bytes, keys, input, output,
                                            10.0f, count, rocprim::plus<float>{},
                                            rocprim::equal_to<unsigned>{}, stream);
```

For an inclusive scan omit the initial value. Input and output values
may share the same pointer. Partial overlap is rejected. Keep the output
disjoint from the keys and reserve a separate scratch range. The ordinary
scan size limits and capture rules apply. Integer addition wraps modulo
2³². Floating-point sums may differ from a sequential fold due to rounding.

Each workgroup scans up to 128 elements in shared memory. It records the
first new segment position and the last segment sum. A recursive scan of
these summaries supplies the carry from preceding groups. Only lanes
before the first new segment receive that carry. This uses two 32-bit
scratch words per workgroup at each level and no host readback.

[The scan-by-key tests](../tests/scan_key.cpp) check inclusive and exclusive
scans against CPU sums and replay a graph with changing segment
boundaries, from one segment per item to one segment for the entire array.

## Sum adjacent values by key

`rocprim::reduce_by_key` returns one key and one sum for each consecutive
run, in input order. With keys `[3, 3, 1, 3, 3]` and values
`[2, 4, 8, 1, 5]`, the outputs are keys `[3, 1, 3]`, sums `[6, 8, 6]`
and a device count of 3. To obtain one sum per distinct key regardless
of input order, first use `rocprim::radix_sort_pairs` to group equal keys.

Include `<rocprim/device/device_reduce_by_key.hpp>` or
`<rocprim/rocprim.hpp>`. The input size comes before all output pointers.

```cpp
// Keys are unsigned, values are float and total points to a device size_t.
size_t bytes = 0;
void* scratch = nullptr;
auto status = rocprim::reduce_by_key(nullptr, bytes, keys, values, count,
                                     out_keys, sums, total);
if (status == hipSuccess)
    status = hipMalloc(&scratch, bytes);
if (status == hipSuccess)
    status = rocprim::reduce_by_key(scratch, bytes, keys, values, count,
                                    out_keys, sums, total, rocprim::plus<float>{},
                                    rocprim::equal_to<unsigned>{}, stream);
```

The supported key types, value types, equality and addition operators
match scan by key. The run count may be a signed or unsigned 32-bit or
64-bit integer. Supply separate, naturally aligned output ranges, each
with room for every run. Allocate one key and one sum per input if the
number of runs is unknown. The output tails remain untouched. For an
empty input, the count is set to zero and both input and both output
arrays may be null. Scratch and the count pointer must remain valid.

An inclusive scan by key puts each sum at the end of its run. A second
scan assigns output positions to the run ends. The GPU then writes
the corresponding keys and sums and the final run count. Scratch holds
two 32-bit arrays of input length plus the larger of the two scan
workspaces. Both scans reuse that workspace on the same stream. The
usual scan limits and capture rules apply.

[The reduce-by-key tests](../tests/reduce_key.cpp) compare against CPU
folds and replay captured work with changing inputs, including one run
spanning 65,537 values.
