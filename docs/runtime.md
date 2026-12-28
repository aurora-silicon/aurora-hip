# Runtime architecture

## Memory

The runtime owns one Vulkan device. Each allocation owns one storage
buffer backed by a persistent, host-visible, host-coherent mapping. Its
host address is the handle passed to kernel wrappers. The launch code
looks up the requested range, binds a descriptor for each buffer and
packs 32-bit scalars into push constants. Interior kernel pointers must
align to their element type, two bytes for half, four for float and int,
eight for two-component vectors and sixteen for four-component vectors.
Version 3 and later modules bind an aligned descriptor and pass the residual
element offset in push constants, one word per pointer after the scalar arguments.
Earlier modules require the descriptor alignment of the device. A binding cannot
exceed the device's maximum storage buffer range. The BLAS wrappers
represent subviews using scalar offsets.

For host staging, `hipHostMalloc` returns coherent mapped Vulkan storage.
Use `hipHostGetDevicePointer` to obtain its device alias and `hipHostFree`
to release it. Queueing a copy between a mapped host block and a device
allocation can use a Vulkan transfer. Wait for completion before the CPU
touches either region. No OS-level memory locking guarantee is made.
`hipPointerGetAttributes` distinguishes device, host, managed and
unregistered pointers.

Use `hipPointerGetAttribute` or the batched `hipDrvPointerGetAttributes`
for [driver queries](../tests/memory_info.cpp) on live allocations.
Interior addresses share their allocation's range and ID. The pointer
aliases include the offset. The driver interface reports managed mappings
as host memory with the managed flag set, matching the tested AMD SDK.

| Attribute suffix | Output |
| --- | --- |
| `MEMORY_TYPE` | `hipMemoryType` |
| `DEVICE_POINTER`, `HOST_POINTER`, `RANGE_START_ADDR` | pointer |
| `BUFFER_ID`, `RANGE_SIZE` | `unsigned` |
| `DEVICE_ORDINAL` | `int` |
| `IS_MANAGED`, `MAPPED`, `SYNC_MEMOPS` | `bool` |

The driver range size rejects allocations larger than UINT32_MAX.
Use `hipMemGetAddressRange` for a full `size_t` result. A device-only
allocation has no host alias in this API. Unsupported attributes fail
before any output in the batch is written.

Use `hipMallocManaged` with `hipMemAttachGlobal` for direct CPU access.
Synchronize the stream before reading or rewriting its results. Managed
memory here uses coherent shared storage with no page migration.
`hipMallocPitch` rounds rows up to a multiple of 128 bytes.
`hipMemcpy2D` and `hipMemset2D` validate the complete region before
touching the first row. Widths and pitches are byte counts. The caller
owns the validity and size of ordinary host memory.

The typed fills `hipMemsetD8`, `hipMemsetD16`, `hipMemsetD32` and
their pitched `hipMemsetD2D8`, `hipMemsetD2D16`, `hipMemsetD2D32`
variants count elements. Pitches always count bytes. Each row must
start on an element boundary. The corresponding `Async` forms support
graph capture for four-byte-aligned addresses, byte widths and pitches.
They replicate the element across a 32-bit Vulkan fill word. Short or
unaligned transfers outside capture use the synchronized CPU path.

### Managed placement and access hints

Aurora keeps managed buffers mapped on CPU and GPU throughout their
lifetime. `hipMemAdvise` tracks read-mostly, preferred-location and
accessed-by hints. `hipMemPrefetchAsync` records the requested destination
without a transfer or a queue wait. Continue to synchronize before host
access. Device zero and `hipCpuDeviceId` are the two destinations. The
`_v2` entry points take `hipMemLocation` and prefetch requires zero flags.
Coarse-grain policy changes and stream-specific attachment are unsupported.
Prefetch during capture invalidates the capture.

Use `hipMemPrefetchBatchAsync` with zero flags and an explicit stream for
portable batched requests. Each location index starts a run of ranges.
For example, start indices `{0, 2}` with three ranges send the first two
to the first location and the last to the second. Indices must start at
zero and increase. Invalid batches leave all placement records unchanged.

`hipMemRangeGetAttribute` and `hipMemRangeGetAttributes` query nonempty
subranges of one live managed allocation. A hint affects every CPU page
touched by the requested bytes. A mixed preferred location or prefetch
destination returns `hipInvalidDeviceId`. Read-mostly requires all pages.
Accessed-by reports the intersection across pages and fills unused
integer slots with `hipInvalidDeviceId`. Coherency is fine-grained.
The runtime stores only boundaries where hints change and merges adjacent
identical records. The [range test](../tests/test_advice.py) compares
overlapping changes against a dense page table. The
[HIP client](../tests/managed.hip) also verifies a kernel between prefetch
requests and checks results through the mapped pointer.

## Stream-ordered device memory

Use `hipMallocAsync(&p, bytes, stream)` before the first use of `p` and
`hipFreeAsync(p, stream)` after the last one. On another stream, use events
to order both the first use and the final free. The [two-stream client](../tests/async_alloc.hip)
sends a buffer to a consumer and waits for the consumer's copy before
freeing the source. No CPU wait is required between those operations.
The [concurrent pool client](../tests/pool_threads.cpp) uses four host threads
with independent streams. They alternate between the default pool and four
private pools and trim idle blocks. On Aurora they destroy their own pools before waiting
for the final copies. The native AMD test waits before pool destruction.
The client checks every copied byte.

Aurora allocates coherent Vulkan storage on the host and returns the
pointer immediately. Free removes the pointer from the live allocation
table and transfers ownership to the stream's queue marker. Storage can
be reused once the corresponding fence retires. Reusing an exact-size
block assigns a fresh allocation ID, so a captured graph that used the
old allocation fails with `hipErrorInvalidDevicePointer`.

`hipDeviceGetDefaultMemPool` returns the permanent default pool.
`hipDeviceGetMemPool` returns the pool currently used by `hipMallocAsync`.
Use `hipDeviceSetMemPool` to change that selection for all threads.
`hipMallocFromPoolAsync` and the four-argument `hipMallocAsync` accept a
specific pool without changing that selection. `hipDeviceAttributeMemoryPoolsSupported`
and `memoryPoolsSupported` report stream-ordered allocator support.

To isolate an allocation budget, create a device-zero pool. Check the
return codes in production code as in the [pool client](../tests/pools.cpp).

```cpp
hipMemPoolProps props{};
props.allocType = hipMemAllocationTypePinned;
props.location = {hipMemLocationTypeDevice, 0};
props.handleTypes = hipMemHandleTypeNone;
props.maxSize = 16u << 20;
hipMemPool_t pool{};
hipMemPoolCreate(&pool, &props);
float* scratch{};
hipMallocFromPoolAsync(&scratch, 4096 * sizeof(float), pool, stream);
// Enqueue work using scratch on this stream.
hipFreeAsync(scratch, stream);
hipMemPoolDestroy(pool);
```

`maxSize` limits Vulkan reservation bytes, including allocation padding.
Zero leaves the pool uncapped. If necessary, Aurora releases idle blocks
from that pool to satisfy the limit. Each pool has its own cache and
counters. `hipMemPoolGetAccess` reports read/write access for device zero,
the only supported location. `hipMemPoolSetAccess` accepts the same grant.

Destroying a custom pool immediately invalidates the handle and drops idle
blocks. Destroying the current pool also restores the default selection.
Outstanding allocations keep their storage through their final free.
`HIP_POINTER_ATTRIBUTE_MEMPOOL_HANDLE` reports the originating handle,
including for interior pointers, or null for ordinary allocations.
A handle returned after pool destruction cannot be used for new allocations.

Use `uint64_t` storage for these pool attributes.

| Attribute after `hipMemPoolAttr` | Meaning |
| --- | --- |
| `UsedMemCurrent` | Requested bytes, including frees awaiting retirement |
| `ReservedMemCurrent` | Rounded Vulkan bytes, including idle blocks |
| `UsedMemHigh`, `ReservedMemHigh` | Peak counters since reset. Write zero to reset to current usage. |
| `ReleaseThreshold` | Target reserved bytes after stream, event or device synchronization. Defaults to zero. |

`hipMemPoolTrimTo(pool, minimum)` releases idle blocks without crossing
the specified floor. Synchronization can release a whole block even if
this drops below the release threshold. Memory pressure can also evict
idle blocks. Reuse-policy switches and IPC are unavailable.
Allocating or freeing asynchronously during graph capture invalidates
capture. Allocate before capture and keep the allocation live through
the final replay.

## Execution

Kernel launches return after queueing work. All streams submit to one
ordered Vulkan compute queue. They provide ordering, with no promise
of concurrent execution. A stream tracks its last submission and the
default stream's dependencies. Events capture a submission sequence
number. Re-recording an event leaves prior waits intact. Timed events
use GPU query pools when the selected queue exposes valid timestamp
bits. Measure durations shorter than one wrap of the hardware counter.
`hipEventDisableTiming` avoids timestamp work.

Each pending GPU submission retains its command pool, descriptor pool,
pipeline or query objects and fence. A 16-entry cache keys compute
pipelines on shader words, block dimensions and parameter layout.
At 32 pending submissions the runtime waits for the oldest fence to
bound resource use. Event and stream queries poll the relevant fences.
Synchronous copies and frees wait for pending work. Aligned
device-to-device asynchronous copies and fills use transfer commands.
Pageable host transfers and unaligned operations complete synchronously.

`hipMemcpy2DAsync` and `hipMemset2DAsync` use byte pitches. Aligned
device rectangles submit as a single queue operation and can be captured
in a graph. Contiguous rows collapse into one region. Padded copies group
up to 64 row regions per Vulkan copy command. Source and destination
rectangles should have disjoint memory ranges. Pageable storage and
misaligned rows use the synchronous path and invalidate active capture.
The [pitched test](../tests/pitched.cpp) checks three replays with changing
source data, row guards, truncated allocations and unaligned host reads.

### Host functions and stream callbacks

Use `hipLaunchHostFunc(stream, fn, data)` to run `fn(data)` after preceding
GPU writes become visible. Later commands observe writes made by the
function. `hipStreamAddCallback(stream, fn, data, 0)` also supplies the
originating stream and the queue completion status. Keep user data alive
until completion. Callbacks must return promptly, must not throw and must
not call HIP. Recursive calls that need the device lock return
`hipErrorNotPermitted`.

A worker starts on the first host operation. It waits for prior work on
the physical queue, executes the function and submits commands queued
behind it. All logical streams share that queue, so a long callback can
delay other streams. Stream and event queries include pending host work.
Direct submission resumes once the worker has submitted the backlog.

Stream capture records `hipLaunchHostFunc` as a host node. The older
`hipStreamAddCallback` invalidates capture. To create a host node directly,
use `hipGraphAddHostNode` with `hipHostNodeParams` or the `host` member of
`hipGraphNodeParams`. Read and replace parameters with
`hipGraphHostNodeGetParams`, `hipGraphHostNodeSetParams` and
`hipGraphExecHostNodeSetParams`. Each queued launch retains its function
and user pointer. The [host node test](../tests/host_nodes.hip) checks
stream ordering, graph updates and 96 alternating host and GPU operations.
The [threaded C API test](../tests/test_callback_threads.py) checks fills,
host edits, device copies and completion notifications from eight threads.

The [receiver example](../examples/receiver.hip) captures a reduction of
4,099 complex samples to 65 peak powers. A host function selects the
median power in mapped storage and writes a gain for the following kernel.
Taking the median limits the effect of a few large impulses. The callback
uses the mapped pointer directly and makes no HIP calls. The inputs change
on every replay, including a silent frame that requires a finite gain.

## Runtime compilation

See [the module test](../tests/rtc.cpp). Use `hiprtcCreateProgram`,
`hiprtcCompileProgram` and `hiprtcGetCode` to generate a NUL-terminated
Aurora image. Put the installed tools on PATH or set
`AURORA_HIPRTC_COMPILER` to the absolute path of
[hiprtc-compile](../tools/hiprtc-compile). The helper reads source from
standard input. Compiler diagnostics are available through the program
log API. The default language is C++17. Both `-std=c++17` and
`--std=c++17` are accepted. Pass joined `-DNAME=value` and `-UNAME`
options to specialize a kernel. Provide parallel arrays of header contents
and relative names to `hiprtcCreateProgram`. The program copies the strings
and permits nested includes. Duplicate names and dot components are invalid.

Source directives, virtual headers or macro flags invoke the host `c++` preprocessor with
`__HIPCC_RTC__` defined and standard include paths disabled. Supply every
required header. Treat source and options as trusted input, as for any
compiler. See [the specialization test](../tests/rtc_headers.cpp).

For an explicit template specialization, register the expression before
compiling and retrieve the generated name afterwards. For example, with
a program containing a `template<class T, int N>` kernel named `plus_n`,
check each call for success in this sequence.

```cpp
const char* expression = "plus_n<float, 7>";
const char* symbol = nullptr;
hiprtcAddNameExpression(program, expression);
hiprtcCompileProgram(program, 0, nullptr);
hiprtcGetLoweredName(program, expression, &symbol);
```

Pass the returned symbol to `hipModuleGetFunction` after loading the image.
The program owns this string. Copy it before recompiling or destroying
the program. Lookup requires the exact registered spelling. Plain kernel
names and explicit [template arguments](frontend.md) are supported,
optionally prefixed by `&` and global scope `::`. Fixed-width template
arguments such as `std::int32_t` resolve to the same symbols as their
canonical types. Namespace-qualified kernel names,
variables, overload resolution and arbitrary C++ expressions are outside
the supported subset. The [name lookup client](../tests/rtc_names.cpp)
runs on both the Aurora and AMD implementations.

Load an image with `hipModuleLoadData`, look up a kernel by source name,
and pass an array of addresses of argument values to
`hipModuleLaunchKernel`. Alternatively, pass null for the argument array
and supply an `extra` list containing `HIP_LAUNCH_PARAM_BUFFER_POINTER`
and the buffer address, `HIP_LAUNCH_PARAM_BUFFER_SIZE` and a pointer to
a `size_t`, then `HIP_LAUNCH_PARAM_END`. The two pairs may be reversed.
Pack fields in declaration order with the native alignment of a pointer
or 32-bit scalar, as in a C struct. The runtime copies values at launch.

Use `hipModuleGetFunctionCount` to count entry points and
`hipModuleEnumerateFunctions` to copy up to the requested number
of handles to a caller-owned array. Aurora iterates in symbol-name order
and leaves unused slots untouched. Match functions by name when sharing
code across SDKs. The [library client](../tests/rtc_library.cpp)
enumerates the module obtained from a HIPRTC library and launches
the selected function using a packed argument buffer.

`hipFuncGetAttribute`
reports the device thread limit, static and available dynamic shared bytes,
and zero user constant bytes. Register counts and vendor binary details
are unavailable.

`hipModuleLoad` reads a text bundle produced by redirecting the helper's
standard output. Use only trusted compiler output. Module unloading
invalidates its function handles while already submitted work retains
its Vulkan resources.

### Looking up compiled host kernels

For a translated host kernel, pass its address to `hipFuncGetAttributes`
to query the thread limit, static shared bytes and available dynamic
shared bytes. Fields for vendor versions, registers, cache mode and
compiler resource usage are zero placeholders. Use `hipGetFuncBySymbol`
to obtain a `hipFunction_t` for individual attribute queries or
`hipModuleLaunchKernel`. Both argument arrays and packed buffers work.
`hipKernelNameRefByPtr` takes a host address and stream. `hipKernelNameRef`
takes a function handle. The returned name belongs to the loaded code.
See the [symbol client](../tests/symbol.hip) for a packed launch recorded
into a graph.

### Loading a kernel library

`hipLibraryLoadData` accepts an Aurora image, including HIPRTC output.
`hipLibraryLoadFromFile` reads the same format from disk. Pass null
option arrays and zero counts. Nonempty JIT and library options return
`hipErrorNotSupported`. This restriction also applies to `hipModuleLoadDataEx`.

Count entries with `hipLibraryGetKernelCount`, enumerate them with
`hipLibraryEnumerateKernels` or use `hipLibraryGetKernel` to find one by
name. Use `hipKernelGetName`, `hipKernelGetLibrary`, `hipKernelGetAttribute`
and `hipKernelGetParamInfo` to inspect a kernel. Parameter indices start
at zero. The offset and size in bytes match the packed launch layout.
The [library client](../tests/rtc_library.cpp) assembles a buffer from
these offsets and compares its output with a direct `hipLaunchKernel`
call using the kernel handle.

`hipLibraryGetModule` and `hipKernelGetFunction` return borrowed handles.
Release the library with `hipLibraryUnload`. Calling `hipModuleUnload`
on its module returns `hipErrorNotPermitted`. Unloading invalidates all
borrowed handles and names. Captured operations retain their own shader
and argument data, so replay can continue with live device allocations.

## Shared memory

Static workgroup array sizes are counted by the translator. A kernel may
also declare one `extern __shared__` array of 32-bit elements. Supply a
positive byte count divisible by four as the third launch configuration
field. The runtime checks the sum of static and dynamic sizes against
the device limit. The dynamic length in words is Vulkan specialization
constant 3 and forms part of the pipeline cache key. Applications must
still size the array for their own indexing pattern.

Aurora image version 2 includes the static byte count and a dynamic
shared array flag for each function. The loader still reads version 1
images, which lack this metadata.

## Configured and timed launches

`hipLaunchKernelEx` converts arguments to a translated kernel's declared
types. `hipLaunchKernelExC` takes an array of argument addresses.
Both use `hipLaunchConfig_t`. For function handles, `hipDrvLaunchKernelEx`
accepts `HIP_LAUNCH_CONFIG` and supports the same packed buffers as
`hipModuleLaunchKernel`. Use grid dimensions in blocks. Ignore entries,
priority hints, disabled cooperative mode and a 1 × 1 × 1 cluster are
accepted. Other launch attributes return `hipErrorNotSupported`.

Include `<hip/hip_ext.h>` for `hipExtLaunchKernelGGL` and
`hipExtModuleLaunchKernel`. The latter takes global sizes in **threads**.
Each size must divide evenly by its corresponding local size. The runtime
rejects partial blocks to prevent out-of-range invocations. The GGL and
`hipExtLaunchKernel` interfaces take grid sizes in blocks. A supplied
start or stop event records a queue marker immediately before or after
the dispatch. These event-bearing launches run outside capture. The
`hipExtAnyOrderLaunch` hint preserves the queue's normal ordering.
See the [configured launch client](../tests/launch_config.hip).

## Capturing work for replay

See [the graph test](../tests/graph.hip) for a fill, device copy and
kernel launch captured on one named stream and replayed on another.
Begin global capture on one thread. Record kernel launches, aligned
asynchronous copies between runtime allocations, aligned asynchronous
fills and external event nodes. End capture on the same stream and thread. Use
`hipGraphInstantiate` to create a replayable executable. Destroying the
graph does not invalidate the executable.

Use `hipGraphDebugDotPrint(graph, "run.dot", 0)` to inspect the graph before
instantiation. Each DOT cluster represents a distinct snapshot. Reused
children point to the same numbered cluster by label. This call takes a
snapshot without launching work and releases the runtime lock before file I/O.
The [export test](../tests/graph_dot.hip) combines a fill, kernel and nested copy.

The kernel, memcpy and memset parameter flags add launch dimensions and
dynamic shared bytes, copy extent and direction, or fill geometry and value.
Kernel names and launch details are available for registered kernels.
The event flag includes event IDs. The handles flag adds top-level node IDs
and kernel function pointers. Verbose enables all fields, so keep verbose
output private. Flags for unavailable node types and attributes have no
effect. Unknown bits return `hipErrorInvalidValue` and file errors return
`hipErrorOperatingSystem`.

`hipGraphInstantiateWithParams` reports the instantiation result and accepts
`hipGraphInstantiateFlagUpload` on a chosen stream. The flags-only form
uses the default stream. Query the selected flags with
`hipGraphExecGetFlags`. Other nonzero flags are unsupported.
On coherent Vulkan memory the graph commands and buffers are already
resident. [Upload](../tests/graph_upload.cpp) validates the stream, events
and allocation generations without executing the graph or inserting a
queue wait. Shader pipelines can still be compiled at first launch.
Launch repeats these checks in case a resource was freed after upload.

Use `hipStreamGetCaptureInfo` to query capture status and the active
capture ID. `hipStreamGetCaptureInfo_v2` also exposes the graph under
construction and the immediate dependencies of the next recorded command.
Copy the returned node IDs before changing the capture. The runtime owns
the array. Its graph handle and surviving node IDs stay valid after a
successful end. Explicit graph additions do not change the stream's
dependencies by themselves. Use `hipStreamUpdateCaptureDependencies`
with `hipStreamAddCaptureDependencies` to join another branch or
`hipStreamSetCaptureDependencies` to replace the entire set. Setting
the count to zero with the latter starts an independent branch.

Use `hipStreamBeginCaptureToGraph` with an existing graph and its node
IDs to append to a selected point. Pass null for the edge data. Aurora
restores the original graph if that capture is invalidated. Destroying
the active graph or removing its nodes during capture invalidates it.
Clones and executables created from a prefix retain that snapshot.
The [live capture test](../tests/capture_info.cpp) joins two memory fills,
appends a second capture and checks rollback and snapshot isolation.

`hipGraphGetNodes`, `hipGraphGetRootNodes` and `hipGraphGetEdges`
describe the topology during or after capture. The node
queries expose immediate dependencies, dependents and the operation type
(kernel, copy, fill, external wait or external record). Pass null output arrays to size these queries.
`hipGraphClone` shares immutable commands and assigns fresh node handles.
`hipGraphNodeFindInClone` maps nodes from the direct parent.

`hipGraphInstantiateWithFlags` accepts zero flags. Use
`hipGraphNodeSetEnabled` and `hipGraphNodeGetEnabled` with nodes from
the live graph that created that executable. Controls apply to subsequent
replays of that instance. Destroying the source retires its node handles
while preserving existing executable state. Disabled operations still
require valid allocations. See the [topology test](../tests/graph_nodes.hip).

Use `hipGraphExecUpdate` to replace an executable's recorded commands
and allocations from another capture. The command count and operation
type at each index must match. A failed replacement preserves the old
executable. Successful replacement keeps the original graph's node handles
for enable controls, including their previous state. Already submitted
work is unaffected. See the [update test](../tests/graph_update.hip).

The implementation records an ordered list and submits each operation
on replay. It saves shader words and scalar arguments, so a later host
variable change has no effect. Replay reads current buffer contents.
Keep all captured allocations alive. Before submitting the first command
the runtime checks every allocation generation, including when an address
has been reused. Kernel execution errors can still occur after submission.

Use `hipEventRecordWithFlags` with `hipEventRecordExternal` or
`hipStreamWaitEvent` with `hipEventWaitExternal` for markers that run on
every replay. Explicit graphs use `hipGraphAddEventRecordNode` and
`hipGraphAddEventWaitNode`. Both support GetEvent and SetEvent, including
executable-specific replacements. Events must remain live. Replay checks
all event handles, including nested graphs, before submitting any work.
See the [producer and consumer test](../tests/graph_events.cpp).

Only one capture can be active per process. Stream synchronization,
internal event recording or waiting, pageable copies, replay inside capture and work on a second
stream are unsupported during capture. After invalidation, call
`hipStreamEndCapture` to clear the state. It returns
`hipErrorStreamCaptureInvalidated` and no graph.


## Optional binary16 support

The runtime enables 16-bit storage in storage buffers and native half
arithmetic only when the selected device exposes both Vulkan features.
It accepts core Vulkan 1.2 arithmetic or the corresponding extension on
Vulkan 1.1. Inspect `hipDeviceProp_t::hasHalf` or call `auroraHasHalf()`
before choosing a half kernel. The environment variable
`AURORA_HIP_DISABLE_FP16` forces the capability off at initialization for
testing. Unsupported kernels return `hipErrorNotSupported` at launch.
Other kernels from the same module can run normally.

Version 4 module rows add a bit mask and a feature requirement flag.
Bit zero describes the first pointer parameter, skipping scalar arguments.
A set bit means the descriptor prefix is counted in binary16 elements.
The requirement flag also covers kernels that use half arithmetic only in
local temporaries. The module loader continues to accept versions 1–3.

## Device queries

`hipDeviceGetUuid` and the `uuid` member of `hipDeviceProp_t` return the
same 16 bytes from Vulkan's physical device ID. Compare the bytes directly
when matching APIs. The two older property query symbols still write
only their respective prefixes, before the UUID and before pool support.
The current device attribute numbers match the tested AMD SDK. The legacy
attribute entry point translates the old shared-memory, unified-addressing,
warp-size and pool numbers for existing binaries.
The Linux implementation of `hipDeviceGetLuid` returns
`hipErrorNotSupported` without modifying either output.

`hipDeviceGetAttribute` reports workgroup limits, dispatch counts, shared
memory, subgroup width and the implemented memory capabilities. The warp
size is the Vulkan device's reported default subgroup size. It does not
guarantee that a workgroup or partial subgroup contains that many active
threads. `hipDeviceTotalMem` and `totalGlobalMem` sum the distinct memory
heaps with a coherent host-visible type, counting each heap once. These
are heap capacities. The OS, driver and other applications also consume
memory, and a single allocation or binding can have a smaller limit.

`hipMemGetInfo(&available, &total)` reports bytes without synchronizing.
The total uses the same heaps as `hipDeviceTotalMem`. When the driver
advertises `VK_EXT_memory_budget`, Aurora queries the current per-heap
budget and usage. It caps each budget at heap capacity and charges at
least the rounded Vulkan sizes of live, pending and cached buffers.
Without the extension, available capacity subtracts just those reservations.
This estimate can be optimistic under system memory pressure. Set
`AURORA_HIP_DISABLE_MEMORY_BUDGET=1` before initialization to test the
fallback. The CUDA adapter exposes the same query as `cudaMemGetInfo`.

## Subgroup requirements

Version 5 adds the required Vulkan subgroup operations and minimum native
subgroup width after the binary16 fields. The runtime compares these
requirements with the selected device's compute-stage support on every
launch, before pipeline creation or graph capture. Use
`hipDeviceProp_t::hasShuffle` to select portable kernels. Set
`AURORA_HIP_DISABLE_SHUFFLE` before initialization to exercise the
unsupported path without disabling unrelated kernels in the same image.
Vote and ballot have independent `hasVote` and `hasBallot` properties
and `AURORA_HIP_DISABLE_VOTE` and `AURORA_HIP_DISABLE_BALLOT` controls.
A HIP ballot represents at most 64 lanes. The runtime disables it on
wider subgroups.

Version 6 stores two more unsigned masks before the shader words, first
for two-component and then for four-component vector pointers. Each bit
counts a pointer binding, skipping scalar arguments. A binding cannot
appear in multiple width masks. A clear bit in all masks denotes four
bytes per element. The loader still accepts v1 through v5 images.
The [driver test](../tests/test_driver.py) runs the same scalar kernel
with both v5 and v6 metadata.

Version 7 adds a per-kernel maximum block size after the vector masks.
Zero means the device limit applies. The compiler emits v7 when any
kernel specifies `__launch_bounds__`, including mixed images containing
unbounded kernels. Images without bounds retain the v6 encoding.
`hipFuncGetAttribute` reports the smaller of the device and kernel limits.
Direct and module launches reject oversized three-dimensional blocks
before submission.

## Stream flags

Use `hipStreamCreateWithFlags` with `hipStreamNonBlocking` to omit the
default stream's implicit dependency from that stream's queries and waits.
Device-wide synchronization still waits for all outstanding commands.
The queue itself remains ordered and may complete unrelated work.

`hipDeviceGetStreamPriorityRange` reports zero for both endpoints.
`hipStreamCreateWithPriority` clamps all requested priorities to zero.
The stream attribute calls support only this priority. Use
`hipStreamGetDevice`, `hipStreamGetId` and `hipStreamGetPriority` to
inspect the device ordinal, stream identifier and effective priority.

## Driver-style memory operations

`hipDeviceptr_t` is a device address represented as `void*`.
`hipMemAllocPitch` accepts element sizes 4, 8 and 16 with a requested
width in bytes. `hipMemPtrGetInfo` returns the full allocation size,
including when given an interior address. `hipMemcpyHtoD`, `hipMemcpyDtoH`
and `hipMemcpyDtoD` and their `Async` variants share validation and
ordering with the corresponding explicit `hipMemcpyKind` calls. The
[driver-memory example](../tests/driver_memory.cpp) reorders rows in
a captured graph while checking the untouched bytes at each row end.

## Pitched volumes

`hipMalloc3D` allocates a volume with rows padded to 128 bytes.
Use `make_hipExtent` with a width in bytes, a row count and a plane count.
`hipMemcpy3D` and `hipMemcpy3DAsync` accept linear pitched pointers and
independent source and destination positions. X is measured in bytes.
The distance between planes is `pitch * ysize` even for a short subregion.
Set the logical row width in bytes when using `make_hipPitchedPtr`.
Array-backed endpoints return `hipErrorNotSupported`.

`hipMemset3D` and `hipMemset3DAsync` repeat a byte over the requested
region starting at the supplied pointer. All rows and planes must fit.
For pageable host memory the caller supplies a valid backing allocation.
Use disjoint regions for copies. Aligned asynchronous device transfers
share one submission across planes and support graph capture. Byte widths,
start addresses and strides in use must be multiples of four for this path.
The [volume test](../tests/volume_memory.cpp) checks different plane
strides, partial planes, nonzero offsets and replay after editing the
original copy parameters.

### Batched transfers

Use `hipMemcpyBatchAsync` for arrays of destination pointers, source
pointers and byte counts. Pass null attribute arrays with a zero count
for the portable default. For `hipMemcpy3DBatchAsync` set both operand
types to `hipMemcpyOperandTypePointer`. Width and row length count bytes.
Layer height counts rows. Zero row length or layer height selects the
corresponding extent. Use `hipMemcpySrcAccessOrderStream` for ordinary
stream ordering and zero for the batch flags.

Keep operations in one batch independent. A destination must not overlap
a source or another destination, including across entries. Multiple
copies may read the same source. Aurora validates descriptors and bounds
on tracked allocations before changing memory. An invalid element reports
its zero-based index through `failIdx` when provided. The caller remains
responsible for the bounds and lifetime of pageable pointers.

Outside capture, an aligned batch of device-accessible ranges uses one
Vulkan submission. Up to 64 consecutive regions sharing the same two
buffers fit in one copy command. During capture each nonempty transfer
becomes an editable memcpy node. A batch containing a pageable pointer,
misaligned transfer or source required during the API call finishes
synchronously and invalidates active capture.

Aurora accepts optional attribute groups whose start indices increase
from zero. Stream and any-order sources follow stream order. Location
and engine preferences are hints on the single queue. Array operands,
swaps and indirect pointers are unsupported. The [batch client](../tests/batch_copy.cpp)
checks partial-batch errors and replay. The [C ABI test](../tests/test_batch_regions.py)
varies pitches and plane heights independently and verifies padding.

### Driver copy descriptors

Use `hip_Memcpy2D` with `hipMemcpyParam2D`, `hipMemcpyParam2DAsync` or
`hipDrvMemcpy2DUnaligned`. For a volume, pass `HIP_MEMCPY3D` to
`hipDrvMemcpy3D` or `hipDrvMemcpy3DAsync`. Select `hipMemoryTypeHost`
and the host field or `hipMemoryTypeDevice` and the device field for
each endpoint. Array and unified memory tags are unsupported. Both LODs
must be zero. Use byte offsets for X and a row count for each slice
height. The height can be zero for a single plane beginning at Z zero.
The [driver copy test](../tests/driver_volume.cpp) checks padding and
partial transfers with different source and destination strides.

Use `hipCtxGetDevice` to query the device of the current context.
`hipCtxSynchronize` waits for all streams on that device. These legacy
calls are deprecated by AMD. The local AMD runtime returned
`hipErrorNotSupported` for context synchronization, so the driver graph
client falls back to `hipDeviceSynchronize` on that implementation.

Use `hipCtxGetCurrent` to obtain the runtime's single primary context for
`hipDrvGraphAddMemcpyNode` and `hipDrvGraphExecMemcpyNodeSetParams`.
There is no context switching. Graph copies use the alignment and
allocation rules below. The [driver graph test](../tests/driver_graph.cpp)
uses `hipDrvGraphMemcpyNodeSetParams` before instantiation, edits the
executable and reads back the original region with
`hipDrvGraphMemcpyNodeGetParams`. The getter reports normalized slice
heights and represents default device copies with two device pointers.

### Inspecting and editing embedded graphs

`hipGraphChildGraphNodeGetGraph` returns a borrowed graph owned by a
child node. Repeated queries return the same handle. Each child receives
an independent snapshot even if two nodes were built from the same
source graph. Destroying the source leaves the embedded graph intact.

Edits to an embedded graph propagate through its parents for future
instantiation. Earlier executables retain their original commands and
buffer references. Replacing or removing the child node, or destroying
its parent, retires borrowed graph and node handles at every nested level.
To keep a separate graph, clone it before retiring its owner. Direct
destruction and capture into borrowed graphs are unsupported. Avoid
editing an embedded graph while capturing into an ancestor.

The [nested graph test](../tests/child_view.cpp) edits a grandchild
fill, changes the live allocation set, then checks sibling isolation
and alternating replays after destroying the parent.

### Keeping a resource alive across replay

Create a user object with a positive initial count, a destructor and
`hipUserObjectNoDestructorSync`. Each `hipUserObjectRetain` adds host
references. `hipUserObjectRelease` drops only host references. A graph can
acquire its own references with `hipGraphRetainUserObject` and drop them
with `hipGraphReleaseUserObject`. Pass `hipGraphUserObjectMove` to transfer
existing host references into the graph. Move outside active capture.
A transfer into the graph being captured invalidates that capture because
rollback would otherwise lose the transferred references.

Clones, embedded graphs and executable snapshots keep their resources
alive independently. After the last owner releases a resource, a worker
waits for the last submission that used it, including the remainder of an
enclosing graph launch. It invokes the destructor once outside the runtime
lock. Keep callback data alive until that call and avoid HIP calls or
exceptions in the destructor. Stream synchronization alone does not
guarantee the callback has run. The [lifetime test](../tests/user_objects.cpp)
checks the final GPU write after immediate executable destruction.

## Building a graph explicitly

The [generic node test](../tests/generic_node.hip) builds a fill, kernel
and copy with `hipGraphAddNode`. Zero-initialize `hipGraphNodeParams`,
set its type and populate the matching union member. Kernel, memcpy,
memset, host, event record, event wait, child graph and empty nodes use the
same validation as the typed functions. Reserved fields and copy flags
must be zero. Use `hipGraphNodeSetParams` to change a graph or
`hipGraphExecNodeSetParams` for one executable. The type must match
the existing node. Child replacements must preserve topology.
The test also wraps the graph in a second graph with an empty node and
two events. For portability use `hipGraphAddEmptyNode` for the empty
node. The installed AMD SDK rejected its generic form on gfx1151.

Start with `hipGraphCreate(&graph, 0)`. Add independent roots with zero
dependencies, then pass an array of existing nodes to each dependent
operation. Dependencies must be unique and belong to the same graph.
Use `hipGraphAddDependencies` and `hipGraphRemoveDependencies` with
parallel arrays of source and destination nodes to change edges. Edits
can connect a newer node to an older one. The single queue executes
ready nodes in creation order. Node handles and enumeration order remain
stable. A cycle, duplicate edge or missing edge on removal rejects the
entire batch and preserves the previous roots and dependencies. Existing
executables and clones retain their original ordering. See [the reversed
chain and two-branch pipeline](../tests/explicit_graph.hip).

- `hipGraphAddEmptyNode` creates a dependency join.
- `hipGraphAddHostNode` schedules a function with a caller-owned data pointer.
- `hipGraphAddMemsetNode` accepts one-, two- and four-byte elements.
  Width counts elements and pitch counts bytes.
- `hipGraphAddMemcpyNode1D` and `hipGraphAddMemcpyNode` copy disjoint
  device regions. The latter uses the same positions and plane strides
  as `hipMemcpy3D`. Fills and copies require four-byte-aligned transfers.
- `hipGraphAddChildGraphNode` takes a snapshot of a graph, including
  captured kernels. Its original handle can then be destroyed.

`hipGraphDestroyNode` removes one node and its incident edges. It does
not add edges between its predecessors and successors. Surviving node
handles retain their identities in clone lookups and executable edits.
Existing executables still run the original commands, so keep their
buffers and events alive. See [node removal](../tests/graph_remove.cpp).

Appending nodes preserves earlier clones and executables. A node added
later cannot be used to control an earlier executable. Updating an
executable also checks dependency edges and the structure of child
graphs. All allocation generations, including those of child graphs,
are checked before submitting the first operation.

Direct kernel nodes use [registered wrapper addresses](frontend.md#launching-a-translated-kernel-by-address).
A [pitched graph client](../tests/graph_volume.cpp) fills a tall 2D
allocation and interprets the rows as seven planes for a 3D subregion
copy. It verifies all row padding and reuses the same executable for
three different inputs.

### Changing a node between launches

Use `hipGraphKernelNodeSetParams`, `hipGraphMemsetNodeSetParams`,
`hipGraphMemcpyNodeSetParams` or `hipGraphMemcpyNodeSetParams1D` to change
the graph used for future instantiations. The corresponding `hipGraphExec`
functions take an executable first and affect only its subsequent launches.
Pass the node from the live graph used to instantiate that executable.
The parameter rules match the add functions. Argument values are copied
during the call. Existing clones, other executables and submitted work keep
their previous parameters.

Updates preserve edges and enable flags. A failed update leaves the old
command intact. Replacing the last use of an allocation removes it from
that snapshot's preflight checks. Any remaining use, even in a nested
graph, still requires the original allocation to be live. See the
[parameter update client](../tests/graph_params.hip).

`hipGraphKernelNodeGetParams`, `hipGraphMemsetNodeGetParams` and
`hipGraphMemcpyNodeGetParams` read a graph node, including a captured
operation. The kernel argument array and its slots belong to the graph.
Treat them as read-only until the node changes or its graph is destroyed.
For edits, pass a new argument array. A module dispatch without a registered
host function and a captured volume fill with gaps between planes cannot
be represented by those parameter structures and return `hipErrorNotSupported`.

`hipGraphExecChildGraphNodeSetParams` replaces a nested snapshot when
the replacement has the same edges, node kinds and nested structure.
The replacement graph can close immediately after the call.
