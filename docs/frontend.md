# HIP kernel frontend

Run `python3 tools/hipvk.py input.hip output.cpp` with `glslc` on PATH.
Compile the generated C++17 file against `aurora_hip`. The CMake helper
`hip_source(output.cpp input.hip)` runs the translation during builds.

The standalone frontend recognizes a small source subset by scanning the translation
unit before C++ preprocessing. The [hipcc driver](driver.md#device-macros-and-included-kernels) can expand macros and headers first. The frontend emits a GLSL 450 compute shader for
each kernel, compiles it to Vulkan 1.1 SPIR-V and embeds the words in an
inline host wrapper. The wrapper takes grid, block, dynamic shared byte
count, stream and the original typed arguments, in that order.

## Supported source

Write kernels directly in the input file, before use, with an explicit
`__global__ void name(...)` definition. At least one buffer is required.
The following example uses a partial last block.

```cpp
__global__ void roots(const float* input, float* output, unsigned n) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) output[i] = sqrtf(fabsf(input[i]));
}

// In host code, with device allocations and a positive count.
roots<<<(n + 63) / 64, 64>>>(input, output, n);
```

- Parameters may be `float` or a [32-bit integer](#fixed-width-integers),
  by value or as pointers. Typed launches also accept
  [wide index scalars](#wide-index-spellings). Half and vector parameters must
  be pointers or arrays. Use `const float* p` or `float const* p` for a
  read-only buffer. Each pointer is a separate storage buffer in set
  zero, in pointer order. Push constants use four bytes per scalar in scalar order,
  followed by four bytes per pointer in pointer order. Observe the
  device's range, descriptor and push constant limits.
- Use `threadIdx`, `blockIdx`, `blockDim` and `gridDim` with `.x`, `.y` and
  `.z`. Workgroup dimensions use specialization IDs 0, 1 and 2.
- The body supports indexed loads and stores, local arithmetic, comparisons,
  ternaries, `if`, `else`, `for`, `while`, `do … while`, `break`, `continue`
  and `return`. Conditions can use comparisons, local `bool` variables,
  `true` and `false`. Compare integer results with zero when using them
  as conditions. Use unsigned indices. Scalar conversions accept
  `float(i)`, `(float)i` and `static_cast<float>(i)`.
- Declare static workgroup arrays at kernel scope with positive constant
  dimensions, for example `__shared__ float tile[8][8 + 1];`. Dynamic
  arrays such as `extern __shared__ float scratch[];` share a single
  allocation sized at launch. Both forms support the
  same 32-bit element types as kernel arguments. Static arrays also accept
  [simple structs](#simple-structs).
- All threads in the block must reach each `__syncthreads()` together.
  This maps to GLSL `barrier()` for shared memory. Do not use it to
  publish global buffer writes.
- Float functions include `sqrtf`, `rsqrtf`, `sinf`, `cosf`, `tanf`, `fabsf`,
  `expf`, `exp2f`, `logf`, `log2f`, `powf`, `floorf`, `ceilf`, `fminf`,
  `fmaxf` and `fmaf`. They inherit GLSL precision and special-value behavior.
- Host code can use `hipLaunchKernelGGL(name, grid, block, 0, nullptr, ...)`
  or `name<<<grid, block[, shared[, stream]]>>>(...)`. The default
  stream and named streams created by
  `hipStreamCreate` share one Vulkan queue. Cross-stream work runs in
  submission order. Parenthesize launch fields containing top-level
  commas. Check `hipGetLastError()` after launch and synchronize before
  reading results on the host.

## Launch bounds

Declare a maximum thread count per block with a positive integer expression
as the first argument to `__launch_bounds__`. An integer template parameter also works
after specialization. The attribute may follow `__global__` or `void`.

```cpp
__global__ void __launch_bounds__(64) fill(float* data) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    data[i] = 1.0f;
}

fill<<<grid, 64>>>(data);
```

The limit applies to the product of all three block dimensions. Grid
size does not affect it. Direct launches and module launches reject a
larger block with `hipErrorInvalidConfiguration` before dispatch. The
device's normal per-axis and total limits still apply. The module query
`HIP_FUNC_ATTRIBUTE_MAX_THREADS_PER_BLOCK` returns the smaller of the
declared limit and the device maximum. An optional second positive integer is accepted
as an AMD occupancy hint. It has no effect on the Vulkan pipeline. Both
arguments use the same checked arithmetic as local integer constants,
with up to four nested levels of parentheses.

HIPRTC emits version 7 when any kernel in an image declares a bound.
Each row then stores the maximum just before its SPIR-V words. A zero
in that field means no extra limit. Images without bounds remain version
6, and the loader still accepts versions 1 through 6. See the
[launch test](../tests/launch_bounds.hip) and [module test](../tests/rtc.cpp).

## Shared tiles

A two-dimensional `__shared__` array is visible to all threads in one
block. For a transpose, write by row, synchronize the entire block,
then read by column. The [tiled transpose](../tests/tiled.hip) uses
16 × 16 threads to process a 53 × 37 matrix. It guards loads and stores
at the edges while keeping the barrier unconditional.

```cpp
__shared__ float tile[16][16 + 1];
tile[threadIdx.y][threadIdx.x] = input[i];
__syncthreads();
output[j] = tile[threadIdx.x][threadIdx.y];
```

Each static dimension accepts a positive integer constant expression.
The compiler folds the dimensions before emitting GLSL and computing
the launch requirement. The array
above reserves 16 × 17 × 4 = 1,088 bytes per block, including the padded
column. Multiple static arrays contribute the sum of their sizes.
An additional dynamically sized array must be one-dimensional.

Index every dimension, including in atomic addresses such as
`atomicAdd(&bins[row][column], 1u)` for an unsigned integer tile.
The frontend rejects incomplete indices and out-of-range literal
indices. The kernel must keep computed indices in bounds. A shared
array has no device buffer offset. A buffer used inside an index,
such as `tile[order[i]][column]`, still uses its own subview offset.

## Fixed-width integers

Include `<cstdint>` to use the fixed-width spellings. The same type
mapping applies to kernel and helper signatures, local variables, scalar
casts, aliases, template parameters and shared or per-thread arrays.

| HIP source types | Shader type | Bytes per element |
| --- | --- | --- |
| `int`, `int32_t`, `std::int32_t` | `int` | 4 |
| `unsigned`, `unsigned int`, `uint32_t`, `std::uint32_t` | `uint` | 4 |

The mapping preserves signed comparisons and unsigned logical right
shifts. For example, `static_cast<std::uint32_t>(value) >> 28u` extracts
the high four bits of a signed word. Equivalent spellings reuse the
same template specialization. The [fixed-width test](../tests/fixed_width.hip)
compares a tiled computation against a CPU reference using negative
integers and unsigned values with the high bit set.

## Wide index spellings

Use `size_t`, `uint64_t`, `unsigned long long`, `int64_t` and `long long`
for index variables, integer casts and by-value parameters. The standard
library names also work with `std::`. Include the appropriate C++ headers.

```cpp
__global__ void scale(const float* a, float* c, size_t n) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) c[i] = 2.0f * a[i];
}
```

**All shader index arithmetic is 32-bit.** The first three spellings
map to `uint` and the last two to `int`. Keep every intermediate within
the corresponding range. The final element index, including any subview
and row offsets, must fit in 0…4,294,967,295 and stay inside the buffer
and the device's storage range. Use consistent signedness and 32-bit
literals. The shader does no overflow or bounds checking.

Typed launches preserve the host signature. Before dispatch the wrapper
checks unsigned values against UINT32_MAX and signed values against
INT32_MIN and INT32_MAX, returning `hipErrorInvalidValue` on overflow.
Each accepted scalar occupies one four-byte push constant. Kernels with
wide scalar parameters require typed launches. They cannot use HIPRTC
bundles, address-based launches or explicit graph nodes that copy raw
scalar slots. Wide array elements and general 64-bit math are unsupported.
The separate two-word ballot representation is unchanged.

## Simple structs

Declare a named aggregate at file scope before its first device use.
Use one field per declaration, with a 32-bit scalar or a two- or
four-component vector of 32-bit values. The frontend preserves the host
definition and emits a matching shader declaration before device functions.

```cpp
struct Pair { float value; int tag; };

__device__ Pair adjust(Pair x) {
    Pair result = {x.value * 2.0f, x.tag + 1};
    return result;
}

__global__ void mirror(float* a) {
    __shared__ Pair tile[32];
    unsigned i = threadIdx.x;
    Pair x = {a[i], int(i)};
    tile[i] = adjust(x);
    __syncthreads();
    a[i] = tile[31u - i].value;
}
```

Launch this example with one block of 32 threads. Local brace lists
initialize fields in order and zero omitted fields. Helpers can take
and return structs by value. Static shared storage accounts for field
alignment and trailing padding. Keep structs flat, without methods,
constructors, pointers, arrays or nested records. Struct kernel arguments,
struct buffers and dynamic shared struct arrays are unsupported.

## Per-thread arrays

Kernels and scalar device helpers can declare one-dimensional local arrays
of `float` or any supported 32-bit integer type. Each invocation
has its own elements. These arrays do not consume the block's shared
memory allowance.

```cpp
__global__ void weighted_sum(const float* input, float* output) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    float weights[4] = {1.0f, 0.5f};
    float acc[4] = {0};
    float scratch[4];
    for (unsigned j = 0u; j < 4u; ++j) {
        scratch[j] = input[4u * i + j];
        acc[j] += scratch[j] * weights[j];
    }
    output[i] = acc[0] + acc[1] + acc[2] + acc[3];
}
```

A brace list evaluates its entries once, from left to right. Omitted
entries become zero. Both `float x[4]{};` and `float x[4] = {0};`
initialize all four elements to zero. A declaration such as
`float scratch[4];` leaves all elements uninitialized. Write each element
before reading it. Inside a loop, initialization repeats each time the
declaration executes.

Use a separate declaration for each array in a braced block. The length
must be a positive integer constant expression. You can omit it with a nonempty initializer such as
`int order[] = {2, 0, 1};`. Dynamic indices are allowed. Keep them in bounds.
Nested lists, multidimensional local arrays, variable
lengths and atomic operations on private storage are unsupported. See
[the local array test](../tests/local_array.hip) for an example with
loop indexing and ordered side effects.

## Scalar casts

Use `(float)` or a 32-bit integer cast such as `(int)`, `(unsigned int)`
or `(std::uint32_t)` in a kernel or device helper. A cast takes
one unary expression, including calls, subscripts and component accesses.
For example, `(int)-input[order[i]] + 2` converts the negated element
before adding two. To convert the sum, use `(int)(-input[order[i]] + 2)`.

The same target types work with `static_cast<T>(expression)`. Use one
parenthesized scalar expression. It can include nested conversions and
calls such as `static_cast<int>(fmaxf(a[i], b[i]))`. In a templated kernel
or helper, `T` can be a type parameter that specializes to a supported
scalar. See [the template example](../tests/static_casts.hip) for integer
and floating-point versions of the same kernel.

Float-to-integer conversion truncates toward zero. Keep inputs finite and
in range for the destination type. Pointer, reference, qualified, vector
and half cast targets are unsupported. Continue to use the explicit half
conversion intrinsics. See [the cast example](../tests/casts.hip) for
chained casts and nested helper calls.

## Scalar type aliases

Declare `using Name = Type;` or `typedef Type Name;` at file scope or in
the outermost block of a kernel or device helper. Both spellings accept
`float`, a supported 32-bit integer type or an earlier visible alias. You can mix the two spellings in a chain. A local alias
can also name a template type parameter that specializes to one of
these types.

A file-scope alias can appear in later kernel signatures, helper return
types, parameters and device expressions. The frontend expands it only
in device definitions and preserves the host declarations.

```cpp
typedef float Scalar;
using Real = Scalar;
typedef unsigned int Index;

__device__ Real weight(Index i) { return Real(i) * 0.5f; }

__global__ void scale(const Real input[], Real* output, Index n) {
    Index i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) output[i] = input[i] * weight(i);
}
```

Local aliases have the scope of one function.

```cpp
template <class T>
__global__ void assign_lane(T* out) {
    typedef T Real;
    using Index = unsigned;
    Index i = threadIdx.x;
    Real value = static_cast<Real>(i);
    out[i] = value;
}
```

Aliases work in scalar declarations, array element types, constructors
and scalar casts. Use a distinct name, declare it before use and avoid
shadowing it in inner blocks. Keep file-scope aliases and the device
functions that use them outside namespaces and conditional compilation.
Host-function aliases stay local to the host. Use concrete types for host
template launches. Explicit helper template arguments can use file-scope
aliases, but are resolved before local aliases. Declare one name per
`typedef`. Pointer, reference, qualified, array, function and vector aliases
are unsupported. The [tiled example](../tests/type_alias.hip) uses aliases
for shared storage, per-thread arrays and a helper's return value.

## Local integer constants

Declare a `constexpr` of any supported 32-bit integer type in the
outermost block of a kernel or device helper.
Use these names in calculations, loops, and static shared or per-thread
array dimensions. The compiler substitutes the values before calculating
storage requirements. Constants add no arguments to a launch.

```cpp
constexpr unsigned Width = 1u << 3, Area = Width * Width;
constexpr int Padding = 1;
__shared__ int tile[Width][Width + Padding];
int scratch[Area / Width];
```

Initializers and array dimensions can combine decimal literals with
optional `u` or `U`, integer template arguments, earlier constants,
parentheses, and binary `+`, `-`, `*`, `/`, `%`, `<<` and `>>`. Integer
division truncates. Keep values and all intermediate results between
zero and 2,147,483,647 inclusive, shift counts below 32, and array
dimensions positive. Use unique names and declare them before use.
Runtime inputs, shadowing, nested constant declarations, and calls to
`constexpr` functions are unsupported. The [tiled example](../tests/constexpr.hip)
uses one template argument to derive several sizes.

## Kernel templates

A kernel template can declare multiple type parameters (`typename T` or
`class T`), integer parameters, or both. Launch after the definition in
the same source file. Each distinct set of template arguments generates
one kernel. Explicit and deduced launches reuse the same specialization.

With a single type parameter and no integer parameters, the host compiler
can deduce the type from a typed pointer. Both launch forms work.

```cpp
template <class T>
__global__ void scale(T* data, T factor) {
    data[threadIdx.x] *= factor;
}

void scale_block(float* values) {
    scale<<<1, 64>>>(values, 2.0f);
    hipLaunchKernelGGL(scale, 1, 64, 0, nullptr, values, 0.5f);
}
```

The translator looks for a simple pointer variable or function parameter
such as `float* values` passed to a `T*`, `const T*` or `T values[]`
parameter. Restricted pointers also participate in deduction. It uses
the nearest matching declaration to select shaders to generate. The C++
compiler checks the full argument list against these specializations.
For example, `scale<<<1, 64>>>(values, 2)` fails deduction because `2` is
an `int`. Use `scale<float>` for a scalar conversion or when pointer types
depend on aliases, shadowed names, `auto` or expressions.

Supply every template argument explicitly when a kernel has more than one
type parameter or any integer parameters. Type and integer parameters
can appear in any order. The compiler keeps the full argument list in
declaration order, so swapping the input and output types creates a
separate kernel. Aliases such as `unsigned int` and `uint32_t` share a
specialization.

```cpp
template <typename T, unsigned Width>
__global__ void broadcast_first(T* data) {
    __shared__ T tile[Width];
    unsigned lane = threadIdx.x;
    unsigned i = blockIdx.x * Width + lane;
    tile[lane] = data[i];
    __syncthreads();
    data[i] = tile[0];
}

broadcast_first<float, 64><<<grid, 64>>>(floats);
hipLaunchKernelGGL(HIP_KERNEL_NAME(broadcast_first<int, 32>),
                   grid, 32, 0, nullptr, ints);
```

Use `HIP_KERNEL_NAME(...)` inside `hipLaunchKernelGGL` to keep commas in a
template argument list together on AMD HIP. The example assumes complete
one-dimensional blocks of `Width` elements. The launch dimensions remain
independent of template values, so the caller must match them. See
[templates.hip](../tests/templates.hip) for partial final blocks.

- Type arguments can be `float`, any supported 32-bit integer type or
  `__half` (also `half`). Half values can be local variables
  or buffer elements. Shared arrays and by-value arguments require
  supported 32-bit types.
- Integer parameters can use any supported 32-bit integer type.
  Use positive decimal literals within the declared 32-bit range, with
  optional `u` or `U`. The declared type determines signedness. A value
  can serve as a static shared dimension, as in `tile[Width]` or
  `tile[Width][Width + 1]`, or appear in an expression.
- Give each template a unique name. Defaults, constant expressions as
  template arguments and explicit specialization definitions are
  unsupported. The translator needs at least one visible launch per
  kernel template in ordinary source files. HIPRTC callers may
  register an explicit specialization using `hiprtcAddNameExpression`
  before compilation. See [runtime compilation](runtime.md).

## Vector buffers and local components

Use `float2`, `float4`, `int2`, `int4`, `uint2` or `uint4` for local
vectors and device buffer elements. The host runtime includes
[hip_vector_types.h](../include/hip/hip_vector_types.h), which defines
aligned aggregates and `make_*` constructors. Pass one scalar per
component. Host code can access individual fields such as `v.x`.

```cpp
__global__ void expand(const float2* input, float4* output) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    float2 v = input[i].yx;
    float4 q = make_float4(v.x, v.y, 0.0f, 1.0f);
    q.xy = q.yx;
    output[i] = q;
}
```

Device code also supports GLSL-style `xyzw` swizzles as an Aurora
extension. For portability to AMD HIP, use individual components and
`make_*` constructors as in the [vector test](../tests/vectors.hip). Read components
may repeat. Assignments must select distinct components. Two-component
arrays of 32-bit elements use 8-byte alignment and stride. Four-component arrays use
16-byte alignment and stride. Thus `input + 1` in this example advances
eight bytes and `output + 1` advances sixteen. Subview offsets are
measured in whole vector elements.

Version 6 HIPRTC bundles carry one pointer mask for each vector width.
The 8- and 16-byte vector buffers must be among the first 32 pointers.
The masks exclude scalar arguments and cannot overlap. Vector arguments
by value, shared vector arrays and vector atomics are unsupported.
See [the vector test](../tests/vectors.hip) for host layout checks,
component selection and integer operations. The [module test](../tests/rtc.cpp)
checks rejection of misaligned launches.

## FP32 complex numbers

Include `<hip/hip_complex.h>`. Both `hipFloatComplex` and `hipComplex`
use the `float2` layout, with the real part in `.x` and the imaginary
part in `.y`. They share the vector alignment, pointer and subview rules
above. Use them for local values and buffer elements.

```cpp
__global__ void product(const hipFloatComplex* a, const hipComplex* b,
                        hipFloatComplex* out) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    out[i] = hipCmulf(a[i], hipConjf(b[i]));
}
```

| Operation | Device calls |
| --- | --- |
| Construct from two floats | `make_hipFloatComplex`, `make_hipComplex` |
| Extract real or imaginary part | `hipCrealf`, `hipCimagf` |
| Conjugate, magnitude, squared magnitude | `hipConjf`, `hipCabsf`, `hipCsqabsf` |
| Add, subtract, multiply, divide | `hipCaddf`, `hipCsubf`, `hipCmulf`, `hipCdivf` |
| Multiply and add a third value | `hipCfmaf` |

Use `hipCmulf` for a complex product. The vector operator `*` multiplies
corresponding components. Each helper evaluates its operands once.
Device magnitude and division follow the AMD HIP formulas using the
FP32 sum of squares, which can overflow or underflow for extreme
inputs. The local host `hipCabsf` uses `std::hypot`. The local header and frontend support
`hipCdivf` and `hipCfmaf` in host and device code. The multiply-add formula
does not guarantee a single rounding. Double complex types are unsupported.

The [complex arithmetic test](../tests/complex_math.hip) compares
offset buffer views with a `std::complex<double>` CPU reference.

## Integer atomics

These operations act on writable 32-bit integers in device buffers
and shared arrays. The increment and decrement operations require
unsigned storage. The others support signed and unsigned storage.
Each call returns the value held at the address **before** the operation.
Match operand signedness to the destination, including for comparisons
in `atomicMin` and `atomicMax`.

| Call | Update |
| --- | --- |
| `atomicAdd(p, x)`, `atomicSub(p, x)` | Add or subtract modulo 2³² |
| `atomicMin(p, x)`, `atomicMax(p, x)` | Store the smaller or larger value |
| `atomicAnd(p, x)`, `atomicOr(p, x)`, `atomicXor(p, x)` | Apply the corresponding bitwise operation |
| `atomicExch(p, x)` | Replace the value with `x` |
| `atomicCAS(p, compare, x)` | Replace the value with `x` only if the old value equals `compare` |
| `atomicInc(p, limit)` | Store zero if `old >= limit`, otherwise store `old + 1` |
| `atomicDec(p, limit)` | Store `limit` if `old == 0` or `old > limit`, otherwise store `old - 1` |

For example, a counter initialized to zero with `atomicInc(p, 3u)`
returns 0, 1, 2, 3, 0 in successive calls. With `atomicDec(p, 3u)`
it returns 0, 3, 2, 1, 0. Both operations use a 32-bit compare-and-swap
loop. The caller's indices and limit are evaluated once, even if another
thread updates the counter and the operation retries.

Use `&buffer[i]` for a device element or `&tile[row][col]` for a shared
element. A bare buffer pointer or one-dimensional shared array addresses
element zero. Pointer arithmetic, read-only storage and private local
arrays are unsupported. Each operation provides atomicity for its addressed
word. Use `__syncthreads()` when a block must finish initializing shared
memory before concurrent access.

The [atomic test](../tests/atomics.hip) checks both CAS outcomes, signed
and unsigned limits, subviews, counter wraparound and concurrent
ticket allocation in global and shared memory. The
[reduction test](../tests/reduce.hip) combines partial sums across blocks.

## FP32 atomic addition and exchange

`atomicAdd` accepts a writable `float*` device buffer or the address of
a directly indexed element. It returns the value held at that address
before adding the supplied float. For example, each thread can record
the previous total for its bin.

```cpp
__global__ void accumulate(float* totals, const unsigned* bins,
                           const float* weights, float* previous, unsigned n) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n)
        previous[i] = atomicAdd(&totals[bins[i]], weights[i]);
}
```

The compiler implements addition with a compare-and-swap loop on the FP32 bit
pattern, so no Vulkan floating-point atomic extension is required.
It evaluates the index and delta once and compares bits during retries
so a NaN cannot prevent termination. Addition follows device FP32 rules,
and the order of concurrent additions can affect rounding.

Each atomic target uses one four-byte buffer view. Plain indexed reads
and standalone assignments on the same argument preserve float bits
and use the same subview offset. Do not race ordinary accesses against
atomic writes. Compound assignments and increments on that buffer,
read-only targets and other float atomic operations are unsupported. See [the FP32 atomic test](../tests/float_atomic.hip)
for contention, subviews, ordinary accesses, signed zero and NaN.

`atomicExch(p, x)` replaces the word at `p` and returns the previous
float. It uses integer exchange with bit casts, preserving signed zero
and NaN payloads. The [exchange test](../tests/float_exchange.hip)
checks that all submitted values occur exactly once among the returned
values and the final stored word.

Static FP32 shared arrays of any supported rank and one-dimensional
dynamic arrays also support `atomicAdd` and `atomicExch`. Supply every
index for a multidimensional element, for example
`atomicAdd(&tile[row][col], delta)`. Each index is evaluated once,
including when another thread causes the addition to retry. Use
ordinary indexed reads and standalone assignments between atomic
phases, with a block barrier separating the phases. The [tile
test](../tests/shared_tile.hip) checks contended additions, exchanges
and ordinary accesses on a padded two-dimensional array.

All dynamic aliases use the same workgroup array, including when an
unsigned view initializes the bits. The [shared atomic test](../tests/shared_atomic.hip)
checks the old values returned to 128 contending threads and the totals
read through a second alias.

## Memory fences

Use `__threadfence_block()` to order a calling thread’s shared-memory
and storage-buffer accesses within its block. It emits GLSL
`groupMemoryBarrier()`. Use `__threadfence()` for storage-buffer
ordering across blocks on the same device. It emits
`memoryBarrierBuffer()` and `memoryBarrierShared()`. Shared storage
remains private to the block. Kernels using either call declare their
storage buffers `coherent`.

A fence does not wait for other threads. Pair it with synchronization
when another thread consumes the data. For example, threads in a block
can publish global writes before a rendezvous and read their peers’
values afterward.

```cpp
stage[base + lane] = lane;
__threadfence_block();
__syncthreads();
__threadfence_block();
out[base + lane] = stage[base + peer];
```

The [fence test](../tests/fences.hip) also uses an atomic counter to
identify the last publishing block. Only that block reads the completed
entries. The test changes the data across 128 launches with grids of
1 to 4,736 blocks. No block spins while waiting for unscheduled work.

These kernel-only intrinsics provide Vulkan acquire-release memory
barriers for the indicated storage classes. The backend does not
guarantee a single sequentially consistent order across all fences.
It rejects `__threadfence_system()`. For host reads, complete the
work with a stream or device synchronization or a synchronous copy.

## Block-wide votes

Each thread supplies an integer predicate. Zero is false and every
nonzero value is true. Each call evaluates its predicate once, waits for
the entire block and returns the same `int` to every thread.

| Call | Result |
| --- | --- |
| `__syncthreads_count(predicate)` | Number of threads with a true predicate |
| `__syncthreads_and(predicate)` | 1 if every predicate is true, otherwise 0 |
| `__syncthreads_or(predicate)` | 1 if any predicate is true, otherwise 0 |

```cpp
__global__ void positives(const int* data, unsigned n, int* counts) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    int count = __syncthreads_count(i < n && data[i] > 0);
    if (threadIdx.x == 0u)
        counts[blockIdx.x] = count;
}
```

All threads in a block must reach the same votes in the same order.
Keep out-of-range threads in the vote with a false predicate. A loop
containing votes must execute them uniformly, including paths through
`break`, `continue` or early returns. Divergent barriers can hang a kernel.

The vote synchronizes earlier shared and device buffer writes within
the block. Kernels using these calls reserve four extra bytes of static
shared memory for one counter, reused across votes and loop iterations.
There is no subgroup feature requirement. The [block vote test](../tests/block_vote.hip)
checks multidimensional blocks, side effects and memory visibility.

## Warp shuffles

The device expression `warpSize` reports the native Vulkan subgroup size.
Check `hipDeviceProp_t::hasShuffle` on the host before using shuffles.
The corresponding host width is `hipDeviceProp_t::warpSize`. This can
vary between GPUs. The compiler uses `gl_SubgroupInvocationID` for lane
positions. It does not infer them from the workgroup's thread indices.

For 32-bit `float`, `int` and `unsigned` values, the following forms
exchange values between active lanes of the current subgroup.

| Call | Source within each partition |
| --- | --- |
| `__shfl(x, source, width)` | Lane `source` modulo `width` |
| `__shfl_xor(x, mask, width)` | Current lane XOR `mask`, with `mask < width` |
| `__shfl_up(x, delta, width)` | Current lane minus `delta`, or itself below the lower bound |
| `__shfl_down(x, delta, width)` | Current lane plus `delta`, or itself beyond the upper bound |

Omit `width` or pass `warpSize` for a full subgroup. An explicit width
must be a decimal power-of-two literal from 1 through 128, optionally
suffixed with `u`. It divides the native subgroup into contiguous lane
partitions. The runtime rejects widths larger than the native subgroup.
Use nonnegative selectors. CUDA masked `_sync` variants are unsupported.

All participating lanes must execute the same collective and every
source lane must be active. Reading an inactive lane in a partial or
divergent subgroup has undefined results. Prefer full subgroups. Code
that assumes contiguous `threadIdx.x` values occupy adjacent lanes
depends on device-specific mapping. The [shuffle test](../tests/shuffle.hip)
discovers this mapping with broadcasts.

Version 5 HIPRTC bundles add the required Vulkan subgroup operation bits
and the largest explicit partition width. Only `warpSize` needs basic
subgroup support alone. The four shuffle forms use the basic and shuffle
features, including when called through a device helper.

## Warp votes and ballots

Check `hipDeviceProp_t::hasVote` for `__any(predicate)` and
`__all(predicate)`. They return integer 1 or 0 for whether any or all
active lanes satisfy the predicate. Use `__any(predicate) != 0` as a
boolean condition. Integer predicates count as true when nonzero.

Check `hipDeviceProp_t::hasBallot` separately for `__ballot(predicate)`.
Bit zero corresponds to Vulkan subgroup invocation zero. A set bit
identifies an active lane that satisfies the predicate. Bits above the
native subgroup width are zero. On a 32-lane GPU, the high word is zero.
On a 64-lane GPU, it covers lanes 32 through 63. Wider subgroups cannot
use this 64-bit interface.

```cpp
const unsigned long long mask = __ballot(value > 0.0f);
unsigned low = unsigned(mask);
unsigned high = unsigned(mask >> 32);
```

Ballot locals may also use `uint64_t` or `auto`. Initialize them directly
from the collective. The frontend implements just the two word extractions
shown above, also with `uint32_t(...)` or `int(...)`. It represents the
mask with two 32-bit words and needs no native 64-bit integer support.
For a [wide index scalar](#wide-index-spellings), the shader uses only
one checked word. General 64-bit arithmetic and masked CUDA `_sync`
intrinsics are unsupported.

All three operations vote over the active subgroup. Shuffle partitions
do not apply. The version 5 bundle records vote and ballot capabilities
independently. The [vote test](../tests/vote.hip) checks each feature
and reconstructs the lane mapping with one-hot masks.

## Half precision

Include `<hip/hip_fp16.h>` in HIP source to use `half` or `__half`.
Check `hipDeviceProp_t::hasHalf` before launch. Half kernels require
Vulkan 16-bit storage buffer access and shader FP16 arithmetic. Other
kernels in the same source file can run independently of this capability.

```cpp
__global__ void scale(const half* input, float gain, __half* output) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    half scaled = input[i] * half(gain);
    output[i] = scaled;
}
```

The frontend emits native GLSL `float16_t` buffers and arithmetic.
Use `__half2float` for FP32 accumulation and `__float2half`,
`__float2half_rn`, `half(x)` or `__half(x)` for narrowing. These lower
to a shader helper that rounds FP32 to the nearest binary16 value with
ties to even. It preserves signed zero and computes subnormal bits before
reinterpreting the result. Half arithmetic still follows the device's
native precision and denormal behavior. Half values are unsupported as
by-value arguments, shared array elements and helper return types.
Helpers may use half buffer pointers and local half expressions.

Version 4 HIPRTC bundles record a 32-bit mask of half buffers and a
separate half capability flag. Bit zero corresponds to the first
pointer, counting only pointer arguments. Half buffers must be among
the first 32 pointers. A kernel using only FP16 temporaries still sets
the capability flag. See [the half test](../tests/half.hip).

### Packed half pairs

Use `half2` or `__half2` from `<hip/hip_fp16.h>` for local pairs and
buffer elements. Each pair contains a low lane `x` and a high lane `y`.
The host layout and Vulkan `f16vec2` arrays have four-byte alignment and
stride. A subview such as `pairs + 1` advances four bytes. Packed buffers
use the ordinary four-byte offset calculation and set the kernel's half
capability flag. They use neither the two-byte half mask nor the
eight-byte vector mask.

```cpp
__global__ void affine_pairs(const half2* input, float2* output) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    half2 bias = __floats2half2_rn(0.25f, -0.5f);
    half2 value = __hfma2(input[i], __float2half2_rn(2.0f), bias);
    output[i] = __half22float2(value);
}
```

| Purpose | Supported operations |
| --- | --- |
| Construct from halves | `make_half2`, `half2(x, y)`, `__halves2half2`, `__half2half2` |
| Narrow two floats, one broadcast float or a float pair | `__floats2half2_rn`, `__float2half2_rn`, `__float22half2_rn` |
| Widen one or both lanes | `__low2float`, `__high2float`, `__half22float2` |
| Extract or broadcast a half | `__low2half`, `__high2half`, `__low2half2`, `__high2half2` |
| Combine or swap lanes | `__lows2half2`, `__highs2half2`, `__lowhigh2highlow` |
| Lane-wise arithmetic | `+`, `-`, `*`, `/`, `__hadd2`, `__hsub2`, `__hmul2`, `__h2div`, `__hneg2`, device-only `__hfma2` |

Explicit float narrowing rounds each lane to nearest with ties to even.
Arithmetic uses native FP16 precision. By-value pair arguments, shared
pair arrays and pair atomics are unsupported. See the
[packed half test](../tests/packed.hip) for subview and rounding checks.

## Bfloat16

Include `<hip/hip_bf16.h>` for `__hip_bfloat16`, `__float2bfloat16`
and `__bfloat162float`. The older `<hip/hip_bfloat16.h>` spelling
provides `hip_bfloat16`. Aurora uses the same two-byte representation
for both types. Explicitly widen to `float` for arithmetic and narrow
the result for storage.

```cpp
__global__ void scale_bf(__hip_bfloat16* values, float gain, unsigned n) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float x = __bfloat162float(values[i]);
        values[i] = __float2bfloat16(x * gain);
    }
}
```

The constructors `float(x)` and `hip_bfloat16(x)` or `__hip_bfloat16(x)`
perform the same widening and narrowing. Narrowing rounds to nearest
with ties to even and preserves NaNs as quiet NaNs. Widening restores
the BF16 bits to the high half of the FP32 word. The Aurora header
also accepts `__float2bfloat16_rn`.

BF16 buffers use the same two-byte alignment, subview offsets, pointer
mask and `hasHalf` runtime check as scalar half buffers. The shader uses
16-bit storage and 32-bit integer operations for conversion. It requires
neither native BF16 arithmetic nor Vulkan `shaderInt16`. A kernel with
only local BF16 values and ordinary FP32 buffers can run without the
half feature. Use simple indexed assignments for stores. By-value BF16
kernel parameters, shared BF16 arrays, atomics and direct BF16 arithmetic
are unsupported. See the [BF16 test](../tests/bfloat.hip) for bitwise
conversion checks and odd-element subviews.

## Device functions

Define a helper before its first use in the same input file. Helpers can
call earlier helpers and read indexing built-ins. For example, two
kernels can share the arithmetic in `energy`.

```cpp
__device__ inline float square(float x) { return x * x; }
__device__ float energy(float x, float y) { return square(x) + square(y); }

__global__ void magnitude_squared(const float* x, const float* y, float* out, unsigned n) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = energy(x[i], y[i]);
}
```

Helpers taking only scalar arguments by value return a scalar.
Use `float` or a supported 32-bit integer type.
The optional `static`, `inline` and `__forceinline__`
qualifiers are accepted. The shader compiler controls inlining.
Shared storage, barriers, atomics, recursion,
forward declarations and overloading are unsupported in helpers.

Helper definitions appear only in shader source, in declaration order.
They add no launch arguments or entries to HIPRTC bundles. See
[the two-kernel test](../tests/device.hip) for nested calls and reuse.

### Buffer pointers and row offsets

A device helper can take explicit `T*` or `const T*` parameters and
return a value or `void`. Pass a kernel buffer, an initialized pointer
alias or either one plus an element offset. The frontend specializes the
helper for each combination of buffers and passes offsets by value.
Nested calls preserve the launch subview exactly once.

```cpp
__device__ float load_scaled(const float* p, unsigned i, float s) {
    return p[i] * s;
}

__global__ void scale_rows(const float* a, float* c, size_t lda, size_t ldc) {
    size_t r = blockIdx.x;
    unsigned col = threadIdx.x;
    const float* row = a + r * lda;
    float* out_row = c + r * ldc;
    out_row[col] = load_scaled(row, col, 2.0f);
}
```

Each alias stores an element offset evaluated at declaration. Update it
with `row += stride;` or `row = a + offset;` inside a loop. Use a unique
alias name, initialize it at declaration and keep it bound to the same
underlying kernel parameter. Match the element type and preserve
read-only access. Use subscripts to read or write elements. Pointer
returns, arbitrary dereferences, pointer differences, local or shared
array arguments and atomics through aliases are unsupported. Float
atomic targets cannot be passed to a helper.

The [extended frontend test](../tests/frontend_extended.hip) combines
offset subviews, nested helper calls, a shared struct tile and a
BabelStream-style triad. It checks padding, a partial final block and
out-of-range host arguments.

### Writable scalar references

A `void` device helper can take one or more writable references to the
same 32-bit scalar types, alongside ordinary value parameters.

```cpp
__device__ void sincos_pair(float angle, float& s, float& c) {
    sincosf(angle, &s, &c);
}

__global__ void angles(const float* input, float* output) {
    unsigned i = threadIdx.x;
    float s, c;
    sincos_pair(input[i], s, c);
    output[i] = s + c;
}
```

Pass distinct, writable local scalar names of the exact parameter types.
A helper may forward its own references to another helper. GLSL `inout`
copies each value in and back out, so initialize a variable before a
helper reads it. A helper that writes first can accept an uninitialized
local. Use a standalone call statement with side-effect-free inputs.
Array elements, kernel parameters, const references and aliased outputs
are unsupported. See [the reference test](../tests/helper_refs.hip)
for nested calls and integer updates.

### Scalar helper templates

A device helper can have multiple type parameters and positive integer
parameters under the same rules as kernel templates. Helper types are
restricted to 32-bit floats and integers. Define helpers before their
callers, including calls from other templates.

```cpp
template <class T>
__device__ T centered(T value, T bias) { return value - bias; }

template <class T, int Scale>
__device__ T adjust(T value, T bias) {
    return T(Scale) * centered(value, bias);
}

template <class T>
__global__ void apply(T* values, T bias) {
    unsigned i = threadIdx.x;
    values[i] = adjust<T, 3>(values[i], bias);
}
```

After the kernel is specialized, the translator resolves the reachable
helper calls in the same file. With one type parameter and no integer
parameters, it can deduce the type from the caller's scalar parameters
and directly indexed pointer parameters such as `values[i]`. All
arguments that determine the type must agree. Use an explicit type for
literals, local variables, compound expressions or nested calls, such as
`centered<float>(x + y, 0.5f)`. Integer template arguments always need
explicit values.

For example, pass input and output types to a helper explicitly, even if
the input type is evident from the call.

```cpp
template <class Input, class Output>
__device__ Output convert(Input value) {
    return static_cast<Output>(value);
}

template <typename A, typename B>
__global__ void copy_as(const A* src, B* dst) {
    unsigned i = threadIdx.x;
    dst[i] = convert<A, B>(src[i]);
}

copy_as<int, float><<<1, 64>>>(integers, floats);
```

The [mixed-type example](../tests/mixed_templates.hip) combines three
helper types with an integer scale and launches two kernel specializations.

Each shader includes only the helper specializations it calls. They
share the kernel's launch interface and do not appear as separate
module functions. See [the helper template test](../tests/helper_template.hip)
for float, signed and unsigned examples.

## Kernel array parameters and restricted pointers

One-dimensional kernel array parameters decay to pointers, as in HIP C++.
For example, these parameters have the same launch layout as
`const float* input, float* output, int n`.

```cpp
__global__ void affine(const float input[], float output[], int n) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < unsigned(n))
        output[i] = input[i] * 2.0f + 1.0f;
}
```

You can leave the brackets empty or supply a positive decimal bound,
including an integer template parameter after specialization. A bound
such as `float data[64]` adds no storage or runtime length check. Pass
the length separately when needed. Multidimensional array parameters,
arrays of pointers and runtime bounds are unsupported.

For restricted pointers, put `__restrict__` or `__restrict` after the
star, as in `const float* __restrict__ src` and `float* __restrict dst`.
Honor the source aliasing contract. The host wrapper retains the qualifier
and the shader uses ordinary storage buffers. Only the element type's
`const` qualifier makes the buffer read-only. See
[the array parameter test](../tests/array_params.hip) for both forms and
a launch with subviews.

## Passing a view of a device allocation

Pass a pointer aligned to the element size inside an allocation. Use
two-byte alignment for half buffers, four-byte alignment for 32-bit
scalars and eight- or sixteen-byte alignment for vectors. For example,
launch
`roots<<<blocks, threads>>>(input + 1, output + 3, n);`. Inside the
kernel, `input[0]` now denotes the second element of the original input.
Keep indices nonnegative and within the remaining allocation. Use
`a[i + 1]` instead of `(a + 1)[i]`. The read-only `__ldg` intrinsic below
also accepts a pointer plus an element offset.

Vulkan may require descriptor offsets to be aligned more strictly. The
runtime rounds the descriptor start down and supplies the remaining
element offset as a push constant. The frontend adds it to each pointer
subscript, including nested indices and atomic operations. Multiple
arguments may refer to the same allocation. Ensure overlapping accesses
from different threads are race-free. See [the subview test](../tests/subview.hip).

Version 3 and newer runtime bundles use this same offset convention. The
offsets are supplied by the runtime, so callers pass only the original
arguments. Regenerate older bundles to enable four-byte subviews. They
retain their original Vulkan descriptor alignment requirement.

### Read-only scalar loads

Use `__ldg(ptr)` for the first element, `__ldg(&ptr[index])` for an indexed
address or `__ldg(ptr + offset)` for an element offset. The pointer must be
a kernel parameter pointing to const `float` or a const 32-bit integer.
Parenthesize compound offsets, for example
`__ldg(input + ((i + 1u) % n))`. For a gather, use
`__ldg(input + __ldg(&order[i]))`. Each buffer retains its own subview
offset.

The compiler emits a normal Vulkan read-only storage-buffer load. Cache
behavior is device dependent. Keep these inputs unchanged throughout the
kernel, including through any aliases. Local and shared arrays, writable
buffers, vector and 16-bit inputs are unsupported. The
[read-only load test](../tests/ldg.hip) exercises nested loads through
several subviews.

## Sizing dynamic shared memory

Pass the dynamic byte count per block in the third launch field. For
example, a kernel using one `float` per thread can launch with
`kernel<<<blocks, threads, threads * sizeof(float)>>>(data);`.
A dynamic array requires a positive multiple of four bytes. Kernels
without one require zero. The runtime checks the sum of static and
dynamic storage against the device's `sharedMemPerBlock`. Allocate
enough elements for every index the kernel uses. The runtime cannot infer
that bound. See [the dynamic array test](../tests/dynamic.hip) for a
kernel that combines fixed and dynamic storage.

Declare each dynamic array at kernel scope before its first use, with
one empty pair of brackets. All declarations start at byte zero, even
when their element types differ. For example, after a block barrier,
`bits[i]` reads the FP32 representation stored by thread `i` here.

```cpp
extern __shared__ float values[];
extern __shared__ unsigned bits[];
unsigned i = threadIdx.x;
values[i] = float(i) + 0.5f;
__syncthreads();
out[i] = bits[i];
```

This needs four bytes per thread. Use explicit index offsets to keep
regions separate. With one element type, aliases support the same
operations as a single dynamic array. With mixed types, the shader
stores unsigned words. Use plain assignments for float and signed
integer stores. Integer atomics return the previous value with the
signedness of the addressed view. For signed `atomicMin` and `atomicMax`,
a compare-and-swap loop compares signed values and retries if another
thread changes the word. The index and operand are evaluated once.
Signed addition, subtraction, bitwise operations, exchange and CAS use
the same underlying 32 bits directly. `atomicInc` and `atomicDec` still
require an unsigned target.

The [alias test](../tests/shared_alias.hip) checks cross-thread reads
through four names at three allocation sizes. The [signed atomic
test](../tests/shared_signed.hip) checks return values, signed limits
and concurrent updates observed through the unsigned view.

The frontend counts static array bytes from the declared dimensions.
It emits specialization ID 3 for the dynamic length in 32-bit words.
Generated wrappers and version 2 or newer runtime bundles carry the static
byte count and a flag indicating whether the kernel declares dynamic
storage. The loader also accepts older `AURORA_HIP_1` bundles, which
lack this metadata. Regenerate them to enable static budget checks.

## Optional Clang validation

Use Clang's HIP parser to check device code before generating GLSL.

```sh
python3 tools/hipvk.py --validate-clang tests/reduce.hip build/reduce.cpp
AURORA_HIP_VALIDATE_CLANG=1 tools/hipcc examples/vector_add.hip -o build/add
```

Both entry points honor `AURORA_HIP_VALIDATE_CLANG=1`. The check needs
`clang++` with HIP support on PATH. It runs in host-only syntax mode
with a small set of declarations for the built-ins listed above. It
requires no AMD headers, libraries or hardware. Diagnostics use line
numbers relative to each function or kernel definition.

Clang catches undeclared variables, invalid calls and writes to constants.
The frontend then checks Clang's syntax tree for unsupported operations,
including unsupported pointer expressions and ambiguous implicit conversions. Use
`float(threadIdx.x)` for an explicit conversion and `1.0f` for a float
literal. Validation is opt-in and deliberately conservative. Clang checks
each definition with earlier device helpers in scope. GLSL and `glslc` still determine its executable
semantics.

## Boundaries

Direct `hipvk.py` translation skips host preprocessing. It rejects kernel
definitions inside conditional branches, preprocessing within a kernel
and references to macros defined earlier in the same file. Conventional
header guards around a file are accepted. Use `hipcc --hip-preprocess`
to expand includes and conditionals before translation. The standalone
translator cannot see definitions from compiler arguments or headers.

Avoid overloaded names and block-scoped shared names even after
preprocessing. Use only the [buffer pointer forms](#buffer-pointers-and-row-offsets)
described above. The named C++ casts `reinterpret_cast`,
`dynamic_cast` and `const_cast` are unsupported. Keep
kernel names and arguments free of the reserved `hipvk_` prefix. There
is no linking of device code across files or loading of AMD binaries.

GLSL determines expression types, conversions, integer overflow behavior
and built-in semantics. Local `const` is erased so an initializer can use
an invocation ID. Unsupported code may fail during translation, shader
compilation or host compilation. Code that compiles can still differ from
HIP, particularly with mixed signedness or out-of-range indexing. Test
results against a CPU reference and keep all buffer accesses in bounds.

Use `__fsub_rn(a, b)` to preserve a separate FP32 subtraction before a
subsequent operation. The generated GLSL uses a `precise` intermediate.
This keeps the centering step of softmax intact before exponentiation.
Subnormal handling still depends on the Vulkan device.

## Fast FP32 intrinsics

The following HIP calls accept scalar FP32 arguments. They select
individual operations and leave the rest of the shader's floating-point
mode unchanged. Each argument is evaluated once.

| HIP call | Vulkan shader calculation |
| --- | --- |
| `__saturatef(x)` | Clamp to [0, 1], preserving a NaN or either signed zero |
| `__expf(x)`, `__logf(x)`, `__log2f(x)` | GLSL `exp`, `log`, `log2` |
| `__exp10f(x)`, `__log10f(x)` | `exp2(x * log2(10))`, `log2(x) * log10(2)` with FP32 constants |
| `__fdividef(x, y)`, `__powf(x, y)` | FP32 division, GLSL `pow` |
| `__sinf(x)`, `__cosf(x)`, `__sincosf(x, &s, &c)` | The same radian range reduction and output rules as `sincosf` below |
| `__tanf(x)` | Sine divided by cosine after the same reduction |

For portable results use finite inputs, positive logarithm arguments
and power bases, and nonzero divisors. Avoid tangent poles and ranges
that overflow or underflow. Saturation also maps negative infinity to
zero and positive infinity to one. Its NaN and signed-zero behavior
follows the comparison-based AMD HIP implementation.

The fast spellings provide source compatibility. Precision and throughput
depend on the Vulkan implementation. There is no promise of a speedup,
correct rounding or bitwise agreement with AMD native intrinsics.
The [fast math test](../tests/fast_math.hip) checks saturation exactly
(including zero signs and NaN classification). For the other operations
it compares a bounded set of inputs against double-precision CPU results
using `2e-5 * (1 + abs(reference))` as the allowed absolute error. This
tolerance applies only to those samples.

## FP32 special functions

`sincosf(x, &s, &c)` evaluates its angle in radians once and writes
the sine and cosine to two distinct writable local `float` variables
or forwarded device helper references.
For angles between π and 262,144 radians in magnitude, the helper
subtracts the nearest whole turns using a split FP32 representation of
2π. It evaluates sine and cosine on the magnitude of the reduced angle
and restores the sine sign using the reduced sign bit. Larger arguments
rely on the device trigonometric implementation. For |x| < 2⁻¹², the sine is x to FP32 precision. This
avoids losing tiny negative angles during device argument reduction.
Declare the variables before the call. Device buffer addresses, array
elements and general pointer expressions are unsupported as destinations.

```cpp
__global__ void rotate(float2* points, float angle) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    float s, c;
    sincosf(angle, &s, &c);
    float2 p = points[i];
    points[i] = make_float2(c * p.x - s * p.y, s * p.x + c * p.y);
}
```

`copysignf(magnitude, sign)` copies the FP32 sign bit, including from
negative zero. `expm1f(x)` computes exp(x) − 1 and `log1pf(x)` computes
log(1 + x). Both preserve signed zero. Use them near zero to avoid
losing significant digits in the subtraction or addition. For |x| ≤ 0.5
the shader evaluates an exponential series or an odd series in
x / (2 + x) using fused multiply-add. Larger finite inputs use the
device exponential and logarithm. At −1, `log1pf` returns negative
infinity. Below −1 it returns NaN.

The [special math test](../tests/special_math.hip) compares all five
outputs with host double-precision references, including tiny nonzero
inputs, the branch boundary and nonfinite inputs.

## FP32 classification and rounding

Use `isnan(x)`, `isinf(x)` and `isfinite(x)` on a float in a condition
or convert the Boolean result to an integer with `int(...)`. These
operations inspect the FP32 exponent and fraction bits, including for
negative infinities and NaNs.

| Function | Rule | Result for −2.5 |
| --- | --- | --- |
| `truncf(x)` | Toward zero | −2 |
| `roundf(x)` | Nearest, ties away from zero | −3 |
| `nearbyintf(x)` | Nearest, ties to even | −2 |

The rounding functions preserve signed zero and pass through infinities
and NaNs. Device `nearbyintf` always uses nearest-even rounding, independent
of changes to the host floating-point environment. The [math test](../tests/math.hip)
checks both neighbors of 0.5, the transition to integral FP32 values at
2²³, and nonfinite inputs.

### FP32 to integer conversions

These device intrinsics round the FP32 input before converting it to a
32-bit integer. The suffix selects the rule independently of the host
floating-point environment.

| Signed result | Unsigned result | Rounding rule |
| --- | --- | --- |
| `__float2int_rn(x)` | `__float2uint_rn(x)` | Nearest, ties to even |
| `__float2int_rd(x)` | `__float2uint_rd(x)` | Toward negative infinity |
| `__float2int_ru(x)` | `__float2uint_ru(x)` | Toward positive infinity |
| `__float2int_rz(x)` | `__float2uint_rz(x)` | Toward zero |

For example, `__float2int_rn(-2.5f)` gives −2 and
`__float2int_rd(-2.5f)` gives −3. Use finite inputs whose rounded values
fit the destination. Results outside that domain are unspecified.
The [conversion test](../tests/conversions.hip) covers both tie parities,
neighbors of 0.5 and values at the signed and unsigned range limits.

### Integer to FP32 conversions

All 32-bit integer inputs are supported. When an integer falls between
two FP32 values, the suffix selects which neighbor to return.

| Signed input | Unsigned input | Rounding rule |
| --- | --- | --- |
| `__int2float_rn(x)` | `__uint2float_rn(x)` | Nearest, ties to even |
| `__int2float_rd(x)` | `__uint2float_rd(x)` | Toward negative infinity |
| `__int2float_ru(x)` | `__uint2float_ru(x)` | Toward positive infinity |
| `__int2float_rz(x)` | `__uint2float_rz(x)` | Toward zero |

FP32 represents every integer from −2²⁴ through 2²⁴ exactly.
At 16777217, nearest-even returns 16777216 and rounding up returns
16777218. At 16777219, nearest-even selects 16777220. Rounding
`0xffffffffu` up gives 2³², which is representable in FP32.
The [conversion test](../tests/conversions.hip) checks both signs and
tie parities at each change in spacing, using FP64 distances between
adjacent FP32 values for the CPU reference.

## 32-bit bit operations

`__popc`, `__clz`, `__ffs` and `__brev` operate on one 32-bit word.
The first set bit counts from one at the least significant end. Zero
has no set bits, so `__ffs(0)` gives zero and `__clz(0)` gives 32.
Use `__clz(int(x))` for an unsigned input with Clang validation.
`__int_as_float`, `__uint_as_float`, `__float_as_int` and
`__float_as_uint` reinterpret bits without a numeric conversion.
The [device test](../tests/bits.hip) includes both signs of zero and
normal FP32 values. NaN payload preservation across arithmetic and
subnormal behavior are device dependent.

### Packed dot products

The scalar AMD HIP overloads of `amd_mixed_dot(a, b, acc, saturate)`
treat each 32-bit input word as eight four-bit lanes. Each lane multiplies
the lane at the same position in the other word. The result is the sum
of those eight products plus the 32-bit accumulator.

Use `int` for all three numeric arguments to select signed lanes (−8 to
7), or `unsigned` for all three to select unsigned lanes (0 to 15).
For example, `amd_mixed_dot(0x11111111u, 0x22222222u, 3u, false)`
returns 19. Passing `true` clamps the final result to the destination
integer range. Passing `false` retains the low 32 bits.

For four byte lanes, pass two local `char4` values with an `int`
accumulator, or two `uchar4` values with an `unsigned` accumulator.
`make_char4` and `make_uchar4` keep the low eight bits of each integer
argument and interpret them as signed or unsigned respectively.
The same final saturation rule applies.

```cpp
char4 a = make_char4(-128, 1, 2, 127);
char4 b = make_char4(1, 2, 3, 4);
int result = amd_mixed_dot(a, b, 0, false);  // 388
```

For two 16-bit lanes, use `make_short2(x, y)` with an `int` accumulator
or `make_ushort2(x, y)` with an `unsigned` accumulator. Each constructor
takes the low 16 bits of each argument. The signed form interprets the
lanes as two’s-complement values.

```cpp
short2 a = make_short2(-32768, 32767);
short2 b = make_short2(1, -1);
int result = amd_mixed_dot(a, b, 10, true);  // -65525
```

For short pairs, Aurora retains the low 32 bits of the sum of the two
products before adding the accumulator. Saturation applies to the
accumulator addition. The unsigned cases, including intermediate sums
that wrap, matched native HIP on gfx1151. For portability, keep the
intermediate sum within the 32-bit range of the chosen signedness.
In particular, avoid a signed dot of two pairs whose four components
are all −32768.

Byte and short vectors are local dot operands only. Component access,
general vector operators and buffer parameters for these types are
unsupported. The [packed vector test](../tests/device_ops.hip) covers
negative lanes, truncated inputs, unsigned partial sums above 2³²−1
and both accumulator limits.

Integer shaders use 32-bit bitfield extraction and arithmetic. On FP16
devices, `amd_mixed_dot(half2, half2, float, bool)` widens the lanes to
FP32 for the dot product and addition. Both flag values preserve finite
out-of-unit-range results on the tested gfx1151 device. Aurora follows
that behavior. Nonfinite inputs and FP16 overflow are unverified.
The [packed dot test](../tests/intrinsics.hip) checks both signednesses
and both saturation modes against a CPU reference with wide accumulators.

### Unsigned bitfields

`__bitextract_u32(word, offset, width)` returns the selected bits
right-aligned and zero-extended. `__bitinsert_u32(base, value, offset, width)`
replaces the selected field of `base` with the low bits of `value`.
Both calls take and return 32-bit unsigned values. Bit zero is the
least significant bit.

```cpp
unsigned field = __bitextract_u32(0xabcd1234u, 8u, 8u);       // 0x12
unsigned word = __bitinsert_u32(0xabcd1234u, 0x56u, 8u, 8u); // 0xabcd5634
```

The AMD HIP helpers use the low five bits of both offset and width.
A width of 32 therefore selects zero bits. Extraction returns zero
and insertion leaves the base unchanged in that case. Aurora clips
fields at bit 31. For portable extraction keep the masked offset plus
width at or below 32, since the AMD SDK implementation can otherwise
shift by an invalid count. The [bitfield test](../tests/bitops.hip)
compares the results with a bit-by-bit CPU reference.

### Funnel shifts

Each intrinsic takes three unsigned 32-bit arguments `(lo, hi, shift)`.
Treat `hi` and `lo` as the high and low halves of a single word. Left
shifts return the high half of the shifted word and right shifts return
the low half. The count either wraps modulo 32 or clamps to 32.

| Intrinsic | Count | Result at 0 | Result at 32 |
| --- | --- | --- | --- |
| `__funnelshift_l` | Wrapped | `hi` | `hi` |
| `__funnelshift_lc` | Clamped | `hi` | `lo` |
| `__funnelshift_r` | Wrapped | `lo` | `lo` |
| `__funnelshift_rc` | Clamped | `lo` | `hi` |

Passing the same word for both halves implements a rotation with either
wrapped intrinsic. The shader uses only 32-bit operations and handles
the endpoints before shifting. The [funnel shift test](../tests/funnel.hip)
compares all four forms with a 64-bit CPU reference.

### Integer averages, distances and byte selection

For 32-bit `int` operands, `__hadd(a, b)` rounds the average toward
negative infinity and `__rhadd(a, b)` rounds toward positive infinity.
For example, averaging −4 and 1 gives −2 and −1 respectively.
`__uhadd` and `__urhadd` take and return `unsigned`. The implementation
avoids overflow even when both inputs are near the same limit.
Only the integer overload of `__hadd` is supported.

`__sad(a, b, c)` compares signed `int` inputs and `__usad(a, b, c)`
compares unsigned inputs. Both add the absolute difference to the
unsigned accumulator `c` and return an unsigned result modulo 2³².
Aurora subtracts unsigned representations after comparing the signed
operands. The tested AMD SDK header performs signed subtraction first.
For cross-SDK results without `-fwrapv`, keep the absolute signed
difference at or below INT_MAX. The native comparison uses `-fwrapv`
only for this client to exercise the entire range.

`__byte_perm(a, b, selector)` takes three unsigned words. Number the
bytes of `a` from 0 to 3 starting at the least significant byte, then
those of `b` from 4 to 7. Each of the four low nibbles of `selector`
selects a result byte using its low three bits. The lowest nibble
selects the least significant result byte. For example, `0x3210u`
copies `a` and `0x7654u` copies `b`. The
[integer math test](../tests/integer_math.hip) checks these operations
against a CPU reference. No 64-bit shader arithmetic is needed.

### Integer products

| Call | Operands | Result |
| --- | --- | --- |
| `__mulhi(a, b)` | Signed 32-bit | High 32 bits of the signed product |
| `__umulhi(a, b)` | Unsigned 32-bit | High 32 bits of the unsigned product |
| `__mul24(a, b)` | Low 24 bits, sign-extended from bit 23 | Low 32 bits of the product |
| `__umul24(a, b)` | Low 24 bits, zero-extended | Low 32 bits of the product |

Use `int` for signed operands and `unsigned` for unsigned operands.
The AMD HIP SDK returns `int` from both 24-bit intrinsics. Write
`unsigned(__umul24(a, b))` to interpret that word as unsigned.
For example, the low 24 bits of `0x00ffffff` represent −1 for
`__mul24` and 16777215 for `__umul24`.

High-word products use GLSL extended multiplication, so the shader
requires no 64-bit integer feature. The [bit operations test](../tests/bits.hip)
checks signed and unsigned boundary cases against CPU references.

## Launching a translated kernel by address

The generated host wrapper registers the shader, argument layout and
launch requirements for `hipLaunchKernel` and `hipGraphAddKernelNode`.
For a concrete kernel, pass the wrapper address and an array of addresses
of argument variables in declaration order. Pointer arguments need the
address of the pointer variable. The [address test](../tests/kernel_address.hip)
uses this form with a read-only subview and interleaved scalar arguments.

```cpp
void* args[] = {&src, &factor, &dst, &bias, &count};
auto fn = reinterpret_cast<void*>(scale_bias);
hipError_t status = hipLaunchKernel(fn, dim3(3), dim3(64), args, 0, stream);
```

The address must identify a translated kernel in a loaded translation
unit. The caller supplies one valid argument slot per parameter. The
runtime copies 32-bit scalars and pointer values at launch or node creation
and applies the same bounds and feature checks as ordinary launches.
Direct graph nodes accept `kernelParams` with null `extra`. Use the
module API for HIPRTC functions. Taking the address of an arbitrary
template specialization does not itself trigger specialization.
