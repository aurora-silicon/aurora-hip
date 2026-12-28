# Running ROCm hip-tests on Aurora HIP

[run_hip_tests.py](../tools/run_hip_tests.py) builds one executable per
selected upstream Catch2 `.cc` file. Use it to find common compiler blockers
or exercise the files that build. A file can register many Catch2 cases.

## Set up on Linux

Use the [Aurora build prerequisites](../README.md#first-run), Clang++,
Python 3.9+ with PyYAML, CMake 3.20+, `ar` and the NUMA development library
for the memory suite. Use a trusted checkout because discovery evaluates
its CMake files and full runs execute its tests.

From the Aurora HIP repository root, prepare local dependencies in a
separate directory. The pinned hip-tests revision uses Catch2 3.8.1.

```sh
deps=$(mktemp -d)
git clone https://github.com/ROCm/hip-tests.git "$deps/hip-tests"
git -C "$deps/hip-tests" checkout --detach 7ec62e8e3a914bd59de4181e7ce64e5351841477
git clone --depth 1 --branch v3.8.1 https://github.com/catchorg/Catch2.git "$deps/Catch2"
cmake -S "$deps/Catch2" -B "$deps/catch-build" -DCMAKE_BUILD_TYPE=Release \
  -DBUILD_TESTING=OFF -DBUILD_SHARED_LIBS=OFF -DCMAKE_INSTALL_LIBDIR=lib \
  -DCMAKE_INSTALL_PREFIX="$deps/catch2"
cmake --build "$deps/catch-build" --parallel 8 --target install
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --target aurora_hip --parallel 8
```

Keep Aurora's headers and runtime from the same build. The driver searches
the directory passed to `--build-dir` for `libaurora_hip.a` or
`libaurora_hip.so`. Catch2's prefix must contain `include/catch2` and
`lib/libCatch2.a`. Upstream supplies its own main.

## Run

```sh
python3 tools/run_hip_tests.py --hip-tests "$deps/hip-tests" --catch2 "$deps/catch2" \
  --build-dir build --suites errorHandling,stream,event,device --max-per-suite 5 \
  --jobs 8 --timeout 25 --backend hipvk --json smoke.json

python3 tools/run_hip_tests.py --hip-tests "$deps/hip-tests" --catch2 "$deps/catch2" \
  --build-dir build --suites all --probe-only --raw-headers --json probe.json
```

Omit `--suites` for the 24 core suites. `all` scans every suite with a
`CMakeLists.txt` under `catch/unit`. The limit takes the alphabetically first
files per suite. The defaults are eight workers, 25 seconds per test process,
`hipvk` and `CXX=clang++`. For the other backend, see the
[Clang SPIR-V requirements](clang-spv.md) and pass `--backend clang-spv`.
The runner uses temporary directories under `TMPDIR` and removes them on exit.

- `--probe-only` compiles each test source to an object with the real Catch2
  headers. It skips shared objects, linking and execution. A successful
  object counts only in **Compiled**. Use this mode when `hipTestMain` fails.
- Full runs build the five `hipTestMain` sources once into `libhipTestMain.a`.
  The listener object is also linked explicitly for static registration.
  **Compiled** counts linked executables. Exit 0 counts as **Passed** and
  exit 4 as **Skipped**. Other exits, signals and timeouts count as
  **RuntimeFail**. **CompileFail** includes translation, helper and link errors.
- The runner prints the 25 most frequent diagnostics for each failure stage.
  Counts measure affected files, so repeated occurrences in one file count
  once and different messages can overlap. JSON contains the full histograms,
  suite totals and individual file results. The runner exits nonzero on any
  build or runtime failure. A timeout has a null exit code.

## Scope

Discovery evaluates the AMD Linux shared-library branches with `gfx1151`
for feature selection. It reads `TEST_SRC` and `COMMON_SHARED_SRC`, folds
duplicate source variants together, and excludes negative compilation inputs
and helper programs from the denominator. At the pinned revision, the graph
prefetch target overwrites the second graph source list. Discovery corrects
that assignment in memory. The two graph collapse cases run separately with
their upstream environment settings.

The runner invokes `catch/config/parse_config.py` on the upstream YAML
configs to generate both `hip_test_parameters.hh` and `hip_test_config.hh`.
In a private header copy it spells the dependent launch in
`HipTest::launchKernel` as `hipLaunchKernelGGL` so the host compiler can
parse it. The upstream argument validation and assertions remain intact.
Use `--raw-headers` for the original triple-chevron syntax.

Shared helpers such as `streamCommon.cc` compile once. The runner also
links common implementations listed among tests and builds companion
executables named directly in a test. It does not reproduce all CTest
fixtures, ROCm code objects, compiler flag variants or optional SDK probes.
Tests requiring them may fail for setup reasons. Inspect the individual
diagnostics before attributing a failure to the runtime.

## Baseline on 2026-12-28

The raw probe used Aurora headers and `hipvk` from `e0196a594487`, the
hip-tests revision above, Clang 23.1.7, Catch2 3.8.1 and eight workers on
x86-64 Linux. The command above with `--suites all --probe-only --raw-headers`
found 779 standalone files across 42 suites. Five more directories had no
selected targets (`TDM`, `g++`, `gcc`, `gl_interop`, `vulkan_interop`).
All 779 failed to compile. No tests ran. The default 24 suites accounted
for 563 of those files.

The following counts use just the first diagnostic per file. The full
histogram contained 1,238 distinct messages across all suites.

| First diagnostic | Core files | All files |
| --- | ---: | ---: |
| `use of undeclared identifier 'hipErrorPeerAccessAlreadyEnabled'` | 335 | 462 |
| `'hip/hip_cooperative_groups.h' file not found` | 72 | 114 |
| `vectorADD: kernel template requires an explicit launch in the same file` | 74 | 82 |
| `expected __device__ result name(scalar arguments) { ... }` | 17 | 18 |

The first group also reported missing `hipDeviceProp_t` fields such as
`gcnArchName` and `multiProcessorCount`. These errors also blocked
`hipTestMain`. Fixing the shared header path exposes further errors in
individual files. For example, 240 files reported an unknown
`__global__` type and 201 reported an undeclared `threadIdx`.

### Probe and smoke tests with work in progress

A second run used a private snapshot of the in-progress Aurora headers and
tools with the launch spelling adjustment. The SHA-256 prefixes were
`e8095de866e2` for `hip_runtime.h`, `7928fb04da81` for `hip_vmm_arrays.h`,
`c1cc9095a2a6` for `hipcc` and `cb1d919fa8ee` for the supplied runtime.
These measurements describe that snapshot only.

With `--suites all --probe-only`, 110 of 779 files produced objects,
including 88 of 563 in the core suites. Of the 669 failures, 214 first
reported an unknown `hipArray_Format`, 127 first reported an undeclared
`blockIdx` and 114 first reported a missing `hip/hip_cooperative_groups.h`.
Both the Aurora headers and the launch spelling changed from the raw probe,
so the difference cannot be attributed to either change alone.

With `--suites errorHandling,device,event,stream,context,channelDescriptor
--max-per-suite 5 --jobs 5`, the runner built the archive and passed three
of 26 files through `hipvk` (`hipGetErrorName.cc`,
`hipDeviceGetStreamPriorityRange.cc` and `hipMemsetD8.cc`). Thirteen failed
during compilation and ten at link time. No executable failed or skipped.
The prebuilt runtime exported V2 and V3 of the device properties entry
point while these headers requested `auroraHipGetDevicePropertiesV4`.
Two files hit this mismatch. Rebuild the runtime before drawing conclusions
about device support. With `--backend clang-spv --suites errorHandling
--max-per-suite 5`, one file passed (`hipGetErrorName.cc`) and four failed
to build.

### Wave 5 full sweep (2026-12-28)

After integrating the Wave 5 runtime API expansion, VMM/array implementation,
HIPRTC/module conformance updates, and Clang SPIR-V OCML/C++ expansion
(294/294 Aurora CTests passing), full 779-file sweeps across all 42 active
suites on AMD Radeon 8060S (`gfx1151`, `--jobs 12 --timeout 20`) produced:

| Backend | Total | Compiled | Passed | Skipped | RuntimeFail | CompileFail |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `hipvk` (pre-Wave 5 raw) | 779 | 0 | 0 | 0 | 0 | 779 |
| `hipvk` (Wave 5) | 779 | 105 | 54 | 3 | 48 | 674 |
| `clang-spv` (Wave 5) | 779 | 292 | 129 | 20 | 143 | 487 |

Top remaining `clang-spv` blockers identified for the next wave:
- `llvm.readsteadycounter` (`wall_clock64`/`clock64`, 73 files)
- Missing kernel-registry registration for `hipGraphAddKernelNode` / `hipLaunchKernel` (33 runtime failures)
- `AURORA_HIPRTC_COMPILER` / `clang-spv` fallback for HIPRTC tests (21 `rtc` failures)
- 64-bit atomics (`VK_KHR_shader_atomic_int64`) and atomic/volatile loads/stores (36 `atomics` + `memory`/`event` files)
- `hip/hip_cooperative_groups.h`, `hip/device_functions.h`, 64-bit warp shuffles, `unreachable`, and `llvm.amdgcn.ballot.i32`
- `streamCommon.cc` multi-TU `empty_kernel` linkage/registration and `WaitForHostRelease`
- FP64 (`double`) lowering and texture/surface API declarations.

### Wave 6 full sweep (2026-12-28)

After integrating the Wave 6 Clang SPIR-V upgrade (`aurora::KernelRegistration`,
`wall_clock64`/`llvm.readsteadycounter`, 64-bit atomics, atomic/volatile
loads/stores, FP64, zero-arg/narrow kernel layout, 16/64-bit shuffles,
`OpUnreachable`, `ballot.i32`), Vulkan `shaderBufferInt64Atomics`/`shaderFloat64`,
fork-safe `pthread_atfork` runtime lifecycle, `hip_cooperative_groups.h` /
`device_functions.h`, HIPRTC Clang SPIR-V fallback, companion `.code` runner
support, and VMM/array conformance fixes (215/215 static Aurora CTests +
`test_coop_groups` passing), the full 779-file `--backend clang-spv` sweep on
AMD Radeon 8060S (`--jobs 12 --timeout 25`) produced:

| Backend | Total | Compiled | Passed | Skipped | RuntimeFail | CompileFail |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `clang-spv` (Wave 5) | 779 | 292 | 129 | 20 | 143 | 487 |
| **`clang-spv` (Wave 6)** | **779** | **519** | **350** | **48** | **121** | **260** |

Suite highlights: `warp` 13/13 compiled pass, `kernel` 11/11 compiled pass,
`occupancy` 7/7 compiled pass, `streamperthread` 4/4 compiled pass, `context`
4/4 compiled pass, `callback` 3/3 compiled pass, `channelDescriptor` 1/1 pass,
`virtualMemoryManagement` 13/14 pass (fork IPC import passing; only
`hipGetProcAddressVmmApis` missing symbols), `atomics` 25 pass / 7 skip / 1 fail,
`rtc` 20/24 pass, `module` 14/16 pass, `graph` 68/103 pass, `memory` 63 pass /
19 skip, `deviceLib` 30/34 pass, `device` 21/27 pass, `stream` 16/23 pass.

Top remaining `clang-spv` clusters targeted by Wave 7:
- Mutable/external `__device__` globals (25+ files across `graph`, `printf`, `kernel`, `memory`, `module`)
- Host `__half` struct vs `_Float16` ambiguity (`math` 20/20 + `warp` 4 + `deviceLib` FP16/BF16 = 30+ files)
- Missing `texture<>` / `hip/texture_types.h` / `hipModuleGetTexRef` / `HIP_RESOURCE_DESC` / image-query lowering (`texture` 59 + `surface` 6 = 65 files)
- `hipMemPoolPtrExportData` / `hipMemPoolExportToShareableHandle` / `hipPointerSetAttribute` / `hipGraphAddBatchMemOpNode` / `_spt` & `hipGetProcAddress` symbol table gaps (35+ files)
- Compiler SPIR-V gaps: `pointer phi/select across different allocations`, `fence` (void result), `insertelement` vector types, `llvm.usub.sat.i64`, `llvm.memset.p5.i64`, 16-bit atomics, missing FP64/FP16 OCML math (`cospi`, `log10`, `nextafter`, `j0`, `cos_2f16`), `i128`
- Runtime conformance: `graph` (35 RuntimeFails: `hipGraphAddMemcpyNode`/memset `operation not supported`, cycle/capture checks), `memory` (41 RuntimeFails: invalid-arg, `device not ready`/async stream query semantics, capture checks), `stream` (7: non-zero priority range, flags/legacy), `device`/`dynamicLoading` (`hipGetProcAddress` + IPC handles).

### Wave 7 full sweep (2026-12-28)

After integrating all five Wave 7 streams — Clang SPIR-V device/constant/managed
globals (`aurora::SymbolRegistration`), fences, vectors, pointer phi/select,
OCML FP64 math, 16-bit atomics, `i128`, and real-time clock loops; Vulkan 1.1
colocated-descriptor textures and surfaces (`hip/texture_types.h`,
`hip/surface_types.h`, `hip/hip_image_functions.h`, `hipModuleGetTexRef`,
driver `hipTexObject*`); trivially-copyable struct `__half`/`__half2`,
`HIP_vector_type`, `hip_bfloat162`, `hip_fp8.h`, `math_functions.h`,
`hip_deprecated.h`; static-archive `hipGetProcAddress` (~520 symbols + `_spt` +
`hipGetDriverEntryPoint`), module globals (bundle v8), `hipLink*`, `syncthreads`
fixes; and runtime graph/memory/stream/event fixes (including CPU-cached
pinned/managed memory, 688× faster host reads on APU) — all **215/215 Aurora
CTests** and `test_coop_groups` passed on `ewb-pc` (AMD Radeon RX 7900 XTX,
RADV NAVI31).

Full 779-file `--backend clang-spv` sweep on `ewb-pc` (`graph,memory` at
`--jobs 1`, remaining 40 suites at `--jobs 6`, `--timeout 25`):

| Wave | Backend | Total | Compiled | Passed | Skipped | RuntimeFail | CompileFail |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Pre-Wave 5 | `hipvk` | 779 | 0 | 0 | 0 | 0 | 779 |
| Wave 5 | `clang-spv` | 779 | 292 | 129 | 20 | 143 | 487 |
| Wave 6 | `clang-spv` | 779 | 519 | 350 | 48 | 121 | 260 |
| **Wave 7** | **`clang-spv`** | **779** | **744 (95.5%)** | **560 (71.9%)** | **64** | **120** | **35** |

Suite highlights:
- **100% pass/skip across all files:** `virtualMemoryManagement` (14/14),
  `surface` (8/8), `callback` (4/4), `compiler` (4/4), `dynamicLoading` (4/4),
  `library` (4/4), `multiThread` (4/4), `syncthreads` (4/4), `threadfence` (3/3),
  `vector_types` (2/2), `p2p` (2/2 skip), `channelDescriptor` (1/1),
  `hip_specific` (1/1).
- **Zero RuntimeFails among compiled files:** `atomics` (28 pass, 8 skip, 1
  CompileFail), `module` (23 pass, 3 skip, 2 CompileFail), `kernel` (16 pass, 3
  CompileFail), `occupancy` (7 pass, 2 CompileFail), `streamperthread` (5 pass,
  1 CompileFail), `printf` (12 skip, 2 CompileFail).
- **Major jumps:** `texture` 11 → **70/75 pass** (75/75 compiled, 3 upstream-empty,
  1 skip), `graph` 68 → **100/125 pass** (125/125 compiled), `memory` 63 →
  **90/151 pass** (+20 skip, 150/151 compiled), `deviceLib` 30 → **47/64 pass**
  (+1 skip), `stream` 16 → **26/31 pass** (31/31 compiled), `rtc` 20 → **23/26
  pass** (+1 skip, 26/26 compiled), `errorHandling` 5 → **8/9 pass** (9/9
  compiled), `math` 0 → **18/20 compiled** (8 of 13 fails are a single HIPRTC
  error-code mismatch `5 == 6` and 4 are FP32 denormals).
