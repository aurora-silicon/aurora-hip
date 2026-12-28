# M5 Ultra and Radeon 8060S HIP comparison

December 28, 2026. The [benchmark](../tools/compare.hip) uses identical
device-resident inputs and checks results on all paths. The
[samples](ultra-hip.csv) give microseconds per operation. Each cell below is
the median of 21 samples across three independent interleaved processes.

| Operation | Native 8060S (`amd`) | Aurora 8060S (`compare`) | Aurora M5 Ultra baseline (`ultra_control`) | Aurora M5 Ultra optimized (`ultra`) |
|---|---:|---:|---:|---:|
| 256-thread triad and sync | 7.36 | 14.62 | 132.31 | 130.22 |
| FP32 triad, 16,777,216 elements | 887.17 | 973.79 | 199.24 | 196.02 |
| FP32 square GEMM, 1024 | 693.03 | 265.15 | 801.75 | 110.73 |
| FP16 square GEMM, 1024 | 60.47 | 96.83 | 798.01 | 50.92 |
| Signed Q4 projection, 1 × 4096 × 4096 | 28.81 | 19.68 | 298.52 | 22.61 |
| Cached attention, 512 positions | 45.46 | 56.90 | 229.09 | 108.68 |

Effective throughput from the optimized medians above:

- **FP32 triad bandwidth (201.3 MB/op):** 227 GB/s (Native 8060S), 207 GB/s (Aurora 8060S), **1,027 GB/s** (M5 Ultra, 4.53×).
- **FP32 1024³ GEMM:** 3.10 TFLOPS (Native 8060S), 8.10 TFLOPS (Aurora 8060S), **19.39 TFLOPS** (M5 Ultra, 6.26× native ROCm, 7.24× vs baseline).
- **FP16 1024³ GEMM:** 35.51 TFLOPS (Native 8060S), 22.18 TFLOPS (Aurora 8060S), **42.17 TFLOPS** (M5 Ultra, 1.19× native ROCm, 15.67× vs baseline).
- **Signed Q4 projection (1 × 4096 × 4096):** 28.81 µs (Native 8060S), 19.68 µs (Aurora 8060S), **22.61 µs** (M5 Ultra, 1.27× native ROCm, 13.20× vs baseline).

## M5 Max follow-up (swizzled/prefetched NAX GEMM and fused zero-barrier attention)

Subsequent tuning on **Apple M5 Max (`ewb-m5`, 40-core G17C, 614 GB/s)** with
maxed fans replaced the 64×64 shared-memory cooperative-matrix path with a direct
8-wide L2-swizzled, register-pipelined cooperative-matrix path (zero shared
memory, zero barriers, all four transpose modes) and fused `append_kv` into a
zero-barrier `__shfl_xor` online-softmax `cached_attention` kernel (with a
no-shuffle fallback).

### 21-sample `compare` medians (µs/op, 3 processes)

| Operation | Native 8060S (`amd`) | Aurora 8060S (`compare`) | Aurora M5 Max (`ewb-m5`) | M5 Max / Native ROCm |
|---|---:|---:|---:|---:|
| 256-thread triad and sync | 7.35 | 14.56 | 139.47 | 0.05× |
| FP32 triad, 16,777,216 elements | 896.30 | 966.56 | 378.15 | **2.37×** (533 vs 225 GB/s) |
| FP32 square GEMM, 1024 | 693.31 | 273.49 | 179.29 | **3.87×** (12.0 vs 3.1 TFLOPS) |
| FP16 square GEMM, 1024 | 60.46 | 98.14 | 62.47 | 0.97× (34.4 vs 35.5 TFLOPS; 52.4 TF GPU) |
| Signed Q4 projection, 1 × 4096 × 4096 (8.9 MB) | 30.19 | 19.64 | 27.08 | 1.11× *(8.9 MB fits in 8060S 32 MB MALL)* |
| Cached attention, 512 positions | 22.25 | 20.08 | 32.81 | 0.68× *(~23.8 µs GPU + ~9 µs sync)* |

### Sustained scaling (1024³–4096³ GEMM and 54 MB DRAM-bound Q4)

| Workload | Native 8060S (ROCm 10.2) | Aurora 8060S (RADV) | Aurora M5 Max (Borealis) | M5 Max / Native ROCm |
|---|---:|---:|---:|---:|
| SGEMM 1024³ | 3.09 TFLOPS | 8.11 TFLOPS | **12.01 TFLOPS** | 3.89× *(ROCm gfx1151 SGEMM untuned)* |
| SGEMM 2048³ | 3.26 TFLOPS | 7.69 TFLOPS | **14.09 TFLOPS** | 4.32× |
| SGEMM 4096³ | 3.12 TFLOPS | 9.01 TFLOPS | **14.31 TFLOPS** | 4.59× |
| HGEMM 1024³ | 35.40 TFLOPS | 21.78 TFLOPS | **34.37 TFLOPS** *(52.4 GPU)* | 0.97× |
| HGEMM 2048³ | 38.65 TFLOPS | 22.37 TFLOPS | **52.07 TFLOPS** *(57.6 GPU)* | **1.35×** |
| HGEMM 4096³ | 30.86 TFLOPS | 17.80 TFLOPS | **58.64 TFLOPS** *(62.8 GPU)* | **1.90×** |
| Q4 1 × 4096 × 24576 (54 MB) | 306.2 µs (205.8 GB/s) | 314.7 µs (200.3 GB/s) | **129.6 µs (486.4 GB/s)** | **2.36×** *(vs 2.40× BW ratio)* |

## What changed

1. **Cooperative-matrix and shared-memory tiled GEMM** ([blas_gemm.cpp](../src/blas_gemm.cpp),
   [gemm_shaders.py](../tools/gemm_shaders.py)):
   - Runtime queries `VK_KHR_cooperative_matrix` at device creation (overridable with
     `AURORA_HIP_DISABLE_COOPMAT=1`).
   - FP16 inputs (`hipblasHgemm`, `hipblasGemmEx` FP16→FP16 and FP16→FP32) use 16×16×16
     subgroup cooperative matrices across all four transpose modes and strided batches.
     On M5 Ultra at 2048³, the direct cooperative-matrix path reached 86.2 TFLOPS in
     standalone screening.
   - FP32 GEMM uses 8×8×8 subgroup cooperative matrices where advertised (M5 Ultra) and
     falls back to a portable Vulkan 1.1 shared-memory 64×64 tiled kernel (accelerating
     Radeon 8060S to 8.10 TFLOPS and GPUs without FP32 cooperative matrix).
2. **Batched Vulkan command recording and pooled submission objects** ([dispatch.cpp](../src/dispatch.cpp)):
   - Consecutive dispatches, transfers and timestamps record into one open command buffer
     and recycle completed command pools, descriptor pools and fences. Open batches flush
     on synchronization, status queries, host callbacks or batch capacity.
   - On Radeon 8060S, single-launch roundtrip dropped from 74.71 µs to 14.62 µs (5.1×).
     On M5 Ultra, single-launch synchronized roundtrip remains dominated by the ~120 µs
     GPU firmware fence roundtrip, while 64 batched dispatches in one command buffer
     amortize to 4.61 µs per dispatch.
3. **Decode kernel parallelism and coalescing** ([decode.hip](../src/decode.hip)):
   - `linear_q4` splits the inner reduction across 8 threads per output column across
     32-column workgroups (128 workgroups at `cols=4096`, saturating all 80 M5 Ultra cores).
   - `cached_attention` expands to 256 threads per head with coalesced 8-lane key dot
     products and 4-way split value accumulation. Both native AMD HIP and Aurora HIP ran
     the same updated `src/decode.hip` kernels in the table above.

## Environment and methodology

The Ultra ran `7.4.0-1-daily41+` with `vulkan-aurora` `2084903cff9` under an
exclusive quiet `hwlock` lease, interleaving `ultra_control` (commit `d8dee1c`)
and `ultra` in `control, new, new, control, control, new` order. Framework ran
Linux 7.3.10-1-cachyos, RADV 26.3.2 and ROCm 10.2 on gfx1151, interleaving
`amd` and `compare` in `amd, compare, compare, amd, amd, compare` order.

All reported runs use at least 150 ms of warmup per operation and seven timed
samples per process. Wall time includes host submission and completion. The
round trip averages 64 individually synchronized launches per sample. GEMMs use
six calls per synchronization and other samples use 16. Setup, compilation,
uploads and readback are excluded. Effective bandwidth counts two reads and one
write per element, without measuring DRAM traffic. GEMM counts 2 × 1024³ FLOPs.

These synthetic constant-input checks do not establish end-to-end model speed,
sustained thermals or general library performance.

## Reproduction

With a Release build of `aurora_hipblas` in `build`, run the following from
the repository root. For ARM64 use the cross compiler and corresponding
library directory with its target Vulkan loader. Run on the target GPU.

```sh
python3 -B tools/hipvk.py tools/compare.hip build/compare.cpp
python3 -B tools/hipvk.py src/decode.hip build/decode.cpp
g++ -O3 -std=c++17 -Iinclude build/compare.cpp build/decode.cpp -Lbuild \
    -laurora_hipblas -laurora_hip -lvulkan -o build/compare
build/compare
```

For the AMD comparison, expose only the extension declarations so that
HIP and hipBLAS headers come from the installed SDK.

```sh
mkdir -p build/native
ln -s "$PWD/include/aurora" build/native/aurora
/opt/rocm/bin/hipcc -O3 -std=c++17 --offload-arch=gfx1151 -Ibuild/native \
    -x hip tools/compare.hip src/decode.hip -lhipblas -o build/amd
build/amd
```
