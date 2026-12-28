# M5 Ultra and Radeon 8060S HIP comparison

December 28, 2026. Runtime revision 4803dd0. The [benchmark](../tools/compare.hip)
uses identical device-resident inputs and checks results on all three paths.
The [samples](ultra-hip.csv) give microseconds per operation. Each cell below
is the median of 21 samples across three independent processes.

| Operation | Native 8060S (amd) | Aurora 8060S (compare) | Aurora M5 Ultra (ultra) |
|---|---:|---:|---:|
| 256-thread triad and sync | 7.34 | 74.71 | 132.43 |
| FP32 triad, 16,777,216 elements | 897.81 | 992.91 | 200.18 |
| FP32 square GEMM, 1024 | 693.33 | 2508.83 | 803.15 |
| FP16 square GEMM, 1024 | 60.41 | 2447.86 | 799.39 |
| Signed Q4 projection, 1 × 4096 × 4096 | 204.10 | 163.76 | 298.24 |
| Cached attention, 512 positions | 92.33 | 249.32 | 229.96 |

The Ultra ran daily41 with Borealis 2084903cff9 under an exclusive quiet
lease. Framework ran Linux 7.3.10-1-cachyos, RADV 26.3.2 and ROCm 10.2
on gfx1151. Framework is shared. Its process order was native, Aurora,
Aurora, native, native, Aurora. The Ultra ran separately.

An initial five-call warmup gave a much slower first Ultra triad run.
All reported runs use at least 150 ms of warmup per operation and seven
timed samples per process. Wall time includes host submission and completion.
The round trip averages 64 individually synchronized launches per sample.
GEMMs use six calls per synchronization and other samples use 16.
Setup, compilation, uploads and readback are excluded. Effective bandwidth
counts two reads and one write per element, without measuring DRAM traffic.
GEMM counts 2 × 1024³ FLOPs.

GEMM uses each implementation's hipBLAS. Q4 and attention use the same
[HIP kernels](../src/decode.hip) on every platform. Attention has 16 query
heads, four KV heads, width 64, a full cache, no rotary pairs and batch one.
These synthetic constant-input checks do not establish end-to-end model
speed, sustained thermals or general library performance.

## Reproduction

With a Release build of aurora_hipblas in build, run the following from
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
