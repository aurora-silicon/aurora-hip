# Validation record

## 2026-12-28, local revision 9d6a6eb

The M4 MacBook Air ran the following 23 ARM64 programs on Aurora Linux
daily41 with Borealis from Mesa revision 2084903cff9. They exited
successfully. The build host compiled the kernels and cross-compiled
the clients with the GNU AArch64 toolchain. Only executables and two
compiled module images were staged on the test machine.

| Group | Programs | What was checked |
| --- | --- | --- |
| Examples | vector_add, mlp | 10,007 sums and 32 epochs of XOR training against a double CPU implementation |
| Kernel execution | test_dispatch, test_dynamic, test_device, test_reduce, test_subview | 3D launches, specialization and cache reuse, scalar helpers, shared arrays, integer atomics and four-byte subviews |
| Runtime | test_runtime, test_memory, test_host, test_queue, test_graph, test_transfer, test_timing | Lifetime and errors, managed and mapped buffers, row padding, dependent submissions, capture, replay, async copies and event queries |
| Libraries | test_blas, test_fft, test_rand | FP32 BLAS, 1D and 2D complex transforms, raw and transformed random samples against CPU calculations |
| CUDA source | test_cuda, test_cublas, test_cufft, test_curand | Compiled source aliases for vector operations, Gram matrix, complex transform and Philox |
| Module loading | test_rtc, triton_module | Two HIP kernels from a compiled image, plus 4,099 Triton sums and an untouched guard element |

The XOR network classified all 32 synthetic samples correctly. The largest
absolute probability difference from the CPU implementation was
6.17 × 10⁻⁸. The test measures correctness on a small, deterministic task.

Framework used the Radeon 8060S with RADV for host compiler, loader,
package, Triton and PyTorch checks. PyTorch 2.11 CPU ran a separate
three-layer training example through the explicit backend. Its 111
matrix products included forward, input gradient and weight gradient
operations. Twelve SGD steps gave a final training loss of 0.047635
and 40/40 correct synthetic validation samples. Maximum absolute error
in the trained parameters was 5.96 × 10⁻⁸ against eager CPU training.

The M4 checks did not run Python, PyTorch, the Triton frontend or the
runtime compiler process on the Mac. No other Apple GPU generation
was tested at this revision. These are correctness observations,
with no performance comparison or claim of general ROCm compatibility.

## 2026-12-28, local revision 1f180ca

The M4 MacBook Air and M5 Max MacBook Pro each passed 26 ARM64 programs
on daily41 with Borealis 2084903cff9. The set comprised the 23 clients
above plus test_half, test_hgemm and test_gemm_ex. Both devices reported
32 lanes per subgroup and native FP16 support. The runtime-loaded image
also checked mixed half and float subviews with odd element offsets.

The half conversion checks compare 22 bit patterns for both temporary
round trips and stores. They include both signs of zero, subnormal and
normal transitions, ties and overflow. GEMM coverage includes FP16
storage with FP32 accumulation, strided batches, transposes, subviews,
and FP32 coefficients and output through GemmEx. Both Macs ran the
exported FP32 Triton vector addition example. The Triton FP16 adapter
was exercised on Framework only.

The shared Release build on Framework passed 33 CTest entries including
the Python integrations, compiler-image handling with FP16 disabled,
and independent SPIR-V validation. This was a correctness run. No
throughput or device-to-device performance comparison was made.
