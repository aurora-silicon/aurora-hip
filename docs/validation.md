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

## 2026-12-28, local revision b40549b

The M1, M4, M5 Max and M5 Ultra each passed the same 31 ARM64 programs
on daily41 and Borealis 2084903cff9. These included the previous 26,
plus attention, test_shuffle, test_vote, test_sparse and test_cusparse.
Each reported 32-lane subgroups, vote and ballot support, and native FP16.
CSR matrix–vector multiplication covered both indexing conventions,
empty rows, descriptor rebinding and graph replay. The CUDA-source client
queued a kernel before its sparse multiply on the same stream.

Across five attention shapes, the largest absolute difference from the
double-precision CPU reference was 1.33 × 10⁻⁶ on M1 and 1.40 × 10⁻⁶
on each other device. The [example](attention.md) includes cached-prefix
causal masking and an unmasked case spanning three key tiles.

The host ran 42 shared Release tests on Framework with the Radeon 8060S,
including NumPy, PyTorch, Triton, independent vote and ballot disabling,
and HIPRTC compilation from virtual headers. A separate static Clang
build passed 35 tests with Clang kernel validation enabled. Only the
compiled programs and module images ran on the Macs. These checks did
not exercise Python or runtime source compilation there.

## 2026-12-28, local revision a7ce988

Framework cross-compiled the header-based RMSNorm example with Clang
kernel validation and the AArch64 GNU host compiler. Both the M4 and
M5 Max passed both 32- and 128-thread specializations on daily41 with
Borealis 2084903cff9. All four runs reported a maximum absolute error of
1.45 × 10⁻⁷ against the double-precision reference. These were targeted
runs of RMSNorm only. The M1 and M5 Ultra did not run these binaries.

Framework passed 42 shared and 35 static tests. Both driver test paths
exercise rejection of a 48-thread configuration, expansion of a header
with a conditional device function and offline module generation.

## 2026-12-28, local revision f949307

The M1, M4, M5 Max and M5 Ultra each ran 37 ARM64 programs successfully
on daily41 with Borealis 2084903cff9. Compared with b40549b the suite
adds two RMSNorm specializations, test_gemv, test_atomics, test_pitched
and test_real_fft. The module client now launches mixed scalar and pointer
arguments from a packed buffer and checks invalid lengths and handles.

Real transforms were checked in both directions against independent CPU
DFTs. The pitched test replays a 137-row graph with unequal strides.
Atomic tests include shared and global memory, signed and unsigned updates
and contention. The Radeon host passed all 46 shared and 39 static tests.
The static build enabled Clang validation. The Macs ran precompiled modules.

## 2026-12-28, local revision 92d704f

The Triton 3.8 frontend ran on Framework and exported the same row
softmax image for all four Macs. The native client ran that image through
the packed HIP module interface on daily41 with Borealis 2084903cff9.
Each device checked 9,088 probabilities, 71 row sums and one output guard.
The maximum absolute error against the double-precision CPU reference
was 2.95 × 10⁻⁸ on M1 and 2.32 × 10⁻⁸ on M4, M5 Max and M5 Ultra.
The Radeon produced 2.23 × 10⁻⁸. This was a targeted softmax test.
It did not run the Triton compiler or Python on the Macs.

## 2026-12-28, local revisions 8a16295 and 38f0507

At 8a16295 all four Apple GPUs ran the exported FP16-input Triton
RMSNorm and ReLU module. For 23 rows at each of 1, 17, 97 and 128 columns,
the largest absolute error against the double-precision reference was
1.35 × 10⁻⁷ on M1 and 1.58 × 10⁻⁷ on M4, M5 Max and M5 Ultra. The
Radeon also reported 1.58 × 10⁻⁷. Input was a half-element subview.

At 38f0507 the M4 and M5 Max passed the combined suite of 39 programs on
daily41 with Borealis 2084903cff9. This included the earlier 37 clients
plus the portable softmax and RMSNorm modules. The M1 and M5 Ultra ran
the individual milestones above, without a combined rerun at 38f0507.

Framework passed 53 shared tests and 39 static tests. The shared suite
includes all three Triton export, validation and native execution paths.
With FP16 disabled separately, the half module exported and validated
and its native execution test skipped as expected. All Python compilation
took place on Framework.

## 2026-12-28, local revision b1feab6

The M1, M4, M5 Max and M5 Ultra each passed the same 42 ARM64 programs
on daily41 with Borealis 2084903cff9. The suite adds test_vectors,
test_scan and test_miopen to the 39-program set above. Vector checks
include eight- and sixteen-byte subviews and v6 module argument masks.
Integer prefix sums cover up to 131,077 elements, in-place operation and
graph replay. The MIOpen client compares direct, grouped and depthwise
convolution and gradients for input, filter and bias with CPU references.

Framework passed 59 shared tests and 42 static tests with Clang validation.
The shared suite includes an independent check with AMD HIP 7.17.0
targeting gfx1151. AMD's compiler built and ran the unmodified vector
addition, attention and vector component clients on the Radeon 8060S.
The scan and MIOpen clients passed syntax checks against the AMD SDK.
Only Aurora's implementation ran their runtime tests.

On Framework the PyTorch convolution classifier completed eight SGD
steps, using 84 MIOpen calls and 25 SGEMMs. Its initial training loss was
1.219054 and validation loss was 0.052030 with 30/30 synthetic examples
correct. The largest absolute difference from eager PyTorch across the
checked tensors was 1.67 × 10⁻⁶. The Macs ran the native convolution and
gradient tests, without the Python training loop.

## 2026-12-28, native revision 9c15c6a and Python through 759f4a4

At b119a7c the M1 passed all 46 programs. The M4, M5 Max and M5 Ultra
returned −4.22018711 × 10⁻⁵ for a one-element softmax gradient whose
reference was zero. A diagnostic run isolated the backward check on the
M4. Preserving the subtraction before exponentiation with `__fsub_rn`
fixed that case without changing the 4 × 10⁻⁵ absolute tolerance.

At 9c15c6a the M1, M4 and M5 Max passed all 46 ARM64 programs on daily41
and Borealis 2084903cff9. Additions were explicit kernel templates,
device-wide rocPRIM reductions, MIOpen softmax and captured attention.
Three attention replays had maximum absolute errors of 4.78 × 10⁻⁸ on
the M1 and 5.27 × 10⁻⁸ on the M4 and M5 Max. The M5 Ultra was occupied
during the rerun and still needs the corrected suite.

Framework passed 46 static tests with Clang validation and 64 shared
tests. AMD HIP also ran the template client and syntax-checked five
library clients. The array and Triton suites passed again after adding
the mapped six-head attention test at 759f4a4. This Python test ran on
the Radeon. Apple GPUs ran the native C++ graph and separate exported
Triton modules.

## 2026-12-28, programs at ab2c0a3 and packer at d2db9d2

The M5 Ultra first passed the corrected 46-program suite. The M1, M4,
M5 Max and M5 Ultra then each passed the same 49 ARM64 executables and
four feature override runs on daily41 with Borealis 2084903cff9. The
new programs check stable rocPRIM selection, ten MIOpen activations
and eight HIP bit operations. Kernel template coverage now combines
types and integer arguments. The attention graph now checks gradients.
The [packer](driver.md#packing-arm64-correctness-tests) validated eight
shaders across four modules. Repacking gave a byte-identical archive.
Corrupting a local copy of the RTC module caused the expected checksum
failure before any executable ran.

Maximum absolute errors over three attention replays against a double
CPU reference were as follows. Gradient errors cover dQ, dK and dV.

| Device and implementation | Output | Gradients |
| --- | ---: | ---: |
| M1, Aurora Vulkan | 4.78e-8 | 1.03e-7 |
| M4, M5 Max and M5 Ultra, Aurora Vulkan | 5.27e-8 | 7.81e-8 |
| Radeon 8060S, Aurora Vulkan | 6.25e-8 | 8.58e-8 |
| Radeon 8060S, AMD HIP and libraries | 5.50e-8 | 7.85e-8 |

An initial AMD graph run faulted after early destruction of library
handles, descriptor and stream. Retaining those resources through
execution resolved the fault with managed buffers unchanged. The
individual resource responsible was not isolated. AMD HIP ran seven
clients including the classifier and attention graph, and syntax-checked
six other library clients. Framework passed 70 shared tests and 49
static tests with Clang validation enabled for the static build.

The Framework PyTorch causal attention model reduced held-out mean
squared error from 0.2063532 to 0.0088067 over 16 SGD steps. Maximum
absolute difference from eager PyTorch was 4.77e-7. This included 98
SGEMMs, 114 batched products, 33 softmax forwards and 16 backwards.
The convolution classifier passed with 118 MIOpen calls including
tanh and its derivative. Python training ran on Framework only.

## 2026-12-28, native programs at f21b778

The M1, M4 and M5 Max passed 53 ARM64 programs and four capability
overrides on daily41 with Borealis 2084903cff9. The new programs cover
pooling, sparse matrix products, a Poisson solver and repeated diffusion.
The template client also exercises inferred types. The pooling client
checks both saved max index formats, two average divisors and overlapping
backward windows. Aurora currently supports 32-bit pooling indices only.

The Poisson solve converged in 77 conjugate gradient steps for 667
unknowns. On each of these Macs, the maximum error against the known
solution was 6.27e-7 and the independently recomputed relative residual
was 1.87e-5. AMD HIP on the Radeon converged in 77 steps with maximum
error 9.39e-7 and relative residual 1.93e-5. The workspace query returned
zero bytes on AMD. Supplying a null workspace in that case resolved an
invalid-value error. The 15-step diffusion example had a maximum absolute
error of 1.61e-7 on each tested implementation.

On Framework, the PyTorch graph classifier made 50 hipSPARSE matrix
products and 74 hipBLAS SGEMMs. After 12 SGD steps the held-out loss
went from 1.149651 to 0.098173 and all 24 withheld labels were correct.
The largest difference from the dense eager CPU implementation was
4.77e-7. This synthetic test includes all vertex features and graph
edges during training. It checks numerical agreement on the Radeon.
The Apple GPU runs used native clients only.

Framework passed all 78 shared tests and 53 static tests with the
driver coverage at 96ecd13. Clang HIP validation was enabled for the
static build. The AMD toolchain independently ran nine unmodified
clients and syntax-checked eight library clients. The M5 Ultra was
reserved during the expanded hardware run. Its latest complete result
remains the 49-program suite described above.

## 2026-12-28, native revision 7017b5c and Python at cc3d9a6

The M5 Ultra passed the previous 53-program suite on rerun. The M1, M4,
M5 Max and M5 Ultra then each passed all 57 ARM64 programs and four
capability overrides on daily41 and Borealis 2084903cff9. New clients
exercise packed half pairs, complex matrix products, real 2D transforms
and a spectral example linking hipFFT with hipBLAS.

The spectral example tests five independent 8 × 16 impulse images and
a Gram matrix of 11 complex signals. Maximum absolute errors were as
follows, with analytic phase and time-domain CPU references respectively.

| Implementation | Impulse bins | Gram entries |
| --- | ---: | ---: |
| M1 Vulkan | 2.40e-7 | 1.37e-6 |
| M4, M5 Max and M5 Ultra Vulkan | 3.37e-7 | 1.26e-6 |
| Radeon 8060S Vulkan | 3.48e-7 | 1.26e-6 |
| Radeon 8060S native ROCm | 2.40e-7 | 1.26e-6 |

Framework passed 85 shared and 57 static tests including Clang validation
on the static build. AMD HIP ran 11 clients and syntax-checked nine more.
With FP16 disabled separately, scalar half and packed half tests skipped
while complex GEMM, 2D real FFT and the spectral example passed.

The spectral filter trained for 16 SGD steps on Framework. Held-out MSE
fell from 0.562228 to 0.000406025. Across all compared tensors the
largest absolute difference from eager CPU PyTorch was 5.96e-7, with 66
hipFFT calls and 49 batched complex products. This is a synthetic
correctness check. The Macs ran native clients, without the Python model.

## 2026-12-28, dense solvers and BF16

At native revision `ffbf555`, M1, M4, M5 Max and M5 Ultra each passed
62 ARM64 programs and four capability overrides on daily41 with Borealis
2084903cff9. The offline module check validated eight Vulkan 1.1 shaders
in four images. The new programs covered BF16 conversion, projection,
triangular solves, Cholesky and ridge regression. Device checks included
graph replay with changed inputs, pivot failure, padded buffers and
order 256. The projection matched all 1,073 reference activations exactly
on each Mac and on the Radeon 8060S through both Vulkan and AMD HIP.

The three-target ridge fit checked the largest absolute component of
the regularized normal-equation residual divided by 257 samples. It
measured 1.59e-7 on each Mac, 2.74e-7 on Radeon Vulkan and 2.18e-7 on
native AMD HIP. AMD's compiler and libraries ran 14 unmodified clients
and syntax-checked 11 more. The Clang-validated static suite passed 62
tests. With 16-bit support disabled, the two BF16 programs skipped,
the FP32 GemmEx and solver cases passed and the PyTorch backend kept
BF16 multiplication in eager PyTorch.

The shared build at `9a13f59` passed 93 tests on Framework. The Python
checks used Radeon Vulkan, including BF16 gradient products, first and
second derivatives of dense solves and mapped NumPy graph replay.
After 16 updates the Gaussian process objective per sample went from
−0.454323 to −1.043604, with prediction RMSE 0.013965. The compiled run
matched eager training and issued 17 factorizations, 64 triangular solves
and one Cholesky solve. Additional mapped checks passed all 16 combinations
of triangle, side, transpose and diagonal. Python was not run on the Macs.

## 2026-12-28, pivoted LU, block votes and HIPRTC name expressions

At `24999c9` the M1, M4 and M5 Max each passed 68 ARM64 clients and four
capability overrides on daily41 with Borealis 2084903cff9. The M5 Ultra
was reserved for other work during these checks. The host validated nine
Vulkan 1.1 shaders from four images. The HIPRTC image included a template
histogram loaded by its resolved symbol and checked at block widths
1, 37 and 128. Compilation took place on Framework. The Macs loaded the
image without running the compiler.

The interval example encoded 100,003 samples into 11,916 runs, verified
every reconstructed sample and detected all 11 deliberate changes.
Integer high-word and 24-bit products covered 225 operand pairs.
The dense solver checks included rectangular LU, replay with changing
pivots, transposed systems, invalid pivots and cuSOLVER source wrappers.
No NVIDIA SDK comparison was performed.

PageRank solved four personalized queries on an 83-node graph and
compared each result with a 200-step double-precision power iteration.
Maximum L1 errors were 2.65e-7 on M1, 2.94e-7 on M4 and M5 Max,
3.35e-7 on Radeon Vulkan and 2.30e-7 on native AMD HIP.

Framework passed 100 shared and 68 static tests. Native AMD HIP ran 18
clients, including a HIPRTC program resolving two explicit specializations
and one plain kernel, and syntax-checked 13 other clients. The PyTorch
PageRank fit recovered 0.8099993 from observations generated with 0.81.
It used 20 LU factorizations and 40 solves. A separate comparison of
16 left and right solves up to order 256 against double precision had
maximum absolute error 9.50e-7. The extended frontend suite passed all
48 tests both with and without Clang validation.

## 2026-12-28, spatial normalization and stable sorting

M5 Ultra first completed the earlier 68-client suite at `2f01e0b`,
including four overrides and a PageRank maximum L1 error of 2.94e-7.
At `e6d6a4d` M1, M4, M5 Max and M5 Ultra each passed 75 ARM64 programs
and four capability overrides on daily41 with Borealis 2084903cff9.
The host validated nine shaders from four module images. Only the
native programs and precompiled modules ran on the Macs.

Each Mac reported a maximum error of 3.99e-7 for channel calibration
and inference. Radeon Vulkan matched that error and native AMD MIOpen
reported 3.07e-7. The voxel example placed 8,197 points in 512 occupied
cells. Stable index order, run counts and FP32 atomic sums matched
the CPU reference on each implementation. Input weights are exact
multiples of 1/16 so every possible partial sum is representable.
The hipCUB test covered nine device operations with 1,031 signed keys.

Framework passed 75 static tests with Clang validation and 111 shared
tests at `e6d6a4d`, including 23 unmodified AMD HIP executions and 15
syntax-only clients. The normalized convolution example trained for
eight steps with 152 MIOpen calls and 25 SGEMMs. It classified 30 of
30 synthetic validation samples correctly and differed from eager
PyTorch by at most 2.38e-6 across compared tensors.

The additional quantile example at `ac72a5d` used 28 GPU sorts in 14
updates. It fitted slope 1.599987 and intercept −0.799987 for samples
generated with 1.6 and −0.8, respectively. Sorting and training through
the Python bridge were checked on Radeon Vulkan only.

After adding the quantile case and the argsort wrapper, all 111 shared
tests other than `native_hip` passed again at `ac72a5d`. The unchanged
native HIP comparison was run in the preceding full suite.

## 2026-12-28, Householder QR and private arrays

At `b61ad90`, M1, M4, M5 Max and M5 Ultra each passed 79 ARM64 programs
and four capability overrides on daily41 with Borealis 2084903cff9.
The host validated nine Vulkan shaders across four module images before
packaging. Native programs covered inferred private array extents,
ordered initialization, graph replay for symmetric rank-k products
and QR, and CUDA source wrappers for the new library calls. No NVIDIA
SDK comparison was run. Each Mac ran the same temporary archive.

The least-squares example fits three signals with a 193 × 13 design
matrix. Every Mac reported maximum orthogonality error 2.03e-6.
Maximum absolute residual gradient divided by sample count was 2.40e-7
on M1 and 1.91e-7 on the other three. The same source reported 2.74e-7
on Radeon Vulkan and 8.69e-8 on native AMD HIP.

Framework passed all 79 static Clang checks and 118 shared checks,
including 25 native AMD executions and 17 additional SDK syntax checks.
The Python examples and mapped graph tests ran on Radeon Vulkan only.
Sixteen differentiable QR steps reduced projection loss from 1.83014
to 0.000863614. The frequency example added at `397593f` recovered
2.45 with mean squared error 8.21e-14. All 11 targeted checks passed
after adding that example. The subsequent 50-case randomized test
also passed. Maximum relative solution and gradient errors against
CPU GELS were 1.06e-6 and 4.85e-6, respectively, on the seeded inputs.
These checks assume full column rank for the solve.

## 2026-12-28, segmented operations and launch bounds

At `c096dd6`, M1, M4, M5 Max and M5 Ultra each passed 86 ARM64
programs and four capability overrides on daily41, Borealis 2084903cff9.
The same archive contained three precompiled Triton modules and a
mixed v7 HIPRTC module. Nine Vulkan shaders passed offline validation.
The Macs ran the precompiled code. Runtime compilation ran on Framework.

The transpose test covered a 53 × 37 matrix, a padded 16 × 17 shared
tile, subviews and partial edge blocks. Direct launches enforced the
product of three block dimensions. The mixed module reported a bound
of 64 for its affine kernel and rejected a 5 × 13 × 1 block. GEAM,
scan by key and reduction by key exercised graph replay. Trajectory
reconstruction matched all 49,161 coordinates across 35 tracks. The
graph Laplacian matched CPU assembly for 36,868 contributions, 16,595
distinct entries and all 769 row sums.

Framework passed 86 static Clang checks. The shared run passed 129 tests
including 29 native AMD HIP executions and 20 additional SDK syntax
checks. Python tests ran on Radeon Vulkan. The motion example recovered
all three gains within 1e-6, with final position loss 2.15e-13.

At `e9aaeb9`, 20 targeted checks passed after extending PyTorch
segment sums and means to feature columns. The variable-length example
classified 36 of 36 held-out synthetic collections correctly and matched
the eager training trajectory. A subsequent seeded test compared 96
segment reductions and their gradients with PyTorch. Maximum absolute
forward error was 1.91e-5. Empty means were compared as NaNs.

## 2026-12-28, 3D FFTs, complex vectors and ROCm source adapters

At `b76248f`, M1, M4, M5 Max and M5 Ultra each passed 94 ARM64
programs and four capability overrides on daily41 with Borealis
2084903cff9. The builds used four precompiled modules with nine
validated Vulkan shaders. Tests covered padded in-place real volumes,
complex transforms, independent DFT references, complex vector graph
replay and rocFFT execution after destroying the captured plan.

All four devices located the circular shift (3, −5, 7) at bin (3, 11, 7).
Maximum absolute error across 4,096 correlations was 5.96e-8 on M1,
2.54e-8 on each other Mac, 5.91e-8 on Radeon Vulkan and 2.98e-8 with
native AMD HIP. The rocFFT client matched the expected complex phase
for all 12 batched forward/inverse plan pairs. Five rocBLAS covariance
matrices agreed with the CPU reference to 6.5e-7.

At `bb941b6`, M1 returned zero for the sine of −1e-12. The corrected
sincosf helper uses the angle magnitude and restores the sign. The M1
passed a focused rerun before the complete four-machine check.
Separately, native AMD gfx1151 returned +0 for expm1f(−0) even with
signed zeros enabled. The SDK comparison reports that specific difference.
Aurora must preserve the negative sign on all tested devices.

Framework passed 94 static tests with Clang validation and 139 shared
tests including 33 AMD executions and 22 SDK syntax checks. The 3D
diffusion fit recovered 0.1149626 for a coefficient of 0.115.
The extended spectral tests at `3378b90` checked six Hermitian wrappers
and 192 batched volume transforms with gradients. Maximum absolute error
in the volume sweep was 1.19e-6. All nine targeted checks passed after
the Hermitian additions. Python runs used Radeon Vulkan.

## 2026-12-28, sampled products and ROCm solver clients

At `33edddf` M4 and M5 Max each passed 101 ARM64 programs and four
capability overrides on daily41 with Borealis `2084903cff9`. The portable
suite used four bundles with nine validated shaders. Both machines
matched 8,245 sampled recommendation scores. The staged sparse and
Cholesky client recovered five signals with maximum absolute error
3.58e-7 and residual 1.64e-6. Both passed the device helper template,
SpMV v2 structure rebinding, padded SDDMM and captured solver tests.
The same two example sources also ran with AMD hipcc on gfx1151.

On Radeon Vulkan at `c46ff90`, the sampled recommendation fit issued 24
SDDMM calls and 48 sparse matrix products. Training RMSE on 2,330
observed ratings fell from 1.38681 to 0.13693. CPU reference checks
covered both factor gradients and every update. Separate PyTorch checks
covered second derivatives and sparse CSR output with stored NaNs.

Framework passed all 101 static Clang checks. All 147 shared checks
passed across runs, including the corrected CSR NaN case and the
downstream package test after adding the missing example header to its
fixture. Native AMD validation ran 36 programs and checked 26 additional
sources against the installed headers. The M1 and M5 Ultra were in use
elsewhere during this checkpoint.

## 2026-12-28, transformer components and mapped Python on Apple GPUs

The native build at `beff314` passed 106 ARM64 programs and four
capability overrides on each of M1, M4, M5 Max and M5 Ultra. All used
daily41 with Borealis `2084903cff9`. Nine shaders in four module
bundles passed validation before packaging. Tests included nested helper
references, activation gradients, the previous sparse and solver clients
and replay of 131,072 log-normal samples. In the 35-token MIOpen client,
maximum absolute errors against double arithmetic were 1.22e-6 for
LayerNorm and 8.89e-7 for RMSNorm on M1, and 1.45e-6 and 1.31e-6 on each
other Mac. The AMD SDK run measured 1.28e-6 and 8.31e-7 respectively.

At `438cd50` each Mac also passed all 39 mapped tests using the existing
Python 3.14.10 and NumPy 2.5.5. The temporary shared-library package
covered graph replay, DLPack, BLAS, transforms, dense solvers, sparse
products, sort, scan, random generation and normalization. A 65,537-row
check verified reused workgroups on inputs with a large common offset.

Framework passed 106 static tests with Clang validation and 155 shared
tests including 39 native AMD executions and 28 SDK syntax checks.
The additional mapped normalization suite and ten related checks passed
in a targeted rerun. On Radeon Vulkan, 18 decoder updates reduced
evaluation loss from 2.364355 to 0.620182, with 81.25% accuracy on the
synthetic cycle task. Maximum absolute difference from eager CPU PyTorch
across logits, losses, gradients and parameters was 1.43e-6. The Mac
runs did not include PyTorch.

## 2026-12-28, training through mapped grouped-query attention

The first single-head decoder at `fc98284` passed 24 checked updates and
46 mapped tests on M1, M4, M5 Max and M5 Ultra. Each machine agreed
with FP64 NumPy within 3.99e-7 across the forward result, input gradient,
all ten parameter gradients and all updated weights.

The [grouped decoder](mapped_attention.md) at `857b6ff` uses four query
heads and two KV heads with rotary embeddings. M1, M4 and M5 Max passed
48 mapped tests and the decoder. Training MSE on one synthetic sequence
went from 0.2258968 to 0.0451080. The largest absolute discrepancy was
8e-7. Resetting the parameters and queuing 24 updates without a host
read between replays also passed. The same three devices passed 110
native programs plus four capability overrides on daily41, Borealis
`2084903cff9`. The portable bundles contained nine validated shaders.
The channel gate example matched its CPU reference within 3.13e-7.
PyTorch ran only on Framework. The Macs used NumPy with the ARM64
shared libraries for training and verification.

Radeon Vulkan initially showed rotary errors up to 4.79e-4 with angles
up to 3,000 radians. After the split-turn reduction in `c2b6b50`, a
separate sweep of 32,768 unit vectors at each of three angle limits
(π, 3,000 and 262,144 radians) had a maximum component error of 3.71e-7
and maximum round-trip error of 2.39e-7. The grouped decoder agreed
with NumPy within 5.39e-7. Independent PyTorch autograd checks covered
four model shapes, including odd head widths and shared KV gradients.

Framework passed 110 static checks with Clang validation, 162 shared
checks and the separate native AMD suite of 42 executions and 29 syntax
checks. That suite includes local constexpr tile dimensions, scalar
C-style casts and the 3,003-element channel gate, which matched the
CPU reference within 2.53e-7 on AMD HIP.

M5 Ultra was reserved elsewhere during the grouped decoder checks.
Its single-head result applies only to the earlier revision.

## 2026-12-28, incremental inference and greedy token feedback

At `bbcddfc` M4 and M5 Max on daily41+ with Vulkan 2084903cff9
each passed 114 programs, four capability overrides, 52 mapped tests,
the training example and [incremental inference](mapped_attention.md#incremental-inference).
The native cached attention test differed from its FP64 reference by
at most 1.45e-7. The full incremental block differed by at most 2.52e-7
over two 141-token sequences with 67 cache slots. With greedy feedback,
all 282 IDs matched the CPU reference on each GPU, with 36 distinct IDs.
The weights and seeds are synthetic. These checks measure correctness.

An earlier M5 Ultra run exposed a stale capture error when all mapped
tests ran in one process. The Aurora path now checks direct launch
status. A regression invalidates capture before queuing decode. M1 and
M5 Ultra were in use during the corrected runs and remain unverified
for this change.

Framework passed 114 Clang-validated static checks and 168 shared checks.
Native AMD HIP on gfx1151 passed 31 syntax checks and 44 executions.
The expanded decoder client was rerun separately on each backend after
adding the greedy tie case. AMD cached attention error was 1.50e-7.
A further [cross-library client](../tests/tensor_extrema.cpp) passed
separately on native AMD HIP, both Aurora host builds, M4 and M5 Max.
It checks all 510 tensor elements and the one-based indices returned
after a tied maximum and a unique minimum.

## 2026-12-28, live HIPRTC on four Apple GPUs and INT4 projections

At `b174291` the M1, M4, M5 Max and M5 Ultra each passed 122 ARM64
programs and four capability overrides on Linux 7.4.0-1-daily41+
with Vulkan 2084903cff9. The [portable suite](driver.md#packing-arm64-correctness-tests)
used `--live-rtc`. Each Mac compiled the module fixture locally and
also loaded its precompiled counterpart. Separate programs checked
nested virtual headers, macro definitions and lowered names. The
mixed template converted floats to integers using a read-only load
and an explicit cast. All four bundles passed host-side SPIR-V
validation for nine shaders.

The four Macs each passed 55 mapped checks, followed by 56 checks at
`8ce05dd` with a new 3 × 4099 by 4099 × 1025 projection. For that case
the inputs and scales are exactly representable binary fractions.
Every result matched dense FP64 multiplication exactly. This checks
both tails and accumulation across 129 groups. It does not measure
the error of rounding arbitrary weights to four bits.

The [streaming example](mapped_attention.md#four-bit-projections)
matched all 282 decisions of each model's CPU reference on all four
GPUs. The FP32 run emitted 36 distinct IDs and the packed run emitted
37. Maximum absolute error for the incremental FP32 block was 2.52e-7.
Cached attention alone reached 1.99e-7 on M1 and 1.45e-7 on the
other three. This includes the previously pending M1 and M5 Ultra
regression checks after an invalidated capture. The sequences and
weights are synthetic. These are correctness tests.

On gfx1151 the native AMD run passed 33 syntax checks and 48 executions.
The driver memory and signed-stride rotation clients also passed in
separate AMD runs. The expanded HIPRTC name-expression test passed
again with the mixed template. The runner now executes the rotation
client in place of its syntax check, for 32 syntax checks and 50
executions on the next complete run.

The installed AMD runtime produced repeated low bytes for captured
pitched 16- and 32-bit fills. Both calls passed outside capture on
that machine. The [typed fill test](../tests/typed_fill.cpp) issues
those two operations directly on AMD and retains the complete graph
test on Aurora. Single-row typed fills and pitched byte fills were
captured on both implementations.

Framework passed all 120 static checks with Clang validation and all
175 shared checks at `8ce05dd`, with native AMD coverage counted separately.

## 2026-12-28, volume transfers and executable graph updates

M4 and M5 Max each passed 129 ARM64 programs, four capability overrides
and live HIPRTC checks at `ccc2db6` on Linux 7.4.0-1-daily41+ with Vulkan
2084903cff9. Both passed 57 mapped checks and the decoder examples.
At `35e2683` both passed all 58 mapped checks, including 192 randomized
volume copies against NumPy slicing. Half deliberately used four-byte
alignment and graph replay. The other half varied offsets, widths and
strides in single bytes. Each comparison covered the entire destination
allocation, including padding and untouched planes.

[Heat diffusion](../examples/heat3d.hip) evolved 7,315 cells for 24 steps.
Maximum absolute error against dense FP64 was 8.29e-8 on both Macs,
Radeon Vulkan and native AMD HIP on gfx1151. The [3D copy test](../tests/volume_memory.cpp)
also exercised a five-plane subregion with 85 rows, nonzero X/Y/Z
coordinates and changed inputs across graph replays.

The [graph controls](../tests/graph_nodes.hip) and [replacement test](../tests/graph_update.hip)
passed on both Macs and both Radeon paths. The mapped decoder cloned
its training sequence and skipped the backward pass and all ten weight
updates, checking the forward output, untouched gradients and unchanged
weights. The original graph then passed the 24 checked and 24 queued
training replays. A separate Radeon Vulkan stress check ran 256 pairs
of clones across all eight enable masks of a three-command chain and
verified storage release.

Framework passed 127 static checks with Clang validation and 182 shared
checks before adding the randomized volume test. The latter passed in a
six-test rerun. Native AMD HIP passed 33 syntax checks and 54 programs,
including symmetric BLAS and graph node controls. The update and heat
clients passed separately, bringing total native executions to 56.
M1 and M5 Ultra were reserved elsewhere during these checks.

### December 28, 2026 – explicit graphs and decoder replay

At ac81465, M1, M4, M5 Max and M5 Ultra each passed 135 native programs,
four capability overrides, live HIPRTC, 58 mapped tests and the decoder
examples on Linux 7.4.0-1-daily41+ with Vulkan Aurora 2084903cff9.
Coverage includes kernel address dispatch, explicit graph nodes and joins,
nested captures, scalar aliases, SYR and cross-channel LRN. Framework passed
133 static and 189 shared checks with Clang validation. AMD gfx1151 passed
34 syntax checks and 60 executions, plus the pitched graph volume case
separately.

At 7cb9372, M4 and M5 Max passed 59 mapped tests and the decoder examples.
One parent graph replay generated 141 steps after closing the child graph.
Both FP32 and Q4 matched every token against the dense FP64 reference.
At 754299d both Macs and both Framework builds also passed the additional
topology rollback and stale nested allocation checks. Those follow-ups
remain unverified on M1 and M5 Ultra. These are correctness checks only.

### December 28, 2026 – graph edits and queued transport

At 802f4b6 the M4 and M5 Max each passed 137 ARM64 programs, four
capability overrides, live HIPRTC, 63 mapped tests and both mapped
decoder examples on daily41 with Vulkan Aurora 2084903cff9. Nine Vulkan
1.1 shaders from four bundles passed validation. FP32 and Q4 generation
each matched all 282 reference tokens. M1 and M5 Ultra were reserved
by another campaign and remain unverified for this revision.

The [transport example](../examples/transport.hip) changed the kernel
arguments for 73 consecutive launches before waiting. All 149,869
samples matched the double-precision reference within 3.28e-7 maximum
absolute error on both Macs, Framework Vulkan and AMD gfx1151. The
[graph tests](../tests/graph_params.hip) checked parameter queries,
replaced allocations, independent snapshots and captured child updates.
The pitched copy case changed the box origin between launches and
verified padding as well as the copied region.

Framework passed 135 static checks with Clang validation and 191 shared
checks at 314223f, followed by 22 shared checks and the static pitched
copy test after the mapped SYR/SYR2 and 3D test additions. A separate
seeded comparison with Python graphlib on 17 nodes matched all edge and
root sets over 2,500 edit batches, including 419 cyclic proposals.
Native AMD HIP passed 34 syntax checks and 62 executions in the suite
before adding transport, then transport and the revised dependency and
volume clients separately. No throughput measurements were taken.

### December 28, 2026 – kernel libraries, symbols and symmetric products

At 5b5c8a4, M4 and M5 Max each passed 140 ARM64 programs, four capability
overrides, live HIPRTC, 67 mapped tests and both decoder examples on Linux
daily41 with Vulkan Aurora 2084903cff9. Both matched 282 reference tokens
per precision for FP32 and Q4. Nine shaders from four bundles passed
Vulkan 1.1 validation. M1 and M5 Ultra were reserved by another campaign.

The kernel library client compiled two kernels, queried parameter offsets,
packed a launch buffer and used a kernel handle for a second launch. At
f34c8d1 both Macs and both Framework builds also passed the reload check.
Old kernel and module handles remained invalid after reloading the same
image. A captured dispatch still ran after both libraries were unloaded.

At dc7875a the two Macs repeated the 67 mapped tests and decoder examples.
Each also passed 12 replays of the least-squares graph using SYRK, SYR2K,
SYMV and GEMV. Maximum absolute error against double-precision residuals
and centered finite differences was 1.48e-6 on both Macs and Framework.

Native HIP on gfx1151 passed 34 SDK syntax checks and 65 executions.
The HIPRTC library client passed separately, as did the expanded strided
SYR2K client. Native rocBLAS returned internal error 6 when recording
device-mode SYR2K. The AMD test therefore calls device-mode SYR2K directly
after each host-mode graph replay. Aurora captured both operations.

Framework passed 138 static checks with Clang validation and 195 shared
checks including the sensitivity example. A separate NumPy comparison
with seed 20261228 covered 96 random batched SYR2K shapes and 466,087
output entries, including the untouched triangle. The largest absolute
error against FP64 was 1.72e-6 or less. These were correctness tests.

### December 28, 2026 – configured launches, external events and atomic counters

At 9302897, the M1, M4 and M5 Max each passed 143 ARM64 programs,
four capability overrides, live HIPRTC and 71 mapped tests on Linux
daily41 with Vulkan Aurora 2084903cff9. This includes the previously
pending M1 checks for graph composition, parameter changes and kernel
libraries. All three matched every one of 282 FP32 and 282 Q4 decoder
tokens. The [whitening example](../examples/mapped_whitening.py) checked
16 input sets with eleven signals each against FP64. Maximum absolute
errors were 1.03e-6 on M1 and 1.13e-6 on M4 and M5 Max.

M4 and M5 Max also passed all 144 programs and four overrides at 5980cdb.
The additions exercise three-dimensional launches with dynamic shared
storage, packed arguments, timed launches of HIPRTC functions and
[atomic bucket scatter](../examples/buckets.hip). All five input sets,
including 8,197 observations in a single bin, passed the permutation
and bucket-boundary checks. Nine shaders in four bundles passed Vulkan
1.1 validation. M1 was reserved again for the expanded tests. M5 Ultra
was occupied throughout this round.

AMD gfx1151 passed 34 native SDK syntax checks and 70 executions. The
expanded launch and HIPRTC library clients and the new bucket example
also passed individually. Device-mode SYMM ran directly on AMD while
Aurora captured both coefficient modes. Timestamp checks establish
ordering and valid timing results only.

At 5980cdb Framework passed 142 static checks with Clang validation
and 200 shared checks. An additional 96 randomized mapped SYMM and TRSM
cases with seed 327 covered both sides, both stored triangles and both
transpose modes. Against FP64, the largest absolute residual across
62,966 entries was below 1.46e-6.

### December 28, 2026 – graph removal, fixed-width types and diagonal scaling

At 1184215, M4 and M5 Max each passed 149 ARM64 programs, four
capability overrides, live HIPRTC and 75 mapped tests on Linux daily41
with Vulkan Aurora 2084903cff9. The FP32 and Q4 decoders each matched
all 282 tokens on both machines. M1 and M5 Ultra were reserved by other
users. The packer validated nine Vulkan 1.1 shaders in four modules.
It built the 64-thread RMSNorm variant from standard input with the
language, header path and workgroup width supplied by a response file.

The [graph removal test](../tests/graph_remove.cpp) checked 276 deletions
across twelve shuffled graphs against an independent edge and root set.
It also checked executable snapshots and clone identity. The
[upload client](../tests/graph_upload.cpp) verified that upload left the
buffer untouched until launch. Aurora also rejected use of freed buffers.
The [fixed-width kernel](../tests/fixed_width.hip) checked negative values
and high-bit unsigned inputs across three workgroups. Live HIPRTC resolved
an explicit std::int32_t specialization to the same symbol as int.

The [robust fit](../examples/mapped_robust.py) used diagonal scaling
and QR to fit five channels from 197 observations. Both machines passed
all eight replays against FP64 least squares. The coefficient error
relative to the known synthetic model fell from 2.565 to 0.01695.

AMD gfx1151 passed 34 native SDK syntax checks and 74 executions in the
batch run. The additional upload client and the expanded shuffled removal
test passed separately. The in-place rocBLAS diagonal product ran directly
on AMD and inside capture on Aurora. The qualified HIPRTC alias check
and invalid resource checks were Aurora-specific.

On Framework, a second mapped DGMM check with seed 1451 exercised
96 random shapes, both sides, broadcast factors and exact in-place
updates. All 3,760,860 FP32 outputs across 384 graph replays matched
NumPy exactly. Clang with warnings as errors successfully scanned the
original RMSNorm source and header, expanded a kernel from standard
input and linked a C++ stream input against the static runtime.
At 84fa92a, Framework passed all 146 static checks with Clang validation
and 205 shared checks, excluding the separately run native AMD suite.
The final driver change only affected host preprocessing and dependency
scans. The ARM64 suite was repacked successfully after that change.

### December 28, 2026 – compiler guards, fast math and triangular products

At 1090a83, M4 and M5 Max each passed 152 ARM64 programs, four
capability overrides, live HIPRTC and 78 mapped checks on Linux daily41
and Vulkan Aurora 2084903cff9. FP32 and Q4 decoders each matched all
282 tokens. M1 and M5 Ultra were reserved during this round.

The [fast math client](../tests/fast_math.hip) exercised twelve intrinsics
and checked signed zero, NaN and infinities separately for saturation.
[Triangular products](../tests/trmm.cpp) covered 48 combinations of side,
stored triangle, transpose, diagonal and output aliasing. The
[matrix-normal example](../examples/mapped_correlated.py) applied two
Cholesky factors to fresh Philox samples on twelve replays. The largest
absolute difference from FP64 was 1.83e-6 on each Mac. On Framework an
additional mapped TRMM test with seed 17739 checked 1,928,802 entries
over 288 replays. Maximum absolute error versus FP64 was below 9.16e-6.

AMD gfx1151 passed 34 syntax checks and 77 native executions in the batch,
including fast math and TRMM. The rocBLAS device coefficient path ran
directly on AMD and in a graph on Aurora. The additional
[guarded kernel](../tests/compiler_guard.hip) selected AMD with the SDK
and Aurora with the local driver. Its offline module passed spirv-val.

Framework passed all 148 static checks with Clang validation and 208
shared checks at 1090a83, excluding the separate AMD batch. The downstream
CMake object test passed with both Ninja and Unix Makefiles. An unchanged
build reused the object, while changing a nested header changed the
kernel's last output from 38 to 49. At 092651e, GCC and Clang both built
and executed a forced device header using -imacros and -include with
warnings treated as errors. Both headers appeared in the dependency file.
The driver and downstream package tests passed again on both builds.
The final forced-include change was checked on Framework only.

### December 28, 2026 – memory queries, integer intrinsics and vector solves

At 70266b4, M4 and M5 Max each passed 155 ARM64 programs, five capability
overrides, live HIPRTC and 82 mapped tests on daily41 with Vulkan Aurora
2084903cff9. The expanded mapped suite at 58af422 passed 83 tests on both
GPUs, including 513-element triangular recurrences. Both decoders matched
all 282 tokens in each precision. M1 and M5 Ultra were reserved.

The [Gaussian process example](../examples/mapped_posterior.py) conditions
42 measurements on 137 observations. Both Macs matched the FP64 reference
over 12 replays with maximum absolute error 2.54e-6. The training example
on Framework matched eager PyTorch with RMSE 0.013965, 32 matrix and 32
vector triangular solves. A separate randomized check with seed 8221 and
orders through 1025 compared 44,624 entries against FP64 products and
known solutions. Maximum absolute errors were 5.81e-6 and 5.73e-6 or less.

Framework passed 152 static checks with Clang validation and 213 shared
checks at 70266b4. The updated array, posterior, training and solver checks
also passed at 58af422. AMD gfx1151 passed 34 SDK syntax checks and 81
executions. The unmodified AMD header's signed subtraction overflowed on
the extreme __sad inputs with default compilation. Only the integer math
test used -fwrapv for the successful batch. Aurora uses unsigned subtraction
after a signed comparison. AMD ran the triangular vector routines directly
and Aurora captured them for replay.

An older shared runtime client ran against the extended device property
library. At 15f2413, a second Vulkan instance independently matched the
reported UUID and coherent heap capacity on Framework, M4 and M5 Max.
The memory tests also ran with the Vulkan budget extension disabled.
Available bytes are estimates and no throughput measurements were taken.

### December 28, 2026 – directed conversions, band storage and graph inspection

At c8f2cc2, M4 and M5 Max each passed 158 ARM64 programs, five capability
overrides, live HIPRTC and 86 mapped tests on daily41 with Vulkan Aurora
2084903cff9. Both passed all 88 mapped tests after the additional graph
checks at 6c29a1f. FP32 and Q4 decoding matched 282 tokens each. M1 and
M5 Ultra were reserved. No timings or throughput comparisons were taken.

The [conversion client](../tests/conversions.hip) checked four rounding
directions for signed and unsigned conversions in both directions. It
compared the integer-to-FP32 results bitwise against adjacent FP32 values
and FP64 distances for 4,629 input words. A separate Framework run added
262,144 words generated by iterating x = 1664525x + 1013904223 modulo
2^32 starting at 82731. Both RADV and native AMD HIP passed. The two
HIPRTC conversion shaders passed spirv-val for Vulkan 1.1.

The [band product client](../tests/gbmv.cpp) exercised rectangular matrices,
signed increments, transpose, zero coefficients and poisoned padding.
Device coefficients were read directly on AMD and during graph replay on
Aurora. A separate Framework run with NumPy seed 47332 checked 174,096
outputs from 864 replays against dense FP64 products. Maximum absolute
error was below 7.54e-6. On both Macs, [banded smoothing](../examples/banded.py)
reduced RMSE from 0.2398 to 0.1137 on a smooth signal and from 0.2540 to
0.1235 on a signal with a jump. The maximum absolute residual after 56
iterations per input was at most 1.08e-6.

The [graph export test](../tests/graph_dot.hip) launched the graph after
writing DOT and verified all 123 outputs. Mapped checks destroyed a
1,024-operation graph while its DOT writer was blocked on a pipe. The
result contained every launch and 1,023 edges. A 12-level graph with
shared children emitted 13 clusters and one kernel. Tests checked the
file contents directly. Graphviz was unavailable on Framework.

Framework passed 155 static checks with Clang validation and 217 shared
checks at c8f2cc2. The array suite passed again at 6c29a1f.
The native AMD gfx1151 batch passed 34 SDK syntax checks and 84
executions, including the same conversion, launch bounds, nested graph
and banded BLAS sources. The occupancy argument on the launch bound is
accepted as a hint and has no Vulkan scheduling effect.

Both Framework builds passed the expanded driver test with Clang
validation. A function-like macro expanded a two-argument launch bound
using a command-line definition. The driver rejected 33 threads, accepted
32 and returned 43 through nested conversion intrinsics.

### December 28, 2026 – stream-ordered memory, symmetric bands and funnel shifts

At 91359d8 the M4 and M5 Max passed 162 programs, five capability overrides
and live HIPRTC on daily41 with Vulkan Aurora 2084903cff9. Both passed
90 mapped tests at c8f59d0. Each decoder matched 282 tokens in FP32 and
Q4. M1 and M5 Ultra were reserved. No performance tests were run.

The [allocator client](../tests/async_alloc.hip) checked cross-stream
event ordering, reuse at a new allocation generation, stale graph
rejection, trimming and 137 queued temporary buffers. The [concurrent
client](../tests/pool_threads.cpp) checked 1,572,864 copied bytes across
four threads sharing one pool with interleaved trims. The budget fallback
counted the same Vulkan reservation once in each of its live, pending
and idle states. The [funnel shifts](../tests/funnel.hip) matched a
64-bit host reference for 2,448 input combinations per operation.

The [heat example](../examples/banded_heat.py) preserved mean temperature
and matched discrete cosine decay on both Macs after 64 steps. Maximum
absolute errors were 5.18e-6 and 3.84e-6 for rates 0.125 and 0.1875.
A separate Framework check with NumPy seed 29537 compared 130,374
outputs from 576 symmetric band replays to dense FP64 products. Maximum
absolute error was below 1.38e-5.

Framework passed 159 static checks with Clang validation and 222 shared
checks at 91359d8. AMD gfx1151 passed 34 SDK syntax checks and 87 executions
in the batch. The added concurrent client and expanded allocation and
memory checks also passed individually on AMD.

At 9928730 the public device attribute values matched all 14 corresponding
AMD SDK entries. Runtime, CUDA and async allocation tests passed again
on both Framework builds and both Macs. These were targeted reruns.
An application compiled against the 8918d47 header read matching UUIDs
from the new shared library without modifying the 128-byte trailing guard.
The runtime test also checked that legacy attribute 88 still queries warp
size while new clients use 88 for pool support.

### December 28, 2026 – private pools, shared arrays and triangular bands

At f7d8640 M4 and M5 Max each passed 166 programs, five capability
overrides, live HIPRTC and 93 mapped tests on daily41 with Vulkan Aurora
2084903cff9. Each decoder matched 282 tokens in FP32 and Q4. M1 and
M5 Ultra remained reserved. No performance comparisons were taken.

The [pool client](../tests/pools.cpp) exercised explicit and current-pool
selection, allocation limits and destruction with outstanding buffers.
Framework compared pool property sizes, offsets and selected enums with
the installed AMD headers. Both layouts used 88 bytes for pool properties.
With memory budgets disabled, 128 additional two-pool cycles on Framework
returned available bytes to baseline. A failed allocation in a capped
pool left the other pool's idle reservation intact. All 256 handles
were distinct.

At dea0a3e the [threaded test](../tests/pool_threads.cpp) alternated
between a shared pool and four private pools. Aurora destroyed each
private pool before its worker synchronized. Both Macs passed eight
consecutive runs. One initial native AMD run exited with signal 11
during the experiment with early teardown. Its cause is unresolved.
The AMD branch now synchronizes before destroying the private pool and
passed 16 consecutive runs. This does not establish early teardown
compatibility on AMD.

The [dynamic alias test](../tests/shared_alias.hip) shared a byte base
across four declarations and three launch sizes. The [atomic test](../tests/shared_atomic.hip)
verified 4,864 prior values returned by contending FP32 adds, plus final
totals after a barrier. Both HIPRTC images passed Vulkan 1.1 validation.

The [beam example](../examples/banded_cholesky.py) checked six moving
loads on 193 nodes against an independent dense FP64 solve. Both Macs
reported maximum absolute displacement error 1.31e-7 and maximum residual
2.91e-7. A separate Framework test with seed 21892 checked 172,128
entries across 112 graph replays with orders through 2,049. Maximum
absolute errors were below 2.95e-6 for products and 2.74e-6 for solves.

Framework passed 163 static and 227 shared tests at f7d8640 and again
at dea0a3e with the expanded concurrent pool test. The native
AMD gfx1151 batch passed 34 syntax checks and 91 executions. The shared
FP32 atomic client also passed separately on AMD.

### December 28, 2026 – driver graph copies, atomics and packed covariance

M4 and M5 Max at 728ce34 and M1 at 8002b45 each passed 171 programs,
five capability overrides, live HIPRTC and 95 mapped tests on Linux
daily41 with Vulkan Aurora 2084903cff9. The FP32 and Q4 decoders each
matched all 282 tokens. M5 Ultra was reserved. These are correctness
results. No performance measurements were taken.

The only change in 8002b45 expanded the [driver copy test](../tests/driver_volume.cpp).
It passed again on M4, M5 Max and both Framework builds. The 1,000
seeded regions transfer 472,290 bytes and check 32,768,000 bytes including
padding. A separate host comparison matched all member offsets, sizes
and alignments of both driver descriptors with the local AMD HIP SDK.
The [graph client](../tests/driver_graph.cpp) changed a source offset
in the executable without altering the original graph. The SDK marks
the context getter deprecated. Aurora supports one primary context.

The [signed shared atomics](../tests/shared_signed.hip) and
[FP32 exchange](../tests/float_exchange.hip) also compiled through HIPRTC.
All three emitted shaders passed Vulkan 1.1 validation. Exchange checked
every prior value and the final value for a 1,088-thread global counter
and two shared counters per block, plus signed zero and a NaN payload.

Each Mac computed projected variance 2.83303 against 2.83304 in FP64
for the [packed covariance example](../examples/packed_covariance.py).
An additional Framework sweep with seed 52082 checked 25,259,360 entries
over 168 graph replays, both triangles and orders through 2,049. Maximum
absolute error was below 4.42e-8 for rank-one updates and 1.76e-6 for
matrix-vector products.

Framework passed 168 static tests with Clang validation and 233 shared
tests at 728ce34, excluding the separately executed AMD suite.
The gfx1151 AMD HIP run passed 34 syntax checks and 97 client executions,
including the expanded copy test. The BLAS client uses direct calls on
AMD and captured operations on Aurora. The driver graph client exercises
graph editing on both.

### December 28, 2026 – live graph construction, packed triangular solves and FP32 tiles

At 3246f5b M1, M4, M5 Max and M5 Ultra each passed 175 programs,
five capability overrides, live HIPRTC and 98 mapped tests. All ran
daily41 with Vulkan Aurora 2084903cff9. Each matched 282 decoder
tokens in FP32 and Q4. These checks measured correctness only.

The [capture client](../tests/capture_info.cpp) combined an explicit
fill with a stream fill and joined both before a copy. A second capture
changed only the middle half of the result. Aurora also checked invalidated
capture rollback, stale ID rejection and snapshots of an active prefix.
An additional Framework test constructed 64 successive captures with
16 independent fills and one join each. The resulting 1,088 nodes and
2,032 edges produced the expected contents on all three replays.

The [generic graph client](../tests/generic_node.hip) checked graph and
executable updates to a fill, kernel and copy. At 593ae8e all four Macs
also passed the extended client with a child graph, empty node and
event pair. On gfx1151 the AMD runtime rejected a generic empty node.
The AMD client passed with the typed empty-node function and the other
six node types using tagged descriptors. Local C++ comparisons with
the AMD SDK matched the sizes and alignments of the generic, kernel,
memcpy, memset and edge structures and the selected member offsets.
This checks structure layouts only.

The [shared tile client](../tests/shared_tile.hip) checked contention,
ordinary access and index side effects. Its HIPRTC shader also passed
Vulkan 1.1 validation. All four Macs fit six [ridge regression targets](../examples/packed_solve.py)
with a maximum coefficient error of 6.86e-7 against FP64. A separate
Framework sweep with seed 10925 covered both triangles, transpose and
unit diagonal modes through order 2,049. Across 320 graph replays and
193,792 values, maximum absolute errors were below 5.79e-6 for packed
products and 4.65e-6 for solves. The CUDA client checks the solve with
a tolerance because dividing by three on Vulkan returned 31.9999981
for an expected 32. It restores exact inputs for the next operation.

Framework passed 172 static checks with Clang validation and 238 shared
checks, including the final rerun at 593ae8e. AMD gfx1151 passed 34
syntax checks and 100 executions in the native batch. The generic node
client passed separately. Both final graph clients passed five consecutive
runs each on AMD. The invalidation and prefix snapshot checks in the
capture client run only on Aurora.

### December 28, 2026 – embedded graph edits, module enumeration, fences and SPR2

At e22e40a the M4 and M5 Max each passed 178 programs, five capability
overrides, live HIPRTC and 100 mapped tests on daily41 with Vulkan
Aurora 2084903cff9. Both matched all 282 decoder tokens in FP32 and
Q4. M1 and M5 Ultra were reserved. No performance comparisons were made.

The [embedded graph client](../tests/child_view.cpp) alternated old
and edited executables after destroying the parent. Aurora also tested
sibling isolation, removal and stale allocation detection. A separate
Framework test changed a fill 128 levels deep, destroyed the parent,
verified that all 128 borrowed handles were retired, and replayed 32
independent snapshots in reverse order.

The [HIPRTC library client](../tests/rtc_library.cpp) enumerated the
module and launched a function by its returned handle. A binary linked
to the earlier C++ spelling of `hipCtxGetCurrent` ran unchanged against
the new shared library with the C entry point. The AMD runtime reported
`hipErrorNotSupported` for `hipCtxSynchronize`. Only that path used
`hipDeviceSynchronize` in the driver graph client.

At 5abded5 the [expanded publication test](../tests/fences.hip) passed
128 launches on each of those Macs and AMD gfx1151. Both HIPRTC shaders
passed Vulkan 1.1 validation. The frontend test checked the emitted
memory scopes, acquire-release semantics and absence of a control
barrier in the standalone fences. System-wide fences remain unsupported.

Both Macs reported lag-one covariance 0.1325 for 49 sensors and 80 pairs,
matching the printed FP64 reference. A separate Framework sweep with
seed 67225 covered both triangles through order 2,049. Across 230 graph
replays and 31,578,420 entries, maximum absolute errors were below
9.64e-8 for rank-two updates and 8.31e-7 for matrix-vector products.

Framework passed all 175 static and 242 shared tests at 5abded5.
The native AMD batch passed 34 syntax checks and 104 client executions.
At 2495d96 the additional [C API test](../tests/test_module_threads.py)
passed three times. Each run used eight workers for 512 module load,
enumeration and unload cycles, checking 1,536 distinct handles and one
primary context.

### Graph user objects and FP32 complex arithmetic

At 55e8088 the M4 and M5 Max each passed 181 programs, five capability
overrides and 103 mapped Python tests on daily41 with Borealis 2084903cff9.
The runs included live HIPRTC, CUDA-source complex arithmetic, HIP device
helpers, complex GEMV and the [graph lifetime test](../tests/user_objects.cpp).
Both FP32 and Q4 decoders matched all 282 tokens. The [beamforming
example](../examples/complex_beam.py) identified all five source angles
among 121 candidates using 37 sensors on each Mac.

Framework passed 178 static and 247 shared tests at the initial complex
and user-object milestone (5d33c21). The AMD gfx1151 batch passed 34
syntax checks and 107 client executions, including the HIP complex and
host reference-count clients. Aurora-specific over-release, update and
queued-destruction checks are excluded from the AMD client. The expanded
lifetime test at cb43492 passed ten times per library configuration with
eight workers and 1,024 clone and transfer cycles per run.

A Framework sweep with NumPy seed 281226 compared 168 complex graph
replays against complex128 products, covering normal, transpose and
adjoint modes through 1,025 by 2,049. The maximum absolute error over
60,445 values was 1.06e-5. Matching batches at cb88dd4 also passed
exact checks on integer-valued inputs with complex scaling.

The CUDA helper addition exposed a frontend assertion that expected
every registered helper in a HIP-only kernel. At 2217a4c the test
checks each language separately and rejects unused helpers. The frontend,
SPIR-V, driver, CUDA and package checks passed in both configurations
after rerunning the corrected test.

### Stream callbacks, bitfields and complex receiver graphs

At fba04d8 the M1, M4, M5 Max and M5 Ultra each passed 184 ARM64
programs, five capability overrides and 104 mapped Python tests on
daily41 with Borealis 2084903cff9. Each machine ran live HIPRTC,
checked 8,192 unsigned bitfield combinations, and passed normal,
transposed and conjugate-transposed strided complex GEMV. Both FP32
and Q4 decoders matched all 282 reference tokens. All 24 peak delays
in the [four-channel radar example](../examples/complex_radar.py)
matched the simulated motion across six graph replays.

Each Mac also ran the [threaded callback client](../tests/test_callback_threads.py).
Eight streams processed 1,024 sequences of GPU fill, host edit, GPU copy
and completion notification. All 2,048 callbacks ran in the expected
per-stream order with the expected data. The [receiver](../examples/receiver.hip)
ran 12 frames of 4,099 samples with a maximum absolute error of 1.18e-6
against the FP64 reference on each Mac, Framework Vulkan and AMD HIP.

The native gfx1151 batch passed 34 syntax checks and 109 client runs.
The receiver passed separately as the 110th client. On the installed
AMD runtime a graph executable parameter edit could change the callback
data of an earlier pending launch. The native client synchronizes before
that edit. Aurora checks the in-flight edit directly, including the
original launch observing the original data. This does not establish
identical behavior across runtimes.

Framework passed all 181 Clang-validated static tests and 252 shared
tests. The shared callback stress client, host node client and receiver
each passed 15 consecutive additional runs. These are correctness checks.
The single physical queue can delay unrelated streams during callbacks.

### Managed ranges, packed dot products and complex outer products

At f191dcf the M1, M4, M5 Max and M5 Ultra each passed 188 ARM64
programs, five capability overrides and 106 mapped Python tests on
daily41 with Borealis 2084903cff9. The [channel estimator](../examples/complex_channel.py)
used six graph replays and 48 pilots for 13 transmitters and nine
receivers. Each GPU matched the complex128 reference and reported
0.698% relative error against the simulated noisy channel's ground truth.

The [INT4 search](../examples/int4_search.hip) matched all 56,705 scores
and all 55 top matches against unpacked CPU arithmetic on those Macs,
Framework and native gfx1151. The scalar intrinsic test covered 2,197
input triples with signed and unsigned lanes and both saturation modes.
The [range model](../tests/test_advice.py) matched 16,384 attribute
comparisons after 4,096 changes on 16 KiB Apple and 4 KiB Framework pages.
These checks cover logical placement hints on coherent memory. No
physical migration or throughput improvement was measured.

Framework passed 185 static and 258 shared tests. A package run that
staged headers during the cuBLAS edits failed to find the new functions.
Both package configurations passed with matching headers and clients.
The AMD SDK passed 34 syntax checks and 113 clients in the native batch.
INT4 search passed separately as client 114. Batch prefetch with an
explicit stream and location start indices {0, 2} reported GPU, GPU and
CPU for three successive ranges on both runtimes. The installed AMD
SDK rejected that probe with a null stream.

At b336ee5 the extended [half-pair test](../tests/packed.hip) passed
on all four Macs, native gfx1151 and both Framework library builds.
For 131 finite pairs the two flag values preserved results outside
[0, 1] within 4e-6 of the CPU calculation. The frontend, SPIR-V,
packed arithmetic, integer intrinsic and INT4 search checks passed
after updating the expected kernel list for the added dot kernel.
The complete suites above precede this targeted extension.

### Batched transfers, signed INT8 convolution and Hermitian covariance

On December 28 at 9543862, Framework passed 189 static tests with
Clang validation and 264 shared tests. Native AMD gfx1151 passed 34
syntax checks and 118 client runs including the separately compiled
INT8 convolution. The randomized batch probe checked 2,144 shuffled
volumes across 37,648 pitched rows, including padding, on both runtimes.

M1, M4 and M5 Max each passed 192 portable programs and 108 mapped
Python tests on Linux with Borealis. Each also passed the randomized
batch probe, five capability overrides and both 282-token decoder
checks. Graph replay produced all 37,145 expected integer convolution
outputs across five frames. The complex covariance example recovered
the simulated source at 24 degrees. M5 Ultra was reserved by another
user and was skipped for this revision.

Batched volumes currently require direct linear storage. The four-byte
vector types used for mixed dot products are local to device code.
These checks establish correctness for the cases exercised, with no
throughput claim.

### Hermitian products, power iteration and short dot products

On December 28 at 0acbd2b, Framework passed all 192 static tests with
Clang validation and 267 shared tests. An earlier shared run mixed a
new Python binding with the old library during development. Rebuilding
the shared library and rerunning the full suite resolved the missing
symbol. The native AMD gfx1151 checks for this revision were targeted
to the mixed dot products, Hermitian products, strided batches and
power iteration. The signed 16-bit case with all four inputs equal to
−32768 remains outside the portable comparison.

M4 and M5 Max each passed 195 ARM64 programs, five capability overrides,
112 mapped tests and both 282-token decoder checks on daily41 with
Mesa 2084903cff9. M1 and M5 Ultra were reserved elsewhere for this run.
Each tested Mac recovered Fourier bin 7 with eigenvalue 8.249998 and
residual norm 2.606e-6. The reference eigenvalue is 8.25. The GPU
computed the powers of all 121 directions in one graph replay and
recovered the 24-degree source. The mixed dot program checked 27,000
results for signed and unsigned 8-bit and 16-bit lanes.

#### Reproducing the imaginary diagonal difference

The optional [diagonal probe](../tests/hemv_diagonal.cpp) multiplies a
vector by an identity matrix of each order from 1 through 257. The
leading dimension stays at 257. Only the imaginary diagonal varies.
The probe checks each result and the unused tail of the destination.

```sh
AURORA_HIP_BUILD_DIR=$PWD/build tools/hipcc tests/hemv_diagonal.cpp -lhipblas -o build/hemv_diagonal
build/hemv_diagonal
```

Aurora passed all 1,028 cases on M4, M5 Max and Framework. With the
installed native AMD hipBLAS on gfx1151, the finite sentinel 57 passed
for both triangles. A NaN sentinel passed for the upper triangle and
failed for 253 of 257 sizes for the lower triangle. This is an observed
difference with this installation. The regular native HIP comparison
uses the finite sentinel while the Aurora test retains NaNs. The
standalone probe returns nonzero on any mismatch.
