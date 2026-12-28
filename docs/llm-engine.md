# A GPU-resident Llama-style decoder

[llm_engine.hip](../examples/llm_engine.hip) runs a batch of one from prompt
IDs through greedy generation. It creates deterministic synthetic weights,
embeddings and token IDs locally. No tokenizer, checkpoint or download is
required. The results measure inference on the shapes below and say nothing
about language quality.

## Build and run

From the repository root, build the libraries and translate the example
with the in-tree HIP frontend. This standalone build uses the default static
libraries, a C++17 compiler with `_Float16`, Clang, glslc and Vulkan.

```sh
build=$(mktemp -d)
cmake -S . -B "$build" -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=OFF
cmake --build "$build" --target aurora_miopen -j4
AURORA_HIP_VALIDATE_CLANG=1 python3 -B tools/hipvk.py \
    examples/llm_engine.hip "$build/llm_engine.cpp"
c++ -std=c++17 -O3 -Iinclude -Iexamples "$build/llm_engine.cpp" \
    -L"$build" -laurora_miopen -laurora_hipblas -laurora_hip -lvulkan \
    -o "$build/llm_engine"
"$build/llm_engine" --verify
AURORA_HIP_DISABLE_COOPMAT=1 "$build/llm_engine" --verify
"$build/llm_engine" --bench
```

Running without arguments selects verification. `--bench --layers N` changes the decoder
depth from four to 1–32, with memory use growing with depth. A device needs
FP16 storage and arithmetic. The program prints the cooperative matrix
capability and exits with code 77 on devices lacking half support.

To validate the embedded SPIR-V modules before removing the build directory,
run the following with SPIRV-Tools installed.

```sh
python3 -B - "$build/llm_engine.cpp" <<'PY'
import re, struct, subprocess, sys
source = open(sys.argv[1]).read()
kernels = re.findall(r'uint32_t hipvk_code_(\w+)\[\] = \{([^}]+)\}', source)
assert kernels
for name, data in kernels:
    words = [int(x, 16) for x in re.findall(r'0x[0-9a-f]+', data)]
    binary = struct.pack(f'<{len(words)}I', *words)
    subprocess.run(['spirv-val', '--target-env', 'vulkan1.1', '-'],
                   check=True, input=binary)
    print(name, 'OK')
PY
rm -rf "$build"
```

## GPU data flow

* **Prefill** gathers the prompt embeddings and runs two pre-norm residual
  blocks per layer. RMSNorm uses synthetic per-channel gains and epsilon `1e-5`.
  All projections use `hipblasGemmEx` with FP16 operands and results and
  FP32 accumulation. Row-major weights are stored as `[out, in]`.
* **Attention** rotates adjacent Q and K pairs with RoPE base 500,000 and
  transposes the projections to `[heads, sequence, head_dim]`. The same
  kernel expands the rotated keys and values into a per-layer FP32 cache
  with room for the continuation. Causal `auroraFlashAttentionFP16` uses
  cooperative-matrix FlashAttention-2 on supported hardware and a tiled
  fallback otherwise. Each group of query heads shares a single KV head.
* **Residuals and token selection** use `beta=1` on the attention output
  and feed-forward down projections. The feed-forward block computes
  `SiLU(gate) * up`. Final RMSNorm and the LM head run on the last prompt
  row. `auroraGreedy` records the winning token and gathers its embedding
  for the next forward pass.
* **Decode** uses FP32 activations and GGML `auroraLinearQ4_K` or
  `auroraLinearQ8_0` projections throughout, including the LM head.
  `auroraDecode` rotates the new query and key, appends to the cache,
  attends to the visible prefix and increments that layer's cursor.
  One HIP graph captures the entire step through the next embedding.
  Replays use the same pointers and advance the GPU cursors.

All model data stays on the device between embedding lookup and the end of
generation. Verification retains a device logit trace. Only completed runs
read back results. The generator starts from the same signed bytes and
binary scales for both formats. Q8_0 represents the FP16 weights exactly.
Q4_K groups each 16 consecutive byte values into one bin and uses its
center, with six-bit scales and minima per group of 32 weights.

## Verification

Two layers, four query heads, two KV heads and a 512-token vocabulary
exercise both head dimensions. The two shapes use hidden/FFN widths
256/768 and 512/1536. A 65-token prompt crosses tile boundaries. Each
format runs eight autoregressive steps in both eager and graph mode.

The independent CPU path builds its own cache one token at a time, uses
FP64 projections and full stable softmax, and selects its own next inputs.
It uses the intended dense and quantized weights before bit packing.
The test rejects nonfinite values, checks every element against the
absolute error limit and also checks the RMS error of each array. The
first prediction from prefill, all eight subsequent token IDs and every
final cursor must match exactly.

| Comparison | Max absolute limit | RMS limit |
| --- | ---: | ---: |
| All prompt residual rows after the last layer | 0.004 | 0.0008 |
| Last prompt logit vector | 0.004 | 0.0008 |
| All eight decode logit vectors | 0.0006 | 0.00015 |

## Radeon 8060S measurements

AMD Radeon 8060S Graphics (RADV STRIX_HALO), subgroup 64, 2026-12-28.
The benchmark used cooperative matrices, four layers, hidden width 2048,
FFN width 5632, 16 query heads, four KV heads, head dimension 128 and an
8192-token vocabulary.

Times are the median of five wall-clock samples after one warmup.
Prefill includes embedding lookup, all layers, cache population and first
token selection. Each decode sample generates 16 tokens starting at the
listed prompt length, with one stream synchronization at the end. Before
each sample the GPU restores the cursors and selects the first prediction
again from the retained prompt logits. Setup, graph capture, rewind and
readback are outside the timers. Eager and graph token sequences must agree.

| FP16 prompt tokens | ms | tok/s |
| ---: | ---: | ---: |
| 512 | 28.74 | 17812.1 |
| 1024 | 58.71 | 17442.8 |
| 2048 | 100.49 | 20381.0 |

| Weights | Initial context | Eager ms/tok | Eager tok/s | Graph ms/tok | Graph tok/s |
| --- | ---: | ---: | ---: | ---: | ---: |
| Q4_K | 512 | 1.488 | 671.8 | 1.488 | 671.8 |
| Q4_K | 2048 | 3.244 | 308.3 | 3.254 | 307.4 |
| Q8_0 | 512 | 1.732 | 577.4 | 1.733 | 577.2 |
| Q8_0 | 2048 | 3.491 | 286.4 | 3.497 | 286.0 |

Graph replay and eager submission produced the same tokens. The timings
showed no clear graph speedup on this device. These are single-run medians
on a shared machine.

All nine example shader modules passed Clang validation and `spirv-val`.
With cooperative matrices enabled and disabled, every prediction and
cursor matched the FP64 reference. Across both head dimensions, formats
and submission modes, the largest absolute errors were 0.002307 for prompt
hidden states, 0.001532 for prompt logits and 0.000286 for decode logits
(rounded up).
