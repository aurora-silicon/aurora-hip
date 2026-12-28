# Training a decoder block with mapped arrays

[The decoder example](../examples/mapped_decoder.py) captures one forward
pass, the derivative of mean squared error, the backward pass and SGD
updates for all ten parameter arrays. Replaying it reads the current
weights and writes the next weights in the same allocations. The inputs,
scores, saved statistics, gradients and weights remain in Vulkan buffers.
NumPy initializes the arrays and checks results through coherent mappings.

Build shared libraries for the host and use Python with NumPy.

```sh
cmake -S . -B build-shared -DBUILD_SHARED_LIBS=ON
cmake --build build-shared --target aurora_hipblas aurora_miopen
PYTHONPATH=python python3 -B examples/mapped_decoder.py
```

## Computation

The input is one sequence of 23 vectors with 32 features. The target at
each position is that vector plus the mean of its prefix. The triangular
mask prevents attention from reading future positions.

1. Apply RMSNorm, then project into four query heads and two shared
   key and value heads, each with eight features.
2. Split the projections into heads. Rotate adjacent pairs in queries
   and keys by position-dependent angles. Apply scaled causal attention,
   merge the results, project and add the input residual.
3. Apply LayerNorm, two width-47 projections, a SiLU gate and an
   elementwise product. Project back to 32 features and add the residual.
4. Differentiate the loss through both branches and both normalization
   passes. Compute each weight gradient before updating any weight.

The first run checks each step against FP64 NumPy. The second starts
from the same weights and submits 24 replays before the first host read.
It checks the final output, input gradient, all ten parameter gradients
and all updated parameters. The reported error measures the fit on this
single sequence. The [autograd test](../tests/test_decoder_autograd.py)
also changes sequences between replays and checks parameter updates
against a separate implementation in PyTorch.

## Mapped attention API

All functions in [aurora_tensor](../python/aurora_tensor.py) accept FP32
[Array](array.md) objects. Allocate storage before capture and synchronize
before accessing data through NumPy.

- `binary(a, b, out, op='add', alpha=1, other=1, beta=0)` computes
  `op(alpha*a, other*b) + beta*out`. Operations are add, mul, min and max.
  Only b can broadcast, using trailing-axis alignment up to rank four.
- `softmax(x, out, log=False)` normalizes the last dimension.
  `softmax_backward(dy, y, dx, log=False)` takes the saved forward output.
- `split_heads(src, out, angles=None)` rearranges (tokens, heads × width)
  into (heads, tokens, width). Optional angles of shape (tokens, pairs)
  rotate the first pairs of adjacent features, in radians. Remaining
  features pass through. `merge_heads(src, out, angles=None)` applies
  the transpose, including inverse rotation when given the same table.
- `attention(q, k, v, probs, out, bias=None, scale=None, enable_gqa=False)`
  computes `softmax(scale * q @ k.T + bias) @ v` per head. The default
  scale is the reciprocal square root of the query width. A broadcast
  additive mask can use negative infinity for excluded entries. Leave
  at least one finite score in every row.
- `attention_backward(dy, q, k, v, probs, dq, dk, dv, ds, scale=None, enable_gqa=False)`
  consumes the saved probabilities and produces four distinct gradient
  arrays. The gradient ds is with respect to the pre-softmax scores.
  Sum it over broadcast axes to obtain a shared bias gradient.

| Array | Shape |
| --- | --- |
| q, dq | Hq × queries × width |
| k, dk | Hkv × keys × width |
| v, dv | Hkv × keys × features |
| probs, ds | Hq × queries × keys |
| out, dy | Hq × queries × features |

A single head can omit the head axis on all arrays. With grouped-query
attention, Hq must be a multiple of Hkv. Consecutive query heads that
share a KV head occupy successive rows of one matrix. The transposed
products in backward sum all contributions to the shared gradients.
This uses the original key and value allocations. Score storage still
scales with the product of query length and key length.

## Incremental inference

Run `PYTHONPATH=python python3 -B examples/mapped_stream.py` with the
same shared build. This example feeds two independent sequences of
141 synthetic vectors through one captured block. A 67-token window
wraps twice. The CPU check uses full attention matrices with both the
future and expired history masked. Every output is checked. The example
synchronizes after each replay to replace the mapped input and read the
output. A second pass adds a linear projection to 257 synthetic logits,
selects the highest-scoring ID per row and gathers that embedding into
the next input. Only the initial inputs come from the host. One parent
graph runs 141 copies of the captured step, followed by a single explicit
synchronization. The runtime submits the child commands in order. The oracle reconstructs
the inputs from the recorded IDs, recomputes the dense block and checks
every decision from the seed onward. This exercises greedy generation
with random weights. It has no tokenizer or model checkpoint.

The [decode operation](../python/aurora_decode.py) accepts either packed
FP32 projection matrices or explicit head axes. Each query head uses
the KV head at its index divided by the group size. The cache shape is
`(batch, kv_heads, capacity, depth)`. Depth ranges from 1 to 256 and
the product of batch and query heads must fit in 65535. The optional
frequency vector supplies radians per token for adjacent pairs starting
at channel zero. The default score scale is the inverse square root of
depth. The [C++ entry point](../include/aurora/decode.h) is an Aurora
extension in the MIOpen library.

Initialize each int32 cursor to zero. A replay stores the new rotated key
and raw value at cursor modulo capacity, attends over all valid slots
including the new one, then increments the cursor. A negative cursor or
INT32_MAX leaves that sequence's cache and cursor untouched and returns
zero attention. Save and restore the previous count to resume a paused
sequence. Resetting to zero starts fresh without clearing the buffers.
Synchronize before editing cursors from the host. Rotary phases use FP32,
so large positions can lose precision.

One 64-thread group per query head accumulates the softmax numerator
and denominator a tile at a time. A new maximum rescales both running
sums. After the window fills, the group scans physical slots directly
because reordering key/value pairs preserves the weighted sum. Temporary
storage per group stays fixed as the window grows.

Call `greedy(logits, embeddings, positions, history, out)` after decode.
The updated cursor chooses column `position - 1` in the int32 history.
Positions outside the history leave the input row and history untouched.
Size history for the full run even when the KV window is shorter.
The maximum uses signed scores, chooses the lowest ID for a tie, skips
NaNs and returns ID zero for a row of NaNs. No softmax is required.

## Four-bit projections

The last pass through [mapped_stream.py](../examples/mapped_stream.py)
stores all seven decoder matrices and the vocabulary projection as signed
four-bit weights. Embeddings, activations, normalization parameters and KV
storage remain FP32. The oracle rounds the original matrices on the CPU
without reading the packed words. It checks decisions against the same
quantized model. Quantization can change the sequence from the FP32 run.

For a row-major matrix with K inputs and N outputs, `pack_q4` returns
`uint32[ceil(K/8), N]` and `float32[ceil(K/32), N]`. Each word holds eight
two's-complement nibbles along K with the first in the low four bits.
Each column has its own scale for each 32-channel group. The host uses
nearest-even rounding with a symmetric range of -7 to 7, unit scale for
an all-zero group and a minimum normal float scale. The GPU also accepts
-8. The final word can contain padding in its unused high bits.

Upload the two arrays once and call `linear_q4(x, packed, scales, out,
beta=0)` in a capture. Each GPU thread accumulates one FP32 output,
applying each scale after its group dot product. A nonzero beta adds
the scaled prior output for residuals. No expanded weight matrix is
allocated on the GPU. The C++ entry point is `auroraLinearQ4` in the
same library as decode. This is an Aurora storage layout.
