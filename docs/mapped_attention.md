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
