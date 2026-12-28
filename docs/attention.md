# Scaled dot-product attention

[The HIP example](../examples/attention.hip) computes the forward pass of
multi-head attention in FP32. It needs the Aurora runtime and a C++17
standard library. It has no model weights, dataset or BLAS dependency.

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --target attention
build/attention
```

The program reports the maximum absolute error for each case. It exits
with a failure if any output is nonfinite or differs from a double-precision
CPU reference by more than 0.0002. The reference first computes every
visible score in a row, then evaluates a conventional softmax after
subtracting the row maximum.

## Layout and masking

Q and the output have contiguous row-major shape `[B, H, Q, D]`. K and V
have shape `[B, H, K, D]`. Each query row computes a weighted sum of value
vectors, with weights proportional to `exp(dot(query, key) / sqrt(D))`.

In causal mode, the final `Q` rows of the key sequence correspond to
the supplied queries. Query row `r` sees keys zero through `K - Q + r`,
inclusive. This permits a previously cached prefix. For instance, with
five queries and 131 keys the first query sees 127 keys and the last
sees all 131. Unmasked queries see every key.

## How the kernel keeps intermediate storage small

One 64-thread block processes a query row for one batch and head, producing
up to 64 output features. Each lane scores one key in the current tile.
A shared-memory reduction finds the tile maximum. The block tracks a running
maximum, a softmax denominator and an unnormalized weighted sum.

When a larger score appears, the kernel rescales both previous sums by
`exp(old_max - new_max)`. It then adds this tile's contributions using
`exp(score - new_max)`. All these exponents are nonpositive. The first
tile initializes the maximum directly, including when every score is
negative. The final division produces the normalized result.

Two arrays of 64 floats use 512 bytes of shared memory per block. There
is no global Q-by-K score matrix. For widths above 64, each additional
block of output features recomputes the row's scores.

| Batch | Heads | Queries | Keys | Width | Check |
| ---: | ---: | ---: | ---: | ---: | --- |
| 1 | 1 | 1 | 1 | 1 | Single visible key |
| 2 | 3 | 67 | 67 | 31 | Causal self-attention crossing a tile boundary |
| 1 | 2 | 17 | 137 | 97 | Unmasked rows with large positive scores and increasing tile maxima |
| 2 | 2 | 5 | 131 | 65 | Cached-prefix causal rows with large negative scores |
| 1 | 2 | 13 | 7 | 64 | Unmasked cross-attention with fewer keys than queries |

The example assumes positive dimensions, at least as many keys as queries
in causal mode, finite FP32 dot products and sizes that fit unsigned 32-bit
indices. It omits dropout, arbitrary masks and gradients.

## Captured library calls

Run `./build/attention_graph` to check [cross-attention](../examples/attention_graph.cpp)
using two strided batched hipBLAS matrix products and an in-place MIOpen
softmax. Six heads each process 17 queries and 137 keys with 31 features
and 23 output channels. This variant stores the score matrix. It reuses
the captured graph for three inputs and checks each result on the CPU.

The same graph records four more batched products and MIOpen softmax
backward. The test varies the upstream gradient on every replay and
checks dQ, dK and dV against a double-precision reference. The reference
differentiates each output component directly using the difference
between a value and the weighted row mean. The graph reuses the probability
gradient buffer for the gradient of the unnormalized scores.
