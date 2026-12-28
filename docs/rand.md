# Reproducible random initialization

Include `<hiprand/hiprand.h>` and link `aurora_hiprand` or use `hipcc -lhiprand`.
Aurora implements Philox4x32-10 for numerical work. Both
`HIPRAND_RNG_PSEUDO_PHILOX4_32_10` and `HIPRAND_RNG_PSEUDO_DEFAULT` select
that generator. It starts at seed zero and offset zero on the default stream.

For example, given an existing stream and space for 4096 device floats in
`weights`, this initializes them from a normal distribution. Check each status
in application code.

```cpp
hiprandGenerator_t gen{};
hiprandCreateGenerator(&gen, HIPRAND_RNG_PSEUDO_PHILOX4_32_10);
hiprandSetPseudoRandomGeneratorSeed(gen, 1234);
hiprandSetGeneratorOffset(gen, 8192);
hiprandSetStream(gen, stream);
hiprandGenerateNormal(gen, weights, 4096, 0.0f, 0.02f);
hiprandDestroyGenerator(gen);
hipStreamSynchronize(stream);
```

The generator holds a host cursor. GPU launches capture their inputs by value.
Destroying the generator after submission is safe. Keep the output allocation
alive through completion. Serialize calls on the same generator.

## Sequence and offsets

Aurora counts individual 32-bit words. A successful call for `n` elements
consumes `n` words. `hiprandSetGeneratorOffset` sets the absolute starting word
and rewinds there. Reseeding also rewinds to the configured starting word.
Changing streams preserves the cursor. Generation stops at the end of the
64-bit offset space until the cursor is reset.

Word `i` uses lane `i % 4` of the four-word Philox result. The first two
counter words contain the low and high halves of `i / 4`, and the other two
are zero. The key holds the low and high halves of the seed. This describes
Aurora's order. Applications depending on another library's generator ordering
should compare their expected sequences before migrating.

| Call | Output |
| --- | --- |
| `hiprandGenerate` | Unsigned 32-bit words |
| `hiprandGenerateUniform` | FP32 in `(0, 1]`, using `((word >> 8) + 1) / 2^24` |
| `hiprandGenerateNormal` | FP32 Box–Muller pairs, cosine then sine, scaled by the specified standard deviation and shifted by the mean |

Normals require an even count, an 8-byte aligned output pointer, a finite
mean and a finite nonnegative standard deviation. Floating-point math in
the normal transform can vary across GPUs. Each call supports up to
2,147,483,647 outputs, subject to Vulkan storage-buffer limits.

The `rand` test checks the zero-key, zero-counter known answer and compares
seeded results to a CPU implementation using 64-bit products. It covers
partial blocks, split requests, counter carry, cursor exhaustion, exact
uniforms and a double-precision reference for normal samples.
