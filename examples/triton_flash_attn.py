"""Run or export a single-head FlashAttention-2 forward pass."""
import argparse
from pathlib import Path
import time

import numpy as np
import triton
import triton.language as tl

from aurora_triton import Kernel, compile_image, has_half
from aurora_ttir import lower


@triton.jit
def flash_attn(Q, K, V, Out, seq_len, scale, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
               D: tl.constexpr, CAUSAL: tl.constexpr):
    rows = tl.program_id(0) * BLOCK_M + tl.arange(0, BLOCK_M)
    dim = tl.arange(0, D)
    offsets = rows[:, None] * D + dim[None, :]
    q = tl.load(Q + offsets, rows[:, None] < seq_len, other=0.0)
    maximum = tl.full((BLOCK_M,), -float('inf'), tl.float32)
    denom = tl.zeros((BLOCK_M,), tl.float32)
    acc = tl.zeros((BLOCK_M, D), tl.float32)
    for start_n in range(0, seq_len, BLOCK_N):
        cols = start_n + tl.arange(0, BLOCK_N)
        kv = cols[:, None] * D + dim[None, :]
        k = tl.load(K + kv, cols[:, None] < seq_len, other=0.0)
        scores = tl.dot(q, tl.trans(k)) * scale
        scores = tl.where(cols[None, :] < seq_len, scores, -float('inf'))
        if CAUSAL:
            scores = tl.where(rows[:, None] >= cols[None, :], scores, -float('inf'))
        new_max = tl.maximum(maximum, tl.max(scores, axis=1))
        alpha = tl.exp(maximum - new_max)
        p = tl.exp(scores - new_max[:, None])
        denom = denom * alpha + tl.sum(p, axis=1)
        v = tl.load(V + kv, cols[:, None] < seq_len, other=0.0)
        acc = tl.dot(p.to(v.dtype), v, acc * alpha[:, None])
        maximum = new_max
    tl.store(Out + offsets, acc / denom[:, None], rows[:, None] < seq_len)


def signature(kind):
    return dict(Q='*' + kind, K='*' + kind, V='*' + kind, Out='*fp32', seq_len='i32',
                scale='fp32', BLOCK_M='constexpr', BLOCK_N='constexpr', D='constexpr',
                CAUSAL='constexpr')


TILE = dict(BLOCK_M=16, BLOCK_N=32, D=64)


def reference(q, k, v, causal):
    scores = q.astype(np.float64) @ k.astype(np.float64).T / np.sqrt(q.shape[1])
    if causal:
        scores[np.triu_indices(len(q), 1)] = -np.inf
    p = np.exp(scores - scores.max(axis=1, keepdims=True))
    return (p / p.sum(axis=1, keepdims=True)) @ v.astype(np.float64)


def check(kernel, dtype, causal, size, benchmark):
    import aurora_array as ar

    rng = np.random.default_rng(754)
    shape = (size, TILE['D'])
    grid = triton.cdiv(size, TILE['BLOCK_M'])
    with (ar.Array(shape, dtype) as q, ar.Array(shape, dtype) as k,
          ar.Array(shape, dtype) as v, ar.Array(shape) as out):
        for x in (q, k, v):
            x.numpy()[:] = rng.standard_normal(shape)
        out.numpy().fill(np.nan)
        expected = reference(q.numpy(), k.numpy(), v.numpy(), causal)
        args = (grid, q, k, v, out, size, 1 / np.sqrt(TILE['D']))
        kernel.enqueue(*args)
        ar.synchronize()
        # The second dot rounds the unnormalized probabilities to the V dtype.
        tol = 6e-4 if dtype == np.float16 else 3e-6
        np.testing.assert_allclose(out.numpy(), expected, atol=tol, rtol=tol)
        print(f'{dtype.__name__} S={size} D={shape[1]} causal={causal} verified')
        if benchmark:
            samples = []
            for _ in range(7):
                start = time.perf_counter()
                for _ in range(20):
                    kernel.enqueue(*args)
                ar.synchronize()
                samples.append((time.perf_counter() - start) / 20)
            median = np.median(samples)
            print(f'median of 7 x 20: {median * 1e6:.1f} us, '
                  f'{4 * size**2 * shape[1] / median / 1e12:.3f} TFLOP/s '
                  f'({min(samples) * 1e6:.1f}–{max(samples) * 1e6:.1f} us)')
            np.testing.assert_allclose(out.numpy(), expected, atol=tol, rtol=tol)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--export', type=Path, help='export one kernel (default FP32, non-causal)')
    parser.add_argument('--dtype', choices=('fp16', 'fp32'))
    parser.add_argument('--causal', action=argparse.BooleanOptionalAction)
    parser.add_argument('--benchmark', action='store_true', help='also time S=512 and 1024')
    parser.add_argument('--subgroup', type=int, choices=(32, 64),
                        help='export for a device with this FP16 cooperative subgroup size')
    options = parser.parse_args()
    if options.subgroup and (not options.export or options.dtype != 'fp16'):
        parser.error('--subgroup requires --export and --dtype fp16')
    if options.export:
        source, block = lower(flash_attn, signature(options.dtype or 'fp32'),
                              dict(TILE, CAUSAL=bool(options.causal)), subgroup=options.subgroup)
        options.export.write_bytes(compile_image(source))
        print(f'Exported {options.export} with {block} threads per workgroup')
        return
    for kind in ([options.dtype] if options.dtype else ['fp32', 'fp16']):
        if kind == 'fp16' and not has_half():
            if options.dtype:
                parser.error('FP16 unavailable on this device')
            print('Skipping FP16, unavailable on this device')
            continue
        for causal in ([options.causal] if options.causal is not None else [False, True]):
            with Kernel(flash_attn, signature(kind), dict(TILE, CAUSAL=causal)) as kernel:
                for size in (137, 512, 1024):
                    check(kernel, np.float16 if kind == 'fp16' else np.float32, causal,
                          size, options.benchmark and size >= 512)


if __name__ == '__main__':
    main()
