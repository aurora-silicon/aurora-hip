"""Run or export tiled Triton matrix multiplication with an optional fused activation."""
import argparse
from pathlib import Path
import time

import numpy as np
import triton
import triton.language as tl

from aurora_triton import Kernel, compile_image, coop_subgroup, has_half
from aurora_ttir import lower


@triton.jit
def matmul_kernel(A, B, C, M, N, K, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
                  BLOCK_K: tl.constexpr, ACTIVATION: tl.constexpr):
    rows = tl.program_id(0) * BLOCK_M + tl.arange(0, BLOCK_M)
    cols = tl.program_id(1) * BLOCK_N + tl.arange(0, BLOCK_N)
    acc = tl.zeros((BLOCK_M, BLOCK_N), tl.float32)
    for k in range(0, K, BLOCK_K):
        inner = k + tl.arange(0, BLOCK_K)
        a = tl.load(A + rows[:, None] * K + inner[None, :],
                    (rows[:, None] < M) & (inner[None, :] < K), other=0.0)
        b = tl.load(B + inner[:, None] * N + cols[None, :],
                    (inner[:, None] < K) & (cols[None, :] < N), other=0.0)
        acc = tl.dot(a, b, acc)
    if ACTIVATION == 'relu':
        acc = tl.maximum(acc, 0.0)
    elif ACTIVATION == 'silu':
        acc = acc / (1.0 + tl.exp(-acc))
    tl.store(C + rows[:, None] * N + cols[None, :], acc,
             (rows[:, None] < M) & (cols[None, :] < N))


def signature(kind):
    return dict(A='*' + kind, B='*' + kind, C='*fp32', M='i32', N='i32', K='i32',
                BLOCK_M='constexpr', BLOCK_N='constexpr', BLOCK_K='constexpr',
                ACTIVATION='constexpr')


TILE = dict(BLOCK_M=32, BLOCK_N=32, BLOCK_K=16)


def check(kernel, dtype, activation, m, n, k, benchmark, tile=TILE):
    import aurora_array as ar

    rng = np.random.default_rng(417)
    grid = (triton.cdiv(m, tile['BLOCK_M']), triton.cdiv(n, tile['BLOCK_N']))
    with ar.Array((m, k), dtype) as a, ar.Array((k, n), dtype) as b, ar.Array((m, n)) as c:
        a.numpy()[:] = rng.standard_normal(a.shape) * 0.25
        b.numpy()[:] = rng.standard_normal(b.shape) * 0.25
        c.numpy().fill(np.nan)
        ref = a.numpy().astype(np.float64) @ b.numpy().astype(np.float64)
        if activation == 'relu':
            ref = np.maximum(ref, 0.0)
        elif activation == 'silu':
            ref /= 1.0 + np.exp(-ref)
        args = (grid, a, b, c, m, n, k)
        # The dot carries its FP32 accumulator across K tiles. Allow for
        # the longer accumulation chain when doubling the inner dimension.
        tol = 1.e-5 * max(1, k / 512)
        kernel.enqueue(*args)
        ar.synchronize()
        np.testing.assert_allclose(c.numpy(), ref, atol=tol, rtol=1.e-5)
        print(f'{dtype.__name__} M={m} N={n} K={k} activation={activation} verified')
        if benchmark:
            # Keep mapped tensors resident. Include submission and one wait
            # per batch, excluding compilation, warmup and NumPy reference.
            samples = []
            # Short kernels can finish several batches while the GPU is
            # still ramping up. Warm one full batch before the seven samples.
            repeats = 100
            for _ in range(repeats):
                kernel.enqueue(*args)
            ar.synchronize()
            for _ in range(7):
                start = time.perf_counter()
                for _ in range(repeats):
                    kernel.enqueue(*args)
                ar.synchronize()
                samples.append((time.perf_counter() - start) / repeats)
            elapsed = np.median(samples)
            rate = 2 * m * n * k / elapsed / 1.e12
            print(f'{dtype.__name__} median of 7 x {repeats}: {elapsed * 1.e6:.1f} us, '
                  f'{rate:.3f} TFLOP/s ({min(samples) * 1.e6:.1f}–{max(samples) * 1.e6:.1f} us)')
            np.testing.assert_allclose(c.numpy(), ref, atol=tol, rtol=1.e-5)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--export', type=Path, help='write one bundle offline (default FP32)')
    parser.add_argument('--dtype', choices=('fp32', 'fp16'), help='default runs both precisions')
    parser.add_argument('--activation', choices=('none', 'relu', 'silu'), default='none')
    parser.add_argument('--benchmark', action='store_true', help='time the 512 and 1024 cubed cases')
    parser.add_argument('--subgroup', type=int, choices=(32, 64),
                        help='export for a device with this FP16 cooperative subgroup size')
    options = parser.parse_args()
    if options.subgroup and (not options.export or options.dtype != 'fp16'):
        parser.error('--subgroup requires --export and --dtype fp16')
    constants = dict(TILE, ACTIVATION=options.activation)
    if options.export:
        source, block = lower(matmul_kernel, signature(options.dtype or 'fp32'), constants,
                              subgroup=options.subgroup)
        options.export.write_bytes(compile_image(source))
        print(f'Exported {options.export} with {block} threads per workgroup')
        return
    for kind in ([options.dtype] if options.dtype else ['fp32', 'fp16']):
        if kind == 'fp16' and not has_half():
            if options.dtype:
                parser.error('FP16 unavailable on this device')
            print('Skipping FP16, unavailable on this device')
            continue
        dtype = np.float16 if kind == 'fp16' else np.float32
        if kind == 'fp16' and options.activation == 'none' and coop_subgroup():
            constants = dict(constants, BLOCK_N=64)
        with Kernel(matmul_kernel, signature(kind), constants) as kernel:
            sizes = [(256, 256, 256), (137, 193, 95), (512, 512, 512)]
            if options.benchmark:
                sizes.append((1024, 1024, 1024))
            for m, n, k in sizes:
                check(kernel, dtype, options.activation, m, n, k, options.benchmark and m >= 512, constants)


if __name__ == '__main__':
    main()
