"""Time synchronized PyTorch BF16 products with a transposed right operand."""
import argparse
import statistics
import time

import torch
import torch_aurora as aurora


def measure(size):
    # Form inputs before timing and use their rounded BF16 values for the reference.
    rng = torch.Generator().manual_seed(1729)
    a, b = [torch.randn(size, size, generator=rng).bfloat16() for _ in range(2)]
    x, w = a.to("aurora"), b.to("aurora")
    times = []
    aurora.synchronize()
    fallbacks = aurora.cpu_fallback_count()
    for i in range(25):
        start = time.perf_counter()
        y = x @ w.T
        aurora.synchronize()
        elapsed = time.perf_counter() - start
        if i >= 5:
            times.append(elapsed)
    if aurora.cpu_fallback_count() != fallbacks or y.dtype != torch.bfloat16:
        raise RuntimeError("Expected BF16 output without CPU fallback")

    step = size // 32
    ref = a[::step].double() @ b[::step].double().T
    sample = y.cpu()[::step, ::step].double()
    error = (sample - ref).norm().item() / ref.norm().item()
    if not error < 0.005:
        raise RuntimeError(f"Relative error {error} exceeds the BF16 threshold")
    work = 2 * size**3 / 1e12
    print(f"BF16 {size} mean {work / statistics.mean(times):.4f} TFLOP/s "
          f"median {work / statistics.median(times):.4f} relative_error {error:.8f} "
          f"ms {[round(t * 1000, 3) for t in times]}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sizes", type=int, nargs="*", default=[8192])
    args = parser.parse_args()
    if any(n < 32 or n % 32 for n in args.sizes):
        parser.error("sizes must be positive multiples of 32")
    aurora.strict_mode(True)
    for size in args.sizes:
        measure(size)
