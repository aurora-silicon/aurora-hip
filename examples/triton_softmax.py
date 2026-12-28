"""Export a fixed-width FP32 row softmax from an actual Triton JIT function."""
import argparse
from pathlib import Path
import subprocess

import triton
import triton.language as tl

from aurora_ttir import lower


@triton.jit
def softmax(x, y, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    i = row * BLOCK + tl.arange(0, BLOCK)
    values = tl.load(x + i)
    shifted = values - tl.max(values, axis=0)
    weights = tl.exp(shifted)
    tl.store(y + i, weights / tl.sum(weights, axis=0))


signature = dict(x='*fp32', y='*fp32', BLOCK='constexpr')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--export', type=Path, required=True)
    args = parser.parse_args()
    source, width = lower(softmax, signature, {'BLOCK': 128})
    if width != 128:
        raise ValueError('unexpected block width')
    helper = Path(__file__).resolve().parents[1] / 'tools/hiprtc-compile'
    args.export.write_bytes(subprocess.check_output([helper], input=source.encode()))
