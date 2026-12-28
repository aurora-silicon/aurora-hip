"""Export an FP16 input, FP32 accumulation RMSNorm and ReLU kernel."""
import argparse
from pathlib import Path
import subprocess

import triton
import triton.language as tl

from aurora_ttir import lower


@triton.jit
def rms_relu(x, out, cols, BLOCK: tl.constexpr):
    col = tl.arange(0, BLOCK)
    i = tl.program_id(0) * cols + col
    value = tl.load(x + i, col < cols, other=0.0).to(tl.float32)
    variance = tl.sum(value * value, axis=0) / cols
    scaled = value * tl.rsqrt(variance + 1.e-5)
    tl.store(out + i, tl.where(value > 0.0, scaled, 0.0), col < cols)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--export', type=Path, required=True)
    args = parser.parse_args()
    signature = dict(x='*fp16', out='*fp32', cols='i32', BLOCK='constexpr')
    source, width = lower(rms_relu, signature, {'BLOCK': 128})
    if width != 128:
        raise ValueError('unexpected block width')
    helper = Path(__file__).resolve().parents[1] / 'tools/hiprtc-compile'
    args.export.write_bytes(subprocess.check_output([helper], input=source.encode()))
