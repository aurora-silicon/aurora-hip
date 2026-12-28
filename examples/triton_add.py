"""Build a portable Vulkan module from a Triton kernel, or execute locally."""
import argparse
from pathlib import Path
import subprocess
import numpy as np
import triton
import triton.language as tl
from aurora_ttir import lower
from aurora_triton import Kernel


@triton.jit
def vector_add(x, y, z, n, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    a = tl.load(x + i, mask=i < n, other=0.0)
    b = tl.load(y + i, mask=i < n, other=0.0)
    tl.store(z + i, a + b, mask=i < n)


signature = dict(x='*fp32', y='*fp32', z='*fp32', n='i32', BLOCK='constexpr')
constants = {'BLOCK': 128}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--export', type=Path, help='write a module without initializing Vulkan')
    options = parser.parse_args()
    if options.export:
        source, block = lower(vector_add, signature, constants)
        if block != constants['BLOCK']:
            raise ValueError('unexpected block size')
        compiler = Path(__file__).resolve().parents[1] / 'tools/hiprtc-compile'
        image = subprocess.check_output([compiler], input=source.encode())
        options.export.write_bytes(image)
        return
    x = np.arange(4099, dtype=np.float32)
    y = x * np.float32(0.125)
    z = np.zeros_like(x)
    with Kernel(vector_add, signature, constants) as kernel:
        kernel.run(triton.cdiv(x.size, kernel.block), x, y, z, x.size)
    np.testing.assert_array_equal(z, x + y)
    print(f'Triton vector addition verified for {x.size} elements')


if __name__ == '__main__':
    main()
