"""Check selected unmodified clients with an independent AMD HIP toolchain."""
from pathlib import Path
import subprocess
import sys
import tempfile


def main():
    compiler, arch = sys.argv[1:]
    flags = [compiler, '-std=c++17', '-x', 'hip']
    if arch:
        flags.append('--offload-arch=' + arch)
    root = Path(__file__).resolve().parents[1]
    # Intentionally omit Aurora include and link flags. The library clients
    # cover Aurora-specific invalid arguments that must not be executed on
    # other implementations, so only compile-check their SDK signatures.
    for source in ('tests/scan.cpp', 'tests/miopen.cpp', 'tests/softmax.cpp',
                   'tests/primitive_reduce.cpp', 'tests/select.cpp', 'tests/activation.cpp',
                   'examples/attention_graph.cpp'):
        subprocess.run([*flags, '-fsyntax-only', root / source], check=True)
    with tempfile.TemporaryDirectory(prefix='native-hip-') as directory:
        for source in ('examples/vector_add.hip', 'examples/attention.hip', 'tests/vectors.hip', 'tests/templates.hip'):
            output = Path(directory) / Path(source).stem
            subprocess.run([*flags, root / source, '-o', output], check=True)
            subprocess.run([output], check=True, timeout=30)


if __name__ == '__main__':
    main()
