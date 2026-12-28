"""Install to a temporary prefix, then build and run a downstream CMake app."""
from pathlib import Path
import subprocess
import sys
import tempfile

root = Path(__file__).resolve().parents[1]
build = Path(sys.argv[1]).resolve()


def run(*cmd):
    subprocess.run(cmd, check=True)


with tempfile.TemporaryDirectory(prefix='Aurora HIP package ') as tmp:
    source = Path(tmp)
    prefix = source / 'prefix'
    run('cmake', '--install', build, '--prefix', prefix)
    (source / 'CMakeLists.txt').write_text('''cmake_minimum_required(VERSION 3.20)
project(consumer LANGUAGES CXX)
find_package(AuroraHIP REQUIRED)
aurora_hip_source(add.cpp vector_add.hip)
add_executable(add add.cpp)
target_link_libraries(add PRIVATE AuroraHIP::runtime AuroraHIP::blas AuroraHIP::solver AuroraHIP::fft AuroraHIP::sparse AuroraHIP::rand AuroraHIP::miopen AuroraHIP::rocprim)
''')
    (source / 'vector_add.hip').write_bytes((root / 'examples/vector_add.hip').read_bytes())
    run('cmake', '-S', source, '-B', source / 'build', f'-DCMAKE_PREFIX_PATH={prefix}')
    run('cmake', '--build', source / 'build', '--parallel', '2')
    run(source / 'build' / 'add')
    run(sys.executable, '-B', root / 'tests/test_driver.py', build, prefix / 'bin/hipcc')
