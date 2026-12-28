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
aurora_hip_object(generated/tile.o tile.hip -DLANES=32)
add_executable(tile generated/tile.o)
set_target_properties(tile PROPERTIES LINKER_LANGUAGE CXX)
target_link_libraries(tile PRIVATE AuroraHIP::runtime)
target_link_libraries(add PRIVATE AuroraHIP::runtime AuroraHIP::blas AuroraHIP::solver AuroraHIP::fft AuroraHIP::sparse AuroraHIP::rand AuroraHIP::miopen AuroraHIP::rocprim)
''')
    config = source / 'tile_config.h'
    config.write_text('#define OFFSET 7\n')
    (source / 'kernel.h').write_text(r"""
#include "tile_config.h"
__global__ void tile(unsigned* out) {
    unsigned lane = threadIdx.x;
    out[lane] = lane + OFFSET;
}
""")
    (source / 'tile.hip').write_text(r"""
#include "kernel.h"
#include <cstdio>
int main() {
    unsigned* out;
    if (hipMallocManaged(&out, LANES * sizeof(unsigned))) return 1;
    tile<<<1, LANES>>>(out);
    if (hipGetLastError() || hipDeviceSynchronize()) return 2;
    std::printf("%u\n", out[LANES - 1]);
    return hipFree(out);
}
""")
    (source / 'vector_add.hip').write_bytes((root / 'examples/vector_add.hip').read_bytes())
    run('cmake', '-S', source, '-B', source / 'build', f'-DCMAKE_PREFIX_PATH={prefix}')
    run('cmake', '--build', source / 'build', '--parallel', '2')
    run(source / 'build' / 'add')
    obj = source / 'build/generated/tile.o'
    old_time = obj.stat().st_mtime_ns
    if subprocess.check_output([source / 'build/tile']).strip() != b'38':
        raise RuntimeError('wrong first kernel result')
    run('cmake', '--build', source / 'build', '--target', 'tile')
    if obj.stat().st_mtime_ns != old_time:
        raise RuntimeError('unchanged device source triggered a rebuild')
    config.write_text('#define OFFSET 18\n')
    run('cmake', '--build', source / 'build', '--target', 'tile')
    if subprocess.check_output([source / 'build/tile']).strip() != b'49':
        raise RuntimeError('nested device header did not trigger a rebuild')
    run(sys.executable, '-B', root / 'tests/test_driver.py', build, prefix / 'bin/hipcc')

    # Separate project with conventional SDK targets and no Aurora imports.
    client = source / 'clients'
    client.mkdir()
    (client / 'CMakeLists.txt').write_text('''cmake_minimum_required(VERSION 3.20)
project(clients LANGUAGES CXX)
foreach(lib rocsolver rocsparse rocblas rocfft rocrand)
  find_package(${lib} CONFIG REQUIRED NO_DEFAULT_PATH PATHS "${compat}")
endforeach()
add_executable(restore restore.cpp)
target_link_libraries(restore PRIVATE roc::rocsolver roc::rocsparse)
add_executable(covariance rocblas_covariance.cpp)
target_link_libraries(covariance PRIVATE roc::rocblas)
add_executable(noise noise.cpp)
target_link_libraries(noise PRIVATE roc::rocrand)
add_executable(volume rocfft_volume.cpp)
target_link_libraries(volume PRIVATE roc::rocfft)
''')
    for name in ('device_buffer.hpp', 'noise.cpp', 'restore.cpp', 'rocblas_covariance.cpp', 'rocfft_volume.cpp'):
        (client / name).write_bytes((root / 'examples' / name).read_bytes())
    run('cmake', '-S', client, '-B', client / 'build',
        f'-Dcompat={prefix}/share/aurora-hip/rocm')
    run('cmake', '--build', client / 'build', '--parallel', '2')
    for name in ('noise', 'restore', 'covariance', 'volume'):
        run(client / 'build' / name)
