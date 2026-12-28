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
