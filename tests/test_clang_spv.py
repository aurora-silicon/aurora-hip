"""Build and run Clang-generated Vulkan kernels and their host reference checks."""

from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
DRIVER = ROOT / 'tools/hipcc'
CASES = ROOT / 'tests/clang_spv'


def check(build, validator):
    env = dict(os.environ, AURORA_HIP_BUILD_DIR=str(build.resolve()),
               AURORA_HIP_SPIRV_VAL=validator)
    env.pop('AURORA_HIP_CLANG_SPV', None)
    for feature in ('FP16', 'VOTE', 'BALLOT'):
        env.pop('AURORA_HIP_DISABLE_' + feature, None)

    def run(*args, **extra):
        subprocess.run(args, check=True, env={**env, **extra})

    with tempfile.TemporaryDirectory(prefix='clang spv ') as tmp:
        work = Path(tmp)
        fp16 = CASES / 'clang_spv_fp16_structs.hip'
        cpp17 = CASES / 'clang_spv_cpp17_vote.hip'
        vote = ROOT / 'tests/vote.hip'
        special = CASES / 'clang_spv_special_math.hip'
        registration = CASES / 'clang_spv_registration.hip'
        host = CASES / 'clang_spv_host.cc'
        launches = CASES / 'clang_spv_launches.cpp'
        sources = [CASES / 'clang_spv_test.hip', CASES / 'clang_spv_loops_atomics.hip',
                   CASES / 'clang_spv_math.hip', special, host, launches, registration,
                   *(CASES / f'clang_spv_{x}.hip' for x in ('wide', 'globals', 'lowering', 'library_math')),
                   ROOT / 'tests/half.hip', ROOT / 'tests/special_math.hip',
                   fp16, cpp17, vote, ROOT / 'tests/bfloat.hip',
                   ROOT / 'tests/packed.hip', ROOT / 'tests/block_vote.hip']
        sources.extend(ROOT / 'examples' / name for name in
                       ('babelstream.hip', 'flash_attn2.hip', 'flash_attn2_fp16.hip',
                        'heat3d.hip', 'transport.hip', 'int4_search.hip', 'int8_conv.hip'))

        def build_case(source):
            flags = []
            if source in (host, launches):
                flags = ['-x', 'hip', '--offload-arch=gfx1151', '--amdgpu-target=gfx1151',
                         '-fgpu-rdc', '-fno-gpu-rdc', '-mprintf-kind=buffered', '-MMD']
            companion = []
            if source == registration:
                obj = work / 'companion.o'
                run(DRIVER, '--clang-spv', '-O3', '-x', 'hip', '-c',
                    CASES / 'clang_spv_companion.cpp', '-o', obj)
                companion.append(obj)
            run(DRIVER, '--clang-spv', '-O3', *flags, source, *companion, '-o', work / source.stem)

        # Overlap independent compiler invocations. Keep GPU runs serial.
        with ThreadPoolExecutor(max_workers=3) as pool:
            list(pool.map(build_case, sources))
        for source in sources:
            print(f'Checking {source.name}', flush=True)
            exe = work / source.stem
            run(exe)
            if source == vote:
                run(exe, AURORA_HIP_DISABLE_VOTE='1')
                run(exe, AURORA_HIP_DISABLE_BALLOT='1')
            if source == fp16:
                run(exe, AURORA_HIP_DISABLE_FP16='1')
            if source in (fp16, cpp17, special, host):
                native = Path('/opt/rocm/bin/hipcc')
                if native.is_file():
                    run(native, '-std=c++17', '-O2', '--offload-arch=gfx1151', '-x', 'hip', source,
                        '-o', work / 'native')
                    run(work / 'native')
                else:
                    print('Skipping native gfx1151 comparison (no ROCm hipcc)', flush=True)

        # Both parses and the generated host source must see identical
        # definitions, including options that follow the source filename.
        system = work / 'system'
        system.mkdir()
        (system / 'value.h').write_text('#define VALUE 40\n')
        (work / 'settings.h').write_text('#include <value.h>\n#define EXPECTED (VALUE + BIAS)\n')
        source = work / 'flags.hip'
        source.write_text('''
#if defined(REMOVED) || EXPECTED != 42
#error incorrect command line
#endif
#include <hip/hip_runtime.h>
struct Params { int value; };
__global__ void set_value(int* out, Params p) { *out = VALUE + p.value; }
int main() {
    int* out;
    if (hipMallocManaged(&out, sizeof(int))) return 1;
    Params p{BIAS};
    set_value<<<1, 1>>>(out, p);
    if (hipGetLastError() || hipDeviceSynchronize() || *out != EXPECTED) return 2;
    return hipFree(out);
}
''')
        flags = ['-I', work, '-I' + str(ROOT / 'include'), '-DREMOVED', '-U', 'REMOVED', '-D', 'BIAS=2',
                 '-isystem', system, '-include', 'settings.h', '-O0']
        run(DRIVER, source, *flags, '-lhipblas', '-o', work / 'flags', AURORA_HIP_CLANG_SPV='1')
        run(work / 'flags')
        run(ROOT / 'tools/hip_clang_spv.py', *flags,
            '--clang-arg', '-Werror', source, work / 'flags.cpp')

        # Storage defined by another object resolves when the program links.
        source.write_text('''
#include <hip/hip_runtime.h>
extern __device__ int total;
__global__ void add_total(int* x) { *x = total += 2; }
int main() {
    int* out;
    if (hipMallocManaged(&out, sizeof(int))) return 1;
    add_total<<<1, 1>>>(out);
    if (hipGetLastError() || hipDeviceSynchronize() || *out != 42) return 2;
    return hipFree(out);
}
''')
        storage = work / 'storage.hip'
        storage.write_text('#include <hip/hip_runtime.h>\n__device__ int total = 40;\n')
        objects = []
        for path in (source, storage):
            objects.append(work / (path.stem + '.o'))
            run(DRIVER, '--clang-spv', '-fgpu-rdc', '-c', path, '-o', objects[-1])
        run(DRIVER, '--clang-spv', *objects, '-o', work / 'external')
        run(work / 'external')

if __name__ == '__main__':
    check(Path(sys.argv[1]), sys.argv[2])
