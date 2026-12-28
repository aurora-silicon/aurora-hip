"""Exercise hipcc from a working directory outside the source tree."""

import argparse
import os
from pathlib import Path
import subprocess
import shutil
import tempfile

ROOT = Path(__file__).resolve().parents[1]


def check(build_dir, installed):
    env = os.environ.copy()
    if installed:
        driver = installed.resolve()
        env.pop('AURORA_HIP_BUILD_DIR', None)
    else:
        driver = ROOT / 'tools' / 'hipcc'
        env['AURORA_HIP_BUILD_DIR'] = str(build_dir.resolve())

    with tempfile.TemporaryDirectory(prefix='hipcc test ') as temp:
        cwd = Path(temp)

        def run(*args, error=None, source=None):
            proc = subprocess.run(args, env=env, cwd=cwd, text=True, input=source, capture_output=True)
            if error is None:
                ok = proc.returncode == 0
            else:
                ok = proc.returncode != 0 and error in proc.stderr and 'Traceback' not in proc.stderr
            if not ok:
                raise RuntimeError(f'{args} returned {proc.returncode}\n{proc.stdout}{proc.stderr}')
            return proc.stdout

        if 'Aurora HIP' not in run(driver, '--version'):
            raise RuntimeError('unexpected driver version')
        guarded = ROOT / 'tests/compiler_guard.hip'
        run(driver, guarded, '-o', 'guard')
        if 'selected Aurora' not in run(cwd / 'guard'):
            raise RuntimeError('incorrect compiler guard')
        run(driver, '--genco', '-', '-o', 'guard.bundle', source=guarded.read_text())
        if b'\nguarded p ' not in (cwd / 'guard.bundle').read_bytes():
            raise RuntimeError('stdin lost conditionally compiled device code')
        macros = run(driver, '-E', '-dM', '-xhip', '-', source='')
        for name in ('__HIPCC__', '__HIP__', '__HIP_PLATFORM_AURORA__'):
            if f'#define {name} 1' not in macros:
                raise RuntimeError(f'missing {name} in preprocessor output')
        run(driver, '-U__HIPCC__', guarded, '-c', error='expected HIP compiler')
        run(driver, '-xc++', '-', '-c', '-o', 'plain.o',
            source='#ifdef __HIPCC__\n#error leaked HIP macro\n#endif\nint value;')
        run(driver, '-o', error='requires a value')
        run(driver, '-x', error='requires a value')
        run(driver, '-x', 'opencl', error='unsupported input language')
        run(driver, '-', error='standard input requires')
        run(driver, '-xc++', '-', '-', source='', error='can only be read once')
        (cwd / 'loop.rsp').write_text('@loop.rsp')
        run(driver, '@loop.rsp', error='recursive')
        (cwd / 'settings file.rsp').write_text('-x hip -DCOUNT=32 -o "standard input"')
        (cwd / 'options.rsp').write_text('@"settings file.rsp" -')
        (cwd / 'constants.h').write_text('constexpr unsigned count = COUNT;')
        run(driver, '@options.rsp', source=r"""
#include "constants.h"
__global__ void write_index(int* x) { x[threadIdx.x] = int(threadIdx.x); }
int main() {
    int* x;
    if (hipMallocManaged(&x, count * sizeof(int))) return 1;
    write_index<<<1, count>>>(x);
    if (hipDeviceSynchronize() || x[count-1] != 31) return 2;
    return hipFree(x);
}
""")
        run(cwd / 'standard input')
        run(driver, '-xcuda', '-', '-o', 'stdin_cuda', source='int main(){return cudaDeviceSynchronize();}')
        run(cwd / 'stdin_cuda')
        run(driver, '-xc++', '-', '-o', 'stdin_host', source='int main(){return 0;}')
        run(cwd / 'stdin_host')
        # A language selection persists until reset and applies regardless of suffix.
        (cwd / 'forced.cpp').write_text((ROOT / 'examples/vector_add.hip').read_text())
        (cwd / 'host.hip').write_text('int helper() { return 4; }')
        run(driver, '-xc++', '-c', 'host.hip', '-o', 'host.o')
        run(driver, '-c', 'host.hip', '-o', 'hip_host.o')
        run(driver, '-MMD', '-c', 'host.hip', '-o', 'host only.o')
        if r'host\ only.o: host.hip' not in (cwd / 'host only.d').read_text():
            raise RuntimeError('missing host-only HIP dependency rule')
        run(driver, '-x', 'hip', 'forced.cpp', '-xnone', 'host.o', '-o', 'forced')
        run(cwd / 'forced')
        (cwd / 'cuda.txt').write_text('int main() { return cudaDeviceSynchronize(); }')
        run(driver, '-xcuda', 'cuda.txt', '-o', 'forced_cuda')
        run(cwd / 'forced_cuda')
        run(driver, 'missing.hip', error='missing.hip')
        (cwd / 'bad.hip').write_text('__global__ void bad(double* a) {}')
        run(driver, '-c', 'bad.hip', error='unsupported kernel argument')

        # Offline output can be loaded by a plain C++ client with no compiler
        # executable on its runtime search path.
        run(driver, '--genco', ROOT / 'examples/vector_add.hip', '-o', 'add.bundle')
        before = (cwd / 'add.bundle').read_bytes()
        run(driver, '--genco', '-', '-o', 'stdin.bundle', source=(cwd / 'forced.cpp').read_text())
        if (cwd / 'stdin.bundle').read_bytes() != before:
            raise RuntimeError('standard input changed the compiled module')
        run(driver, '--genco', 'bad.hip', '-o', 'add.bundle', error='unsupported kernel argument')
        if before != (cwd / 'add.bundle').read_bytes():
            raise RuntimeError('failed compilation overwrote a good module')
        (cwd / 'loader.cpp').write_text(r"""
#include <hip/hip_runtime.h>
int main() {
    hipModule_t module;
    hipFunction_t add;
    if (hipModuleLoad(&module,"add.bundle") || hipModuleGetFunction(&add,module,"add")) return 1;
    float* a;
    if (hipMallocManaged(&a, 3 * sizeof(float))) return 2;
    float *b = a+1, *c = a+2;
    *a = 42; *b = -5; *c = 0;
    unsigned n = 1;
    void* params[] = {&a,&b,&c,&n};
    if (hipModuleLaunchKernel(add,1,1,1,1,1,1,0,nullptr,params,nullptr) ||
        hipModuleUnload(module) || hipDeviceSynchronize() || *c != 37) return 3;
    return hipFree(a);
}
""")
        run(driver, 'loader.cpp', '-o', 'loader')
        run(cwd / 'loader')
        # Scalar-only v5 images used the same SPIR-V layout without the
        # two vector masks. Load an older image through the same client.
        version, kernel = before.decode().splitlines()
        fields = kernel.split()
        if version != 'AURORA_HIP_6' or fields[8:10] != ['0', '0']:
            raise RuntimeError('unexpected vector metadata for scalar kernel')
        legacy = 'AURORA_HIP_5\n' + ' '.join(fields[:8] + fields[10:]) + '\n'
        (cwd / 'add.bundle').write_text(legacy)
        run(cwd / 'loader')

        # Single-step translation and linking, including a nontrivial kernel.
        run(driver, ROOT / 'tests' / 'reduce.hip', '-O2', '-o', 'test reduce')
        run(cwd / 'test reduce')

        # Exercise the same clients as the independent AMD SDK check.
        # Both the build-tree and staged drivers must translate templates
        # after preprocessing and resolve the public library spellings.
        for source, flags in [
            ('tests/templates.hip', ['--hip-preprocess']),
            ('tests/helper_refs.hip', ['--hip-preprocess']),
            ('tests/constexpr.hip', []),
            ('tests/casts.hip', []),
            ('tests/decode.cpp', ['-lMIOpen']),
            ('tests/rotation.cpp', ['-lhipblas']),
            ('tests/transform_tensor.cpp', ['-lMIOpen']),
            ('tests/static_casts.hip', []),
            ('tests/ldg.hip', []),
            ('tests/mixed_templates.hip', []),
            ('tests/typed_fill.cpp', []),
            ('tests/driver_memory.cpp', []),
            ('tests/rank_one.cpp', ['-lhipblas']),
            ('tests/conv_bias.cpp', ['-lMIOpen']),
            ('tests/volume_memory.cpp', []),
            ('tests/array_params.hip', []),
            ('tests/syr.cpp', ['-lhipblas']),
            ('tests/lrn.cpp', ['-lMIOpen']),
            ('tests/type_alias.hip', []),
            ('tests/explicit_graph.hip', []),
            ('tests/kernel_address.hip', []),
            ('tests/graph_volume.cpp', []),
            ('tests/graph_nodes.hip', []),
            ('tests/graph_update.hip', []),
            ('examples/heat3d.hip', []),
            ('examples/channel_gate.cpp', ['-lMIOpen']),
            ('examples/bf_projection.hip', ['-lhipblas']),
            ('examples/pagerank.cpp', ['-lhipsolver']),
            ('examples/register_volume.hip', ['-lhipfft', '-lhipblas']),
            ('examples/rocfft_volume.cpp', ['-lrocfft']),
            ('examples/rocblas_covariance.cpp', ['-lrocblas']),
            ('examples/recommend.cpp', ['-lhipsparse']),
            ('examples/restore.cpp', ['-lrocsparse', '-lrocsolver']),
            ('examples/assemble.cpp', ['-lrocprim']),
            ('examples/trajectories.cpp', ['-lhipblas', '-lrocprim']),
            ('examples/voxelize.hip', ['-lrocprim']),
            ('tests/hipcub.cpp', ['-lhipcub']),
            ('examples/noise.cpp', ['-lrocrand']),
            ('examples/token_norm.cpp', ['-lMIOpen']),
            ('examples/normalize.cpp', ['-lMIOpen']),
            ('examples/intervals.hip', ['-lrocprim']),
            ('examples/least_squares.cpp', ['-lhipsolver', '-lhipblas']),
            ('examples/ridge.cpp', ['-lhipblas', '-lhipsolver']),
            ('examples/poisson.cpp', ['-lhipsparse', '-lhipblas']),
            ('examples/diffusion.cpp', ['-lhipsparse']),
            ('tests/tensor_extrema.cpp', ['-lhipblas', '-lMIOpen']),
            ('examples/attention_graph.cpp', ['-lhipblas', '-lMIOpen']),
        ]:
            run(driver, ROOT / source, *flags, '-o', 'client')
            run(cwd / 'client')

        # The selected C++ preprocessor resolves device headers, branches
        # and function-like macros before Clang validation and shader lowering.
        headers = cwd / 'kernel headers'
        headers.mkdir()
        (headers / 'compute.h').write_text(r"""
#pragma once
#if FACTOR == 7 && !defined(DISABLE)
#define EVAL(v) ((v) * FACTOR + 1)
__device__ int scale(int x) { return EVAL(x); }
#else
#error wrong branch
#endif
""")
        # A forced device header can precede every ordinary source include.
        # Its generated wrapper already needs the runtime declarations.
        (cwd / 'factor.h').write_text('#define FACTOR 7\n')
        (cwd / 'forced_kernel.h').write_text(
            '__global__ void times(int* x) { x[0] = FACTOR * x[0]; }')
        run(driver, '-Werror', '-MMD', '-imacros', 'factor.h', '-include', 'forced_kernel.h',
            '-xhip', '-', '-c', '-o', 'forced_kernel.o', source='int value;')
        rule = (cwd / 'forced_kernel.d').read_text()
        if 'factor.h' not in rule or 'forced_kernel.h' not in rule:
            raise RuntimeError('missing forced include dependencies')
        (cwd / 'macros.hip').write_text(r"""
#include <compute.h>
#include <compute.h>
#define KERNEL __global__
#define BOUNDED(n) __launch_bounds__(((n) + 1) * 4, 2)
KERNEL void BOUNDED(FACTOR) apply(int* out) {
    if (threadIdx.x != 0u) return;
#if FACTOR > 1
    out[0] = __float2int_rd(__int2float_ru(scale(6)));
#else
    out[0] = 0;
#endif
}
int main() {
    int* result;
    if (hipMallocManaged(&result, sizeof(int))) return 1;
    apply<<<1, 33>>>(result);
    if (hipGetLastError() != hipErrorInvalidConfiguration) return 3;
    apply<<<1, 32>>>(result);
    if (hipGetLastError() || hipDeviceSynchronize() || *result != 43) return 2;
    return hipFree(result);
}
""")
        run(driver, 'macros.hip', '-I', headers, '-D', 'FACTOR=7', '-DDISABLE',
            '-UDISABLE', '-o', 'macros')
        run(cwd / 'macros')
        # Query dependencies without compiling any shader. A temporary .ii
        # name would break the next incremental build after hipcc exits.
        run(driver, 'macros.hip', '-I', headers, '-DFACTOR=7', '-MM',
            '-MT', 'result.o', '-MF', 'result.d')
        deps = (cwd / 'result.d').read_text()
        if not all(part in deps for part in ('result.o:', 'macros.hip', 'compute.h', 'hip_runtime.h')):
            raise RuntimeError(f'incomplete dependency scan: {deps}')
        run(driver, '-xhip', '-', '-E', '-P', '-o', 'device.ii',
            source='#define V 99\n__global__ void k(double* x) { x[0] = V; }')
        if '__global__ void k(double* x) { x[0] = 99; }' not in (cwd / 'device.ii').read_text():
            raise RuntimeError('preprocessing unexpectedly translated a kernel')
        deps = run(driver, '-M', 'bad.hip')
        if 'bad.hip' not in deps or 'hip_runtime.h' not in deps:
            raise RuntimeError('dependency scan did not use original source')
        run(driver, '-c', 'macros.hip', '-I', headers, '-DFACTOR=7', '-MD', '-MP',
            '-MFdeps.mk', '-MQ', 'build dir/kernel.o', '-MTalias', '-o', 'macros.o')
        deps = (cwd / 'deps.mk').read_text()
        for part in (r'build\ dir/kernel.o', 'alias', 'macros.hip', 'compute.h:', 'hip_runtime.h'):
            if part not in deps or 'hipcc-' in deps:
                raise RuntimeError(f'bad compile dependency rule: {deps}')
        run(driver, '-MMD', '-MF', 'deps.mk', '-c', 'bad.hip', error='unsupported kernel argument')
        if (cwd / 'deps.mk').read_text() != deps:
            raise RuntimeError('failed translation replaced dependencies')
        run(driver, '-MMD', '-c', 'host.hip', '-MFhost.hip', error='would overwrite')
        run(driver, '-MMD', '-c', 'host.hip', 'forced.cpp', error='one source')
        run(driver, '-MMD', '-c', '-xhip', '-', '-o', 'pipe.o',
            source='#include "constants.h"\nint read_count(){return count;}', error='COUNT')
        if (cwd / 'pipe.d').exists():
            raise RuntimeError('failed host compilation published dependencies')
        run(driver, '-MMD', '-c', '-xhip', '-', '-DCOUNT=11', '-o', 'pipe.o',
            source='#include "constants.h"\nint read_count(){return count;}')
        if 'constants.h' not in (cwd / 'pipe.d').read_text():
            raise RuntimeError('stdin lost quoted include dependency')
        run(driver, '--genco', '-I', headers, '-DFACTOR=7', 'macros.hip', '-o', 'macros.bundle')
        if b'\napply p ' not in (cwd / 'macros.bundle').read_bytes():
            raise RuntimeError('preprocessed module lacks apply')
        run(driver, 'macros.hip', '-I', headers, '-DFACTOR=3', error='wrong branch')
        run(driver, '--hip-preprocess', ROOT / 'examples/vector_add.hip', '-o', 'preprocessed')
        run(cwd / 'preprocessed')

        rmsnorm = ROOT / 'examples/rmsnorm.cpp'
        if shutil.which('clang++'):
            # Preserve system header semantics in expanded <cmath> and
            # consume preprocessor-only options before compiling the .ii.
            old = env.get('CXX')
            env['CXX'] = 'clang++'
            try:
                run(driver, '-xhip', '-DROW_THREADS=64', '-MMD', '-Werror', '-c',
                    rmsnorm, '-o', 'clang.o')
            finally:
                if old is None:
                    del env['CXX']
                else:
                    env['CXX'] = old
            if 'rmsnorm_kernel.h' not in (cwd / 'clang.d').read_text():
                raise RuntimeError('Clang dependency rule lost device header')
        for width in (32, 128):
            run(driver, '-xhip', f'-DROW_THREADS={width}', rmsnorm, '-o', 'rmsnorm')
            run(cwd / 'rmsnorm')
        run(driver, '-xhip', '-DROW_THREADS=48', rmsnorm, error='positive power of two')

        # A quoted include relative to the input file must survive translation.
        # Link separately to exercise both default object naming and hipBLAS.
        subdir = cwd / 'source dir'
        subdir.mkdir()
        (subdir / 'local.h').write_text('#define EXPECTED 17\n')
        (subdir / 'driver.hip').write_text(r'''
#include "local.h"
#include <hipblas/hipblas.h>
static_assert(COMPILE_FLAG == EXPECTED);
__global__ void store(int* out, int value) { out[0] = value; }
int main() {
    hipblasHandle_t handle;
    if (hipblasCreate(&handle) || hipblasDestroy(handle)) return 1;
    int* out = nullptr;
    if (hipMalloc(&out, sizeof(int))) return 2;
    store<<<1, 1>>>(out, EXPECTED);
    int result = 0;
    if (hipGetLastError() || hipDeviceSynchronize()) return 3;
    if (hipMemcpy(&result, out, sizeof(int), hipMemcpyDeviceToHost)) return 4;
    return hipFree(out) || result != EXPECTED;
}
''')
        run(driver, '-c', '-DCOMPILE_FLAG=17', subdir / 'driver.hip')
        run(driver, 'driver.o', '-lhipblas', '-o', 'test_driver')
        run(cwd / 'test_driver')

        for client, library in [('cuda', 'cudart'), ('cublas', 'cublas'), ('cufft', 'cufft'), ('curand', 'curand'), ('cusparse', 'cusparse'),
                                ('cusolver', 'cusolver')]:
            run(driver, ROOT / 'tests' / f'{client}.cu', '-l' + library, '-o', 'test_' + client)
            run(cwd / ('test_' + client))

        # A host-only CUDA file receives the runtime header automatically.
        # Use both spellings of -l and make every library supply a symbol.
        (cwd / 'libraries.cu').write_text(r'''
#include <hip/hiprtc.h>
#include <hipblas/hipblas.h>
#include <hipfft/hipfft.h>
int main() {
    hipfftHandle plan;
    hipblasHandle_t blas;
    if (hipfftPlan1d(&plan, 8, HIPFFT_C2C, 1) || hipfftDestroy(plan)) return 1;
    if (hipblasCreate(&blas) || hipblasDestroy(blas)) return 2;
    if (!hiprtcGetErrorString(HIPRTC_SUCCESS)) return 3;
    return cudaDeviceSynchronize() != cudaSuccess;
}
''')
        run(driver, '-lhiprtc', '-l', 'hipfft', 'libraries.cu', '-lamdhip64',
            '-lhipblas', '-lhipfft', '-o', 'test_libraries')
        run(cwd / 'test_libraries')

        # With --as-needed this executable has only an indirect dependency
        # on the runtime. Installed shared FFT must find its sibling library.
        (cwd / 'plan.cu').write_text(r'''
#include <hipfft/hipfft.h>
int main() {
    hipfftHandle plan;
    return hipfftPlan1d(&plan, 8, HIPFFT_C2C, 1) || hipfftDestroy(plan);
}
''')
        run(driver, 'plan.cu', '-Wl,--as-needed', '-lcufft', '-o', 'test_plan')
        run(cwd / 'test_plan')
        run(driver, ROOT / 'tests' / 'sparse.cpp', '-lhipsparse', '-o', 'test_sparse')
        run(cwd / 'test_sparse')
        for test, lib in [('miopen', 'MIOpen'), ('scan', 'rocprim')]:
            run(driver, ROOT / 'tests' / f'{test}.cpp', '-l' + lib, '-o', test)
            run(cwd / test)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('build_dir', type=Path)
    parser.add_argument('installed_hipcc', nargs='?', type=Path)
    options = parser.parse_args()
    check(options.build_dir, options.installed_hipcc)
