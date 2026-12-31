"""Build and run Clang-generated Vulkan kernels and their host reference checks."""

from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import struct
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
    for feature in ('FP16', 'VOTE', 'BALLOT', 'BDA'):
        env.pop('AURORA_HIP_DISABLE_' + feature, None)

    def run(*args, **extra):
        subprocess.run(args, check=True, env={**env, **extra})

    with tempfile.TemporaryDirectory(prefix='clang spv ') as tmp:
        work = Path(tmp)
        bda = CASES / 'clang_spv_bda.hip'
        fp16 = CASES / 'clang_spv_fp16_structs.hip'
        cpp17 = CASES / 'clang_spv_cpp17_vote.hip'
        vote = ROOT / 'tests/vote.hip'
        special = CASES / 'clang_spv_special_math.hip'
        registration = CASES / 'clang_spv_registration.hip'
        host = CASES / 'clang_spv_host.cc'
        launches = CASES / 'clang_spv_launches.cpp'
        sources = [bda, CASES / 'clang_spv_test.hip', CASES / 'clang_spv_loops_atomics.hip',
                   CASES / 'clang_spv_math.hip', special, host, launches, registration,
                   *(CASES / f'clang_spv_{x}.hip' for x in ('wide', 'globals', 'lowering', 'library_math')),
                   ROOT / 'tests/half.hip', ROOT / 'tests/special_math.hip',
                   fp16, cpp17, vote, ROOT / 'tests/bfloat.hip',
                   ROOT / 'tests/packed.hip', ROOT / 'tests/block_vote.hip']
        if env.get('AURORA_HIP_USE_ROCM_HEADERS') != '1':
            sources.extend([CASES / 'clang_spv_ggml_patterns.hip', CASES / 'clang_spv_device_intrinsics.hip',
                            CASES / 'clang_spv_vector_mem.hip', CASES / 'clang_spv_bundle.cu',
                            CASES / 'clang_spv_shared_spill.cu', CASES / 'clang_spv_wmma.cu',
                            CASES / 'clang_spv_recursion.hip'])
        sources.extend(ROOT / 'examples' / name for name in
                       ('babelstream.hip', 'flash_attn2.hip', 'flash_attn2_fp16.hip',
                        'heat3d.hip', 'transport.hip', 'int4_search.hip', 'int8_conv.hip'))

        def build_case(source):
            flags = []
            if source.stem == 'clang_spv_library_math' and env.get('AURORA_HIP_USE_ROCM_HEADERS') == '1':
                flags.append('-DAURORA_TEST_OCML')
            if source in (host, launches):
                flags = ['-x', 'hip', '--offload-arch=gfx1151', '--amdgpu-target=gfx1151',
                         '-fgpu-rdc', '-fno-gpu-rdc', '-mprintf-kind=buffered', '-MMD']
            companion = []
            extra = {}
            if source.suffix == '.cu':
                flags = ['-x', 'c++', '-fPIC']
                if source.stem == 'clang_spv_bundle':
                    flags.extend(['-MD', '-MT', 'bundle', '-MF', work / 'bundle.d'])
                if source.stem == 'clang_spv_shared_spill':
                    extra['AURORA_HIP_WG_SHARED_LIMIT'] = '32768'
                if source.stem == 'clang_spv_wmma':
                    extra['AURORA_HIP_WMMA'] = '1'
            if source == registration:
                obj = work / 'companion.o'
                run(DRIVER, '--clang-spv', '-O3', '-x', 'hip', '-c',
                    CASES / 'clang_spv_companion.cpp', '-o', obj)
                companion.append(obj)
            run(DRIVER, '--clang-spv', '-O3', *flags, source, *companion, '-o', work / source.stem, **extra)

        # Overlap independent compiler invocations. Keep GPU runs serial.
        with ThreadPoolExecutor(max_workers=3) as pool:
            list(pool.map(build_case, sources))
        deps = (work / 'bundle.d')
        if not env.get('AURORA_HIP_USE_ROCM_HEADERS') == '1':
            if not deps.read_text().startswith('bundle:') or 'clang_spv_bundle.cu' not in deps.read_text():
                raise RuntimeError('native HIP host pass lost dependency information')
        # Force the Clang module path with a global, then check both the
        # serialized v9 ABI and the physical addressing model in the binary.
        module = work / 'bda.code'
        image = subprocess.check_output([ROOT / 'tools/hiprtc-compile', '--headers=0'],
                                        text=True, env=env, input="""
struct View { float* data; long long stride; int n; };
__device__ int bias = 5;
extern "C" __global__ void lookup(View view, float* out) {
    *out = view.data[view.stride] + bias;
}
struct Small { int data[30]; };
struct Large { int data[31]; };
extern "C" __global__ void at_limit(int* out, Small s) { *out = s.data[29]; }
extern "C" __global__ void past_limit(int* out, Large s) { *out = s.data[30]; }
__device__ __attribute__((noinline)) int visit(int n, volatile int* p) {
    if (n < 2) return p[n];
    int v = p[n];
    __threadfence();
    return v + visit(n - 1, p) + visit(n - 2, p);
}
extern "C" __global__ void publish_const(const int** slot, int* out) {
    static const int lut[4] = {11, 22, 33, 44};
    if (!threadIdx.x) {
        *slot = lut;
        __threadfence();
    }
    __syncthreads();
    out[threadIdx.x] = (*slot)[threadIdx.x & 3];
}
extern "C" __global__ void packet(volatile int* out, Large s) {
    out[0] = s.data[30];
    __threadfence();
}
extern "C" __global__ void mixed(volatile int* out, int n) {
    out[0] = visit(n, out);
}
""")
        version, _, *kernels = image.splitlines()
        rows = {line.split()[0]: line.split() for line in kernels}
        if rows['at_limit'][12:15] != ['1', '0', '128'] or rows['past_limit'][12:15] != ['1', '1', '132']:
            raise RuntimeError('expected indirect arguments only above 128 bytes')
        fields = rows['lookup']
        if version != 'AURORA_HIP_9' or fields[11:-1] != [
                'bias', '1', '0', '40', '0', '0', '0:24:0,24:8:1', '0', '32']:
            raise RuntimeError(f'unexpected BDA metadata: {fields[:-1]}')

        def disassemble(words):
            code = b''.join(struct.pack('<I', int(words[i:i+8], 16))
                            for i in range(0, len(words), 8))
            return code, subprocess.check_output(['spirv-dis', '-'], input=code).decode()

        # Only the user's pointee is volatile. Even when the trampoline
        # reloads the pointer from a private frame, the pointee stays shared.
        _, mixed = disassemble(rows['mixed'][-1])
        if 'OpMemoryModel PhysicalStorageBuffer64 Vulkan' not in mixed or 'OpMemoryBarrier' not in mixed:
            raise RuntimeError('missing device fence in recursive kernel')
        for op in ('OpLoad', 'OpStore'):
            accesses = [line for line in mixed.splitlines() if op in line and 'Aligned' in line]
            if (not any('Volatile' in line for line in accesses) or
                    not any('Volatile' not in line for line in accesses) or
                    any(('Volatile' in line) != ('NonPrivatePointer' in line) for line in accesses)):
                raise RuntimeError(f'incorrect private frame or shared {op} in recursive kernel')

        _, published = disassemble(rows['publish_const'][-1])
        stores = [line for line in published.splitlines() if 'OpStore' in line and 'Aligned' in line]
        if len(stores) < 6 or any('NonPrivatePointer' not in line for line in stores):
            raise RuntimeError('published constant initialization must remain non-private')

        _, packet = disassemble(rows['packet'][-1])
        loads = [line for line in packet.splitlines() if 'OpLoad' in line and 'Aligned' in line]
        if (not loads or any('NonPrivatePointer' in line for line in loads) or
                not any('OpStore' in line and 'NonPrivatePointer' in line for line in packet.splitlines())):
            raise RuntimeError('expected private packet loads and a non-private output store')

        code, asm = disassemble(fields[-1])
        if (struct.unpack_from('<I', code, 4)[0] != 0x00010500 or
                'OpMemoryModel PhysicalStorageBuffer64 GLSL450' not in asm or
                'OpConvertUToPtr' not in asm or 'DescriptorSet' in asm or 'Binding' in asm):
            raise RuntimeError('expected descriptor-free SPIR-V 1.5 device addresses')
        module.write_text(image)

        for source in sources:
            print(f'Checking {source.name}', flush=True)
            exe = work / source.stem
            if source == bda:
                run(exe, module)
            elif source.stem == 'clang_spv_shared_spill':
                run(exe, AURORA_HIP_WG_SHARED_LIMIT='32768')
            elif source.stem == 'clang_spv_wmma':
                run(exe, AURORA_HIP_WMMA='1')
            else:
                run(exe)
            if source == vote:
                run(exe, AURORA_HIP_DISABLE_VOTE='1')
                run(exe, AURORA_HIP_DISABLE_BALLOT='1')
            if source == fp16:
                run(exe, AURORA_HIP_DISABLE_FP16='1')
            if env.get('AURORA_HIP_USE_ROCM_HEADERS') == '1' and source in (fp16, cpp17, special, host):
                native = Path(env.get('ROCM_PATH', '/opt/rocm')) / 'bin/hipcc'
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

        # Keep both ways of selecting the legacy ABI covered.
        run(ROOT / 'tools/hip_clang_spv.py', '--no-bda', *flags, source, work / 'legacy.cpp')
        if 'aurora::launch(' not in (work / 'legacy.cpp').read_text():
            raise RuntimeError('expected descriptor-based launch with --no-bda')
        run(DRIVER, '--clang-spv', source, *flags, '-o', work / 'legacy', AURORA_HIP_DISABLE_BDA='1')
        run(work / 'legacy', AURORA_HIP_DISABLE_BDA='1')

        depfile = work / 'flags.d'
        obj = work / 'flags.o'
        run(DRIVER, '--no-bda', '-fPIC', '-pthread', '-MD', '-MT', 'hip-target', '-MF', depfile,
            '-x', 'hip', '-c', source, *flags, '-o', obj)
        if 'hip-target:' not in depfile.read_text() or 'settings.h' not in depfile.read_text():
            raise RuntimeError('missing original HIP dependencies')
        run(DRIVER, obj, '-pthread', '-o', work / 'no_bda')
        run(work / 'no_bda', AURORA_HIP_DISABLE_BDA='1')
        # A default static build of Aurora may not be PIC. Exercise shared
        # library linking without pulling that archive into the shared object.
        plugin = work / 'plugin.cpp'
        plugin.write_text('extern "C" int answer() { return 42; }')
        run(DRIVER, '--clang-spv', '-x', 'hip', '-fPIC', '-shared', '-pthread', plugin,
            '-o', work / 'flags.so')
        run(DRIVER, '--clang-spv', '-x', 'cuda', ROOT / 'tests/cuda.cu', '-o', work / 'cuda')
        run(work / 'cuda')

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
