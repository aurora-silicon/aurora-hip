"""Validate the emitted binaries independently of the local Vulkan driver."""
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
from types import SimpleNamespace

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root / 'tools'))
import hipvk


def check(path):
    count = 0

    def validate(name, args, words, info):
        nonlocal count
        binary = struct.pack(f'<{len(words)}I', *words)
        validator = subprocess.run([sys.argv[1], '--target-env', 'vulkan1.1', '-'],
                                   input=binary, capture_output=True)
        if validator.returncode:
            raise RuntimeError(f'{path.name}/{name}: {validator.stderr.decode()}')
        # SPIR-V OpCapability Float16 (9) and StorageBuffer16BitAccess
        # (4433) may appear only behind the runtime's half support check.
        i = 5
        capabilities = set()
        while i < len(words):
            if words[i] & 0xffff == 17:
                capabilities.add(words[i+1])
            i += words[i] >> 16
        if capabilities.intersection({9, 4433}) and not info.needs_half:
            raise AssertionError(f'{path.name}/{name} has unguarded FP16 operations')
        # Basic, vote, ballot and shuffle have SPIR-V capabilities
        # 61, 62, 64 and 65. Device subgroup operation flags use a different enum.
        for capability, flag in ((61, 1), (62, 2), (64, 8), (65, 16)):
            if capability in capabilities and not info.subgroup_ops & flag:
                raise AssertionError(f'{path.name}/{name} has unguarded subgroup capability {capability}')
        count += 1

    if path.name == 'compiler_guard.hip':
        # Only the driver can select the active branch. Validate the
        # resulting module with the same capability checks as raw kernels.
        with tempfile.TemporaryDirectory() as directory:
            module = Path(directory) / 'guard.bundle'
            subprocess.run([root / 'tools/hipcc', '--genco', path, '-o', module], check=True)
            return check(module)
    if path.suffix == '.bundle':
        version, *kernels = path.read_text().splitlines()
        if version not in ('AURORA_HIP_6', 'AURORA_HIP_7') or not kernels:
            raise ValueError(f'unexpected image format in {path}')
        for kernel in kernels:
            fields = kernel.split()
            if version == 'AURORA_HIP_7':
                fields.pop(10)
            name, layout, shared, dynamic, half_mask, half, ops, width, vec2, vec4, code = fields
            if len(code) % 8:
                raise ValueError(f'incomplete SPIR-V word in {path}')
            words = [int(code[i:i+8], 16) for i in range(0, len(code), 8)]
            info = SimpleNamespace(needs_half=int(half), subgroup_ops=int(ops))
            validate(name, layout, words, info)
    else:
        hipvk.compile_kernels(path.read_text(), validate, allow_host_only=True)
    return count


if __name__ == '__main__':
    sources = [Path(arg) for arg in sys.argv[2:]] or [p for folder in ('src', 'examples', 'tests')
               for p in (root / folder).iterdir() if p.suffix in ('.hip', '.cu')]
    count = sum(check(source) for source in sorted(sources))
    if not count:
        raise RuntimeError('expected at least one shader')
    print(f'Validated {count} Vulkan 1.1 shaders from {len(sources)} files')
