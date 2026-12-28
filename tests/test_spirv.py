"""Validate the emitted binaries independently of the local Vulkan driver."""
from pathlib import Path
import struct
import subprocess
import sys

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

    hipvk.compile_kernels(path.read_text(), validate, allow_host_only=True)
    return count


if __name__ == '__main__':
    sources = [p for folder in ('src', 'examples', 'tests')
               for p in (root / folder).iterdir() if p.suffix in ('.hip', '.cu')]
    count = sum(check(source) for source in sorted(sources))
    if not count:
        raise RuntimeError('expected at least one shader')
    print(f'Validated {count} Vulkan 1.1 shaders from {len(sources)} files')
