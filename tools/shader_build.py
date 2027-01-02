# SPDX-License-Identifier: MIT
"""Shared compute shader toolchain. Generators own shader variants and table layouts."""

from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import struct
import subprocess
import sys


def generator_args():
    args = sys.argv[1:]
    validate = '--validate' in args
    if validate:
        args.remove('--validate')
    if len(args) != 2:
        sys.exit(f"usage: {sys.argv[0]} [--validate] <glslc> <output.hpp>")
    return args[0], Path(args[1]), validate


def validate_spirv(binary, env):
    subprocess.run(['spirv-val', '--target-env', env, '-'], input=binary, check=True)


def compile_glsl(glslc, source, env, defines, validate=False):
    cmd = [glslc, '-fshader-stage=compute', f'--target-env={env}', '-O', '-o', '-']
    cmd.extend(f'-D{k}={v}' for k, v in defines.items())
    binary = subprocess.check_output([*cmd, '-'], input=source.encode())
    if validate:
        validate_spirv(binary, env)
    return binary


def compile_variants(glslc, specs, validate):
    """Compile in parallel but preserve input order for indexed dispatch tables."""
    def compile_one(spec):
        name, source, env, defines = spec
        return name, compile_glsl(glslc, source, env, defines, validate)

    with ThreadPoolExecutor(max_workers=min(len(specs), os.cpu_count() or 1)) as pool:
        return list(pool.map(compile_one, specs))


def word_list(binary):
    return ', '.join(str(x) for x, in struct.iter_unpack('<I', binary))


def workgroup_bytes(binary):
    """Reflect the fixed scalar/vector arrays that survived optimization."""
    words = struct.unpack(f'<{len(binary)//4}I', binary)
    sizes, constants = {}, {}
    total, pos = 0, 5  # Skip the SPIR-V module header.
    while pos < len(words):
        size, op = divmod(words[pos], 65536)
        args = words[pos+1:pos+size]
        if op in (21, 22):  # OpTypeInt, OpTypeFloat
            sizes[args[0]] = args[1] // 8
        elif op == 23:  # OpTypeVector
            sizes[args[0]] = sizes[args[1]] * args[2]
        elif op == 43:  # OpConstant
            constants[args[1]] = args[2]
        elif op == 28 and args[1] in sizes and args[2] in constants:  # OpTypeArray
            sizes[args[0]] = sizes[args[1]] * constants[args[2]]
        elif op == 32 and args[1] == 4:  # OpTypePointer Workgroup
            sizes[args[0]] = sizes[args[2]]
        elif op == 59 and args[2] == 4:  # OpVariable Workgroup
            total += sizes[args[0]]
        pos += size
    return total
