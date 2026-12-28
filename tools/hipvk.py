#!/usr/bin/env python3
"""Lower a small subset of HIP kernels to Vulkan, preserving the host C++."""

import argparse
from dataclasses import dataclass
from pathlib import Path
import re
import struct
import subprocess


# Mask comments and literals without changing offsets in the source. The host
# compiler still sees the original spelling of everything outside the kernels.
NON_CODE = re.compile(
    r'//[^\n]*|/\*.*?\*/|R"(?P<tag>[^ ()\\\s]{0,16})\(.*?\)(?P=tag)"'
    r'|"(?:\\.|[^"\\])*"|\'(?:\\.|[^\'\\])*\'', re.S
)
IDENT = r'[a-zA-Z_]\w*'
SIGNATURE = re.compile(rf'__global__\s+void\s+({IDENT})\s*\(([^()]*)\)\s*\{{')
TYPE = r'float|int|unsigned(?:\s+int)?|uint32_t'
SHARED = re.compile(
    rf'\b__shared__\s+({TYPE})\s+({IDENT})((?:\s*\[\s*[1-9]\d*\s*\])+?)\s*;'
)
MATH = {
    'sqrtf': 'sqrt', 'rsqrtf': 'inversesqrt', 'sinf': 'sin', 'cosf': 'cos',
    'tanf': 'tan', 'fabsf': 'abs', 'expf': 'exp', 'exp2f': 'exp2',
    'logf': 'log', 'log2f': 'log2', 'powf': 'pow', 'floorf': 'floor',
    'ceilf': 'ceil', 'fminf': 'min', 'fmaxf': 'max', 'fmaf': 'fma',
}
ARGUMENT = re.compile(
    rf'(?:(const)\s+)?({TYPE})\b\s*(\*)?\s*({IDENT})'
)
BUILTINS = {
    'blockIdx': 'gl_WorkGroupID',
    'blockDim': 'gl_WorkGroupSize',
    'threadIdx': 'gl_LocalInvocationID',
    'gridDim': 'gl_NumWorkGroups',
}


@dataclass(frozen=True)
class Argument:
    declaration: str
    name: str
    shader_type: str
    pointer: bool
    readonly: bool


def shader_type(kind):
    return kind if kind in ('float', 'int') else 'uint'


def arguments(params):
    result = []
    for declaration in params.split(','):
        declaration = declaration.strip()
        match = ARGUMENT.fullmatch(declaration)
        if not match:
            raise ValueError(f'unsupported kernel argument {declaration!r}')
        const, kind, pointer, name = match.groups()
        if name in BUILTINS or name.startswith('hipvk_') or any(a.name == name for a in result):
            raise ValueError(f'duplicate or reserved argument name {name!r}')
        result.append(Argument(declaration, name, shader_type(kind),
                               bool(pointer), bool(const)))
    if not any(a.pointer for a in result):
        raise ValueError('a kernel needs at least one buffer')
    return result


def lower_body(body):
    # Give user identifiers a prefix so GLSL keywords such as "out" are
    # available as ordinary HIP argument and variable names.
    body = re.sub(r'\bunsigned\s+int\b', 'unsigned', body)
    token = re.compile(
        rf'\b({"|".join(BUILTINS)})\s*\.\s*([xyz])\b'
        rf'|\batomicAdd\s*\(\s*&'
        rf'|(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?[uUfF]?'
        rf'|{IDENT}|\s+|[+*/%=!<>&|(){{}}\[\];,?:-]'
    )
    output = []
    pos = 0
    while pos < len(body):
        match = token.match(body, pos)
        if not match:
            raise ValueError(f'unsupported kernel syntax near {body[pos:pos+24]!r}')
        value = match[0]
        if match[1]:
            value = BUILTINS[match[1]] + '.' + match[2]
        elif value.startswith('atomicAdd') and value.endswith('&'):
            value = 'atomicAdd('
        elif value == '__syncthreads':
            value = 'barrier'
        elif value in MATH and re.match(r'\s*\(', body[match.end():]):
            value = MATH[value]
        elif value in ('unsigned', 'uint32_t'):
            value = 'uint'
        elif value == 'const':
            # A HIP local const may depend on a runtime invocation ID.
            value = ''
        elif value.startswith('__') or value in BUILTINS:
            raise ValueError(f'unsupported kernel builtin {value!r}')
        elif value not in ('float', 'int', 'if', 'else', 'for', 'return') and re.fullmatch(IDENT, value):
            value = 'v_' + value
        output.append(value)
        pos = match.end()
    return ''.join(output)


def shader(args, body):
    lines = ['#version 450',
             'layout(local_size_x_id=0, local_size_y_id=1, local_size_z_id=2) in;']
    scalars = []
    binding = 0
    for arg in args:
        if arg.pointer:
            access = 'readonly ' if arg.readonly else ''
            lines.append(f'layout(std430, set=0, binding={binding}) {access}buffer B{binding} '
                         f'{{ {arg.shader_type} v_{arg.name}[]; }};')
            binding += 1
        else:
            scalars.append(f'    {arg.shader_type} v_{arg.name};')
    if scalars:
        lines.extend(['layout(push_constant, std430) uniform Params {', *scalars, '};'])
    # GLSL workgroup variables live at module scope. Literal dimensions keep
    # their layout independent of specialization and host preprocessing.
    def declare_shared(match):
        kind, name, dimensions = match.groups()
        lines.append(f'shared {shader_type(kind)} v_{name}{dimensions};')
        return ''

    body = SHARED.sub(declare_shared, body)
    lines.extend(['void main() {', lower_body(body), '}'])
    return '\n'.join(lines) + '\n'


def compile_shader(source):
    result = subprocess.run(
        ['glslc', '--target-env=vulkan1.1', '-fshader-stage=compute', '-', '-o', '-'],
        input=source.encode(), capture_output=True,
    )
    if result.returncode:
        raise ValueError('glslc rejected translated kernel\n' + result.stderr.decode().strip())
    return [word for word, in struct.iter_unpack('<I', result.stdout)]


def wrapper(name, args, words):
    declarations = ', '.join(a.declaration for a in args)
    pointers = ', '.join(a.name for a in args if a.pointer)
    values = ', '.join(f'aurora::bits({a.name})' for a in args if not a.pointer)
    code = '\n'.join('        ' + ', '.join(f'0x{w:08x}' for w in words[i:i+8]) + ','
                     for i in range(0, len(words), 8))
    return f"""inline hipError_t {name}(dim3 hipvk_grid, dim3 hipvk_block,
    size_t hipvk_shared, hipStream_t hipvk_stream, {declarations}) {{
    static constexpr uint32_t hipvk_code[] = {{
{code}
    }};
    return aurora::launch(hipvk_grid, hipvk_block, hipvk_shared, hipvk_stream,
                          hipvk_code, sizeof(hipvk_code), {{{pointers}}}, {{{values}}});
}}"""


def host_launches(source, masked):
    """Insert the shared-memory and stream defaults for a direct launch."""
    parts = []
    start = 0
    for launch in re.finditer(rf'\b{IDENT}\s*<<<', masked):
        pos = launch.end()
        first = pos
        stack = []
        fields = []
        while pos < len(masked):
            ch = masked[pos]
            if not stack and (ch == ',' or masked.startswith('>>>', pos)):
                if not masked[first:pos].strip():
                    raise ValueError('empty launch configuration field')
                fields.append(source[first:pos])
                if ch == '>':
                    break
                first = pos + 1
            elif ch in '([{':
                stack.append({'(': ')', '[': ']', '{': '}'}[ch])
            elif ch in ')]}':
                if not stack or ch != stack.pop():
                    raise ValueError('unbalanced launch configuration')
            pos += 1
        after = re.compile(r'>>>\s*\(').match(masked, pos)
        if not after or not 2 <= len(fields) <= 4:
            raise ValueError('expected kernel<<<grid, block[, shared[, stream]]>>>(args)')
        fields += ['0'] * (4 - len(fields))
        parts.extend([source[start:launch.end()-3], '(', ','.join(fields), ', '])
        start = after.end()
    return ''.join(parts) + source[start:]


def translate(source):
    masked = NON_CODE.sub(lambda m: re.sub(r'[^\n]', ' ', m[0]), source)
    parts = ['#include <hip/hip_runtime.h>\n']
    start = 0
    for marker in re.finditer(r'\b__global__\b', masked):
        signature = SIGNATURE.match(masked, marker.start())
        if not signature or marker.start() < start:
            raise ValueError('expected __global__ void name(arguments) { ... }')
        name, params = signature.groups()
        depth = 1
        end = signature.end()
        while end < len(masked) and depth:
            depth += (masked[end] == '{') - (masked[end] == '}')
            end += 1
        if depth:
            raise ValueError(f'{name}: unterminated kernel body')
        try:
            for literal in NON_CODE.finditer(source, marker.start(), end):
                if not literal[0].startswith('/'):
                    raise ValueError('kernel strings and character constants are unsupported')
            args = arguments(params)
            words = compile_shader(shader(args, masked[signature.end():end-1]))
        except ValueError as exc:
            raise ValueError(f'{name}: {exc}') from exc
        host = host_launches(source[start:marker.start()], masked[start:marker.start()])
        parts.extend([host, wrapper(name, args, words)])
        start = end
    if not start:
        raise ValueError('no __global__ kernels found')
    return ''.join(parts) + host_launches(source[start:], masked[start:])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('input', type=Path)
    parser.add_argument('output', type=Path)
    options = parser.parse_args()
    try:
        if options.input.resolve() == options.output.resolve():
            raise ValueError('input and output must be different files')
        options.output.write_text(translate(options.input.read_text()))
    except (OSError, ValueError) as exc:
        parser.exit(1, f'hipvk: {options.input}: {exc}\n')


if __name__ == '__main__':
    main()
