"""Lower a straight-line, one-dimensional Triton 3.8 program to Aurora HIP.

One Triton program becomes a workgroup and each tensor element becomes a
single invocation. Reductions use a synchronized tree within a workgroup.
"""

from dataclasses import dataclass
import math
import re
from types import SimpleNamespace

from triton._C.libtriton import ir, passes
from triton.compiler import ASTSource


_TYPES = {'fp32': 'float', 'i32': 'int', 'u32': 'unsigned'}
_POINTER_TYPES = {**_TYPES, 'fp16': '__half'}
_LOCAL_TYPES = {'f16': '__half', 'f32': 'float', 'i32': 'int'}
_MATH = {
    'math.exp': 'expf', 'math.rsqrt': 'rsqrtf', 'math.sqrt': 'sqrtf',
    'math.exp2': 'exp2f', 'math.log': 'logf', 'math.log2': 'log2f',
}
_BINARY = {
    'arith.addi': '+', 'arith.subi': '-', 'arith.muli': '*',
    'arith.addf': '+', 'arith.subf': '-', 'arith.mulf': '*', 'arith.divf': '/',
}


@dataclass(frozen=True)
class _Pointer:
    name: str
    element: str
    index: str = ''

    def access(self):
        if not self.index:
            raise ValueError('unsupported TTIR memory access without an element index')
        return f'{self.name}[{self.index}]'


def _literal(text, kind):
    # The 3.8 Python binding exposes scalar integer constants but returns
    # None for floats and dense splats. Read just their MLIR literal spelling.
    if text.startswith('dense<') and text.endswith('>'):
        text = text[6:-1]
    if kind == 'i32' and re.fullmatch(r'-?\d+', text):
        return text
    if kind in ('f16', 'f32') and re.fullmatch(r'-?[0-9.]+(?:[eE][+-]?\d+)?', text):
        value = float(text)
        if math.isfinite(value):
            literal = repr(value) + 'f'
            return f'__float2half_rn({literal})' if kind == 'f16' else literal
    raise ValueError(f'unsupported TTIR constant {text!r} of type {kind}')


def _reduction_bodies(ops):
    """Match the combiner's SSA edges before replacing a region with a tree."""
    bodies = {op.get_region(0).id(): [] for op in ops if op.get_name() == 'tt.reduce'}
    if not bodies:
        return bodies
    for op in ops:
        if op.get_name() == 'builtin.module':
            continue
        region = op.get_block().get_parent().id()
        if region in bodies:
            bodies[region].append(op)
    for region, body in bodies.items():
        if len(body) != 2:
            raise ValueError('unsupported TTIR reduction body')
        combine, ret = body
        block = combine.get_block()
        if (block.get_num_arguments() != 2 or ret.get_name() != 'tt.reduce.return'
                or combine.get_num_operands() != 2 or combine.get_num_results() != 1
                or ret.get_num_operands() != 1
                or ret.get_operand(0).id() != combine.get_result(0).id()
                or {combine.get_operand(j).id() for j in range(2)}
                != {block.get_argument(j).id() for j in range(2)}):
            raise ValueError('unsupported TTIR reduction data flow')
        bodies[region] = combine.get_name()
    return bodies


def _reduce(lines, op, combine, src, kind, width, tmp):
    if (op.get_int_attr('axis') != 0 or op.get_num_operands() != 1
            or op.get_operand(0).get_shape() != [width] or width & (width - 1)):
        raise ValueError('expected one power-of-two TTIR reduction along axis 0')
    expressions = {
        ('arith.addf', 'f32'): '{a} + {b}',
        ('arith.addi', 'i32'): '{a} + {b}',
        ('arith.maxnumf', 'f32'): 'fmaxf({a}, {b})',
        ('arith.minnumf', 'f32'): 'fminf({a}, {b})',
    }
    expr = expressions.get((combine, kind))
    if expr is None:
        raise ValueError(f'unsupported TTIR reduction {combine} on {kind}')
    array = f'shared{tmp}'
    lane = 'threadIdx.x'
    lhs, rhs = f'{array}[{lane}]', f'{array}[{lane} + step]'
    ctype = _LOCAL_TYPES[kind]
    lines.extend([
        f'    __shared__ {ctype} {array}[{width}];',
        f'    {lhs} = {src};',
        '    __syncthreads();',
        f'    for (unsigned step = {width // 2}u; step > 0u; step >>= 1u) {{',
        f'        if ({lane} < step) {lhs} = {expr.format(a=lhs, b=rhs)};',
        '        __syncthreads();',
        '    }',
        f'    {ctype} {tmp} = {array}[0];',
    ])
    return tmp


def _emit(module, runtime):
    entry = module.get_function(module.get_entry_func_name())
    if entry.get_num_args() != len(runtime):
        raise ValueError('unexpected Triton argument ABI')
    params, values = [], {}
    for i, kind in enumerate(runtime):
        name = f'arg{i}'
        ctype = _POINTER_TYPES[kind.lstrip('*')]
        if kind.startswith('*'):
            params.append(f'{ctype}* {name}')
            value = _Pointer(name, ctype)
        else:
            params.append(f'{ctype} {name}')
            # TTIR represents both signed and unsigned operands with i32.
            value = f'int({name})' if kind == 'u32' else name
        values[entry.args(i).id()] = value

    ops = []
    module.walk(ops.append)
    if sum(op.get_name() == 'tt.func' for op in ops) != 1:
        raise ValueError('unsupported TTIR with multiple functions')
    widths = {op.get_int_attr('end') for op in ops if op.get_name() == 'tt.make_range'}
    if len(widths) != 1:
        raise ValueError('expected one uniform tl.arange width')
    block = widths.pop()
    if not 1 <= block <= 1024:
        raise ValueError(f'unsupported TTIR block width {block}')

    bodies = _reduction_bodies(ops)
    literals = iter(re.findall(r' = arith\.constant (.+?) : ', module.str_nodebug()))
    lines = [f'__global__ void aurora_triton_kernel({", ".join(params)}) {{']
    stores = 0
    for i, op in enumerate(ops):
        name = op.get_name()
        if name in ('builtin.module', 'tt.func', 'tt.return'):
            continue
        if bodies and op.get_block().get_parent().id() in bodies:
            continue
        if (op.get_num_regions() and name != 'tt.reduce') or op.get_num_results() > 1:
            raise ValueError(f'unsupported TTIR operation {name}')
        operands = [op.get_operand(j) for j in range(op.get_num_operands())]
        if any(arg.id() not in values for arg in operands):
            raise ValueError(f'unsupported TTIR control flow at {name}')
        args = [values[arg.id()] for arg in operands]
        if name == 'tt.store':
            shape = operands[0].get_shape()
            if shape not in (None, [block]) or len(args) not in (2, 3):
                raise ValueError('unsupported TTIR store shape or mask')
            target, data = args[:2]
            if target.element == 'unsigned':
                data = f'unsigned({data})'
            conditions = ['threadIdx.x == 0u'] if shape is None else []
            if len(args) == 3:
                conditions.append(args[2])
            guard = 'if (' + ' && '.join(conditions) + ') ' if conditions else ''
            lines.append(f'    {guard}{target.access()} = {data};')
            stores += 1
            continue
        if op.get_num_results() != 1:
            raise ValueError(f'unsupported TTIR operation {name}')

        result = op.get_result(0)
        kind = str(result.get_type())
        if result.get_shape() is not None:
            if result.get_shape() != [block]:
                raise ValueError(f'unsupported TTIR shape {kind} at {name}')
            kind = kind.removeprefix(f'tensor<{block}x').removesuffix('>')
        if kind not in (*_LOCAL_TYPES, 'i1', '!tt.ptr<f16>', '!tt.ptr<f32>', '!tt.ptr<i32>'):
            raise ValueError(f'unsupported TTIR type {kind} at {name}')
        tmp = f't{i}'
        if name == 'tt.get_program_id':
            if op.get_int_attr('axis') != 0:
                raise ValueError('only tl.program_id(0) is supported')
            value = 'int(blockIdx.x)'
        elif name == 'tt.reduce':
            value = _reduce(lines, op, bodies[op.get_region(0).id()], args[0], kind, block, tmp)
        elif name in _MATH and kind == 'f32':
            lines.append(f'    float {tmp} = {_MATH[name]}({args[0]});')
            value = tmp
        elif name == 'tt.make_range':
            if op.get_int_attr('start') != 0:
                raise ValueError('only tl.arange(0, BLOCK) is supported')
            value = 'int(threadIdx.x)'
        elif name == 'arith.constant':
            value = _literal(next(literals, ''), kind)
        elif name == 'tt.splat':
            value = args[0]
        elif name == 'arith.bitcast' and str(operands[0].get_type()) == str(result.get_type()):
            # Triton represents a change of integer signedness this way.
            value = args[0]
        elif name == 'tt.addptr':
            base, offset = args
            index = f'({base.index}) + ({offset})' if base.index else offset
            value = _Pointer(base.name, base.element, index)
        elif name == 'arith.cmpf':
            # MLIR ordered comparisons and unordered not-equal match C++
            # relational operators, including their behavior for NaNs.
            predicate = op.get_int_attr('predicate')
            relation = {1: '==', 2: '>', 3: '>=', 4: '<', 5: '<=', 13: '!='}.get(predicate)
            if relation is None:
                raise ValueError(f'unsupported TTIR floating predicate {predicate}')
            value = f'({args[0]} {relation} {args[1]})'
        elif name == 'arith.select' and kind in _LOCAL_TYPES:
            lines.append(f'    {_LOCAL_TYPES[kind]} {tmp} = {args[0]} ? {args[1]} : {args[2]};')
            value = tmp
        elif name in ('arith.sitofp', 'arith.uitofp') and kind == 'f32':
            arg = args[0] if name == 'arith.sitofp' else f'unsigned({args[0]})'
            lines.append(f'    float {tmp} = float({arg});')
            value = tmp
        elif name == 'arith.cmpi':
            predicate = op.get_int_attr('predicate')
            if predicate not in range(10):
                raise ValueError(f'unsupported TTIR integer predicate {predicate}')
            lhs, rhs = args
            if predicate >= 6:
                lhs, rhs = f'unsigned({lhs})', f'unsigned({rhs})'
            symbol = ('==', '!=', '<', '<=', '>', '>=', '<', '<=', '>', '>=')[predicate]
            value = f'({lhs} {symbol} {rhs})'
        elif name == 'arith.extf' and kind == 'f32':
            lines.append(f'    float {tmp} = __half2float({args[0]});')
            value = tmp
        elif name == 'arith.truncf' and kind == 'f16':
            lines.append(f'    __half {tmp} = __float2half_rn({args[0]});')
            value = tmp
        elif name in _BINARY and kind in _LOCAL_TYPES:
            lhs, rhs = args
            if kind == 'f16':
                # TTIR's half-typed result is a rounding boundary, even if
                # the next operation immediately extends it to float.
                lhs, rhs = f'__half2float({lhs})', f'__half2float({rhs})'
            expr = f'{lhs} {_BINARY[name]} {rhs}'
            if kind == 'f16':
                expr = f'__float2half_rn({expr})'
            lines.append(f'    {_LOCAL_TYPES[kind]} {tmp} = {expr};')
            value = tmp
        elif name == 'tt.load':
            if op.get_bool_attr('isVolatile') or len(args) not in (1, 2, 3):
                raise ValueError('unsupported volatile or nonstandard TTIR load')
            source = args[0]
            access = source.access()
            if source.element == 'unsigned':
                access = f'int({access})'
            ctype = _LOCAL_TYPES[kind]
            if len(args) == 1:
                lines.append(f'    {ctype} {tmp} = {access};')
            else:
                other = args[2] if len(args) == 3 else _literal('0', kind)
                lines.append(f'    {ctype} {tmp} = {other};')
                lines.append(f'    if ({args[1]}) {tmp} = {access};')
            value = tmp
        else:
            raise ValueError(f'unsupported TTIR operation {name}')
        values[result.id()] = value
    if not stores:
        raise ValueError('TTIR pointwise kernel needs a tensor store')
    return '\n'.join(lines + ['}', '']), block


def lower(fn, signature, constants):
    """Return HIP source and threads per block for a Triton JIT function."""
    if list(signature) != list(fn.arg_names):
        raise ValueError('signature must match the Triton argument order')
    if set(constants) != {key for key, ty in signature.items() if ty == 'constexpr'}:
        raise ValueError('constants must match the constexpr arguments')
    runtime = [kind for kind in signature.values() if kind != 'constexpr']
    for kind in runtime:
        if kind not in _TYPES and not (kind.startswith('*') and kind[1:] in _POINTER_TYPES):
            raise ValueError(f'unsupported Triton signature type {kind}')
    context = ir.context()
    ir.load_dialects(context)
    # The AST frontend needs these options for arithmetic, but no backend,
    # target driver, device library or target-specific compilation passes.
    options = SimpleNamespace(arch='aurora', debug=False, sanitize_overflow=False)
    source = ASTSource(fn, signature, constexprs=constants)
    module = source.make_ir(None, options, {}, {}, context)
    # tl.sum and tl.max use JIT helper functions for their combiners.
    # Inline them with Triton's own pass before inspecting the region.
    pm = ir.pass_manager(context)
    passes.common.add_inliner(pm)
    pm.run(module, 'aurora-inline')
    return _emit(module, runtime)
