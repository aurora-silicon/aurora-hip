"""Lower Triton 3.8 TTIR to Aurora HIP, one Vulkan workgroup per program."""

from dataclasses import dataclass
import math
import re
from types import SimpleNamespace

from triton._C.libtriton import ir, passes
from triton.compiler import ASTSource


_TYPES = {'fp32': 'float', 'i32': 'int', 'u32': 'unsigned'}
_POINTER_TYPES = {**_TYPES, 'fp16': '__half'}
_LOCAL_TYPES = {'i1': 'bool', 'f16': '__half', 'f32': 'float', 'i32': 'int'}
_MATH = {
    'math.exp': 'expf', 'math.rsqrt': 'rsqrtf', 'math.sqrt': 'sqrtf',
    'math.exp2': 'exp2f', 'math.log': 'logf', 'math.log2': 'log2f',
}
_BINARY = {
    'arith.andi': '&', 'arith.ori': '|', 'arith.xori': '^',
    'arith.addi': '+', 'arith.subi': '-', 'arith.muli': '*',
    'arith.addf': '+', 'arith.subf': '-', 'arith.mulf': '*', 'arith.divf': '/',
}


@dataclass(frozen=True)
class _Value:
    # Pure index expressions use @ for a row-major coordinate. Register
    # tuples instead hold one value per block-strided element of this lane.
    expr: str | tuple
    base: str = ''
    unsigned: bool = False

    def at(self, part, block):
        if isinstance(self.expr, tuple):
            return self.expr[part]
        return self.expr.replace('@', _index(part, block))

    def access(self, part, block):
        if not self.base:
            raise ValueError('expected TTIR pointer')
        return f'{self.base}[{self.at(part, block)}]'


def _index(part, block):
    return f'(int(threadIdx.x) + {part * block})' if part else 'int(threadIdx.x)'


def _kind(value):
    kind = str(value.get_type())
    shape = value.get_shape()
    if shape:
        prefix = 'tensor<' + ''.join(f'{d}x' for d in shape)
        kind = kind.removeprefix(prefix).removesuffix('>')
    if kind in ('!tt.ptr<f16>', '!tt.ptr<f32>', '!tt.ptr<i32>'):
        return 'i32'  # The base descriptor is separate from the element offset.
    if kind not in _LOCAL_TYPES:
        raise ValueError(f'unsupported TTIR type {kind}')
    return kind


def _literal(text, kind):
    # The 3.8 Python binding exposes scalar integer constants but returns
    # None for floats and dense splats. Read just their MLIR literal spelling.
    if text.startswith('dense<') and text.endswith('>'):
        text = text[6:-1]
    if kind == 'i1' and text in ('true', 'false'):
        return text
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
    options = SimpleNamespace(arch='aurora', debug=False, sanitize_overflow=False,
                              default_dot_input_precision='ieee',
                              allowed_dot_input_precisions=('ieee',))
    source = ASTSource(fn, signature, constexprs=constants)
    # Scalar FMAs impose no hardware matrix-instruction shape constraints.
    codegen = {'min_dot_size': lambda lhs, rhs: (1, 1, 1)}
    module = source.make_ir(None, options, codegen, {}, context)
    # tl.sum and tl.max use JIT helper functions for their combiners.
    # Inline them with Triton's own pass before inspecting the region.
    pm = ir.pass_manager(context)
    passes.common.add_inliner(pm)
    pm.run(module, 'aurora-inline')
    return _emit(module, runtime)


def _expression(op, args, kind):
    """Return a scalar expression for one element of a pointwise operation."""
    name = op.get_name()
    if name in _MATH and kind == 'f32':
        return f'{_MATH[name]}({args[0]})'
    if name in ('arith.maxnumf', 'arith.minnumf') and kind == 'f32':
        fn = 'fmaxf' if name == 'arith.maxnumf' else 'fminf'
        return f'{fn}({args[0]}, {args[1]})'
    if name == 'arith.select':
        return f'({args[0]} ? {args[1]} : {args[2]})'
    if name == 'arith.negf':
        return f'(-{args[0]})'
    if name in ('arith.sitofp', 'arith.uitofp') and kind == 'f32':
        arg = args[0] if name == 'arith.sitofp' else f'unsigned({args[0]})'
        return f'float({arg})'
    if name == 'arith.extf' and kind == 'f32':
        return f'__half2float({args[0]})'
    if name == 'arith.truncf' and kind == 'f16':
        return f'__float2half_rn({args[0]})'
    if name == 'arith.cmpf':
        # Ordered relations and unordered not-equal have C++ NaN semantics.
        predicate = op.get_int_attr('predicate')
        relation = {1: '==', 2: '>', 3: '>=', 4: '<', 5: '<=', 13: '!='}.get(predicate)
        if relation is None:
            raise ValueError(f'unsupported TTIR floating predicate {predicate}')
        return f'({args[0]} {relation} {args[1]})'
    if name == 'arith.cmpi':
        predicate = op.get_int_attr('predicate')
        if predicate not in range(10):
            raise ValueError(f'unsupported TTIR integer predicate {predicate}')
        lhs, rhs = args
        if predicate >= 6:
            lhs, rhs = f'unsigned({lhs})', f'unsigned({rhs})'
        symbol = ('==', '!=', '<', '<=', '>', '>=', '<', '<=', '>', '>=')[predicate]
        return f'({lhs} {symbol} {rhs})'
    if name == 'tt.addptr':
        return f'({args[0]} + {args[1]})'
    if name in _BINARY:
        lhs, rhs = args
        if kind == 'f16':
            # Each half-typed result is a rounding boundary.
            lhs, rhs = f'__half2float({lhs})', f'__half2float({rhs})'
        symbol = _BINARY[name]
        if kind == 'i1':
            symbol = {'&': '&&', '|': '||', '^': '!='}[symbol]
        expr = f'({lhs} {symbol} {rhs})'
        return f'__float2half_rn({expr})' if kind == 'f16' else expr
    raise ValueError(f'unsupported TTIR operation {name}')


def _block_size(ops):
    shapes = [op.get_result(i).get_shape() for op in ops for i in range(op.get_num_results())]
    shapes = [s for s in shapes if s]
    if any(len(s) > 2 or any(d <= 0 or d & (d - 1) for d in s) for s in shapes):
        raise ValueError('expected power-of-two TTIR vectors or matrices')
    if any(len(s) == 2 for s in shapes):
        block = min(256, max(map(math.prod, shapes)))
        if any(math.prod(s) > block * 64 for s in shapes):
            raise ValueError('unsupported TTIR tile with more than 64 elements per thread')
        return block
    widths = {s[0] for s in shapes}
    if len(widths) > 1 or any(w > 1024 for w in widths):
        raise ValueError('expected one uniform tl.arange width up to 1024')
    return next(iter(widths), 1)


class _Emitter:
    def __init__(self, module, runtime):
        entry = module.get_function(module.get_entry_func_name())
        if entry.get_num_args() != len(runtime):
            raise ValueError('unexpected Triton argument ABI')
        self.values = {}
        params = []
        for i, kind in enumerate(runtime):
            name = f'arg{i}'
            ctype = _POINTER_TYPES[kind.lstrip('*')]
            if kind.startswith('*'):
                params.append(f'{ctype}* {name}')
                value = _Value('0', name, ctype == 'unsigned')
            else:
                params.append(f'{ctype} {name}')
                value = _Value(f'int({name})' if kind == 'u32' else name)
            self.values[entry.args(i).id()] = value

        ops = []
        module.walk(ops.append)
        functions = [op for op in ops if op.get_name() == 'tt.func']
        if len(functions) != 1:
            raise ValueError('unsupported TTIR with multiple functions')
        self.body = functions[0].get_region(0).id()
        self.block = _block_size(ops)
        self.bodies = _reduction_bodies(ops)
        self.literals = iter(re.findall(r' = arith\.constant (.+?) : ', module.str_nodebug()))
        # walk visits loop bodies before their enclosing operation. Rebuild
        # region order so block arguments exist before we lower their users.
        self.regions = {}
        for i, op in enumerate(ops):
            if op.get_name() not in ('builtin.module', 'tt.func'):
                region = op.get_block().get_parent().id()
                self.regions.setdefault(region, []).append((f't{i}', op))
        self.lines = [f'__global__ void aurora_triton_kernel({", ".join(params)}) {{']
        self.stores = 0
        self.shared = 0

    def parts(self, shape):
        return range(max(1, math.prod(shape or ()) // self.block))

    def allocate(self, size):
        self.shared += size * 4
        if self.shared > 32 * 1024:
            raise ValueError('TTIR workgroup exceeds 32 KiB of shared memory')

    def registers(self, tmp, result, expr, base=None):
        """Materialize all parts, including snapshots for simultaneous yields."""
        names = []
        ctype = _LOCAL_TYPES[_kind(result)]
        for part in self.parts(result.get_shape()):
            name = f'{tmp}_{part}'
            self.lines.append(f'    {ctype} {name} = {expr(part)};')
            names.append(name)
        return _Value(tuple(names), base.base if base else '', base.unsigned if base else False)

    def stage(self, tmp, operand, value):
        size = math.prod(operand.get_shape())
        self.allocate(size)
        kind = _kind(operand)
        ctype = 'float' if kind in ('f16', 'f32') else 'int'
        self.lines.append(f'    __shared__ {ctype} {tmp}[{size}];')
        guard = f'if (threadIdx.x < {size}u) ' if size < self.block else ''
        for part in self.parts(operand.get_shape()):
            expr = value.at(part, self.block)
            if kind == 'f16':
                expr = f'__half2float({expr})'
            elif kind == 'i1':
                expr = f'int({expr})'
            self.lines.append(f'    {guard}{tmp}[{_index(part, self.block)}] = {expr};')

    def dot(self, tmp, result, operands, args):
        if (len(result.get_shape()) != 2 or _kind(result) != 'f32'
                or _kind(operands[0]) not in ('f16', 'f32')):
            raise ValueError('expected 2D FP16 or FP32 dot with FP32 accumulation')
        m, n = result.get_shape()
        k = operands[0].get_shape()[1]
        if operands[0].get_shape() != [m, k] or operands[1].get_shape() != [k, n]:
            raise ValueError('incompatible TTIR dot shapes')
        self.stage(tmp + 'a', operands[0], args[0])
        self.stage(tmp + 'b', operands[1], args[1])
        self.lines.append('    __syncthreads();')
        acc = self.registers(tmp, result, lambda p: args[2].at(p, self.block))
        self.lines.append(f'    for (int j = 0; j < {k}; ++j) {{')
        for p, reg in enumerate(acc.expr):
            idx = _index(p, self.block)
            if m * n < self.block:
                idx = f'({idx} % {m * n})'
            a = f'{tmp}a[({idx} / {n}) * {k} + j]'
            b = f'{tmp}b[j * {n} + ({idx} % {n})]'
            self.lines.append(f'        {reg} = fmaf({a}, {b}, {reg});')
        # Every lane must finish reading before the next K tile overwrites A/B.
        self.lines.extend(['    }', '    __syncthreads();'])
        return acc

    def broadcast(self, tmp, result, operand, value):
        shape = operand.get_shape()
        target = result.get_shape()
        if shape == target:
            return value
        if len(shape) != 2 or any(a not in (1, b) for a, b in zip(shape, target)):
            raise ValueError('unsupported TTIR broadcast')
        # Wrap the row too when a small target is replicated across lanes.
        if math.prod(shape) == 1:
            index = '0'
        elif shape[0] == 1:
            index = f'(@ % {target[1]})'
        elif math.prod(target) < self.block:
            index = f'((@ / {target[1]}) % {target[0]})'
        else:
            index = f'(@ / {target[1]})'
        if isinstance(value.expr, str):
            return _Value(value.expr.replace('@', index), value.base, value.unsigned)
        # Unlike offsets, a previously loaded vector may live in another lane.
        self.stage(tmp + 's', operand, value)
        self.lines.append('    __syncthreads();')
        expr = f'{tmp}s[{index}]'
        if _kind(result) == 'f16':
            expr = f'__float2half_rn({expr})'
        elif _kind(result) == 'i1':
            expr = f'bool({expr})'
        mapped = _Value(expr)
        out = self.registers(tmp, result, lambda p: mapped.at(p, self.block), value)
        self.lines.append('    __syncthreads();')
        return out

    def loop(self, tmp, op, operands, args):
        body = op.get_region(0).id()
        block = self.regions[body][0][1].get_block()
        if (block.get_num_arguments() != len(args) - 2
                or any(str(v.get_type()) != 'i32' for v in operands[:3])):
            raise ValueError('expected TTIR for with scalar i32 bounds')
        iv = tmp + 'i'
        self.values[block.get_argument(0).id()] = _Value(iv)
        carried = []
        for i, initial in enumerate(args[3:]):
            result = op.get_result(i)
            reg = self.registers(f'{tmp}r{i}', result, lambda p: initial.at(p, self.block), initial)
            self.values[block.get_argument(i + 1).id()] = reg
            self.values[result.id()] = reg
            carried.append(reg)
        start, end, step = (arg.at(0, self.block) for arg in args[:3])
        self.lines.append(f'    for (int {iv} = {start}; {iv} < {end}; {iv} += {step}) {{')
        first = len(self.lines)
        yielded = self.region(body)
        if yielded is None or len(yielded) != len(carried):
            raise ValueError('expected matching scf.yield')
        # Snapshot every RHS before updating any register (e.g. a, b = b, a).
        updates = []
        for i, (dst, src) in enumerate(zip(carried, yielded)):
            if dst.base != src.base:
                raise ValueError('loop cannot change pointer base')
            temp = self.registers(f'{tmp}y{i}', op.get_result(i), lambda p: src.at(p, self.block))
            updates.extend(zip(dst.expr, temp.expr))
        for dst, src in updates:
            self.lines.append(f'    {dst} = {src};')
        self.lines[first:] = ['    ' + line for line in self.lines[first:]]
        self.lines.append('    }')

    def store(self, operands, args):
        target, data = args[:2]
        shape = operands[0].get_shape()
        size = math.prod(shape or ())
        for p in self.parts(shape):
            expr = data.at(p, self.block)
            if target.unsigned:
                expr = f'unsigned({expr})'
            conditions = [f'threadIdx.x < {size}u'] if size < self.block else []
            if len(args) == 3:
                conditions.append(args[2].at(p, self.block))
            guard = 'if (' + ' && '.join(conditions) + ') ' if conditions else ''
            self.lines.append(f'    {guard}{target.access(p, self.block)} = {expr};')
        self.stores += 1

    def operation(self, tmp, op, operands, args):
        name = op.get_name()
        result = op.get_result(0)
        kind = _kind(result)
        shape = result.get_shape()
        if name in ('tt.get_program_id', 'tt.get_num_programs'):
            axis = 'xyz'[op.get_int_attr('axis')]
            dim = 'gridDim' if name == 'tt.get_num_programs' else 'blockIdx'
            return _Value(f'int({dim}.{axis})')
        if name == 'tt.make_range':
            if op.get_int_attr('start') != 0:
                raise ValueError('only tl.arange(0, BLOCK) is supported')
            # Small vectors repeat across the workgroup. Only the first copy
            # stores, and every replica can safely load its own element.
            return _Value(f'(@ % {shape[0]})' if shape[0] < self.block else '@')
        if name == 'arith.constant':
            return _Value(_literal(next(self.literals, ''), kind))
        if name == 'tt.splat':
            return _Value(args[0].at(0, self.block), args[0].base, args[0].unsigned)
        if name == 'tt.expand_dims' or (name == 'arith.bitcast' and
                str(operands[0].get_type()) == str(result.get_type())):
            return args[0]
        if name == 'tt.broadcast':
            return self.broadcast(tmp, result, operands[0], args[0])
        if name == 'tt.reduce':
            self.allocate(self.block)
            combine = self.bodies[op.get_region(0).id()]
            reduced = _reduce(self.lines, op, combine, args[0].at(0, self.block),
                              kind, self.block, tmp)
            if op.get_block().get_parent().id() != self.body:
                # Finish reading lane zero before the next iteration reuses it.
                self.lines.append('    __syncthreads();')
            return _Value(reduced)
        if name == 'tt.dot':
            return self.dot(tmp, result, operands, args)
        if name == 'tt.load':
            if op.get_bool_attr('isVolatile') or len(args) not in (1, 2, 3):
                raise ValueError('unsupported volatile or nonstandard TTIR load')

            def load(p):
                access = args[0].access(p, self.block)
                if args[0].unsigned:
                    access = f'int({access})'
                if len(args) == 1:
                    return access
                other = args[2].at(p, self.block) if len(args) == 3 else _literal('0', kind)
                return f'{args[1].at(p, self.block)} ? {access} : {other}'

            return self.registers(tmp, result, load)

        base = args[0] if name == 'tt.addptr' else None
        # Keep index arithmetic symbolic until the consuming load/store has
        # selected its coordinates. This avoids shuffling rows/columns.
        if kind in ('i32', 'i1') and shape and all(isinstance(a.expr, str) for a in args):
            expr = _expression(op, [a.expr for a in args], kind)
            # Bound growth when a chain repeatedly uses both copies of a value.
            if len(expr) <= 512:
                return _Value(expr, base.base if base else '', base.unsigned if base else False)
        return self.registers(tmp, result, lambda p: _expression(
            op, [a.at(p, self.block) for a in args], kind), base)

    def region(self, region):
        for tmp, op in self.regions[region]:
            name = op.get_name()
            if name == 'tt.return':
                continue
            operands = [op.get_operand(i) for i in range(op.get_num_operands())]
            args = [self.values[v.id()] for v in operands]
            if name == 'scf.for':
                self.loop(tmp, op, operands, args)
            elif name == 'scf.yield':
                return args
            elif name == 'tt.store' and len(args) in (2, 3):
                self.store(operands, args)
            elif op.get_num_results() != 1 or (op.get_num_regions() and name != 'tt.reduce'):
                raise ValueError(f'unsupported TTIR operation {name}')
            else:
                self.values[op.get_result(0).id()] = self.operation(tmp, op, operands, args)


def _emit(module, runtime):
    emitter = _Emitter(module, runtime)
    emitter.region(emitter.body)
    if not emitter.stores:
        raise ValueError('TTIR kernel needs a store')
    return '\n'.join(emitter.lines + ['}', '']), emitter.block
