"""Lower Triton 3.8 TTIR to Aurora HIP, one Vulkan workgroup per program."""

from collections import Counter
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
    if kind == 'f32' and text in ('0xFF800000', '0x7F800000'):
        return f'__uint_as_float({text}u)'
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
    expr = _combiner(combine, kind)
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


def _combiner(combine, kind):
    expressions = {
        ('arith.addf', 'f32'): '{a} + {b}',
        ('arith.addi', 'i32'): '{a} + {b}',
        ('arith.maximumf', 'f32'): '(isnan({a}) ? {a} : (isnan({b}) ? {b} : fmaxf({a}, {b})))',
        ('arith.maxnumf', 'f32'): 'fmaxf({a}, {b})',
        ('arith.minnumf', 'f32'): 'fminf({a}, {b})',
    }
    expr = expressions.get((combine, kind))
    if expr is None:
        raise ValueError(f'unsupported TTIR reduction {combine} on {kind}')
    return expr


def lower(fn, signature, constants, *, subgroup=0):
    """Return portable HIP or device-specific GLSL and threads per block."""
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
    if subgroup in (32, 64):
        try:
            return _emit(module, runtime, subgroup)
        except _TileTooLarge:
            # An otherwise legal portable tile may not fit the extra FP32
            # scratch needed to redistribute cooperative fragments.
            pass
    return _emit(module, runtime, 0)


def _expression(op, args, kind):
    """Return a scalar expression for one element of a pointwise operation."""
    name = op.get_name()
    if name in _MATH and kind == 'f32':
        return f'{_MATH[name]}({args[0]})'
    if name in ('arith.maxnumf', 'arith.maximumf', 'arith.minnumf') and kind == 'f32':
        return _combiner(name, kind).format(a=args[0], b=args[1])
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


class _TileTooLarge(ValueError):
    pass


def _cooperative(op):
    if op.get_name() != 'tt.dot' or _kind(op.get_result(0)) != 'f32':
        return False
    return all(_kind(v) == 'f16' and len(v.get_shape()) == 2
               and all(d % 16 == 0 for d in v.get_shape())
               for v in (op.get_operand(0), op.get_operand(1)))


def _dense_product(ops, entry, runtime, text):
    """Prove an entire masked row-major product before bypassing its scalar exchanges.

    Match SSA edges, including both axes of each bounds check. A different
    stride, mask, accumulator, epilogue or side effect keeps the generic path.
    """
    if runtime != ['*fp16', '*fp16', '*fp32', 'i32', 'i32', 'i32']:
        return None
    loops = [op for op in ops if op.get_name() == 'scf.for']
    stores = [op for op in ops if op.get_name() == 'tt.store']
    dots = [op for op in ops if op.get_name() == 'tt.dot']
    if len(loops) != 1 or len(stores) != 1 or len(dots) != 1:
        return None
    loop, store, dot = loops[0], stores[0], dots[0]
    if (loop.get_num_results() != 1 or store.get_num_operands() != 3
            or store.get_operand(1).id() != loop.get_result(0).id()
            or dot.get_block().get_parent().id() != loop.get_region(0).id()):
        return None
    block = dot.get_block()
    yields = [op for op in ops if op.get_name() == 'scf.yield']
    if (len(yields) != 1 or yields[0].get_operand(0).id() != dot.get_result(0).id()
            or dot.get_operand(2).id() != block.get_argument(1).id()):
        return None
    m, n = dot.get_result(0).get_shape()
    k = dot.get_operand(0).get_shape()[1]
    values = {entry.args(i).id(): name for i, name in enumerate('ABCMNK')}
    values[block.get_argument(0).id()] = 'p'
    literals = iter(re.findall(r' = arith\.constant (.+?) : ', text))
    for op in ops:
        name = op.get_name()
        if op.get_num_results() != 1:
            continue
        result = op.get_result(0)
        args = tuple(values.get(op.get_operand(i).id()) for i in range(op.get_num_operands()))
        if name == 'arith.constant':
            value = _literal(next(literals), _kind(result))
        elif name == 'tt.get_program_id':
            value = ('pid', op.get_int_attr('axis'))
        elif name == 'tt.make_range':
            value = ('range', op.get_int_attr('start'), result.get_shape()[0])
        elif name in ('tt.splat', 'tt.broadcast'):
            value = args[0]
        elif name == 'tt.expand_dims':
            value = ('expand', op.get_int_attr('axis'), args[0])
        elif name == 'arith.cmpi' and op.get_int_attr('predicate') == 2:
            value = ('lt', *args)
        elif name in ('arith.muli', 'arith.addi', 'tt.addptr', 'arith.andi', 'tt.load'):
            value = (name, *args)
        else:
            continue
        values[result.id()] = value

    def arg(op, i):
        return values.get(op.get_operand(i).id())

    def access(base, row, col, height, width):
        x, y = ('expand', 1, row), ('expand', 0, col)
        ptr = ('tt.addptr', ('tt.addptr', base, ('arith.muli', x, width)), y)
        mask = ('arith.andi', ('lt', x, height), ('lt', y, width))
        return ptr, mask

    rows = ('arith.addi', ('arith.muli', ('pid', 0), str(m)), ('range', 0, m))
    cols = ('arith.addi', ('arith.muli', ('pid', 1), str(n)), ('range', 0, n))
    inner = ('arith.addi', 'p', ('range', 0, k))
    if ([arg(loop, i) for i in range(4)] == ['0', 'K', str(k), '0.0f']
            and arg(dot, 0) == ('tt.load', *access('A', rows, inner, 'M', 'K'), '__float2half_rn(0.0f)')
            and arg(dot, 1) == ('tt.load', *access('B', inner, cols, 'K', 'N'), '__float2half_rn(0.0f)')
            and (arg(store, 0), arg(store, 2)) == access('C', rows, cols, 'M', 'N')):
        return m, n, k
    return None


def _direct_product(m, n, k, groups):
    # Share each A and B fragment across several accumulator fragments.
    gm = min(groups, m // 16)
    gn = groups // gm
    rm, rn = m // (16 * gm), n // (16 * gn)
    return f"""
    if (arg3 >= int(gl_NumWorkGroups.x * {m}u) && arg4 >= int(gl_NumWorkGroups.y * {n}u)
            && arg5 >= 0 && arg5 % {k} == 0 && arg4 % 8 == 0
            && (off0 | off1) % 8u == 0u && off2 % 4u == 0u) {{
        // Traverse adjacent columns together so neighboring groups reuse A.
        uint idx = gl_WorkGroupID.x + gl_WorkGroupID.y * gl_NumWorkGroups.x;
        uint row0 = (idx / gl_NumWorkGroups.y) * {m}u;
        uint col0 = (idx % gl_NumWorkGroups.y) * {n}u;
        uint row = row0 + (gl_SubgroupID % {gm}u) * {rm * 16}u;
        uint col = col0 + (gl_SubgroupID / {gm}u) * {rn * 16}u;
        uint stride = uint(arg4), depth = uint(arg5);
        MC acc[{rm * rn}];
        for (int i = 0; i < {rm * rn}; ++i) acc[i] = MC(0.0);
        for (uint p = 0u; p < depth; p += 16u) {{
            MA a[{rm}]; MB b[{rn}];
            for (int i = 0; i < {rm}; ++i)
                coopMatLoad(a[i], arg0, off0 + (row + i * 16u) * depth + p, depth, ROW);
            for (int j = 0; j < {rn}; ++j)
                coopMatLoad(b[j], arg1, off1 + p * stride + col + j * 16u, stride, ROW);
            for (int i = 0; i < {rm}; ++i)
                for (int j = 0; j < {rn}; ++j)
                    acc[i * {rn} + j] = coopMatMulAdd(a[i], b[j], acc[i * {rn} + j]);
        }}
        for (int i = 0; i < {rm}; ++i)
            for (int j = 0; j < {rn}; ++j)
                coopMatStore(acc[i * {rn} + j], arg2, off2 + (row + i * 16u) * stride
                             + col + j * 16u, stride, ROW);
        return;
    }}"""


class _Emitter:
    def __init__(self, module, runtime, subgroup):
        ops = []
        module.walk(ops.append)
        self.block = _block_size(ops)
        dots = [op for op in ops if _cooperative(op)] if subgroup else []
        self.subgroup = subgroup if dots else 0
        if dots:
            fragments = min(math.prod(op.get_result(0).get_shape()) // 256 for op in dots)
            self.block = min(self.block, fragments * subgroup)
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
                offset = f'int(off{i})' if self.subgroup else '0'
                value = _Value(offset, name, ctype == 'unsigned')
            else:
                params.append(f'{ctype} {name}')
                value = _Value(f'int({name})' if kind == 'u32' else name)
            self.values[entry.args(i).id()] = value

        functions = [op for op in ops if op.get_name() == 'tt.func']
        if len(functions) != 1:
            raise ValueError('unsupported TTIR with multiple functions')
        self.body = functions[0].get_region(0).id()
        self.bodies = _reduction_bodies(ops)
        text = module.str_nodebug()
        self.literals = iter(re.findall(r' = arith\.constant (.+?) : ', text))
        # The binding has no dense integer array attribute accessor.
        self.orders = iter(re.findall(r'tt\.trans .*?order = array<i32: (.*?)>', text))
        # A transpose consumed only as the RHS of a dot can stay in the
        # producer's layout. The matrix load selects the alternate stride.
        uses = Counter(op.get_operand(i).id() for op in ops for i in range(op.get_num_operands()))
        self.dot_rhs = {op.get_operand(1).id() for op in ops if op.get_name() == 'tt.dot'
                        and uses[op.get_operand(1).id()] == 1}
        self.column_major = set()
        # walk visits loop bodies before their enclosing operation. Rebuild
        # region order so block arguments exist before we lower their users.
        self.regions = {}
        for i, op in enumerate(ops):
            if op.get_name() not in ('builtin.module', 'tt.func'):
                region = op.get_block().get_parent().id()
                self.regions.setdefault(region, []).append((f't{i}', op))
        self.lines = [f'__global__ void aurora_triton_kernel({", ".join(params)}) {{']
        if dots:
            dense = _dense_product(ops, entry, runtime, text)
            if dense:
                # One 64-lane wave or two 32-lane waves for common tiles.
                self.block = min(self.block, max(64, math.prod(dense[:2]) // 64))
                self.lines.append(_direct_product(*dense, self.block // subgroup))
            if any(math.prod(op.get_result(i).get_shape() or ()) > self.block * 64
                   for op in ops for i in range(op.get_num_results())):
                raise _TileTooLarge('too many elements per cooperative lane')
        self.stores = 0
        self.shared = 0

    def parts(self, shape):
        return range(max(1, math.prod(shape or ()) // self.block))

    def allocate(self, size, width=4):
        self.shared += size * width
        if self.shared > 32 * 1024:
            raise _TileTooLarge('TTIR workgroup exceeds 32 KiB of shared memory')

    def registers(self, tmp, result, expr, base=None):
        """Materialize all parts, including snapshots for simultaneous yields."""
        names = []
        ctype = _LOCAL_TYPES[_kind(result)]
        for part in self.parts(result.get_shape()):
            name = f'{tmp}_{part}'
            self.lines.append(f'    {ctype} {name} = {expr(part)};')
            names.append(name)
        return _Value(tuple(names), base.base if base else '', base.unsigned if base else False)

    def stage(self, tmp, operand, value, *, half=False):
        size = math.prod(operand.get_shape())
        self.allocate(size, 2 if half else 4)
        kind = _kind(operand)
        ctype = 'float' if kind in ('f16', 'f32') else 'int'
        if half:
            ctype = '__half'
        self.lines.append(f'    __shared__ {ctype} {tmp}[{size}];')
        guard = f'if (threadIdx.x < {size}u) ' if size < self.block else ''
        for part in self.parts(operand.get_shape()):
            expr = value.at(part, self.block)
            if kind == 'f16' and not half:
                expr = f'__half2float({expr})'
            elif kind == 'i1':
                expr = f'int({expr})'
            self.lines.append(f'    {guard}{tmp}[{_index(part, self.block)}] = {expr};')

    def row_reduce(self, tmp, result, operand, value, combine):
        rows, cols = operand.get_shape()
        kind = _kind(result)
        expr = _combiner(combine, kind)
        # Transpose into shared storage so consecutive readers visit distinct
        # rows in the same column. Replicate short result vectors like arange.
        self.allocate(rows * cols)
        array = tmp + 's'
        self.lines.append(f'    __shared__ {_LOCAL_TYPES[kind]} {array}[{rows * cols}];')
        guard = f'if (threadIdx.x < {rows * cols}u) ' if rows * cols < self.block else ''
        for p in self.parts([rows, cols]):
            i = _index(p, self.block)
            self.lines.append(f'    {guard}{array}[({i} % {cols}) * {rows} + {i} / {cols}]'
                              f' = {value.at(p, self.block)};')
        self.lines.append('    __syncthreads();')
        indices = [f'({_index(p, self.block)} % {rows})' for p in self.parts([rows])]
        out = self.registers(tmp, result, lambda p: f'{array}[{indices[p]}]')
        self.lines.append(f'    for (int j = 1; j < {cols}; ++j) {{')
        for reg, i in zip(out.expr, indices):
            rhs = expr.format(a=reg, b=f'{array}[j * {rows} + {i}]')
            self.lines.append(f'        {reg} = {rhs};')
        self.lines.extend(['    }', '    __syncthreads();'])
        return out

    def transpose(self, tmp, result, operand, value):
        order = next(self.orders, '')
        if order == '0, 1':
            return value
        if order != '1, 0' or len(result.get_shape()) != 2:
            raise ValueError('expected a two-dimensional TTIR transpose')
        if result.id() in self.dot_rhs:
            self.column_major.add(result.id())
            return value
        rows, cols = operand.get_shape()
        return self.remap(tmp, result, operand, value, f'((@ % {rows}) * {cols} + (@ / {rows}) % {cols})')

    def matrix_dot(self, tmp, result, operands, args, m, n, k):
        # Cooperative components have no portable mapping to lanes. Exchange
        # them through a row-major tile when crossing a scalar SSA boundary.
        self.stage(tmp + 'a', operands[0], args[0], half=True)
        self.stage(tmp + 'b', operands[1], args[1], half=True)
        zero = args[2].expr == '0.0f'
        if zero:
            self.allocate(m * n)
            self.lines.append(f'    __shared__ float {tmp}c[{m * n}];')
        else:
            self.stage(tmp + 'c', operands[2], args[2])
        self.lines.append('    __syncthreads();')
        groups = self.block // self.subgroup
        b_layout = (f'col * {k}u + j, {k}, COL' if operands[1].id() in self.column_major
                    else f'j * {n}u + col, {n}, ROW')
        for i in range(0, m * n // 256, groups):
            self.lines.extend([
                '    {',
                f'        uint frag = gl_SubgroupID + {i}u;',
                f'        uint row = (frag / {n // 16}u) * 16u;',
                f'        uint col = (frag % {n // 16}u) * 16u;',
                '        MC accum = MC(0.0);' if zero else
                f'        MC accum; coopMatLoad(accum, {tmp}c, row * {n}u + col, {n}, ROW);',
                f'        for (uint j = 0u; j < {k}u; j += 16u) {{',
                '            MA a; MB b;',
                f'            coopMatLoad(a, {tmp}a, row * {k}u + j, {k}, ROW);',
                f'            coopMatLoad(b, {tmp}b, {b_layout});',
                '            accum = coopMatMulAdd(a, b, accum);',
                '        }',
                f'        coopMatStore(accum, {tmp}c, row * {n}u + col, {n}, ROW);',
                '    }',
            ])
        self.lines.append('    __syncthreads();')
        out = self.registers(tmp, result, lambda p: f'{tmp}c[{_index(p, self.block)}]')
        self.lines.append('    __syncthreads();')
        return out

    def dot(self, tmp, op, result, operands, args):
        if (len(result.get_shape()) != 2 or _kind(result) != 'f32'
                or _kind(operands[0]) not in ('f16', 'f32')):
            raise ValueError('expected 2D FP16 or FP32 dot with FP32 accumulation')
        m, n = result.get_shape()
        k = operands[0].get_shape()[1]
        if operands[0].get_shape() != [m, k] or operands[1].get_shape() != [k, n]:
            raise ValueError('incompatible TTIR dot shapes')
        if self.subgroup and _cooperative(op):
            return self.matrix_dot(tmp, result, operands, args, m, n, k)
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
            if operands[1].id() in self.column_major:
                b = f'{tmp}b[({idx} % {n}) * {k} + j]'
            else:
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
        return self.remap(tmp, result, operand, value, index)

    def remap(self, tmp, result, operand, value, index):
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
        if name == 'tt.trans':
            return self.transpose(tmp, result, operands[0], args[0])
        if name == 'tt.reduce':
            combine = self.bodies[op.get_region(0).id()]
            if (len(operands) == 1 and len(operands[0].get_shape()) == 2
                    and op.get_int_attr('axis') == 1):
                return self.row_reduce(tmp, result, operands[0], args[0], combine)
            self.allocate(self.block)
            reduced = _reduce(self.lines, op, combine, args[0].at(0, self.block),
                              kind, self.block, tmp)
            if op.get_block().get_parent().id() != self.body:
                # Finish reading lane zero before the next iteration reuses it.
                self.lines.append('    __syncthreads();')
            return _Value(reduced)
        if name == 'tt.dot':
            return self.dot(tmp, op, result, operands, args)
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


def _emit(module, runtime, subgroup):
    emitter = _Emitter(module, runtime, subgroup)
    emitter.region(emitter.body)
    if not emitter.stores:
        raise ValueError('TTIR kernel needs a store')
    if emitter.subgroup:
        return _glsl(emitter, runtime), emitter.block
    return '\n'.join(emitter.lines + ['}', '']), emitter.block


_GLSL_HEADER = """#version 460
#extension GL_KHR_cooperative_matrix : require
#extension GL_KHR_memory_scope_semantics : require
#extension GL_KHR_shader_subgroup_basic : require
#extension GL_EXT_shader_explicit_arithmetic_types_float16 : require
#extension GL_EXT_shader_16bit_storage : require
#pragma use_vulkan_memory_model
#define MA coopmat<float16_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseA>
#define MB coopmat<float16_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseB>
#define MC coopmat<float, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator>
#define ROW gl_CooperativeMatrixLayoutRowMajor
#define COL gl_CooperativeMatrixLayoutColumnMajor
layout(local_size_x_id=0, local_size_y_id=1, local_size_z_id=2) in;"""

# Only the identifiers generated by the scalar emitter need translation.
_GLSL_NAMES = {
    '__half': 'float16_t', '__half2float': 'float', '__float2half_rn': 'half_rn',
    '__uint_as_float': 'uintBitsToFloat', 'unsigned': 'uint', '__syncthreads': 'barrier',
    'threadIdx': 'gl_LocalInvocationID', 'blockIdx': 'gl_WorkGroupID', 'gridDim': 'gl_NumWorkGroups',
    'fmaf': 'fma', 'fmaxf': 'max', 'fminf': 'min', 'rsqrtf': 'inversesqrt',
    'sqrtf': 'sqrt', 'expf': 'exp', 'exp2f': 'exp2', 'logf': 'log', 'log2f': 'log2',
}


def _glsl(emitter, runtime):
    """Emit the same descriptor and push-constant ABI as hipvk.shader."""
    lines = [_GLSL_HEADER]
    layout = ''
    scalars, offsets = [], []
    half_mask = 0
    for i, kind in enumerate(runtime):
        ty = _POINTER_TYPES[kind.lstrip('*')]
        ty = _GLSL_NAMES.get(ty, ty)
        if kind.startswith('*'):
            binding = len(offsets)
            if ty == 'float16_t':
                if binding >= 32:
                    raise ValueError('FP16 binding exceeds the pointer mask')
                half_mask |= 1 << binding
            layout += 'p'
            lines.append(f'layout(std430, binding={binding}) buffer B{binding} {{ {ty} arg{i}[]; }};')
            offsets.append(f'    uint off{i};')
        else:
            layout += 's'
            scalars.append(f'    {ty} arg{i};')
    lines.extend(['layout(push_constant, std430) uniform Params {', *scalars, *offsets, '};'])
    lines.extend(['float16_t half_rn(float x) {',
                  '    return unpackFloat2x16(packHalf2x16(vec2(x, 0.0))).x;', '}'])
    body = ['void main() {']
    for line in emitter.lines[1:]:
        line = re.sub(r'\b\w+\b', lambda m: _GLSL_NAMES.get(m[0], m[0]), line)
        if line.strip().startswith('__shared__ '):
            lines.append(line.strip().replace('__shared__', 'shared'))
        else:
            body.append(line)
    # Keep the launch metadata with the source for offline compilation.
    lines.append(f'// aurora_triton_kernel {layout} {emitter.shared} 0 {half_mask} 1 1 '
                 f'{emitter.subgroup} 0 0')
    return '\n'.join(lines + body + ['}', ''])
