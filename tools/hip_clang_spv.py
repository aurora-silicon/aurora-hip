#!/usr/bin/env python3
"""Compile HIP device code to Vulkan 1.1 compute shaders and Aurora host C++.

Requires matching Clang 23, Python clang.cindex and libLLVM, ROCm headers
and SPIRV-Tools. Run hip_clang_spv.py input.hip output.cpp, then build the
output as C++17 with Aurora's include path and runtime.

Prototype subset: top-level kernels and direct template launches, 32-bit scalar arguments,
word-aligned buffer views, static shared memory, inlined C++ helpers and
structured acyclic control flow. Byte/halfword loads require the enclosing
word to be accessible. Wide integers use pairs of words (add/sub/mul/bitwise).
Unsupported IR is diagnosed before writing the host file.
"""

import argparse
import ctypes as ct
from dataclasses import dataclass
from pathlib import Path
import struct
import subprocess
import sys
import tempfile

import clang.cindex as ci

sys.dont_write_bytecode = True
import hipvk  # Reuse the host launch syntax, registration and runtime ABI only.


# Use the LLVM C API to walk optimized bitcode. In particular, source type
# spellings are insufficient to compute GEP strides and nested record padding.
llvm = ct.CDLL('libLLVM.so')
P, U, S, Q = ct.c_void_p, ct.c_uint, ct.c_char_p, ct.c_ulonglong


def bind(result, args, names):
    for name in names.split():
        fn = getattr(llvm, 'LLVM' + name)
        fn.restype, fn.argtypes = result, args
        setattr(llvm, name, fn)


bind(P, [], 'ContextCreate')
bind(None, [P], 'ContextDispose DisposeMemoryBuffer DisposeModule DisposeMessage')
bind(P, [S, ct.c_size_t, S], 'CreateMemoryBufferWithMemoryRangeCopy')
bind(U, [P, P, ct.POINTER(P)], 'ParseBitcodeInContext2')
bind(P, [P, S], 'GetNamedFunction')
bind(P, [P], '''GetModuleDataLayout TypeOf GetElementType GetGEPSourceElementType
    GlobalGetValueType GetFirstBasicBlock GetNextBasicBlock GetBasicBlockTerminator
    GetFirstInstruction GetNextInstruction GetPreviousInstruction GetCalledValue GetCondition PrintValueToString
    IsAConstantInt IsAConstantFP IsAGlobalVariable IsAConstantExpr''')
bind(P, [P, U], '''GetParam GetOperand GetSuccessor GetIncomingValue GetIncomingBlock
    StructGetTypeAtIndex''')
bind(U, [P], '''GetTypeKind GetIntTypeWidth GetPointerAddressSpace GetInstructionOpcode
    GetNumOperands CountParams GetNumSuccessors GetICmpPredicate GetFCmpPredicate
    CountIncoming GetAlignment GetVolatile GetOrdering GetConstOpcode''')
bind(S, [P], 'GetValueName')
bind(Q, [P], 'ConstIntGetZExtValue')
bind(ct.c_double, [P, ct.POINTER(ct.c_int)], 'ConstRealGetDouble')
bind(Q, [P, P], 'ABISizeOfType')
bind(Q, [P, P, U], 'OffsetOfElement')


def describe(v):
    text = llvm.PrintValueToString(v)
    try:
        return ct.string_at(text).decode().strip()
    finally:
        llvm.DisposeMessage(text)


def walk(first, following):
    while first:
        yield first
        first = following(first)


def operands(v):
    return [llvm.GetOperand(v, i) for i in range(llvm.GetNumOperands(v))]


def kind(v):
    ty = llvm.TypeOf(v)
    k = llvm.GetTypeKind(ty)
    if k == 8:
        return f'i{llvm.GetIntTypeWidth(ty)}'
    return {0: 'void', 2: 'float', 3: 'double', 12: 'ptr'}.get(k, 'unsupported')


@dataclass(frozen=True)
class Address:
    space: str
    base: str
    # Byte offset modulo 2^32. Vulkan descriptor ranges fit one uint.
    offset: str


# LLVMOpcode values from llvm-c/Core.h. Integer values below 32 bits are
# zero-extended in registers. Sign extension is explicit at signed uses.
BINARY = {
    8: 'IAdd', 9: 'FAdd', 10: 'ISub', 11: 'FSub', 12: 'IMul', 13: 'FMul',
    14: 'UDiv', 15: 'SDiv', 16: 'FDiv', 17: 'UMod', 18: 'SRem', 19: 'FRem',
    20: 'ShiftLeftLogical', 21: 'ShiftRightLogical', 22: 'ShiftRightArithmetic',
    23: 'BitwiseAnd', 24: 'BitwiseOr', 25: 'BitwiseXor',
}
TYPES = {'i1': '%bool', 'i8': '%u', 'i16': '%u', 'i32': '%u',
         'i64': '%wide', 'float': '%f'}


class Shader:
    def __init__(self, module):
        self.layout = llvm.GetModuleDataLayout(module)
        self.decorations = []
        self.declarations = []
        self.body = []
        self.values = {}
        self.constants = {}
        self.shared_bytes = 0
        self.serial = 0

    def fresh(self):
        self.serial += 1
        return f'%v{self.serial}'

    def op(self, opcode, *args, ty='%u'):
        dst = self.fresh()
        self.body.append(f'{dst} = Op{opcode} {ty} ' + ' '.join(args))
        return dst

    def const(self, n):
        n &= 0xffffffff
        if n not in self.constants:
            self.constants[n] = f'%c{n}'
            self.declarations.append(f'%c{n} = OpConstant %u {n}')
        return self.constants[n]

    def extract(self, value, index):
        return self.op('CompositeExtract', value, str(index))

    def pair(self, lo, hi):
        return self.op('CompositeConstruct', lo, hi, ty='%wide')

    def wide(self, opcode, a, b):
        if opcode.startswith('Bitwise'):
            return self.op(opcode, a, b, ty='%wide')
        extended = {'IAdd': 'IAddCarry', 'ISub': 'ISubBorrow', 'IMul': 'UMulExtended'}
        if opcode not in extended:
            raise ValueError(f'unsupported i64 operation {opcode}')
        al, ah = self.extract(a, 0), self.extract(a, 1)
        bl, bh = self.extract(b, 0), self.extract(b, 1)
        product = self.op(extended[opcode], al, bl, ty='%result')
        carry = self.extract(product, 1)
        if opcode == 'IMul':
            high = self.op('IAdd', self.op('IMul', ah, bl), self.op('IMul', al, bh))
            high = self.op('IAdd', high, carry)
        else:
            high = self.op(opcode, self.op(opcode, ah, bh), carry)
        return self.pair(self.extract(product, 0), high)

    def shared(self, v):
        size = llvm.ABISizeOfType(self.layout, llvm.GlobalGetValueType(v))
        if not size:
            raise ValueError('dynamic shared memory is unsupported')
        words = (size + 3) // 4
        self.shared_bytes += words * 4
        var = self.fresh()
        self.declarations.extend([
            f'{var}_array = OpTypeArray %u {self.const(words)}',
            f'{var}_ptr = OpTypePointer Workgroup {var}_array',
            f'{var} = OpVariable {var}_ptr Workgroup',
        ])
        return Address('Workgroup', var, self.const(0))

    def value(self, v):
        if v in self.values:
            return self.values[v]
        if llvm.IsAConstantInt(v) and kind(v) in TYPES:
            n = llvm.ConstIntGetZExtValue(v)
            if kind(v) == 'i1':
                return '%true' if n else '%false'
            if kind(v) == 'i64':
                pair = self.fresh()
                self.declarations.append(
                    f'{pair} = OpConstantComposite %wide {self.const(n)} {self.const(n >> 32)}')
                return pair
            return self.const(n)
        if llvm.IsAConstantFP(v) and kind(v) == 'float':
            f = llvm.ConstRealGetDouble(v, ct.byref(ct.c_int()))
            constant = self.fresh()
            self.declarations.append(f'{constant} = OpConstant %f {f.hex()}')
            return constant
        if llvm.IsAGlobalVariable(v) and llvm.GetPointerAddressSpace(llvm.TypeOf(v)) == 3:
            self.values[v] = self.shared(v)
            return self.values[v]
        if llvm.IsAConstantExpr(v) and llvm.GetConstOpcode(v) == 29:
            return self.gep(v)
        raise ValueError('unsupported operand ' + describe(v))

    def gep(self, v):
        root, *indices = operands(v)
        base = self.value(root)
        if base == 'implicit':
            # ROCm code object v6 implicit kernel arguments, group_size_{x,y,z}.
            if len(indices) == 1 and llvm.IsAConstantInt(indices[0]):
                offset = llvm.ConstIntGetZExtValue(indices[0])
                if offset in (12, 14, 16):
                    return ('local_size', (offset - 12) // 2)
            raise ValueError('unsupported implicit kernel argument')
        if not isinstance(base, Address):
            raise ValueError('unrecognized pointer base')
        ty = llvm.GetGEPSourceElementType(v)
        offset = base.offset
        for i, index in enumerate(indices):
            if i and llvm.GetTypeKind(ty) == 10:
                field = llvm.ConstIntGetZExtValue(index)
                delta = self.const(llvm.OffsetOfElement(self.layout, ty, field))
                ty = llvm.StructGetTypeAtIndex(ty, field)
            else:
                if i:
                    ty = llvm.GetElementType(ty)
                stride = llvm.ABISizeOfType(self.layout, ty)
                delta = self.value(index)
                if kind(index) == 'i64':
                    delta = self.extract(delta, 0)
                elif kind(index) != 'i32':
                    raise ValueError('expected 32- or 64-bit GEP index')
                if stride != 1:
                    delta = self.op('IMul', delta, self.const(stride))
            offset = self.op('IAdd', offset, delta)
        return Address(base.space, base.base, offset)

    def memory(self, inst, address, ty, data=None):
        if llvm.GetVolatile(inst) or llvm.GetOrdering(inst):
            raise ValueError('atomic or volatile memory operation')
        if isinstance(address, tuple) and ty == 'i16' and data is None:
            return self.extract('%localSize', address[1])
        if not isinstance(address, Address):
            raise ValueError('unsupported memory address')
        align = llvm.GetAlignment(inst)
        if align < {'i8': 1, 'i16': 2}.get(ty, 4):
            raise ValueError('unaligned access')
        index = self.op('ShiftRightLogical', address.offset, self.const(2))
        prefix = [address.base]
        if address.space == 'StorageBuffer':
            prefix.append(self.const(0))

        def ptr(i):
            return self.op('AccessChain', *prefix, i, ty=f'%{address.space}Word')

        p = ptr(index)
        if ty == 'i64':
            q = ptr(self.op('IAdd', index, self.const(1)))
            if data is None:
                return self.pair(self.op('Load', p), self.op('Load', q))
            self.body.append(f'OpStore {p} {self.extract(data, 0)}')
            self.body.append(f'OpStore {q} {self.extract(data, 1)}')
        elif ty in ('i8', 'i16') and data is None:
            shift = self.op('BitwiseAnd', address.offset, self.const(3))
            shift = self.op('IMul', shift, self.const(8))
            return self.op('BitFieldUExtract', self.op('Load', p), shift, self.const(int(ty[1:])))
        elif ty in ('float', 'i32'):
            if data is None:
                word = self.op('Load', p)
                return self.op('Bitcast', word, ty='%f') if ty == 'float' else word
            word = self.op('Bitcast', data) if ty == 'float' else data
            self.body.append(f'OpStore {p} {word}')
        else:
            raise ValueError(f'unsupported memory operation on {ty}')

    def call(self, v):
        name = llvm.GetValueName(llvm.GetCalledValue(v)).decode()
        if name == 'llvm.amdgcn.implicitarg.ptr':
            return 'implicit'
        if name == 'llvm.amdgcn.s.barrier':
            # AcquireRelease | WorkgroupMemory | UniformMemory, Workgroup scope.
            self.body.append(f'OpControlBarrier {self.const(2)} {self.const(2)} {self.const(0x148)}')
            return
        for intrinsic, var in [('workitem', '%localId'), ('workgroup', '%groupId')]:
            if name in [f'llvm.amdgcn.{intrinsic}.id.{axis}' for axis in 'xyz']:
                return self.extract(self.op('Load', var, ty='%xyz'), 'xyz'.index(name[-1]))
        if name == '__ockl_get_num_groups':
            axis = llvm.GetOperand(v, 0)
            if llvm.IsAConstantInt(axis):
                groups = self.op('Load', '%groups', ty='%xyz')
                return self.pair(self.extract(groups, llvm.ConstIntGetZExtValue(axis)), self.const(0))
        if name in ('llvm.fma.f32', 'llvm.fmuladd.f32'):
            return self.op('ExtInst', '%glsl', 'Fma', *map(self.value, operands(v)[:-1]), ty='%f')
        raise ValueError(f'unsupported call to {name}')

    def cast_int(self, opcode, src, dst, a):
        if src == 'i64':
            a = self.extract(a, 0)
        if src == 'i1':
            a = self.op('Select', a, self.const(-1 if opcode == 32 else 1), self.const(0))
        if opcode == 32 and src in ('i8', 'i16'):
            a = self.op('BitFieldSExtract', a, self.const(0), self.const(int(src[1:])))
        if dst == 'i64':
            hi = self.op('ShiftRightArithmetic', a, self.const(31)) if opcode == 32 else self.const(0)
            return self.pair(a, hi)
        if dst in ('i1', 'i8', 'i16'):
            a = self.op('BitwiseAnd', a, self.const((1 << int(dst[1:])) - 1))
        return self.op('INotEqual', a, self.const(0), ty='%bool') if dst == 'i1' else a

    def lower(self, v, opcode):
        ty = kind(v)
        args = operands(v)
        if opcode == 45:
            return self.call(v)
        if opcode == 29:
            return self.gep(v)
        if opcode == 27:
            return self.memory(v, self.value(args[0]), ty)
        if opcode == 28:
            return self.memory(v, self.value(args[1]), kind(args[0]), self.value(args[0]))
        if opcode == 55 and describe(v) in ('fence syncscope("workgroup") release',
                                           'fence syncscope("workgroup") acquire'):
            # Clang brackets s.barrier with a release/acquire pair. Our
            # control barrier already provides both semantics at that scope.
            adjacent = (llvm.GetNextInstruction(v) if llvm.GetOrdering(v) == 5
                        else llvm.GetPreviousInstruction(v))
            if (adjacent and llvm.GetInstructionOpcode(adjacent) == 45 and
                    llvm.GetValueName(llvm.GetCalledValue(adjacent)) == b'llvm.amdgcn.s.barrier'):
                return
            self.body.append(f'OpMemoryBarrier {self.const(2)} {self.const(0x148)}')
            return
        if ty not in TYPES:
            raise ValueError(f'unsupported result type {ty}')
        values = [self.value(x) for x in args]
        if ty == 'i1' and opcode in (23, 24, 25):
            return self.op({23: 'LogicalAnd', 24: 'LogicalOr', 25: 'LogicalNotEqual'}[opcode],
                           *values, ty='%bool')
        if opcode in BINARY and ty in ('i32', 'i64', 'float'):
            if ty == 'i64':
                return self.wide(BINARY[opcode], *values)
            return self.op(BINARY[opcode], *values, ty=TYPES[ty])
        if opcode in (30, 31, 32) and kind(args[0]) in TYPES:
            return self.cast_int(opcode, kind(args[0]), ty, values[0])
        if opcode == 42 and kind(args[0]) == 'i32':
            cmp = ('IEqual', 'INotEqual', 'UGreaterThan', 'UGreaterThanEqual',
                   'ULessThan', 'ULessThanEqual', 'SGreaterThan', 'SGreaterThanEqual',
                   'SLessThan', 'SLessThanEqual')[llvm.GetICmpPredicate(v) - 32]
            return self.op(cmp, *values, ty='%bool')
        if opcode == 43 and kind(args[0]) == 'float':
            pred = llvm.GetFCmpPredicate(v)
            if pred in (1, 2, 3, 4, 5, 6, 9, 10, 11, 12, 13, 14):
                cmp = ('Equal', 'GreaterThan', 'GreaterThanEqual', 'LessThan',
                       'LessThanEqual', 'NotEqual')[(pred & 7) - 1]
                return self.op(('FOrd' if pred < 8 else 'FUnord') + cmp, *values, ty='%bool')
        if opcode == 46 and ty != 'i64':
            return self.op('Select', *values, ty=TYPES[ty])
        if opcode in (33, 34, 35, 36, 41, 66) and {kind(args[0]), ty} <= {'float', 'i32'}:
            cast = {33: 'ConvertFToU', 34: 'ConvertFToS', 35: 'ConvertUToF',
                    36: 'ConvertSToF', 41: 'Bitcast', 66: 'FNegate'}
            return self.op(cast[opcode], *values, ty=TYPES[ty])
        raise ValueError('unsupported instruction')

    def arguments(self, fn, args):
        if not args or llvm.CountParams(fn) != len(args):
            raise ValueError('expected one LLVM argument per kernel parameter')
        self.declarations.extend([
            f'%params = OpTypeStruct {" ".join(["%u"] * len(args))}',
            '%pcPtr = OpTypePointer PushConstant %params',
            '%pc = OpVariable %pcPtr PushConstant',
        ])
        self.decorations.append('OpDecorate %params Block')
        scalar = binding = 0
        nscalar = sum(not arg.pointer for arg in args)
        for i, arg in enumerate(args):
            param = llvm.GetParam(fn, i)
            slot = nscalar + binding if arg.pointer else scalar
            self.decorations.append(f'OpMemberDecorate %params {slot} Offset {4 * slot}')
            ptr = self.op('AccessChain', '%pc', self.const(slot), ty='%pcWord')
            word = self.op('Load', ptr)
            if arg.pointer and kind(param) == 'ptr':
                var = f'%buffer{binding}'
                self.decorations.extend([f'OpDecorate {var} DescriptorSet 0',
                                         f'OpDecorate {var} Binding {binding}'])
                self.declarations.append(f'{var} = OpVariable %ssbo StorageBuffer')
                offset = self.op('IMul', word, self.const(4))
                self.values[param] = Address('StorageBuffer', var, offset)
                binding += 1
            elif not arg.pointer and kind(param) in ('i32', 'float'):
                self.values[param] = (self.op('Bitcast', word, ty='%f')
                                      if kind(param) == 'float' else word)
                scalar += 1
            else:
                raise ValueError(f'unsupported parameter {arg.declaration}')

    def function(self, fn, args):
        # Process predecessors first. For a structured diamond the nearest
        # common postdominator is the Vulkan selection's merge block.
        blocks = list(walk(llvm.GetFirstBasicBlock(fn), llvm.GetNextBasicBlock))
        labels = {b: self.fresh() for b in blocks}
        succ = {}
        for b in blocks:
            term = llvm.GetBasicBlockTerminator(b)
            if llvm.GetInstructionOpcode(term) not in (1, 70, 71):
                raise ValueError('unsupported terminator ' + describe(term))
            succ[b] = [llvm.GetSuccessor(term, i) for i in range(llvm.GetNumSuccessors(term))]
        postdom = {}
        while len(postdom) < len(blocks):
            before = len(postdom)
            for b in reversed(blocks):
                if b not in postdom and all(s in postdom for s in succ[b]):
                    common = set.intersection(*(postdom[s] for s in succ[b])) if succ[b] else set()
                    postdom[b] = common | {b}
            if len(postdom) == before:
                raise ValueError('loops remaining after LLVM optimization are unsupported')
        for b in reversed(postdom):
            self.body.append(f'{labels[b]} = OpLabel')
            if b == blocks[0]:
                self.arguments(fn, args)
            for v in walk(llvm.GetFirstInstruction(b), llvm.GetNextInstruction):
                opcode = llvm.GetInstructionOpcode(v)
                try:
                    if opcode == 1:
                        self.body.append('OpReturn')
                    elif opcode == 70:
                        self.body.append(f'OpBranch {labels[succ[b][0]]}')
                    elif opcode == 71:
                        merge = max(postdom[b] - {b}, key=lambda x: len(postdom[x]), default=None)
                        if merge is None:
                            raise ValueError('no common selection merge block')
                        cond = self.value(llvm.GetCondition(v))
                        yes, no = (labels[s] for s in succ[b])
                        self.body.extend([f'OpSelectionMerge {labels[merge]} None',
                                          f'OpBranchConditional {cond} {yes} {no}'])
                    elif opcode == 44 and kind(v) in TYPES:
                        incoming = []
                        for i in range(llvm.CountIncoming(v)):
                            val = self.value(llvm.GetIncomingValue(v, i))
                            incoming.extend([val, labels[llvm.GetIncomingBlock(v, i)]])
                        self.values[v] = self.op('Phi', *incoming, ty=TYPES[kind(v)])
                    else:
                        self.values[v] = self.lower(v, opcode)
                except ValueError as exc:
                    raise ValueError(f'{exc} in {describe(v)}') from exc

    def assembly(self):
        return f"""OpCapability Shader
%glsl = OpExtInstImport "GLSL.std.450"
OpMemoryModel Logical GLSL450
OpEntryPoint GLCompute %main "main" %localId %groupId %groups
OpExecutionMode %main LocalSize 1 1 1
OpDecorate %localId BuiltIn LocalInvocationId
OpDecorate %groupId BuiltIn WorkgroupId
OpDecorate %groups BuiltIn NumWorkgroups
OpDecorate %localSize BuiltIn WorkgroupSize
OpDecorate %sx SpecId 0
OpDecorate %sy SpecId 1
OpDecorate %sz SpecId 2
OpDecorate %words ArrayStride 4
OpMemberDecorate %block 0 Offset 0
OpDecorate %block Block
{chr(10).join(self.decorations)}
%void = OpTypeVoid
%fn = OpTypeFunction %void
%bool = OpTypeBool
%true = OpConstantTrue %bool
%false = OpConstantFalse %bool
%u = OpTypeInt 32 0
%f = OpTypeFloat 32
%wide = OpTypeVector %u 2
%result = OpTypeStruct %u %u
%xyz = OpTypeVector %u 3
%input = OpTypePointer Input %xyz
%localId = OpVariable %input Input
%groupId = OpVariable %input Input
%groups = OpVariable %input Input
%sx = OpSpecConstant %u 1
%sy = OpSpecConstant %u 1
%sz = OpSpecConstant %u 1
%localSize = OpSpecConstantComposite %xyz %sx %sy %sz
%words = OpTypeRuntimeArray %u
%block = OpTypeStruct %words
%ssbo = OpTypePointer StorageBuffer %block
%StorageBufferWord = OpTypePointer StorageBuffer %u
%WorkgroupWord = OpTypePointer Workgroup %u
%pcWord = OpTypePointer PushConstant %u
{chr(10).join(self.declarations)}
%main = OpFunction %void None %fn
{chr(10).join(self.body)}
OpFunctionEnd
"""

    def compile(self):
        data = self.assembly().encode()
        for cmd in (['spirv-as', '--target-env', 'vulkan1.1', '-o', '-'],
                    ['spirv-opt', '--target-env=vulkan1.1', '-O', '-', '-o', '-']):
            data = subprocess.run(cmd, input=data, stdout=subprocess.PIPE, check=True).stdout
        for env in ('vulkan1.1', 'vulkan1.2'):
            subprocess.run(['spirv-val', '--target-env', env, '-'], input=data, check=True)
        return [w for w, in struct.iter_unpack('<I', data)]


def wrapper(module, cursor, name):
    fn = llvm.GetNamedFunction(module, cursor.mangled_name.encode())
    if not fn or not llvm.GetFirstBasicBlock(fn):
        raise ValueError(f'missing device function {cursor.spelling}')
    args = []
    for param in cursor.get_arguments():
        ty = param.type.get_canonical()
        pointer = ty.kind in (ci.TypeKind.POINTER, ci.TypeKind.INCOMPLETEARRAY,
                              ci.TypeKind.CONSTANTARRAY)
        if not param.spelling or (not pointer and ty.get_size() != 4):
            raise ValueError('expected named pointers or 32-bit scalar arguments')
        spelling = param.type.spelling
        if ty.kind in (ci.TypeKind.INCOMPLETEARRAY, ci.TypeKind.CONSTANTARRAY):
            spelling = ty.element_type.spelling + '*'
        decl = f'{spelling} {param.spelling}'
        args.append(hipvk.Argument(decl, param.spelling, '', pointer, False))
    shader = Shader(module)
    shader.function(fn, args)
    info = hipvk.KernelInfo(shader.shared_bytes, False, 0, False, 0, 0, 0, 0)
    return hipvk.wrapper(name, args, shader.compile(), info)


def host_code(tu, path, module):
    source = path.read_bytes()
    declarations = [c for c in tu.cursor.get_children()
                    if c.location.file and Path(c.location.file.name) == path]
    edits = []
    kernels = set()
    templates = {}
    for c in declarations:
        attrs = {child.kind for child in c.get_children()}
        if ci.CursorKind.CUDAGLOBAL_ATTR in attrs:
            if c.spelling in kernels:
                raise ValueError('overloads and redeclarations are unsupported')
            kernels.add(c.spelling)
            if c.kind == ci.CursorKind.FUNCTION_TEMPLATE:
                templates[c.spelling] = c
                continue
            replacement = wrapper(module, c, c.spelling)
        elif ci.CursorKind.CUDADEVICE_ATTR in attrs and ci.CursorKind.CUDAHOST_ATTR not in attrs:
            replacement = ''
        else:
            continue
        edits.append((c.extent.start.offset, c.extent.end.offset, replacement))

    # Clang supplies the concrete function, including deduced types and
    # non-type template arguments. Rewrite only the reference at each launch.
    for name, template in templates.items():
        instances = {}
        wrappers = []
        for decl in declarations:
            for ref in decl.walk_preorder():
                if ref.kind != ci.CursorKind.DECL_REF_EXPR or ref.spelling != name:
                    continue
                fn = ref.referenced
                if not fn or fn.specialized_template != template:
                    continue
                if fn.mangled_name not in instances:
                    symbol = f'hip_spv_{name}_{len(instances)}'
                    instances[fn.mangled_name] = symbol
                    wrappers.append(wrapper(module, fn, symbol))
                edits.append((ref.extent.start.offset, ref.extent.end.offset,
                              instances[fn.mangled_name]))
        edits.append((template.extent.start.offset, template.extent.end.offset,
                      '\n'.join(wrappers)))
    if not kernels:
        raise ValueError('no top-level HIP kernels found')
    parts = ['#include <hip/hip_runtime.h>\n#define __device__\n#define __host__\n']
    start = 0
    for begin, end, replacement in sorted(edits):
        if begin < start or end <= begin:
            raise ValueError('overlapping or macro-generated kernel reference')
        parts.extend([source[start:begin].decode(), replacement])
        start = end
    parts.append(source[start:].decode())
    host = ''.join(parts)
    return hipvk.host_launches(host, hipvk.mask_source(host))


def translate(path):
    flags = ['-x', 'hip', '-std=c++17', '--cuda-device-only', '--offload-arch=gfx1151',
             '--rocm-path=/opt/rocm', '-nogpulib']
    with tempfile.TemporaryDirectory() as tmp:
        if b'hipLaunchKernelGGL' in path.read_bytes():
            # ROCm's statement macro rejects Aurora hosts checking the result.
            # This header is visible only to Clang's device compilation.
            shim = Path(tmp) / 'launch.h'
            shim.write_text("""#include <hip/hip_runtime.h>
#undef hipLaunchKernelGGL
const hipError_t& hip_spv_launch_status();
#define hipLaunchKernelGGL(k,g,b,s,t,...) (k<<<g,b,s,t>>>(__VA_ARGS__), hip_spv_launch_status())
""")
            flags.extend(['-include', str(shim)])
        bc = subprocess.check_output(['clang++', *flags, '-O2', '-fno-vectorize',
                                      '-fno-slp-vectorize', '-emit-llvm', '-c', path, '-o', '-'])
        resource = subprocess.check_output(['clang++', '-print-resource-dir'], text=True).strip()
        tu = ci.Index.create().parse(str(path), args=[*flags, '-resource-dir=' + resource])
    for diag in tu.diagnostics:
        if diag.severity >= ci.Diagnostic.Error:
            raise ValueError(str(diag))
    context = llvm.ContextCreate()
    buf = llvm.CreateMemoryBufferWithMemoryRangeCopy(bc, len(bc), b'hip')
    module = P()
    try:
        if llvm.ParseBitcodeInContext2(context, buf, ct.byref(module)):
            raise ValueError('LLVM could not read device bitcode')
        return host_code(tu, path, module)
    finally:
        if module:
            llvm.DisposeModule(module)
        llvm.DisposeMemoryBuffer(buf)
        llvm.ContextDispose(context)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('input', type=Path)
    parser.add_argument('output', type=Path)
    options = parser.parse_args()
    try:
        if options.input.resolve() == options.output.resolve():
            raise ValueError('input and output must be different files')
        options.output.write_text(translate(options.input.resolve()))
    except (ValueError, OSError, subprocess.CalledProcessError, ci.TranslationUnitLoadError) as exc:
        parser.exit(1, f'hip_clang_spv: {options.input}: {exc}\n')


if __name__ == '__main__':
    main()
