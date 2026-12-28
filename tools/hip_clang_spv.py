#!/usr/bin/env python3
"""Compile HIP device code to Vulkan 1.1 compute shaders and Aurora host C++.

Requires matching Clang 23, opt, Python clang.cindex and libLLVM, ROCm headers
and SPIRV-Tools. Run hip_clang_spv.py input.hip output.cpp, then build the
output as C++17 with Aurora's include path and runtime.

Handles reducible control flow, inlined C++ helpers, workgroup memory,
subgroup votes and shuffles, and 32-bit atomics. See docs/clang-spv.md for limits.
"""

import argparse
import math
import ctypes as ct
import os
import re
from dataclasses import dataclass
from graphlib import CycleError, TopologicalSorter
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
bind(P, [P, U, S, U], 'GetStringAttributeAtIndex')
bind(P, [P, ct.POINTER(U)], 'GetStringAttributeValue')
bind(P, [P, ct.POINTER(ct.c_size_t)], 'GetRawDataValues')
bind(P, [P], 'GetInitializer IsAConstantDataSequential IsAConstantAggregateZero GetFirstUse')
bind(U, [P], 'IsGlobalConstant')
bind(P, [P], '''GetModuleDataLayout TypeOf GetElementType GetGEPSourceElementType GetAllocatedType
    GlobalGetValueType GetFirstBasicBlock GetNextBasicBlock GetBasicBlockTerminator
    GetFirstInstruction GetNextInstruction GetPreviousInstruction GetCalledValue GetCondition PrintValueToString
    IsAConstantInt IsAConstantFP IsAGlobalVariable IsAConstantExpr GetTypeAttributeValue''')
bind(U, [S, ct.c_size_t], 'GetEnumAttributeKindForName')
bind(P, [P, U, U], 'GetEnumAttributeAtIndex')
bind(P, [P, U], '''GetParam GetOperand GetSuccessor GetSwitchCaseValue GetIncomingValue GetIncomingBlock
    StructGetTypeAtIndex''')
bind(U, [P], '''GetTypeKind GetVectorSize GetIntTypeWidth GetPointerAddressSpace GetInstructionOpcode
    GetNumOperands CountParams GetNumSuccessors GetICmpPredicate GetFCmpPredicate
    CountIncoming GetAlignment GetVolatile GetOrdering GetConstOpcode GetAtomicRMWBinOp
    GetCmpXchgSuccessOrdering GetCmpXchgFailureOrdering IsUndef''')
bind(S, [P], 'GetValueName')
bind(ct.POINTER(U), [P], 'GetIndices')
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
    if k == 13:
        element = llvm.GetElementType(ty)
        if llvm.GetTypeKind(element) == 1 and llvm.GetVectorSize(ty) == 2:
            return 'packed'
        if llvm.GetTypeKind(element) == 8:
            if (llvm.GetVectorSize(ty), llvm.GetIntTypeWidth(element)) in ((4, 8), (2, 16)):
                return 'packed'
    return {0: 'void', 1: 'half', 2: 'float', 3: 'double', 12: 'ptr', 18: 'bfloat'}.get(k, 'unsupported')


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
         'i64': '%wide', 'float': '%f', 'half': '%h', 'packed': '%u', 'bfloat': '%u'}


EXT_INST = {
    'llvm.fma.f16': 'Fma', 'llvm.fmuladd.f16': 'Fma', 'llvm.fabs.f16': 'FAbs',
    'llvm.fma.f32': 'Fma', 'llvm.fmuladd.f32': 'Fma', 'llvm.exp.f32': 'Exp',
    'llvm.exp2.f32': 'Exp2', 'llvm.log.f32': 'Log', 'llvm.log2.f32': 'Log2',
    'llvm.sqrt.f32': 'Sqrt', '__ocml_rsqrt_f32': 'InverseSqrt',
    '__ocml_sin_f32': 'Sin', '__ocml_cos_f32': 'Cos', 'llvm.sin.f32': 'Sin',
    'llvm.cos.f32': 'Cos', 'llvm.maxnum.f32': 'NMax', 'llvm.minnum.f32': 'NMin',
    'llvm.fabs.f32': 'FAbs', 'llvm.floor.f32': 'Floor', 'llvm.ceil.f32': 'Ceil',
    'llvm.trunc.f32': 'Trunc', 'llvm.nearbyint.f32': 'RoundEven',
    'llvm.smin.i32': 'SMin', 'llvm.smax.i32': 'SMax', 'llvm.umin.i32': 'UMin',
    'llvm.umax.i32': 'UMax', 'llvm.rint.f32': 'RoundEven',
    '__ocml_native_sin_f32': 'Sin', '__ocml_native_cos_f32': 'Cos',
    'llvm.amdgcn.exp2.f32': 'Exp2', 'llvm.amdgcn.log.f32': 'Log2',
    'llvm.pow.f32': 'Pow',
    '__ocml_sqrt_f32': 'Sqrt', '__ocml_native_sqrt_f32': 'Sqrt',
    '__ocml_sqrt_rte_f32': 'Sqrt', '__ocml_fma_rte_f32': 'Fma',
    'llvm.amdgcn.rsq.f32': 'InverseSqrt',
    'llvm.ldexp.f32.i32': 'Ldexp',
    **{f'__ocml_{op.lower()}_f32': op for op in
       ('Sinh', 'Cosh', 'Tanh', 'Asinh', 'Acosh', 'Atanh', 'Atan', 'Atan2', 'Tan')},
}


class ControlFlow:
    """Find natural loops and order the acyclic regions between backedges."""

    def __init__(self, fn):
        self.blocks = list(walk(llvm.GetFirstBasicBlock(fn), llvm.GetNextBasicBlock))
        self.index = {b: i for i, b in enumerate(self.blocks, 1)}
        self.index[None] = 0  # A return can leave several nested loops at once.
        self.succ = {}
        self.instructions = {}
        self.phis = {}
        self.copies = {b: [] for b in self.blocks}
        pred = {b: set() for b in self.blocks}
        for b in self.blocks:
            term = llvm.GetBasicBlockTerminator(b)
            if llvm.GetInstructionOpcode(term) not in (1, 3, 70, 71):
                raise ValueError('unsupported terminator ' + describe(term))
            self.succ[b] = [llvm.GetSuccessor(term, i) for i in range(llvm.GetNumSuccessors(term))]
            for s in self.succ[b]:
                pred[s].add(b)
            self.instructions[b] = []
            self.phis[b] = []
            for v in walk(llvm.GetFirstInstruction(b), llvm.GetNextInstruction):
                if v == term:
                    break
                if llvm.GetInstructionOpcode(v) != 44:
                    self.instructions[b].append(v)
                    continue
                if kind(v) not in TYPES and kind(v) != 'ptr':
                    raise ValueError('unsupported phi ' + describe(v))
                self.phis[b].append(v)
                for i in range(llvm.CountIncoming(v)):
                    self.copies[llvm.GetIncomingBlock(v, i)].append((v, llvm.GetIncomingValue(v, i)))

        # Edge copies use their operands in the predecessor, which may
        # differ from both the defining block and the phi's own block.
        self.uses = {}
        for b in self.blocks:
            for v in self.instructions[b] + [llvm.GetBasicBlockTerminator(b)]:
                for arg in operands(v):
                    self.uses.setdefault(arg, set()).add(b)
            for _, arg in self.copies[b]:
                self.uses.setdefault(arg, set()).add(b)

        dom = {b: set(self.blocks) for b in self.blocks}
        dom[self.blocks[0]] = {self.blocks[0]}
        changed = True
        while changed:
            changed = False
            for b in self.blocks[1:]:
                if not pred[b]:
                    raise ValueError('unreachable LLVM block')
                new = {b} | set.intersection(*(dom[p] for p in pred[b]))
                if dom[b] != new:
                    dom[b] = new
                    changed = True

        self.loops = {}
        for latch in self.blocks:
            for header in self.succ[latch]:
                if header in dom[latch]:
                    members = self.loops.setdefault(header, {header})
                    todo = [latch]
                    while todo:
                        b = todo.pop()
                        if b not in members:
                            members.add(b)
                            todo.extend(pred[b])

    def region(self, header):
        # Contract immediate children. Edges to this region's header or
        # outside it become outcomes, not dependencies in the scheduling DAG.
        members = self.loops[header] if header else set(self.blocks)
        nodes = {b: {b} for b in self.blocks if b in members}
        for h, body in sorted(self.loops.items(), key=lambda pair: -len(pair[1])):
            if h != header and h in nodes:
                nodes[h] = body
                for b in body - {h}:
                    del nodes[b]
        edges = {}
        deps = {b: set() for b in nodes}
        for b, body in nodes.items():
            targets = {s for m in body for s in self.succ[m] or [None]}
            if b in self.loops and b != header:
                targets -= body
            edges[b] = targets
            for s in targets:
                if s in members and s != header:
                    if s not in nodes:
                        raise ValueError('irreducible loop entry')
                    deps[s].add(b)
        try:
            order = list(TopologicalSorter(deps).static_order())
        except CycleError as exc:
            raise ValueError('irreducible control flow') from exc
        for b in order:
            yield b, nodes[b], edges[b]


@dataclass(frozen=True)
class Parameter(hipvk.Argument):
    packed_size: int = 0
    half_buffer: bool = False
    unused_object: bool = False

    @property
    def words(self):
        return (self.packed_size + 3) // 4 if self.packed_size else 1


class Shader:
    def __init__(self, module):
        self.layout = llvm.GetModuleDataLayout(module)
        self.decorations = []
        self.declarations = []
        self.body = []
        self.values = {}
        self.constants = {}
        self.shared_bytes = 0
        self.reduction = None
        self.dynamic = False
        self.half_buffers = set()
        self.half_mask = 0
        self.needs_half = False
        self.min_warp = 0
        self.subgroup_ops = 0
        self.native_widths = set()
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

    def wide_shift(self, opcode, a, b):
        # Split off whole-word shifts first. SPIR-V leaves shifts by 32
        # undefined even when the result will later be masked.
        lo, hi = self.extract(a, 0), self.extract(a, 1)
        count = self.extract(b, 0)
        n = self.op('BitwiseAnd', count, self.const(31))
        whole = self.op('UGreaterThanEqual', count, self.const(32), ty='%bool')
        zero = self.op('IEqual', n, self.const(0), ty='%bool')
        reverse = self.op('BitwiseAnd', self.op('ISub', self.const(0), n), self.const(31))
        if opcode == 'ShiftLeftLogical':
            carry = self.op('ShiftRightLogical', lo, reverse)
            carry = self.op('Select', zero, self.const(0), carry)
            low = self.op(opcode, lo, n)
            high = self.op('BitwiseOr', self.op(opcode, hi, n), carry)
            return self.pair(self.op('Select', whole, self.const(0), low),
                             self.op('Select', whole, low, high))
        carry = self.op('ShiftLeftLogical', hi, reverse)
        carry = self.op('Select', zero, self.const(0), carry)
        low = self.op('BitwiseOr', self.op('ShiftRightLogical', lo, n), carry)
        high = self.op(opcode, hi, n)
        fill = self.op(opcode, hi, self.const(31)) if opcode == 'ShiftRightArithmetic' else self.const(0)
        return self.pair(self.op('Select', whole, high, low),
                         self.op('Select', whole, fill, high))

    def wide_compare(self, cmp, a, b):
        al, ah = self.extract(a, 0), self.extract(a, 1)
        bl, bh = self.extract(b, 0), self.extract(b, 1)
        high_equal = self.op('IEqual', ah, bh, ty='%bool')
        if cmp in ('IEqual', 'INotEqual'):
            equal = self.op('LogicalAnd', high_equal, self.op('IEqual', al, bl, ty='%bool'),
                            ty='%bool')
            return equal if cmp == 'IEqual' else self.op('LogicalNot', equal, ty='%bool')
        low = self.op('U' + cmp[1:], al, bl, ty='%bool')
        high = self.op(cmp, ah, bh, ty='%bool')
        return self.op('Select', high_equal, low, high, ty='%bool')

    def wide_select(self, condition, a, b):
        return self.pair(*(self.op('Select', condition, self.extract(a, i), self.extract(b, i))
                           for i in (0, 1)))

    def wide_divide(self, opcode, a, b):
        # Restoring division. The quotient starts with the dividend and
        # feeds one bit per step into the remainder. At step k the partial
        # dividend fits k bits, so the remainder never needs a 65th bit.
        zero = self.pair(self.const(0), self.const(0))
        signed = opcode in ('SDiv', 'SRem')
        if signed:
            negative = self.wide_compare('SLessThan', a, zero)
            divisor_negative = self.wide_compare('SLessThan', b, zero)
            a = self.wide_select(negative, self.wide('ISub', zero, a), a)
            b = self.wide_select(divisor_negative, self.wide('ISub', zero, b), b)
            if opcode == 'SDiv':
                negative = self.op('LogicalNotEqual', negative, divisor_negative, ty='%bool')

        before = self.current
        header, body, latch, done = (self.fresh() for _ in range(4))
        next_q, next_r, next_i = (self.fresh() for _ in range(3))
        self.body.append(f'OpBranch {header}')
        self.label(header)
        q = self.op('Phi', a, before, next_q, latch, ty='%wide')
        r = self.op('Phi', zero, before, next_r, latch, ty='%wide')
        i = self.op('Phi', self.const(64), before, next_i, latch)
        self.body.extend([f'OpLoopMerge {done} {latch} DontUnroll', f'OpBranch {body}'])
        self.label(body)
        bit = self.op('ShiftRightLogical', self.extract(q, 1), self.const(31))
        shifted = self.wide('IAdd', r, r)
        trial = self.op('BitwiseOr', shifted, self.pair(bit, self.const(0)), ty='%wide')
        fits = self.wide_compare('UGreaterThanEqual', trial, b)
        rem = self.wide_select(fits, self.wide('ISub', trial, b), trial)
        digit = self.op('Select', fits, self.const(1), self.const(0))
        quot = self.op('BitwiseOr', self.wide('IAdd', q, q),
                       self.pair(digit, self.const(0)), ty='%wide')
        more = self.op('UGreaterThan', i, self.const(1), ty='%bool')
        self.body.append(f'OpBranchConditional {more} {latch} {done}')
        self.label(latch)
        self.body.extend([f'{next_q} = OpCopyObject %wide {quot}',
                          f'{next_r} = OpCopyObject %wide {rem}',
                          f'{next_i} = OpISub %u {i} {self.const(1)}', f'OpBranch {header}'])
        self.label(done)
        result = quot if opcode in ('UDiv', 'SDiv') else rem
        if signed:
            result = self.wide_select(negative, self.wide('ISub', zero, result), result)
        return result

    def wide(self, opcode, a, b):
        if opcode in ('UDiv', 'SDiv', 'UMod', 'SRem'):
            return self.wide_divide(opcode, a, b)
        if opcode.startswith('Shift'):
            return self.wide_shift(opcode, a, b)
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

    def constant_bytes(self, value):
        # Device data is little endian. Preserve element stride and record
        # padding when packing nested aggregates into the word-addressed ABI.
        ty = llvm.TypeOf(value)
        size = llvm.ABISizeOfType(self.layout, ty)
        if llvm.IsUndef(value) or llvm.IsAConstantAggregateZero(value):
            return bytes(size)
        if llvm.IsAConstantDataSequential(value):
            length = ct.c_size_t()
            raw = llvm.GetRawDataValues(value, ct.byref(length))
            return ct.string_at(raw, length.value).ljust(size, b'\0')
        if llvm.IsAConstantInt(value) and size <= 8:
            return llvm.ConstIntGetZExtValue(value).to_bytes(size, 'little')
        if kind(value) in ('float', 'half') and llvm.IsAConstantFP(value):
            f = llvm.ConstRealGetDouble(value, ct.byref(ct.c_int()))
            return struct.pack('<f' if size == 4 else '<e', f)
        if llvm.GetTypeKind(ty) in (10, 11, 13):
            data = bytearray(size)
            for i, item in enumerate(operands(value)):
                field = self.constant_bytes(item)
                start = (llvm.OffsetOfElement(self.layout, ty, i)
                         if llvm.GetTypeKind(ty) == 10 else i * len(field))
                data[start:start + len(field)] = field
            return data
        raise ValueError('unsupported constant initializer ' + describe(value))

    def allocation(self, space, words, data=None):
        var = self.fresh()
        self.declarations.extend([
            f'{var}_array = OpTypeArray %u {self.const(words)}',
            f'{var}_ptr = OpTypePointer {space} {var}_array',
        ])
        init = ''
        if data is not None:
            padded = data.ljust(words * 4, b'\0')
            items = ' '.join(self.const(x) for x, in struct.iter_unpack('<I', padded))
            init = f' {var}_init'
            self.declarations.append(f'{var}_init = OpConstantComposite {var}_array {items}')
        self.declarations.append(f'{var} = OpVariable {var}_ptr {space}{init}')
        return Address(space, var, self.const(0))

    def shared(self, v):
        size = llvm.ABISizeOfType(self.layout, llvm.GlobalGetValueType(v))
        if not size:
            # All extern shared declarations alias the same allocation.
            if not self.dynamic:
                self.dynamic = True
                self.decorations.append('OpDecorate %dynamicWords SpecId 3')
                self.declarations.extend([
                    '%dynamicWords = OpSpecConstant %u 1',
                    '%dynamicArray = OpTypeArray %u %dynamicWords',
                    '%dynamicPtr = OpTypePointer Workgroup %dynamicArray',
                    '%dynamic = OpVariable %dynamicPtr Workgroup',
                ])
            return Address('Workgroup', '%dynamic', self.const(0))
        words = (size + 3) // 4
        self.shared_bytes += words * 4
        return self.allocation('Workgroup', words)

    def value(self, v):
        if v in self.values:
            return self.values[v]
        if llvm.IsUndef(v) and kind(v) in TYPES:
            return '%undef_' + TYPES[kind(v)][1:]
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
        if llvm.IsAConstantFP(v) and kind(v) in ('float', 'half', 'bfloat'):
            f = llvm.ConstRealGetDouble(v, ct.byref(ct.c_int()))
            if kind(v) == 'bfloat':
                return self.const(int.from_bytes(struct.pack('<f', f)[2:], 'little'))
            ty = TYPES[kind(v)]
            if not math.isfinite(f):
                if ty == '%h':
                    bits, = struct.unpack('<H', struct.pack('<e', f))
                    return self.to_half(self.const(bits))
                bits, = struct.unpack('<I', struct.pack('<f', f))
                return self.op('Bitcast', self.const(bits), ty='%f')
            constant = self.fresh()
            self.declarations.append(f'{constant} = OpConstant {ty} {f.hex()}')
            return constant
        if llvm.IsAGlobalVariable(v):
            space = llvm.GetPointerAddressSpace(llvm.TypeOf(v))
            if space == 3:
                self.values[v] = self.shared(v)
            elif space in (1, 4) and llvm.IsGlobalConstant(v) and llvm.GetInitializer(v):
                data = self.constant_bytes(llvm.GetInitializer(v))
                self.values[v] = self.allocation('Private', (len(data) + 3) // 4, data)
            else:
                raise ValueError('unsupported mutable or external device global ' +
                                 llvm.GetValueName(v).decode() + '. Pass a kernel buffer instead')
            return self.values[v]
        if kind(v) == 'packed' and (llvm.IsAConstantDataSequential(v)
                                    or llvm.IsAConstantAggregateZero(v)):
            return self.const(int.from_bytes(self.constant_bytes(v), 'little'))
        if llvm.IsAConstantExpr(v) and llvm.GetConstOpcode(v) == 60:
            return self.value(llvm.GetOperand(v, 0))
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

    def word_pointer(self, address, extra=0):
        index = self.op('ShiftRightLogical', address.offset, self.const(2))
        if extra:
            index = self.op('IAdd', index, self.const(extra))
        prefix = [address.base]
        if address.space in ('StorageBuffer', 'PushConstant'):
            prefix.append(self.const(0))
        return self.op('AccessChain', *prefix, index, ty=f'%{address.space}Word')

    def atomic_retry(self, ptr, scope, op, arg, field=None):
        # Integer CAS compares the bits, so a NaN cannot make FP add spin.
        relaxed = self.const(0)
        initial = self.op('AtomicLoad', ptr, scope, relaxed)
        header, body, latch, done = (self.fresh() for _ in range(4))
        before, observed = self.current, self.fresh()
        self.body.append(f'OpBranch {header}')
        self.label(header)
        old = self.op('Phi', initial, before, observed, latch)
        self.body.extend([f'OpLoopMerge {done} {latch} None', f'OpBranch {body}'])
        self.label(body)
        if field:
            # Different lanes may update separate bytes of the same word.
            new = self.op('BitFieldInsert', old, arg, *field)
        elif op == 11:  # fadd
            x = self.op('Bitcast', old, ty='%f')
            new = self.op('Bitcast', self.op('FAdd', x, arg, ty='%f'))
        elif op == 15:  # uinc_wrap
            wrap = self.op('UGreaterThanEqual', old, arg, ty='%bool')
            new = self.op('Select', wrap, self.const(0), self.op('IAdd', old, self.const(1)))
        else:  # udec_wrap
            zero = self.op('IEqual', old, self.const(0), ty='%bool')
            wrap = self.op('LogicalOr', zero, self.op('UGreaterThan', old, arg, ty='%bool'),
                           ty='%bool')
            new = self.op('Select', wrap, arg, self.op('ISub', old, self.const(1)))
        self.body.append(f'{observed} = OpAtomicCompareExchange %u {ptr} {scope} '
                         f'{relaxed} {relaxed} {new} {old}')
        success = self.op('IEqual', observed, old, ty='%bool')
        self.body.append(f'OpBranchConditional {success} {done} {latch}')
        self.label(latch)
        self.body.append(f'OpBranch {header}')
        self.label(done)
        return self.op('Bitcast', old, ty='%f') if op == 11 else old

    def atomic(self, v, opcode, args):
        address = self.value(args[0])
        ty = kind(args[1])
        if ty == 'i64':
            raise ValueError('64-bit atomics (including atomicAdd and atomicCAS) require '
                             'Vulkan Int64Atomics, which the Aurora runtime does not enable')
        if (not isinstance(address, Address) or address.space == 'Private'
                or ty not in ('i32', 'float')
                or llvm.GetAlignment(v) < 4 or llvm.GetVolatile(v)):
            raise ValueError('expected an aligned 32-bit HIP atomic')
        ptr = self.word_pointer(address)
        scope = self.const(2 if address.space == 'Workgroup' else 1)
        relaxed = self.const(0)
        arg = self.value(args[1])
        if opcode == 56:  # cmpxchg returns {previous, exchanged}.
            if (ty != 'i32' or llvm.GetCmpXchgSuccessOrdering(v) != 2
                    or llvm.GetCmpXchgFailureOrdering(v) != 2):
                raise ValueError('expected a relaxed integer CAS')
            old = self.op('AtomicCompareExchange', ptr, scope, relaxed, relaxed,
                          self.value(args[2]), arg)
            return old, self.op('IEqual', old, arg, ty='%bool')
        op = llvm.GetAtomicRMWBinOp(v)
        if llvm.GetOrdering(v) != 2:
            raise ValueError('expected a relaxed atomicrmw')
        if op in (11, 15, 16):
            return self.atomic_retry(ptr, scope, op, arg)
        operations = {0: 'Exchange', 1: 'IAdd', 2: 'ISub', 3: 'And', 5: 'Or', 6: 'Xor',
                      7: 'SMax', 8: 'SMin', 9: 'UMax', 10: 'UMin'}
        if op not in operations:
            raise ValueError('unsupported atomicrmw')
        if ty == 'float':
            arg = self.op('Bitcast', arg)
        old = self.op('Atomic' + operations[op], ptr, scope, relaxed, arg)
        return self.op('Bitcast', old, ty='%f') if ty == 'float' else old

    # Clang uses i16 for plain __half copies. Bitcast via a pair to keep
    # payload bits intact without requiring the optional shaderInt16 feature.
    def to_half(self, bits):
        return self.op('CompositeExtract', self.op('Bitcast', bits, ty='%hh'), '0', ty='%h')

    def narrow_half(self, value):
        # Match hipvk's HALF_RN. RADV can truncate both OpFConvert and
        # PackHalf2x16, so round the significand explicitly. For subnormals
        # restore the implicit one and shift relative to a fixed exponent.
        bits = self.op('Bitcast', value)
        mag = self.op('BitwiseAnd', bits, self.const(0x7fffffff))
        sign = self.op('BitwiseAnd', self.op('ShiftRightLogical', bits, self.const(16)),
                       self.const(0x8000))
        normal = self.op('UGreaterThanEqual', mag, self.const(0x38800000), ty='%bool')
        exponent = self.op('ShiftRightLogical', mag, self.const(23))
        sub_shift = self.op('ISub', self.const(126), exponent)
        shift = self.op('Select', normal, self.const(13),
                        self.op('ExtInst', '%glsl', 'UMin', sub_shift, self.const(25)))
        sub = self.op('BitwiseOr', self.op('BitwiseAnd', mag, self.const(0x7fffff)),
                      self.const(0x800000))
        mantissa = self.op('Select', normal, self.op('ISub', mag, self.const(0x38000000)), sub)
        odd = self.op('BitwiseAnd', self.op('ShiftRightLogical', mantissa, shift), self.const(1))
        halfway = self.op('ShiftLeftLogical', self.const(1), self.op('ISub', shift, self.const(1)))
        bias = self.op('IAdd', self.op('ISub', halfway, self.const(1)), odd)
        rounded = self.op('ShiftRightLogical', self.op('IAdd', mantissa, bias), shift)
        finite = self.op('ExtInst', '%glsl', 'UMin', rounded, self.const(0x7c00))
        nan = self.op('UGreaterThan', mag, self.const(0x7f800000), ty='%bool')
        return self.to_half(self.op('BitwiseOr', sign, self.op('Select', nan, self.const(0x7e00), finite)))

    def half_bits(self, value):
        pair = self.op('CompositeConstruct', value, value, ty='%hh')
        return self.op('BitwiseAnd', self.op('Bitcast', pair), self.const(65535))

    def memory(self, inst, address, ty, data=None):
        if llvm.GetVolatile(inst) or llvm.GetOrdering(inst):
            raise ValueError('atomic or volatile memory operation')
        if isinstance(address, tuple) and ty == 'i16' and data is None:
            return self.extract('%localSize', address[1])
        if not isinstance(address, Address):
            raise ValueError('unsupported memory address')
        align = llvm.GetAlignment(inst)
        if ty == 'bfloat':
            ty = 'i16'
        if align < {'i8': 1, 'i16': 2, 'half': 2}.get(ty, 4):
            raise ValueError('unaligned access')
        if address.base in self.half_buffers:
            if ty not in ('half', 'i16'):
                raise ValueError(f'unsupported {ty} access through a half buffer')
            index = self.op('ShiftRightLogical', address.offset, self.const(1))
            p = self.op('AccessChain', address.base, self.const(0), index, ty='%halfPtr')
            if data is None:
                value = self.op('Load', p, ty='%h')
                return self.half_bits(value) if ty == 'i16' else value
            value = self.to_half(data) if ty == 'i16' else data
            self.body.append(f'OpStore {p} {value}')
            return
        p = self.word_pointer(address)
        if ty == 'i64':
            q = self.word_pointer(address, 1)
            if data is None:
                return self.pair(self.op('Load', p), self.op('Load', q))
            self.body.append(f'OpStore {p} {self.extract(data, 0)}')
            self.body.append(f'OpStore {q} {self.extract(data, 1)}')
        elif ty in ('i8', 'i16', 'half'):
            shift = self.op('BitwiseAnd', address.offset, self.const(3))
            shift = self.op('IMul', shift, self.const(8))
            width = self.const(8 if ty == 'i8' else 16)
            shared = address.space in ('StorageBuffer', 'Workgroup')
            scope = self.const(2 if address.space == 'Workgroup' else 1)
            if data is None:
                word = (self.op('AtomicLoad', p, scope, self.const(0)) if shared
                        else self.op('Load', p))
                bits = self.op('BitFieldUExtract', word, shift, width)
                return self.to_half(bits) if ty == 'half' else bits
            bits = self.half_bits(data) if ty == 'half' else data
            if shared:
                self.atomic_retry(p, scope, None, bits, (shift, width))
            elif address.space == 'Private':
                word = self.op('BitFieldInsert', self.op('Load', p), bits, shift, width)
                self.body.append(f'OpStore {p} {word}')
            else:
                raise ValueError('store to read-only memory')
        elif ty in ('float', 'i32', 'packed'):
            if data is None:
                word = self.op('Load', p)
                return self.op('Bitcast', word, ty='%f') if ty == 'float' else word
            word = self.op('Bitcast', data) if ty == 'float' else data
            self.body.append(f'OpStore {p} {word}')
        else:
            raise ValueError(f'unsupported memory operation on {ty}')

    def shuffle(self, args):
        mode, value, selector, width = args
        if not llvm.IsAConstantInt(mode) or llvm.ConstIntGetZExtValue(mode) > 3:
            raise ValueError('invalid shuffle mode')
        if llvm.IsAConstantInt(width):
            n = llvm.ConstIntGetZExtValue(width)
            if n not in (1, 2, 4, 8, 16, 32, 64, 128):
                raise ValueError('expected a power-of-two shuffle width through 128')
            self.min_warp = max(self.min_warp, n)
        elif width not in self.native_widths:
            raise ValueError('expected a constant shuffle width or warpSize')
        self.subgroup_ops |= 0x11  # VK_SUBGROUP_FEATURE_BASIC_BIT | SHUFFLE_BIT
        width = self.value(width)
        mask = self.op('ISub', width, self.const(1))
        lane = self.op('Load', '%laneId')
        base = self.op('BitwiseAnd', lane, self.op('Not', mask))
        selector = self.value(selector)
        mode = llvm.ConstIntGetZExtValue(mode)
        if mode == 0:
            src = self.op('BitwiseOr', base, self.op('BitwiseAnd', selector, mask))
        else:
            op = {1: 'BitwiseXor', 2: 'ISub', 3: 'IAdd'}[mode]
            src = self.op(op, lane, selector)
            if mode == 1:
                # HIP permits XOR reads from earlier partitions.
                valid = self.op('ULessThan', src, self.op('IAdd', base, width), ty='%bool')
            else:
                pos = self.op('ISub', lane, base)
                distance = pos if mode == 2 else self.op('ISub', mask, pos)
                valid = self.op('ULessThanEqual', selector, distance, ty='%bool')
            src = self.op('Select', valid, src, lane)
        return self.op('GroupNonUniformShuffle', self.const(3), self.value(value), src)

    def round_away(self, x):
        # GLSL Round allows either tie direction. Truncating before testing
        # the fraction also avoids rounding the float just below 0.5 up to 1.
        whole = self.op('ExtInst', '%glsl', 'Trunc', x, ty='%f')
        fraction = self.op('FSub', x, whole, ty='%f')
        magnitude = self.op('ExtInst', '%glsl', 'FAbs', fraction, ty='%f')
        half = self.op('Bitcast', self.const(0x3f000000), ty='%f')
        away = self.op('FOrdGreaterThanEqual', magnitude, half, ty='%bool')
        sign = self.op('BitwiseAnd', self.op('Bitcast', x), self.const(0x80000000))
        unit = self.op('Bitcast', self.op('BitwiseOr', sign, self.const(0x3f800000)), ty='%f')
        return self.op('Select', away, self.op('FAdd', whole, unit, ty='%f'), whole, ty='%f')

    def packed_dot(self, name, args):
        # OCKL's gfx11 fallback accumulates the packed product in one
        # word, then optionally saturates the final add to the accumulator.
        x, y, acc, saturate = map(self.value, args)
        signed = name.startswith('__ockl_s')
        bits = 32 // int(name[-1])
        dot = self.const(0)
        for shift in range(0, 32, bits):
            op = 'BitFieldSExtract' if signed else 'BitFieldUExtract'
            a = self.op(op, x, self.const(shift), self.const(bits))
            b = self.op(op, y, self.const(shift), self.const(bits))
            dot = self.op('IAdd', dot, self.op('IMul', a, b))
        total = self.op('IAdd', dot, acc)
        if signed:
            # Signed overflow flips the sign relative to both operands.
            flips = self.op('BitwiseAnd', self.op('BitwiseXor', total, dot),
                            self.op('BitwiseXor', total, acc))
            overflow = self.op('SLessThan', flips, self.const(0), ty='%bool')
            limit = self.op('BitwiseXor', self.op('ShiftRightArithmetic', acc, self.const(31)),
                            self.const(0x7fffffff))
        else:
            overflow = self.op('ULessThan', total, acc, ty='%bool')
            limit = self.const(-1)
        clamp = self.op('LogicalAnd', saturate, overflow, ty='%bool')
        return self.op('Select', clamp, limit, total)

    def workgroup_reduce(self, operation, value):
        # Reuse one scratch word even in loops. Every invocation must read
        # the result before lane zero can reset it for the next collective.
        if self.reduction is None:
            self.reduction = self.allocation('Workgroup', 1)
        p = self.word_pointer(self.reduction)
        scope, relaxed = self.const(2), self.const(0)
        barrier = f'OpControlBarrier {scope} {scope} {self.const(0x148)}'
        first = self.op('IEqual', self.op('Load', '%localIndex'), relaxed, ty='%bool')
        init, merge = self.fresh(), self.fresh()
        self.body.extend([f'OpSelectionMerge {merge} None',
                          f'OpBranchConditional {first} {init} {merge}'])
        self.label(init)
        identity = self.const(-1 if operation == 'And' else 0)
        self.body.extend([f'OpStore {p} {identity}', f'OpBranch {merge}'])
        self.label(merge)
        self.body.append(barrier)
        self.op('Atomic' + operation, p, scope, relaxed, value)
        self.body.append(barrier)
        result = self.op('Load', p)
        self.body.append(barrier)
        return result

    def directed_float(self, name, x):
        # Discard the unrepresentable tail before conversion. The upper
        # neighbor may be 2**32, so scale back only after converting.
        zero = self.const(0)
        negative = (self.op('SLessThan', x, zero, ty='%bool')
                    if name.endswith('s32') else '%false')
        mag = self.op('Select', negative, self.op('ISub', zero, x), x)
        msb = self.op('ExtInst', '%glsl', 'FindUMsb', mag)
        shift = self.op('ExtInst', '%glsl', 'SMax', self.op('ISub', msb, self.const(23)), zero)
        unit = self.op('ShiftLeftLogical', self.const(1), shift)
        high = self.op('ShiftRightLogical', mag, shift)
        if 'rtz' not in name:
            tail = self.op('BitwiseAnd', mag, self.op('ISub', unit, self.const(1)))
            up = negative if 'rtn' in name else self.op('LogicalNot', negative, ty='%bool')
            adjust = self.op('LogicalAnd', up, self.op('INotEqual', tail, zero, ty='%bool'),
                             ty='%bool')
            high = self.op('IAdd', high, self.op('Select', adjust, self.const(1), zero))
        result = self.op('FMul', self.op('ConvertUToF', high, ty='%f'),
                         self.op('ConvertUToF', unit, ty='%f'), ty='%f')
        return self.op('Select', negative, self.op('FNegate', result, ty='%f'), result, ty='%f')

    def fpclass(self, x, mask):
        # LLVM orders negative classes from infinity to zero and positive
        # classes in reverse order. Use the raw bits to retain signed zeros,
        # subnormals and the distinction between quiet and signaling NaNs.
        bits = self.op('Bitcast', x)
        sign = self.op('SLessThan', bits, self.const(0), ty='%bool')
        mag = self.op('BitwiseAnd', bits, self.const(0x7fffffff))
        result = self.const(2)
        for limit, negative, positive in ((0x7fc00000, 1, 1), (0x7f800001, 4, 512),
                                          (0x7f800000, 8, 256), (0x800000, 16, 128),
                                          (1, 32, 64)):
            category = self.op('Select', sign, self.const(negative), self.const(positive))
            below = self.op('ULessThan', mag, self.const(limit), ty='%bool')
            result = self.op('Select', below, category, result)
        return self.op('INotEqual', self.op('BitwiseAnd', result, mask), self.const(0), ty='%bool')

    def call(self, v):
        name = llvm.GetValueName(llvm.GetCalledValue(v)).decode()
        if name in ('llvm.lifetime.start.p5', 'llvm.lifetime.end.p5', 'llvm.assume'):
            return
        if name == 'printf':
            return self.const(0)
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
        args = operands(v)[:-1]
        if name in ('__ockl_sdot2', '__ockl_sdot4', '__ockl_sdot8',
                    '__ockl_udot2', '__ockl_udot4', '__ockl_udot8'):
            return self.packed_dot(name, args)
        if name in ('aurora_any', 'aurora_all', 'aurora_ballot'):
            predicate = self.value(args[0])
            if name == 'aurora_ballot':
                self.subgroup_ops |= 0x09  # BASIC | BALLOT, up to 64 lanes.
                mask = self.op('GroupNonUniformBallot', self.const(3), predicate, ty='%mask')
                return self.pair(self.extract(mask, 0), self.extract(mask, 1))
            self.subgroup_ops |= 0x03  # BASIC | VOTE.
            op = 'GroupNonUniformAny' if name == 'aurora_any' else 'GroupNonUniformAll'
            return self.op('Select', self.op(op, self.const(3), predicate, ty='%bool'),
                           self.const(1), self.const(0))
        if name == 'aurora_wave_size':
            self.subgroup_ops |= 1
            self.native_widths.add(v)
            return self.op('Load', '%waveSize')
        if name == 'aurora_shuffle':
            return self.shuffle(args)
        reductions = {'__ockl_wgred_add_i32': 'IAdd', '__ockl_wgred_and_i32': 'And',
                      '__ockl_wgred_or_i32': 'Or'}
        if name in reductions:
            return self.workgroup_reduce(reductions[name], self.value(args[0]))
        if name == '__ockl_fdot2':
            # gfx1151 fdot2 widens each pair before accumulating in FP32.
            self.needs_half = True
            x, y, total, _ = map(self.value, args)
            x, y = (self.op('Bitcast', word, ty='%hh') for word in (x, y))
            for lane in ('0', '1'):
                a, b = (self.op('FConvert', self.op('CompositeExtract', pair, lane, ty='%h'),
                                ty='%f') for pair in (x, y))
                total = self.op('FAdd', total, self.op('FMul', a, b, ty='%f'), ty='%f')
            return total
        if name in ('llvm.fshr.i32', 'llvm.fshl.i32'):
            a, b, count = map(self.value, args)
            right = name == 'llvm.fshr.i32'
            n = self.op('BitwiseAnd', count, self.const(31))
            rev = self.op('BitwiseAnd', self.op('ISub', self.const(0), n), self.const(31))
            hi = self.op('ShiftLeftLogical', a, rev if right else n)
            lo = self.op('ShiftRightLogical', b, n if right else rev)
            zero = self.op('IEqual', n, self.const(0), ty='%bool')
            return self.op('Select', zero, b if right else a, self.op('BitwiseOr', hi, lo))
        if name in ('llvm.umax.i64', 'llvm.umin.i64', 'llvm.smax.i64', 'llvm.smin.i64'):
            a, b = map(self.value, args)
            pred = name[5].upper() + ('GreaterThan' if 'max' in name else 'LessThan')
            return self.wide_select(self.wide_compare(pred, a, b), a, b)
        if name == 'llvm.usub.sat.i32':
            a, b = map(self.value, args)
            return self.op('ISub', self.op('ExtInst', '%glsl', 'UMax', a, b), b)
        if name in ('__ockl_mul24_i32', '__ockl_mul24_u32'):
            op = 'BitFieldSExtract' if name.endswith('i32') else 'BitFieldUExtract'
            return self.op('IMul', *(self.op(op, self.value(x), self.const(0), self.const(24))
                                     for x in args))
        if name in ('__ocml_cvtrtn_f32_s32', '__ocml_cvtrtp_f32_s32', '__ocml_cvtrtz_f32_s32',
                    '__ocml_cvtrtn_f32_u32', '__ocml_cvtrtp_f32_u32', '__ocml_cvtrtz_f32_u32'):
            return self.directed_float(name, self.value(args[0]))
        if name == '__ocml_sincos_f32':
            x, address = map(self.value, args)
            if not isinstance(address, Address) or address.space != 'Private':
                raise ValueError('expected a private cosine output')
            cosine = self.op('ExtInst', '%glsl', 'Cos', x, ty='%f')
            self.body.append(f'OpStore {self.word_pointer(address)} {self.op("Bitcast", cosine)}')
            return self.op('ExtInst', '%glsl', 'Sin', x, ty='%f')
        if name == 'llvm.amdgcn.rcp.f32':
            one = self.op('Bitcast', self.const(0x3f800000), ty='%f')
            return self.op('FDiv', one, self.value(args[0]), ty='%f')
        if name in ('__ocml_add_rte_f32', '__ocml_sub_rte_f32', '__ocml_mul_rte_f32',
                    '__ocml_div_rte_f32'):
            op = 'F' + name.split('_')[3].capitalize()
            value = self.op(op, *map(self.value, args), ty='%f')
            self.decorations.append(f'OpDecorate {value} NoContraction')
            return value
        if name == 'llvm.is.fpclass.f32':
            return self.fpclass(*map(self.value, args))
        if name == 'llvm.frexp.f32.i32':
            pair = self.op('ExtInst', '%glsl', 'FrexpStruct', self.value(args[0]), ty='%frexp')
            return self.op('CompositeExtract', pair, '0', ty='%f'), self.extract(pair, 1)
        if name == 'llvm.copysign.f32':
            x, y = (self.op('Bitcast', self.value(a)) for a in args)
            mag = self.op('BitwiseAnd', x, self.const(0x7fffffff))
            sign = self.op('BitwiseAnd', y, self.const(0x80000000))
            return self.op('Bitcast', self.op('BitwiseOr', mag, sign), ty='%f')
        if name == '__ocml_fmod_f32':
            return self.op('FRem', *map(self.value, args), ty='%f')
        if name == 'llvm.exp10.f32':
            log2_10 = self.op('Bitcast', self.const(0x40549a78), ty='%f')
            power = self.op('FMul', self.value(args[0]), log2_10, ty='%f')
            return self.op('ExtInst', '%glsl', 'Exp2', power, ty='%f')
        if name == 'llvm.log10.f32':
            log2 = self.op('ExtInst', '%glsl', 'Log2', self.value(args[0]), ty='%f')
            return self.op('FMul', log2, self.op('Bitcast', self.const(0x3e9a209b), ty='%f'), ty='%f')
        if name == 'llvm.round.f32':
            return self.round_away(self.value(args[0]))
        if name in ('llvm.ctlz.i32', 'llvm.cttz.i32'):
            bits = self.value(args[0])
            if name == 'llvm.cttz.i32':
                bits = self.op('BitReverse', bits)
            msb = self.op('ExtInst', '%glsl', 'FindUMsb', bits)
            return self.op('ISub', self.const(31), msb)
        if name in ('llvm.ctpop.i32', 'llvm.bitreverse.i32'):
            return self.op('BitCount' if name == 'llvm.ctpop.i32' else 'BitReverse',
                           self.value(args[0]))
        if name in EXT_INST:
            return self.op('ExtInst', '%glsl', EXT_INST[name], *map(self.value, args),
                           ty=TYPES[kind(v)])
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
        self.needs_half |= ty == 'half' or any(kind(x) == 'half' for x in args)
        if opcode == 26:
            if v not in self.cfg.instructions[self.cfg.blocks[0]]:
                raise ValueError('private allocation outside the entry block')
            if not llvm.IsAConstantInt(args[0]) or llvm.ConstIntGetZExtValue(args[0]) != 1:
                raise ValueError('variable-sized private allocation')
            size = llvm.ABISizeOfType(self.layout, llvm.GetAllocatedType(v))
            if not size:
                raise ValueError('empty private allocation')
            return self.allocation('Private', (size + 3) // 4)
        if opcode in (50, 51) and kind(args[0]) == 'packed':
            n = llvm.GetVectorSize(llvm.TypeOf(args[0]))
            width = self.const(32 // n)
            index = self.value(args[-1])
            if kind(args[-1]) == 'i64':
                index = self.extract(index, 0)
            shift = self.op('IMul', index, width)
            word = self.value(args[0])
            if opcode == 50:
                bits = self.op('BitFieldUExtract', word, shift, width)
                return self.to_half(bits) if ty == 'half' else bits
            item = self.value(args[1])
            if kind(args[1]) == 'half':
                item = self.half_bits(item)
            return self.op('BitFieldInsert', word, item, shift, width)
        if opcode == 41 and {kind(args[0]), ty} == {'bfloat', 'i16'}:
            return self.value(args[0])
        if opcode == 41 and {kind(args[0]), ty} == {'packed', 'i32'}:
            return self.value(args[0])
        if opcode == 41 and {kind(args[0]), ty} == {'half', 'i16'}:
            convert = self.to_half if ty == 'half' else self.half_bits
            return convert(self.value(args[0]))
        if opcode == 60:  # Keep the underlying allocation across addrspacecast.
            return self.value(args[0])
        if opcode == 68 and ty in TYPES:
            # Freeze must choose one stable value for all uses of undef.
            if llvm.IsUndef(args[0]):
                zero = self.fresh()
                self.declarations.append(f'{zero} = OpConstantNull {TYPES[ty]}')
                return zero
            return self.value(args[0])
        if opcode == 46 and ty == 'ptr':
            cond, a, b = map(self.value, args)
            if not isinstance(a, Address) or not isinstance(b, Address) or a.base != b.base:
                raise ValueError('pointer select across different allocations')
            return Address(a.space, a.base, self.op('Select', cond, a.offset, b.offset))
        if opcode in (56, 57):
            return self.atomic(v, opcode, args)
        if opcode == 53:  # extractvalue from cmpxchg or frexp
            result = self.value(args[0])
            if isinstance(result, tuple) and result[0] != 'local_size':
                return result[llvm.GetIndices(v)[0]]
        if opcode == 45:
            return self.call(v)
        if opcode == 29:
            return self.gep(v)
        if opcode == 27:
            return self.memory(v, self.value(args[0]), ty)
        if opcode == 28:
            return self.memory(v, self.value(args[1]), kind(args[0]), self.value(args[0]))
        if opcode == 55 and describe(v) in ('fence syncscope("workgroup") seq_cst',
                                           'fence syncscope("agent") seq_cst'):
            # HIP threadfence orders the caller's memory without a rendezvous.
            scope = 2 if '"workgroup"' in describe(v) else 1
            self.body.append(f'OpMemoryBarrier {self.const(scope)} {self.const(0x148)}')
            return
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
        if opcode in BINARY and ty in ('i8', 'i16'):
            if opcode in (15, 18, 22):
                values = [self.cast_int(32, ty, 'i32', x) for x in values]
            return self.cast_int(30, 'i32', ty, self.op(BINARY[opcode], *values))
        if opcode in BINARY and ty in ('i32', 'i64', 'float', 'half'):
            if ty == 'i64':
                return self.wide(BINARY[opcode], *values)
            return self.op(BINARY[opcode], *values, ty=TYPES[ty])
        if opcode in (30, 31, 32) and kind(args[0]) in TYPES:
            return self.cast_int(opcode, kind(args[0]), ty, values[0])
        if opcode == 42 and kind(args[0]) in ('i8', 'i16', 'i32', 'i64'):
            cmp = ('IEqual', 'INotEqual', 'UGreaterThan', 'UGreaterThanEqual',
                   'ULessThan', 'ULessThanEqual', 'SGreaterThan', 'SGreaterThanEqual',
                   'SLessThan', 'SLessThanEqual')[llvm.GetICmpPredicate(v) - 32]
            if kind(args[0]) == 'i64':
                return self.wide_compare(cmp, *values)
            if cmp.startswith('S') and kind(args[0]) in ('i8', 'i16'):
                values = [self.cast_int(32, kind(args[0]), 'i32', x) for x in values]
            return self.op(cmp, *values, ty='%bool')
        if opcode == 43 and kind(args[0]) in ('float', 'half'):
            pred = llvm.GetFCmpPredicate(v)
            if pred in (7, 8):
                nan = self.op('LogicalOr', *(self.op('IsNan', x, ty='%bool') for x in values),
                              ty='%bool')
                return nan if pred == 8 else self.op('LogicalNot', nan, ty='%bool')
            if pred in (1, 2, 3, 4, 5, 6, 9, 10, 11, 12, 13, 14):
                cmp = ('Equal', 'GreaterThan', 'GreaterThanEqual', 'LessThan',
                       'LessThanEqual', 'NotEqual')[(pred & 7) - 1]
                return self.op(('FOrd' if pred < 8 else 'FUnord') + cmp, *values, ty='%bool')
        if opcode == 46:
            if ty == 'i64':
                return self.wide_select(*values)
            return self.op('Select', *values, ty=TYPES[ty])
        if opcode == 37 and ty == 'bfloat' and kind(args[0]) == 'float':
            # Round to nearest, ties to even. Keep a quiet NaN even if
            # truncation would discard every payload bit.
            bits = self.op('Bitcast', values[0])
            hi = self.op('ShiftRightLogical', bits, self.const(16))
            bias = self.op('IAdd', self.const(0x7fff), self.op('BitwiseAnd', hi, self.const(1)))
            rounded = self.op('ShiftRightLogical', self.op('IAdd', bits, bias), self.const(16))
            return self.op('Select', self.op('IsNan', values[0], ty='%bool'),
                           self.op('BitwiseOr', hi, self.const(0x40)), rounded)
        if opcode == 38 and ty == 'float' and kind(args[0]) == 'bfloat':
            return self.op('Bitcast', self.op('ShiftLeftLogical', values[0], self.const(16)), ty='%f')
        if opcode == 37 and ty == 'half' and kind(args[0]) == 'float':
            return self.narrow_half(values[0])
        if opcode == 38 and ty == 'float' and kind(args[0]) == 'half':
            return self.op('FConvert', values[0], ty='%f')
        if opcode in (35, 36) and kind(args[0]) in ('i1', 'i8', 'i16') and ty in ('float', 'half'):
            a = self.cast_int(32 if opcode == 36 else 31, kind(args[0]), 'i32', values[0])
            return self.op('ConvertSToF' if opcode == 36 else 'ConvertUToF', a, ty=TYPES[ty])
        if opcode in (33, 34) and ty in ('i8', 'i16') and kind(args[0]) in ('float', 'half'):
            a = self.op('ConvertFToS' if opcode == 34 else 'ConvertFToU', values[0])
            return self.cast_int(30, 'i32', ty, a)
        if opcode in (33, 34, 35, 36, 41, 66) and {kind(args[0]), ty} <= {'float', 'half', 'i32'}:
            cast = {33: 'ConvertFToU', 34: 'ConvertFToS', 35: 'ConvertUToF',
                    36: 'ConvertSToF', 41: 'Bitcast', 66: 'FNegate'}
            return self.op(cast[opcode], *values, ty=TYPES[ty])
        raise ValueError('unsupported instruction')

    def push_word(self, slot):
        ptr = self.op('AccessChain', '%pc', self.const(0), self.const(slot), ty='%PushConstantWord')
        return self.op('Load', ptr)

    def arguments(self, fn, args):
        if llvm.CountParams(fn) != len(args):
            raise ValueError('expected one LLVM argument per kernel parameter')
        # The launch ABI packs scalar words first, then one subview offset
        # per binding. An array permits indexed loads from byref records.
        count = sum(arg.words for arg in args if not arg.unused_object)
        if not count:
            return
        self.declarations.extend([
            f'%pcArray = OpTypeArray %u {self.const(count)}',
            '%params = OpTypeStruct %pcArray',
            '%pcPtr = OpTypePointer PushConstant %params',
            '%pc = OpVariable %pcPtr PushConstant',
        ])
        self.decorations.extend(['OpDecorate %pcArray ArrayStride 4',
                                 'OpMemberDecorate %params 0 Offset 0',
                                 'OpDecorate %params Block'])
        scalar = binding = 0
        nscalar = sum(arg.words for arg in args if not arg.pointer)
        for i, arg in enumerate(args):
            if arg.unused_object:
                continue
            param = llvm.GetParam(fn, i)
            slot = nscalar + binding if arg.pointer else scalar
            if not arg.pointer:
                scalar += arg.words
            if arg.packed_size and kind(param) == 'ptr':
                byref = llvm.GetEnumAttributeKindForName(b'byref', 5)
                attr = llvm.GetEnumAttributeAtIndex(fn, i + 1, byref)
                if (not attr or
                        llvm.ABISizeOfType(self.layout, llvm.GetTypeAttributeValue(attr)) != arg.packed_size):
                    raise ValueError(f'unsupported by-value layout for {arg.declaration}')
                self.values[param] = Address('PushConstant', '%pc', self.const(4 * slot))
                continue
            word = self.push_word(slot)
            if arg.pointer and kind(param) == 'ptr':
                var = f'%buffer{binding}'
                self.decorations.extend([f'OpDecorate {var} DescriptorSet 0',
                                         f'OpDecorate {var} Binding {binding}'])
                if arg.half_buffer:
                    if binding >= 32:
                        raise ValueError('half buffer binding exceeds the 32-bit runtime mask')
                    self.half_buffers.add(var)
                    self.half_mask |= 1 << binding
                    self.needs_half = True
                ssbo = '%halfSsbo' if arg.half_buffer else '%ssbo'
                self.declarations.append(f'{var} = OpVariable {ssbo} StorageBuffer')
                offset = self.op('IMul', word, self.const(2 if arg.half_buffer else 4))
                self.values[param] = Address('StorageBuffer', var, offset)
                binding += 1
            elif arg.packed_size == 8 and kind(param) == 'i64':
                self.values[param] = self.pair(word, self.push_word(slot + 1))
            elif arg.packed_size == 2 and kind(param) == 'half':
                self.needs_half = True
                self.values[param] = self.to_half(word)
            elif not arg.pointer and kind(param) in ('i8', 'i16', 'i32', 'float', 'bfloat') and arg.words == 1:
                self.values[param] = (self.op('Bitcast', word, ty='%f')
                                      if kind(param) == 'float' else word)
            else:
                raise ValueError(f'unsupported parameter {arg.declaration}')

    def label(self, name):
        self.current = name
        self.body.append(f'{name} = OpLabel')

    def merge_value(self, v, taken, previous, before, after):
        # Vulkan logical pointers cannot be carried around a loop as ordinary
        # SSA values. Keep the descriptor constant and merge byte offsets.
        if kind(v) == 'ptr' and not isinstance(taken, Address):
            raise ValueError('unsupported implicit pointer phi')
        if isinstance(taken, Address):
            if previous is not None and (not isinstance(previous, Address) or
                                         previous.base != taken.base):
                raise ValueError('pointer phi across different allocations')
            old = previous.offset if previous else '%undef_u'
            offset = self.op('Phi', taken.offset, after, old, before)
            return Address(taken.space, taken.base, offset)
        if kind(v) not in TYPES:
            raise ValueError('unsupported phi value ' + describe(v))
        ty = TYPES[kind(v)]
        return self.op('Phi', taken, after, previous or '%undef_' + ty[1:], before, ty=ty)

    def switch(self, term, targets):
        # Keep the region scheduler's single next-block value. Repeated
        # labels, fallthrough and loop exits all use the same edge copies.
        key = llvm.GetOperand(term, 0)
        cases = [llvm.GetSwitchCaseValue(term, i) for i in range(1, len(targets))]
        selector = self.value(key)
        if kind(key) not in ('i1', 'i8', 'i16', 'i32', 'i64'):
            raise ValueError('unsupported switch selector ' + describe(key))
        literals = [llvm.ConstIntGetZExtValue(c) for c in cases]
        if kind(key) == 'i64':
            # An OpSwitch selector must be scalar. Assign a unique index
            # after comparing both halves, even for colliding low words.
            index = self.const(0)
            literals = range(1, len(targets))
            for i, c in zip(literals, cases):
                match = self.wide_compare('IEqual', selector, self.value(c))
                index = self.op('Select', match, self.const(i), index)
            selector = index
        elif kind(key) == 'i1':
            selector = self.op('Select', selector, self.const(1), self.const(0))
        merge = self.fresh()
        labels = {target: self.fresh() for target in dict.fromkeys(targets)}
        choices = ' '.join(f'{n} {labels[t]}' for n, t in zip(literals, targets[1:]))
        self.body.extend([f'OpSelectionMerge {merge} None',
                          f'OpSwitch {selector} {labels[targets[0]]} {choices}'])
        for label in labels.values():
            self.label(label)
            self.body.append(f'OpBranch {merge}')
        self.label(merge)
        return self.op('Phi', *(x for pair in labels.items() for x in pair))

    def block(self, b):
        cfg = self.cfg
        for v in cfg.phis[b]:
            self.values[v] = self.incoming.pop(v)
        for v in cfg.instructions[b]:
            try:
                self.values[v] = self.lower(v, llvm.GetInstructionOpcode(v))
            except ValueError as exc:
                raise ValueError(f'{exc} in {describe(v)}') from exc
        # Parallel edge copies. Each destination consumes only the last
        # executed predecessor's copy, even when both arms share a join.
        for dest, src in cfg.copies[b]:
            self.incoming[dest] = self.value(src)
        targets = [self.const(cfg.index[s]) for s in cfg.succ[b] or [None]]
        if len(targets) == 1:
            return targets[0]
        term = llvm.GetBasicBlockTerminator(b)
        if llvm.GetInstructionOpcode(term) == 3:
            return self.switch(term, targets)
        cond = self.value(llvm.GetCondition(term))
        return self.op('Select', cond, *targets)

    def loop(self, header):
        entry, body, latch, exit_block = (self.fresh() for _ in range(4))
        before = self.current
        self.body.append(f'OpBranch {entry}')
        self.label(entry)
        # Reserve the header phis until the backedge values are available.
        phis = {}
        for v in self.cfg.phis[header]:
            initial = self.incoming[v]
            if kind(v) == 'ptr' and not isinstance(initial, Address):
                raise ValueError('unsupported implicit pointer phi')
            dst = self.fresh()
            phis[v] = (len(self.body), initial, dst)
            self.body.append(None)
            self.incoming[v] = (Address(initial.space, initial.base, dst)
                                if isinstance(initial, Address) else dst)
        self.body.extend([f'OpLoopMerge {exit_block} {latch} None', f'OpBranch {body}'])
        self.label(body)
        target = self.region(header)
        for v, (pos, initial, dst) in phis.items():
            back = self.incoming.pop(v)
            if isinstance(initial, Address):
                if not isinstance(back, Address) or back.base != initial.base:
                    raise ValueError('loop changes pointer allocation')
                back = back.offset
            ty = '%u' if isinstance(initial, Address) else TYPES[kind(v)]
            first = initial.offset if isinstance(initial, Address) else initial
            self.body[pos] = f'{dst} = OpPhi {ty} {first} {before} {back} {latch}'
        again = self.op('IEqual', target, self.const(self.cfg.index[header]), ty='%bool')
        self.body.append(f'OpBranchConditional {again} {latch} {exit_block}')
        self.label(latch)
        self.body.append(f'OpBranch {entry}')
        self.label(exit_block)
        return target

    def region(self, header):
        # At each point 'pending' contains all possible next blocks. Only
        # guard a node when some path can skip it. All lanes reconverge at
        # each guard merge, including before a postdominating barrier.
        pending = {header or self.cfg.blocks[0]}
        target = None
        for b, members, exits in self.cfg.region(header):
            guarded = len(pending) > 1
            if guarded:
                before, taken, merge = self.current, self.fresh(), self.fresh()
                skipped, incoming = target, self.incoming.copy()
                test = self.op('IEqual', target, self.const(self.cfg.index[b]), ty='%bool')
                self.body.extend([f'OpSelectionMerge {merge} None',
                                  f'OpBranchConditional {test} {taken} {merge}'])
                self.label(taken)
            if b != header and b in self.cfg.loops:
                target = self.loop(b)
            else:
                target = self.block(b)
            if guarded:
                after = self.current
                self.body.append(f'OpBranch {merge}')
                self.label(merge)
                target = self.op('Phi', target, after, skipped, before)
                for v, value in self.incoming.items():
                    if value != incoming.get(v):
                        self.incoming[v] = self.merge_value(v, value, incoming.get(v), before, after)
                # A guarded definition no longer dominates subsequent uses.
                # Phi edge operands were already captured by the copies above.
                for m in sorted(members, key=self.cfg.index.get):
                    for v in self.cfg.phis[m] + self.cfg.instructions[m]:
                        if not self.cfg.uses.get(v, set()) - members:
                            continue
                        self.values[v] = self.merge_value(v, self.values[v], None, before, after)
            pending.remove(b)
            pending.update(exits)
        return target

    def function(self, fn, args):
        self.cfg = ControlFlow(fn)
        self.incoming = {}
        self.label(self.fresh())
        self.arguments(fn, args)
        self.region(None)
        self.body.append('OpReturn')

    def assembly(self):
        subgroup = ''
        interface = ''
        decorations = list(self.decorations)
        declarations = list(self.declarations)
        if self.reduction:
            interface += ' %localIndex'
            decorations.append('OpDecorate %localIndex BuiltIn LocalInvocationIndex')
            declarations.extend(['%indexPtr = OpTypePointer Input %u',
                                 '%localIndex = OpVariable %indexPtr Input'])
        if self.subgroup_ops:
            subgroup = 'OpCapability GroupNonUniform\n'
            declarations.append('%sgPtr = OpTypePointer Input %u')
            if self.native_widths:
                interface += ' %waveSize'
                decorations.append('OpDecorate %waveSize BuiltIn SubgroupSize')
                declarations.append('%waveSize = OpVariable %sgPtr Input')
            if self.subgroup_ops & 2:
                subgroup += 'OpCapability GroupNonUniformVote\n'
            if self.subgroup_ops & 8:
                subgroup += 'OpCapability GroupNonUniformBallot\n'
                declarations.append('%mask = OpTypeVector %u 4')
            if self.subgroup_ops & 16:
                subgroup += 'OpCapability GroupNonUniformShuffle\n'
                interface += ' %laneId'
                decorations.append('OpDecorate %laneId BuiltIn SubgroupLocalInvocationId')
                declarations.append('%laneId = OpVariable %sgPtr Input')
        half = ''
        if self.needs_half:
            half = ('OpCapability Float16\nOpCapability StorageBuffer16BitAccess\n'
                    'OpExtension "SPV_KHR_16bit_storage"\n')
            decorations.extend(['OpDecorate %halves ArrayStride 2',
                                'OpMemberDecorate %halfBlock 0 Offset 0',
                                'OpDecorate %halfBlock Block'])
            declarations[:0] = [
                '%h = OpTypeFloat 16',
                '%hh = OpTypeVector %h 2',
                '%undef_h = OpUndef %h',
                '%halves = OpTypeRuntimeArray %h',
                '%halfBlock = OpTypeStruct %halves',
                '%halfSsbo = OpTypePointer StorageBuffer %halfBlock',
                '%halfPtr = OpTypePointer StorageBuffer %h',
            ]
        return f"""OpCapability Shader
{subgroup}{half}%glsl = OpExtInstImport "GLSL.std.450"
OpMemoryModel Logical GLSL450
OpEntryPoint GLCompute %main "main" %localId %groupId %groups{interface}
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
{chr(10).join(decorations)}
%void = OpTypeVoid
%fn = OpTypeFunction %void
%bool = OpTypeBool
%true = OpConstantTrue %bool
%false = OpConstantFalse %bool
%u = OpTypeInt 32 0
%f = OpTypeFloat 32
%wide = OpTypeVector %u 2
%undef_u = OpUndef %u
%undef_f = OpUndef %f
%undef_bool = OpUndef %bool
%undef_wide = OpUndef %wide
%result = OpTypeStruct %u %u
%frexp = OpTypeStruct %f %u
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
%PrivateWord = OpTypePointer Private %u
%PushConstantWord = OpTypePointer PushConstant %u
{chr(10).join(declarations)}
%main = OpFunction %void None %fn
{chr(10).join(self.body)}
OpFunctionEnd
"""

    def compile(self):
        data = self.assembly().encode()
        for cmd in (['spirv-as', '--target-env', 'vulkan1.1', '-o', '-'],
                    ['spirv-opt', '--target-env=vulkan1.1', '-O', '-', '-o', '-']):
            data = subprocess.run(cmd, input=data, stdout=subprocess.PIPE, check=True).stdout
        validator = os.environ.get('AURORA_HIP_SPIRV_VAL', 'spirv-val')
        for env in ('vulkan1.1', 'vulkan1.2'):
            subprocess.run([validator, '--target-env', env, '-'], input=data, check=True)
        return [w for w, in struct.iter_unpack('<I', data)]


def packed_wrapper(name, args, words, info):
    # Keep hipvk's launch ABI and registration for the flattened function.
    # An address-based launch cannot describe a record as a single scalar.
    flat, setup, values = [], [], []
    for i, arg in enumerate(args):
        if arg.unused_object:
            setup.append(f'    (void){arg.name};')
            continue
        if not arg.packed_size:
            flat.append(arg)
            values.append(arg.name)
            continue
        data = f'hip_spv_record_{i}'
        setup.extend([
            f'    static_assert(sizeof({arg.name}) == {arg.packed_size}, "HIP record layout mismatch");',
            f'    uint32_t {data}[{arg.words}] = {{}};',
            f'    std::memcpy({data}, &{arg.name}, sizeof({arg.name}));',
        ])
        for j in range(arg.words):
            word = f'{data}_{j}'
            flat.append(hipvk.Argument('uint32_t ' + word, word, '', False, False))
            values.append(f'{data}[{j}]')
    impl = 'hip_spv_flat_' + name
    return hipvk.wrapper(impl, flat, words, info) + f"""
inline hipError_t {name}(dim3 hipvk_grid, dim3 hipvk_block,
    size_t hipvk_shared, hipStream_t hipvk_stream, {', '.join(a.declaration for a in args)}) {{
{chr(10).join(setup)}
    return {impl}(hipvk_grid, hipvk_block, hipvk_shared, hipvk_stream{''.join(', ' + v for v in values)});
}}"""


def wrapper(module, cursor, name):
    fn = llvm.GetNamedFunction(module, cursor.mangled_name.encode())
    if not fn or not llvm.GetFirstBasicBlock(fn):
        raise ValueError(f'missing device function {cursor.spelling}')
    args = []
    for index, param in enumerate(cursor.get_arguments()):
        ty = param.type.get_canonical()
        pointer = ty.kind in (ci.TypeKind.POINTER, ci.TypeKind.INCOMPLETEARRAY,
                              ci.TypeKind.CONSTANTARRAY)
        packed_size = 0
        if ty.kind in (ci.TypeKind.LONGLONG, ci.TypeKind.ULONGLONG, ci.TypeKind.LONG,
                       ci.TypeKind.ULONG, ci.TypeKind.SCHAR, ci.TypeKind.UCHAR,
                       ci.TypeKind.SHORT, ci.TypeKind.USHORT):
            packed_size = ty.get_size()
        elif ty.kind in (ci.TypeKind.RECORD, ci.TypeKind.FLOAT16):
            packed_size = ty.get_size()
            if not ty.is_pod() or packed_size <= 0:
                raise ValueError(f'expected a complete POD record for {param.spelling}')
        if not (pointer or packed_size or ty.get_size() == 4):
            raise ValueError('expected pointers, POD structs or supported scalar types')
        spelling = param.type.spelling
        element = ty.get_pointee()
        if ty.kind in (ci.TypeKind.INCOMPLETEARRAY, ci.TypeKind.CONSTANTARRAY):
            element = ty.element_type
            spelling = element.spelling + '*'
        half = pointer and (element.kind == ci.TypeKind.FLOAT16 or
                            element.get_declaration().spelling in ('__half', '__hip_bfloat16'))
        arg_name = param.spelling or f'__hip_spv_arg_{index}'
        decl = f'{spelling} {arg_name}'
        # A stateless functor can be called through a host pointer. Only
        # omit its binding when Clang eliminated every use of the object.
        unused = (pointer and element.kind == ci.TypeKind.RECORD and element.get_size() == 1
                  and not list(element.get_fields()) and index < llvm.CountParams(fn)
                  and not llvm.GetFirstUse(llvm.GetParam(fn, index)))
        args.append(Parameter(decl, arg_name, '', pointer, False, packed_size=packed_size,
                              half_buffer=half, unused_object=unused))
    shader = Shader(module)
    shader.function(fn, args)
    # LLVM may scalarize a partially used array into a single word. Keep
    # the launch budget consistent with the kernel's declared static size.
    declared = sum((c.type.get_size() + 3) // 4 * 4 for c in cursor.walk_preorder()
                   if c.kind == ci.CursorKind.VAR_DECL and c.type.get_size() > 0
                   and any(a.kind == ci.CursorKind.CUDASHARED_ATTR for a in c.get_children()))
    key = b'amdgpu-flat-work-group-size'
    bound = llvm.GetStringAttributeAtIndex(fn, -1, key, len(key))
    max_threads = 0
    if bound:
        length = U()
        limits = llvm.GetStringAttributeValue(bound, ct.byref(length))
        max_threads = int(ct.string_at(limits, length.value).split(b',')[1])
    static_bytes = max(declared, shader.shared_bytes) + (4 if shader.reduction else 0)
    info = hipvk.KernelInfo(static_bytes, shader.dynamic,
                            shader.half_mask, shader.needs_half,
                            shader.subgroup_ops, shader.min_warp, 0, 0, max_threads)
    packed = any(arg.packed_size or arg.unused_object for arg in args)
    emit = packed_wrapper if packed else hipvk.wrapper
    host = emit(name, args, shader.compile(), info)
    if all(arg.unused_object for arg in args):
        # hipvk assumes a nonempty argument list after the launch config.
        host = host.replace('hipStream_t, )', 'hipStream_t)').replace('hipvk_stream, )', 'hipvk_stream)')
    if cursor.kind == ci.CursorKind.CXX_METHOD:
        # Member definitions and registration tables live inside the class.
        host = re.sub(r'^auto .*?;\n', '', host, flags=re.M)
        host = host.replace('inline hipError_t ', 'static inline hipError_t ')
        host = re.sub(r'static aurora::KernelRegistration (\w+)\((.*?)\);',
                      r'inline static aurora::KernelRegistration \1{\2};', host, flags=re.S)
    return host


def template_instances(tu, templates):
    # walk_preorder omits implicit instantiations, e.g. two concrete launches
    # at the same source location in a Catch2 TEMPLATE_TEST_CASE. Ask Clang's
    # indexer for the referenced specializations, preserving overload identity.
    instances = {t.get_usr(): {} for t in templates}
    names = {t.spelling for t in templates}
    if not templates:
        return instances

    class Reference(ct.Structure):
        # Prefix of CXIdxEntityRefInfo in clang-c/Index.h.
        _fields_ = [('kind', U), ('cursor', ci.Cursor)]

    @ct.CFUNCTYPE(None, P, ct.POINTER(Reference))
    def visit(_, info):
        cursor = info.contents.cursor
        cursor._tu = tu
        if (cursor.is_null() or cursor.kind != ci.CursorKind.DECL_REF_EXPR or
                cursor.spelling not in names):
            return
        fn = cursor.referenced
        if fn and fn.kind == ci.CursorKind.FUNCTION_DECL:
            template = fn.specialized_template
            if template and template.get_usr() in instances:
                instances[template.get_usr()][fn.mangled_name] = fn

    lib = ci.conf.lib
    lib.clang_IndexAction_create.restype = P
    action = P(lib.clang_IndexAction_create(tu.index))
    # Only indexEntityReference (the last IndexerCallbacks field) is needed.
    callbacks = (P * 8)(*[None] * 7, ct.cast(visit, P))
    try:
        if lib.clang_indexTranslationUnit(action, None, callbacks, ct.sizeof(callbacks),
                                          4, tu):  # CXIndexOpt_IndexImplicitTemplateInstantiations
            raise ValueError('cannot index kernel template instantiations')
    finally:
        lib.clang_IndexAction_dispose(action)
    return instances


LAUNCH_TYPES = ['dim3', 'dim3', 'size_t', 'hipStream_t']


def forward_launch(fn, name, symbol):
    params = LAUNCH_TYPES + [a.type.spelling for a in fn.get_arguments()]
    values = [f'arg{i}' for i in range(len(params))]
    signature = ', '.join(f'{t} {v}' for t, v in zip(params, values))
    return (f'inline hipError_t {name}({signature}) {{\n'
            f"    return {symbol}({', '.join(values)});\n}}")


def template_wrappers(module, template, instances):
    # Keep the original name for deduction and explicit template arguments.
    # Each specialization forwards to its own uniquely registered shader.
    name = template.spelling
    params, args = [], LAUNCH_TYPES.copy()
    for c in template.get_children():
        if c.kind in (ci.CursorKind.TEMPLATE_TYPE_PARAMETER, ci.CursorKind.TEMPLATE_NON_TYPE_PARAMETER):
            params.append(' '.join(t.spelling for t in c.get_tokens()))
        elif c.kind == ci.CursorKind.PARM_DECL:
            args.append(c.type.spelling)
    yield f"template<{', '.join(params)}> hipError_t {name}({', '.join(args)});"
    for fn in instances:
        symbol = 'hip_spv_' + fn.mangled_name
        yield wrapper(module, fn, symbol)
        types = []
        for j in range(fn.get_num_template_arguments()):
            kind = fn.get_template_argument_kind(j)
            if kind == ci.TemplateArgumentKind.TYPE:
                types.append(fn.get_template_argument_type(j).spelling)
            elif kind == ci.TemplateArgumentKind.INTEGRAL:
                types.append(str(fn.get_template_argument_value(j)))
            else:
                raise ValueError(f'unsupported template argument for {name}')
        specialization = f"{name}<{', '.join(types)}>"
        yield 'template<> ' + forward_launch(fn, specialization, symbol)


def host_file(tu, path, module):
    source = path.read_bytes()

    def top_level(cursor):
        for c in cursor.get_children():
            if c.location.file and c.location.file.name == str(path):
                if c.kind in (ci.CursorKind.LINKAGE_SPEC, ci.CursorKind.NAMESPACE):
                    yield from top_level(c)
                elif c.kind in (ci.CursorKind.STRUCT_DECL, ci.CursorKind.CLASS_DECL):
                    for method in c.get_children():
                        if (method.kind == ci.CursorKind.CXX_METHOD and method.is_static_method()
                                and any(a.kind == ci.CursorKind.CUDAGLOBAL_ATTR
                                        for a in method.get_children())):
                            yield method
                else:
                    yield c

    declarations = list(top_level(tu.cursor))
    edits = []
    kernels = set()
    templates = []
    for c in declarations:
        attrs = {child.kind for child in c.get_children()}
        if ci.CursorKind.CUDAGLOBAL_ATTR in attrs:
            key = (c.semantic_parent.get_usr(), c.spelling)
            if c.kind == ci.CursorKind.FUNCTION_TEMPLATE:
                templates.append(c)
                continue
            if key in kernels:
                # Give overloaded shaders distinct registration symbols.
                symbol = 'hip_spv_overload_' + c.mangled_name
                replacement = wrapper(module, c, symbol)
                replacement += '\n' + forward_launch(c, c.spelling, symbol)
            else:
                replacement = wrapper(module, c, c.spelling)
            kernels.add(key)
        elif (ci.CursorKind.CUDACONSTANT_ATTR in attrs or
              (ci.CursorKind.CUDADEVICE_ATTR in attrs and ci.CursorKind.CUDAHOST_ATTR not in attrs)):
            # An initialized __constant__ symbol is marked constant in LLVM
            # even when hipMemcpyToSymbol could update it between launches.
            if c.kind == ci.CursorKind.VAR_DECL and not c.type.get_canonical().is_const_qualified():
                raise ValueError(f'unsupported mutable or external device global {c.spelling}. '
                                 'Pass a kernel buffer instead')
            replacement = ''
        else:
            continue
        edits.append((c.extent.start.offset, c.extent.end.offset, replacement))

    instances = template_instances(tu, templates)
    for template in templates:
        wrappers = template_wrappers(module, template, instances[template.get_usr()].values())
        edits.append((template.extent.start.offset, template.extent.end.offset,
                      '\n'.join(wrappers)))
    parts = []
    start = 0
    for begin, end, replacement in sorted(edits):
        if begin < start or end <= begin:
            raise ValueError('overlapping or macro-generated kernel reference')
        parts.extend([source[start:begin].decode(), replacement])
        start = end
    parts.append(source[start:].decode())
    host = ''.join(parts)
    # Let the launch scanner recognize the end of a template-id as an
    # identifier, without changing the original host expression.
    masked = re.sub(r'\w*>(?=\s*<<<)', lambda m: '_' * len(m[0]), hipvk.mask_source(host))
    # A zero-argument direct launch needs no comma after the stream.
    empty = [m.end() for m in re.finditer(r'>>>\s*\(\s*(?=\))', masked)]
    for pos in reversed(empty):
        host = host[:pos] + '/*hip_spv_empty*/' + host[pos:]
        masked = masked[:pos] + ' ' * len('/*hip_spv_empty*/') + masked[pos:]
    return re.sub(r',\s*/\*hip_spv_empty\*/', '', hipvk.host_launches(host, masked))


# Keep HIP's host source intact. Preserve shuffle widths for runtime feature
# checks before ROCm folds the operations into target-specific lane arithmetic.
DEVICE_HEADER = """
extern "C" __attribute__((device, const)) unsigned aurora_wave_size();
#define __builtin_amdgcn_wavefrontsize() aurora_wave_size()
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <hip/hip_bf16.h>
#undef __builtin_amdgcn_wavefrontsize
// Inline compound operations in Clang so LLVM handles the ordinary FP32
// arithmetic, private output pointers and branches before SPIR-V emission.
extern "C" {
__device__ __forceinline__ float __ocml_expm1_f32(float x) {
    if (fabsf(x) < 0x1p-25f) return x;
    if (fabsf(x) > 0.5f) return expf(x) - 1.0f;
    // Taylor through x^9 on [-1/2, 1/2] avoids cancellation at zero.
    float p = 1.f / 362880;
    p = fmaf(p, x, 1.f / 40320);
    p = fmaf(p, x, 1.f / 5040);
    p = fmaf(p, x, 1.f / 720);
    p = fmaf(p, x, 1.f / 120);
    p = fmaf(p, x, 1.f / 24);
    p = fmaf(p, x, 1.f / 6);
    return fmaf(x * x, fmaf(p, x, 0.5f), x);
}
__device__ __forceinline__ float __ocml_log1p_f32(float x) {
    if (fabsf(x) < 0x1p-25f) return x;
    if (x < -1) return __builtin_nanf("");
    if (x == -1) return -__builtin_inff();
    if (fabsf(x) > 0.5f) return logf(1 + x);
    // log(1+x) = 2 atanh(x/(2+x)), with |z| <= 1/3.
    float z = x / (2 + x), u = z * z;
    float p = 1.f / 15;
    p = fmaf(p, u, 1.f / 13);
    p = fmaf(p, u, 1.f / 11);
    p = fmaf(p, u, 1.f / 9);
    p = fmaf(p, u, 1.f / 7);
    p = fmaf(p, u, 1.f / 5);
    p = fmaf(p, u, 1.f / 3);
    return (2 * z) * fmaf(u, p, 1.f);
}
__device__ __forceinline__ float __ocml_hypot_f32(float x, float y) {
    float hi = fmaxf(fabsf(x), fabsf(y)), lo = fminf(fabsf(x), fabsf(y));
    if (isinf(hi)) return hi;
    if (isnan(x) || isnan(y)) return x + y;
    if (hi == 0) return hi;
    float r = lo / hi;
    return hi * sqrtf(fmaf(r, r, 1.f));
}
__device__ __forceinline__ float __ocml_rhypot_f32(float x, float y) {
    return 1.f / __ocml_hypot_f32(x, y);
}
// RADV's GLSL Asin and Acos lose about 6e-5 near 0.5. Atan2 with
// a factored radicand also avoids cancellation near the endpoints.
__device__ __forceinline__ float __ocml_asin_f32(float x) {
    return atan2f(x, sqrtf((1 - x) * (1 + x)));
}
__device__ __forceinline__ float __ocml_acos_f32(float x) {
    return atan2f(sqrtf((1 - x) * (1 + x)), x);
}
__device__ __forceinline__ float __ocml_pow_f32(float x, float y) {
    if (x == 1 || y == 0 || (x == -1 && isinf(y))) return 1;
    if (isnan(x) || isnan(y)) return x + y;
    bool integer = truncf(y) == y;
    if (x < 0 && isfinite(x) && !integer) return __builtin_nanf("");
    float p = __builtin_powf(fabsf(x), y);
    bool odd = integer && isfinite(y) && y != 2 * truncf(0.5f * y);
    return odd ? copysignf(p, x) : p;
}
__device__ __forceinline__ float __ocml_cbrt_f32(float x) {
    return copysignf(exp2f(log2f(fabsf(x)) / 3.f), x);
}
__device__ __forceinline__ float __ocml_rcbrt_f32(float x) {
    return 1.f / __ocml_cbrt_f32(x);
}
__device__ __forceinline__ float __ocml_sinpi_f32(float x) {
    // Reduce before multiplying by pi, including exact integer zeros.
    float r = x - 2 * rintf(x * 0.5f);
    float a = fabsf(r);
    return copysignf(sinf(0x1.921fb6p1f * fminf(a, 1 - a)), r);
}
__device__ __forceinline__ float __ocml_cospi_f32(float x) {
    float r = fabsf(x - 2 * rintf(x * 0.5f));
    return sinf(0x1.921fb6p1f * (0.5f - r));
}
// Abramowitz and Stegun 7.1.26 approximates the positive erfc tail
// directly. Computing 1-erf(x) instead would lose that tail for large x.
__device__ __forceinline__ float aurora_erfc_tail(float a) {
    float t = 1.f / (1.f + 0.3275911f * a);
    float p = fmaf(1.061405429f, t, -1.453152027f);
    p = fmaf(p, t, 1.421413741f);
    p = fmaf(p, t, -0.284496736f);
    p = fmaf(p, t, 0.254829592f);
    return t * p * expf(-a * a);
}
__device__ __forceinline__ float __ocml_erf_f32(float x) {
    if (fabsf(x) < 0.03125f)
        return 1.128379167f * x * (1.f - x * x / 3.f);
    return copysignf(1.f - aurora_erfc_tail(fabsf(x)), x);
}
__device__ __forceinline__ float __ocml_erfc_f32(float x) {
    float tail = aurora_erfc_tail(fabsf(x));
    return x < 0 ? 2.f - tail : tail;
}
__device__ __forceinline__ float __ocml_remainder_f32(float x, float y) {
    if (isinf(y) && isfinite(x)) return x;
    if (y == 0 || isinf(x)) return __builtin_nanf("");
    // Reduction modulo 2|y| keeps the quotient parity for exact ties.
    float d = fabsf(y);
    float r = d > 0x1.fffffep126f ? fabsf(x) : fmodf(fabsf(x), 2 * d);
    if (r > d * 0.5f) {
        r -= d;
        if (r >= d * 0.5f) r -= d;
    }
    return signbit(x) ? -r : r;
}
__device__ __forceinline__ float __ocml_modf_f32(float x, __attribute__((address_space(5))) float* i) {
    *i = truncf(x);
    return copysignf(isinf(x) ? 0.f : x - *i, x);
}
__device__ __forceinline__ int __ocml_ilogb_f32(float x) {
    if (x == 0 || isnan(x)) return -2147483647 - 1;
    if (isinf(x)) return 2147483647;
    int e;
    frexpf(x, &e);
    return e - 1;
}
__device__ __forceinline__ float __ocml_nextafter_f32(float x, float y) {
    if (isnan(x) || isnan(y)) return x + y;
    if (x == y) return y;
    if (x == 0) return copysignf(0x1p-149f, y);
    unsigned bits = __builtin_bit_cast(unsigned, x);
    bits += ((x < y) == (x > 0)) ? 1u : -1u;
    return __builtin_bit_cast(float, bits);
}
__device__ __forceinline__ float __ocml_fdim_f32(float x, float y) {
    return x <= y ? 0.f : x - y;
}
}

// Keep argument evaluation but discard device diagnostics. The variadic
// fallback (a format string alone) is handled as an ordinary call below.
template<class... Args>
__device__ __forceinline__ int printf(const char*, Args...) { return 0; }
__host__ inline bool operator==(__half x, int y) { return float(x) == y; }
#undef hipLaunchKernelGGL
const hipError_t& hip_spv_launch_status();
// Aurora also provides a typed host overload for mapped allocations.
template<class T> hipError_t hipHostGetDevicePointer(T**, void*, unsigned);
#define hipLaunchKernelGGL(k,g,b,s,t,...) (k<<<g,b,s,t>>>(__VA_ARGS__), hip_spv_launch_status())

extern "C" __device__ __attribute__((convergent))
unsigned aurora_shuffle(unsigned, unsigned, unsigned, unsigned);
template<class T>
__device__ __forceinline__ T aurora_shuffle_value(unsigned op, T x, unsigned lane,
                                                  unsigned width = warpSize) {
    static_assert(sizeof(T) == 4, "expected a 32-bit shuffle value");
    unsigned y = aurora_shuffle(op, __builtin_bit_cast(unsigned, x), lane, width);
    return __builtin_bit_cast(T, y);
}
// Keep the subtraction unsigned even across the full signed input range.
template<class T>
__device__ __forceinline__ unsigned aurora_sad(T x, T y, unsigned z) {
    return (x > y ? unsigned(x) - unsigned(y) : unsigned(y) - unsigned(x)) + z;
}
extern "C" __device__ __attribute__((convergent)) int aurora_any(bool);
extern "C" __device__ __attribute__((convergent)) int aurora_all(bool);
extern "C" __device__ __attribute__((convergent)) unsigned long long aurora_ballot(bool);
#define __any(p) aurora_any(bool(p))
#define __all(p) aurora_all(bool(p))
#define __ballot(p) aurora_ballot(bool(p))
#define __activemask() aurora_ballot(true)
#define __sad(...) aurora_sad<int>(__VA_ARGS__)
#define __usad(...) aurora_sad<unsigned>(__VA_ARGS__)
#define __shfl(...) aurora_shuffle_value(0, __VA_ARGS__)
#define __shfl_xor(...) aurora_shuffle_value(1, __VA_ARGS__)
#define __shfl_up(...) aurora_shuffle_value(2, __VA_ARGS__)
#define __shfl_down(...) aurora_shuffle_value(3, __VA_ARGS__)
"""


def host_code(tu, path, module, header_dir):
    if header_dir is not None:
        # Keep pragma-once identity and quoted sibling includes intact. Mirror
        # user headers containing HIP syntax and their including directories
        # only for this compilation. Never rewrite ROCm or system headers.
        files = {}
        for inc in tu.get_includes():
            header = Path(inc.include.name)
            if (not inc.source or header.is_relative_to('/usr') or
                    header.is_relative_to('/opt/rocm') or not header.is_file()):
                continue
            if header not in files:
                files[header] = bool(re.search(rb'__global__|__device__|<<<', header.read_bytes()))
        if any(files.values()):
            header_dir.mkdir()
            for header, translate_header in files.items():
                dest = header_dir / Path(os.path.abspath(header)).relative_to('/')
                if dest.exists():
                    continue
                dest.parent.mkdir(parents=True, exist_ok=True)
                if translate_header:
                    dest.write_text(host_file(tu, header, module))
                else:
                    dest.symlink_to(header.resolve())
    return ('#define __device__\n#define __host__\n#include <hip/hip_runtime.h>\n'
            '#ifndef HIP_KERNEL_NAME\n#define HIP_KERNEL_NAME(...) __VA_ARGS__\n#endif\n'
            + host_file(tu, path, module))


def translate(path, clang_args=(), header_dir=None):
    flags = ['-x', 'hip', '-std=c++17', '--cuda-device-only', '--offload-arch=gfx1151',
             '--rocm-path=/opt/rocm', '-nogpulib', '-fno-builtin-printf', '-O2']
    with tempfile.TemporaryDirectory() as tmp:
        shim = Path(tmp) / 'device.h'
        header = DEVICE_HEADER
        # Clang also type-checks the host half against ROCm's headers.
        source = path.read_bytes()
        if b'.hasHalf' in source:
            header += ('struct aurora_props : hipDeviceProp_t { int hasHalf; };\n'
                       '#define hipDeviceProp_t aurora_props\n')
        if re.search(rb'\bvolatile\s+(?:__)?half\b', source):
            # Match Aurora's scalar aliases when the host reads volatile
            # half values. ROCm's conversion operator drops volatile.
            header += '#define half _Float16\n#define __half _Float16\n'
        for feature in ('Shuffle', 'Vote', 'Ballot'):
            if f'.has{feature}'.encode() in source:
                header += f'#define has{feature} arch.hasWarp{feature}\n'
        shim.write_text(header)
        # An explicit -I pointing at the Aurora SDK must not shadow the
        # device headers. Keep the rest of the user's search order intact.
        headers = Path(tmp) / 'include'
        headers.mkdir()
        (headers / 'hip').symlink_to('/opt/rocm/include/hip', target_is_directory=True)
        flags.extend(['-I', str(headers), '-include', str(shim), *clang_args])
        bc = subprocess.check_output(['clang++', *flags, '-fno-vectorize',
                                      '-fno-slp-vectorize', '-emit-llvm', '-c', path, '-o', '-'])
        # SROA may leave wide vectors (e.g. a private accumulator array)
        # even with the loop and SLP vectorizers disabled.
        passes = 'function(scalarizer<load-store>,instcombine,loop-simplify)'
        opt = ['opt']
        if next(arg for arg in reversed(flags) if arg.startswith('-O')) == '-O0':
            # Even unoptimized HIP needs inlining and stack promotion to
            # eliminate ROCm calls and private pointers before translation.
            opt.extend(['-force-remove-attribute=optnone', '-force-remove-attribute=noinline'])
            passes = 'forceattrs,default<O1>,' + passes
        bc = subprocess.check_output([*opt, '-passes=' + passes, '-o', '-'], input=bc)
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
        return host_code(tu, path, module, header_dir)
    finally:
        if module:
            llvm.DisposeModule(module)
        llvm.DisposeMemoryBuffer(buf)
        llvm.ContextDispose(context)


def device_options(args, parser):
    # Preserve -D/-U ordering, including interspersed --clang-arg values.
    # argparse otherwise treats a value beginning with '-' as another option.
    tokens = iter(args)
    paired = ('-I', '-D', '-U', '-isystem', '-include')
    for arg in tokens:
        if arg in paired or arg == '--clang-arg':
            value = next(tokens, None)
            if value is None:
                parser.error(f'{arg} requires a value')
            if arg in paired:
                yield '--clang-arg=' + arg
            yield '--clang-arg=' + value
        elif arg.startswith((*paired, '-O')):
            yield '--clang-arg=' + arg
        else:
            yield arg


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False,
                                     epilog='Accepts -I, -D, -U, -isystem, -include and -O levels.')
    parser.add_argument('input', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--host-headers', type=Path, help=argparse.SUPPRESS)
    parser.add_argument('--clang-arg', action='append', default=[], help='one Clang argument (repeatable)')
    options = parser.parse_intermixed_args(list(device_options(sys.argv[1:], parser)))
    try:
        if options.input.resolve() == options.output.resolve():
            raise ValueError('input and output must be different files')
        options.output.write_text(translate(options.input.resolve(), options.clang_arg, options.host_headers))
    except (ValueError, OSError, subprocess.CalledProcessError, ci.TranslationUnitLoadError) as exc:
        parser.exit(1, f'hip_clang_spv: {options.input}: {exc}\n')


if __name__ == '__main__':
    main()
