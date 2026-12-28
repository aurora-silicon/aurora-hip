#!/usr/bin/env python3
"""Compile HIP device code to Vulkan 1.1 compute shaders and Aurora host C++.

Requires matching Clang 23, opt, Python clang.cindex and libLLVM, ROCm headers
and SPIRV-Tools. Run hip_clang_spv.py input.hip output.cpp, then build the
output as C++17 with Aurora's include path and runtime.

Handles reducible control flow, inlined C++ helpers, workgroup memory,
subgroup votes and shuffles, and integer and floating-point atomics. See docs/clang-spv.md for limits.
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
    IsAInstruction IsAConstantPointerNull IsAConstantInt IsAConstantFP IsAGlobalVariable IsAConstantExpr GetTypeAttributeValue''')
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
         'i64': '%wide', 'double': '%d', 'float': '%f', 'half': '%h', 'packed': '%u', 'bfloat': '%u'}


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
    'llvm.pow.f32': 'Pow', '__ocml_pow_f32': 'Pow', '__ocml_log_f32': 'Log',
    '__ocml_log2_f32': 'Log2', '__ocml_exp_f32': 'Exp', '__ocml_exp2_f32': 'Exp2',
    '__ocml_asin_f32': 'Asin', '__ocml_acos_f32': 'Acos', '__ocml_fma_f32': 'Fma',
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
            if llvm.GetInstructionOpcode(term) not in (1, 3, 7, 70, 71):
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
    type_name: str = ""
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
        self.needs_double = False
        self.needs_int64 = False
        self.atomic_buffers = {}
        self.atomics64 = False
        self.wide_shared = set()
        self.wide_globals = set()
        self.counter = False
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
        if kind(value) in ('float', 'half', 'double') and llvm.IsAConstantFP(value):
            f = llvm.ConstRealGetDouble(value, ct.byref(ct.c_int()))
            return struct.pack({2: '<e', 4: '<f', 8: '<d'}[size], f)
        if llvm.GetTypeKind(ty) in (10, 11, 13):
            data = bytearray(size)
            for i, item in enumerate(operands(value)):
                field = self.constant_bytes(item)
                start = (llvm.OffsetOfElement(self.layout, ty, i)
                         if llvm.GetTypeKind(ty) == 10 else i * len(field))
                data[start:start + len(field)] = field
            return data
        raise ValueError('unsupported constant initializer ' + describe(value))

    def allocation(self, space, words, data=None, element='%u'):
        var = self.fresh()
        self.declarations.extend([
            f'{var}_array = OpTypeArray {element} {self.const(words)}',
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
        wide = v in self.wide_globals
        if not size:
            # All extern shared declarations alias the same allocation.
            if not self.dynamic:
                self.dynamic = True
                self.decorations.append('OpDecorate %dynamicWords SpecId 3')
                default = 2 if wide else 1
                self.declarations.append(f'%dynamicWords = OpSpecConstant %u {default}')
                if wide:
                    self.wide_shared.add('%dynamic')
                    self.declarations.append(
                        f'%dynamicCount = OpSpecConstantOp %u ShiftRightLogical %dynamicWords {self.const(1)}')
                self.declarations.extend([
                    ('%dynamicArray = OpTypeArray %ulong %dynamicCount' if wide else
                     '%dynamicArray = OpTypeArray %u %dynamicWords'),
                    '%dynamicPtr = OpTypePointer Workgroup %dynamicArray',
                    '%dynamic = OpVariable %dynamicPtr Workgroup',
                ])
            return Address('Workgroup', '%dynamic', self.const(0))
        words = (size + 3) // 4
        self.shared_bytes += words * 4
        if wide:
            address = self.allocation('Workgroup', (words + 1) // 2, element='%ulong')
            self.wide_shared.add(address.base)
            return address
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
        if llvm.IsAConstantFP(v) and kind(v) in ('float', 'half', 'bfloat', 'double'):
            f = llvm.ConstRealGetDouble(v, ct.byref(ct.c_int()))
            if kind(v) == 'bfloat':
                return self.const(int.from_bytes(struct.pack('<f', f)[2:], 'little'))
            ty = TYPES[kind(v)]
            if not math.isfinite(f):
                if ty == '%d':
                    lo, hi = struct.unpack('<II', struct.pack('<d', f))
                    return self.op('Bitcast', self.pair(self.const(lo), self.const(hi)), ty='%d')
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

    def atomic_pointer(self, address, wide):
        if address.space not in ('StorageBuffer', 'Workgroup') or address.base in self.half_buffers:
            raise ValueError('expected a buffer or workgroup atomic')
        if not wide:
            return self.word_pointer(address)
        self.needs_int64 = self.atomics64 = True
        index = self.op('ShiftRightLogical', address.offset, self.const(3))
        if address.space == 'Workgroup':
            if address.base not in self.wide_shared:
                raise ValueError('unrecognized 64-bit workgroup pointer')
            return self.op('AccessChain', address.base, index, ty='%wg64')
        # A second typed view of the same descriptor preserves word and byte
        # accesses to other fields. Logical pointers cannot be bitcast.
        if address.base not in self.atomic_buffers:
            var = self.fresh()
            self.atomic_buffers[address.base] = var
            binding = int(address.base.removeprefix('%buffer'))
            self.decorations.extend([f'OpDecorate {var} DescriptorSet 0',
                                     f'OpDecorate {var} Binding {binding}'])
            self.declarations.append(f'{var} = OpVariable %ssbo64 StorageBuffer')
        return self.op('AccessChain', self.atomic_buffers[address.base], self.const(0),
                       index, ty='%ptr64')

    def semantics(self, ordering, space, access=None):
        # Vulkan has no sequential consistency. Use the strongest available
        # order for each operation, including the appropriate memory class.
        if ordering == 7:
            ordering = {'load': 4, 'store': 5}.get(access, 6)
        order = {1: 0, 2: 0, 4: 2, 5: 4, 6: 8}[ordering]
        return self.const(order | (0x100 if space == 'Workgroup' else 0x40) if order else 0)

    def atomic_retry(self, ptr, scope, op, arg, field=None, wide=False, semantics=None):
        # Integer CAS compares the bits, so a NaN cannot make FP add spin.
        relaxed = self.const(0)
        bits = '%ulong' if wide else '%u'
        fp = '%d' if wide else '%f'
        initial = self.op('AtomicLoad', ptr, scope, relaxed, ty=bits)
        header, body, latch, done = (self.fresh() for _ in range(4))
        before, observed = self.current, self.fresh()
        self.body.append(f'OpBranch {header}')
        self.label(header)
        old = self.op('Phi', initial, before, observed, latch, ty=bits)
        self.body.extend([f'OpLoopMerge {done} {latch} None', f'OpBranch {body}'])
        self.label(body)
        if field:
            # Different lanes may update separate bytes of the same word.
            if wide:
                shift, width = field
                mask = self.op('ISub', self.op('ShiftLeftLogical', self.const(1), width), self.const(1))
                mask = self.op('ShiftLeftLogical', self.op('UConvert', mask, ty=bits), shift, ty=bits)
                keep = self.op('BitwiseAnd', old, self.op('Not', mask, ty=bits), ty=bits)
                val = self.op('ShiftLeftLogical', self.op('UConvert', arg, ty=bits), shift, ty=bits)
                new = self.op('BitwiseOr', keep, self.op('BitwiseAnd', val, mask, ty=bits), ty=bits)
            else:
                new = self.op('BitFieldInsert', old, arg, *field)
        elif op in (11, 12, 13, 14):
            x = self.op('Bitcast', old, ty=fp)
            if op in (11, 12):
                new = self.op('FAdd' if op == 11 else 'FSub', x, arg, ty=fp)
            else:
                new = self.op('ExtInst', '%glsl', 'NMax' if op == 13 else 'NMin', x, arg, ty=fp)
            new = self.op('Bitcast', new, ty=bits)
        elif op == 15:  # uinc_wrap
            wrap = self.op('UGreaterThanEqual', old, arg, ty='%bool')
            new = self.op('Select', wrap, self.const(0), self.op('IAdd', old, self.const(1)))
        else:  # udec_wrap
            zero = self.op('IEqual', old, self.const(0), ty='%bool')
            wrap = self.op('LogicalOr', zero, self.op('UGreaterThan', old, arg, ty='%bool'),
                           ty='%bool')
            new = self.op('Select', wrap, arg, self.op('ISub', old, self.const(1)))
        self.body.append(f'{observed} = OpAtomicCompareExchange {bits} {ptr} {scope} '
                         f'{semantics or relaxed} {relaxed} {new} {old}')
        success = self.op('IEqual', observed, old, ty='%bool')
        self.body.append(f'OpBranchConditional {success} {done} {latch}')
        self.label(latch)
        self.body.append(f'OpBranch {header}')
        self.label(done)
        return self.op('Bitcast', old, ty=fp) if op in (11, 12, 13, 14) else old

    def atomic(self, v, opcode, args):
        address = self.value(args[0])
        ty = kind(args[1])
        wide = ty in ('i64', 'double')
        if (not isinstance(address, Address) or ty not in ('i32', 'i64', 'float', 'double')
                or llvm.GetAlignment(v) < (8 if wide else 4)):
            raise ValueError('expected an aligned 32- or 64-bit HIP atomic')
        ptr = self.atomic_pointer(address, wide)
        scope = self.const(2 if address.space == 'Workgroup' else 1)
        bits = '%ulong' if wide else '%u'

        def encode(x):
            return x if ty == 'i32' else self.op('Bitcast', x, ty=bits)

        def decode(x):
            return x if ty == 'i32' else self.op('Bitcast', x, ty=TYPES[ty])

        arg = self.value(args[1])
        if opcode == 56:  # cmpxchg returns {previous, exchanged}.
            success = self.semantics(llvm.GetCmpXchgSuccessOrdering(v), address.space)
            failure = self.semantics(llvm.GetCmpXchgFailureOrdering(v), address.space, 'load')
            expected = encode(arg)
            old = self.op('AtomicCompareExchange', ptr, scope, success, failure,
                          encode(self.value(args[2])), expected, ty=bits)
            return decode(old), self.op('IEqual', old, expected, ty='%bool')
        op = llvm.GetAtomicRMWBinOp(v)
        semantics = self.semantics(llvm.GetOrdering(v), address.space)
        if op in (11, 12, 13, 14) or (op in (15, 16) and not wide):
            return self.atomic_retry(ptr, scope, op, arg, wide=wide, semantics=semantics)
        operations = {0: 'Exchange', 1: 'IAdd', 2: 'ISub', 3: 'And', 5: 'Or', 6: 'Xor',
                      7: 'SMax', 8: 'SMin', 9: 'UMax', 10: 'UMin'}
        if op not in operations:
            raise ValueError('unsupported atomicrmw')
        return decode(self.op('Atomic' + operations[op], ptr, scope, semantics, encode(arg), ty=bits))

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

    def narrow_bfloat(self, value):
        # Round to nearest, ties to even. Keep a quiet NaN even if
        # truncation would discard every payload bit.
        bits = self.op('Bitcast', value)
        hi = self.op('ShiftRightLogical', bits, self.const(16))
        bias = self.op('IAdd', self.const(0x7fff), self.op('BitwiseAnd', hi, self.const(1)))
        rounded = self.op('ShiftRightLogical', self.op('IAdd', bits, bias), self.const(16))
        return self.op('Select', self.op('IsNan', value, ty='%bool'),
                       self.op('BitwiseOr', hi, self.const(0x40)), rounded)

    def directed_narrow(self, value, mode, double):
        # Start at round-to-nearest and move by one destination ULP only when
        # the rounded value lies on the wrong side of the requested bound.
        if double:
            narrow = self.op('FConvert', value, ty='%f')
            sign_word = self.extract(self.op('Bitcast', value, ty='%wide'), 1)
            bits = self.op('Bitcast', narrow)
        else:
            narrow = self.narrow_half(value)
            sign_word = self.op('Bitcast', value)
            bits = self.half_bits(narrow)
        rounded = self.op('FConvert', narrow, ty='%d' if double else '%f')
        negative = self.op('SLessThan', sign_word, self.const(0), ty='%bool')
        above = self.op('FOrdGreaterThan', rounded, value, ty='%bool')
        below = self.op('FOrdLessThan', rounded, value, ty='%bool')
        if mode == 'z':
            adjust = self.op('Select', negative, below, above, ty='%bool')
            delta = self.const(-1)
        else:
            adjust = above if mode == 'n' else below
            step = 1 if mode == 'p' else -1
            delta = self.op('Select', negative, self.const(-step), self.const(step))
        result = self.op('Select', adjust, self.op('IAdd', bits, delta), bits)
        return self.op('Bitcast', result, ty='%f') if double else self.to_half(result)

    def half_bits(self, value):
        pair = self.op('CompositeConstruct', value, value, ty='%hh')
        return self.op('BitwiseAnd', self.op('Bitcast', pair), self.const(65535))

    def memory(self, inst, address, ty, data=None):
        volatile = ['Volatile'] if llvm.GetVolatile(inst) else []
        suffix = ' Volatile' if volatile else ''
        if isinstance(address, tuple) and ty == 'i16' and data is None:
            return self.extract('%localSize', address[1])
        if not isinstance(address, Address):
            raise ValueError('unsupported memory address')
        align = llvm.GetAlignment(inst)
        if ty == 'bfloat':
            ty = 'i16'
        if align < {'i8': 1, 'i16': 2, 'half': 2}.get(ty, 4):
            raise ValueError('unaligned access')
        wide = ty in ('i64', 'double')
        if llvm.GetOrdering(inst):
            if ty not in ('i32', 'float', 'i64', 'double') or (wide and align < 8):
                raise ValueError('expected an aligned 32- or 64-bit atomic access')
            ptr = self.atomic_pointer(address, wide)
            scope = self.const(2 if address.space == 'Workgroup' else 1)
            order = self.semantics(llvm.GetOrdering(inst), address.space,
                                   'load' if data is None else 'store')
            bits = '%ulong' if wide else '%u'
            if data is None:
                result = self.op('AtomicLoad', ptr, scope, order, ty=bits)
                return result if ty == 'i32' else self.op('Bitcast', result, ty=TYPES[ty])
            val = data if ty == 'i32' else self.op('Bitcast', data, ty=bits)
            self.body.append(f'OpAtomicStore {ptr} {scope} {order} {val}')
            return
        if address.base in self.wide_shared:
            p = self.atomic_pointer(address, True)
            if wide:
                if data is None:
                    return self.op('Bitcast', self.op('Load', p, *volatile, ty='%ulong'), ty=TYPES[ty])
                self.body.append(f'OpStore {p} {self.op("Bitcast", data, ty="%ulong")}{suffix}')
                return
            if ty not in ('i8', 'i16'):
                raise ValueError('mixed-width 64-bit workgroup access')
            shift = self.op('IMul', self.op('BitwiseAnd', address.offset, self.const(7)), self.const(8))
            width = self.const(int(ty[1:]))
            if data is None:
                word = self.op('AtomicLoad', p, self.const(2), self.const(0), ty='%ulong')
                bits = self.op('UConvert', self.op('ShiftRightLogical', word, shift, ty='%ulong'))
                return self.op('BitFieldUExtract', bits, self.const(0), width)
            self.atomic_retry(p, self.const(2), None, data, (shift, width), wide=True)
            return
        if address.base in self.half_buffers:
            if ty not in ('half', 'i16'):
                raise ValueError(f'unsupported {ty} access through a half buffer')
            index = self.op('ShiftRightLogical', address.offset, self.const(1))
            p = self.op('AccessChain', address.base, self.const(0), index, ty='%halfPtr')
            if data is None:
                value = self.op('Load', p, *volatile, ty='%h')
                return self.half_bits(value) if ty == 'i16' else value
            value = self.to_half(data) if ty == 'i16' else data
            self.body.append(f'OpStore {p} {value}{suffix}')
            return
        p = self.word_pointer(address)
        if wide:
            q = self.word_pointer(address, 1)
            if data is None:
                pair = self.pair(self.op('Load', p, *volatile), self.op('Load', q, *volatile))
                return self.op('Bitcast', pair, ty='%d') if ty == 'double' else pair
            if ty == 'double':
                data = self.op('Bitcast', data, ty='%wide')
            self.body.append(f'OpStore {p} {self.extract(data, 0)}{suffix}')
            self.body.append(f'OpStore {q} {self.extract(data, 1)}{suffix}')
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
                self.body.append(f'OpStore {p} {word}{suffix}')
            else:
                raise ValueError('store to read-only memory')
        elif ty in ('float', 'i32', 'packed'):
            if data is None:
                word = self.op('Load', p, *volatile)
                return self.op('Bitcast', word, ty='%f') if ty == 'float' else word
            word = self.op('Bitcast', data) if ty == 'float' else data
            self.body.append(f'OpStore {p} {word}{suffix}')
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
        # Runtime widths use the same partition arithmetic. HIP requires
        # callers to supply a power of two no larger than the wave size.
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

    def round_away(self, x, ty='%f'):
        # GLSL Round allows either tie direction. Truncating before testing
        # the fraction also avoids rounding the float just below 0.5 up to 1.
        whole = self.op('ExtInst', '%glsl', 'Trunc', x, ty=ty)
        fraction = self.op('FSub', x, whole, ty=ty)
        magnitude = self.op('ExtInst', '%glsl', 'FAbs', fraction, ty=ty)
        half = self.op('Bitcast', self.const(0x3f000000), ty='%f')
        if ty != '%f':
            half = self.op('FConvert', half, ty=ty)
        away = self.op('FOrdGreaterThanEqual', magnitude, half, ty='%bool')
        sign_source = x if ty == '%f' else self.op('FConvert', x, ty='%f')
        sign = self.op('BitwiseAnd', self.op('Bitcast', sign_source), self.const(0x80000000))
        unit = self.op('Bitcast', self.op('BitwiseOr', sign, self.const(0x3f800000)), ty='%f')
        if ty != '%f':
            unit = self.op('FConvert', unit, ty=ty)
        return self.op('Select', away, self.op('FAdd', whole, unit, ty=ty), whole, ty=ty)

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

    def directed_wide(self, name, pair, ty):
        # Truncate the integer significand first so the final conversion
        # is exact, even when rounding up to 2**64.
        self.needs_int64 = True
        def wide(op, *args):
            return self.op(op, *args, ty='%ulong')
        zero, one = (wide('UConvert', self.const(i)) for i in (0, 1))
        x = wide('Bitcast', pair)
        negative = (self.op('SLessThan', x, zero, ty='%bool')
                    if name.endswith('_s64') else '%false')
        mag = wide('Select', negative, wide('ISub', zero, x), x)
        halves = self.op('Bitcast', mag, ty='%wide')
        lo, hi = (self.extract(halves, i) for i in (0, 1))
        empty = self.op('IEqual', hi, self.const(0), ty='%bool')
        msb = self.op('ExtInst', '%glsl', 'FindUMsb', self.op('Select', empty, lo, hi))
        msb = self.op('IAdd', msb, self.op('Select', empty, self.const(0), self.const(32)))
        shift = self.op('ISub', msb, self.const(23 if ty == '%f' else 52))
        shift = self.op('ExtInst', '%glsl', 'SMax', shift, self.const(0))
        high = wide('ShiftRightLogical', mag, shift)
        if 'rtz' not in name:
            tail = self.op('INotEqual', wide('ShiftLeftLogical', high, shift), mag, ty='%bool')
            up = negative if 'rtn' in name else self.op('LogicalNot', negative, ty='%bool')
            adjust = self.op('LogicalAnd', up, tail, ty='%bool')
            high = wide('IAdd', high, wide('Select', adjust, one, zero))
        val = self.op('ConvertUToF', high, ty=ty)
        scaled = self.op('ExtInst', '%glsl', 'Ldexp', val, shift, ty=ty)
        return self.op('Select', negative, self.op('FNegate', scaled, ty=ty), scaled, ty=ty)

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

    def fpclass(self, x, mask, double=False):
        # LLVM orders negative classes from infinity to zero and positive
        # classes in reverse order. Use the raw bits to retain signed zeros,
        # subnormals and the distinction between quiet and signaling NaNs.
        if double:
            pair = self.op('Bitcast', x, ty='%wide')
            bits = self.extract(pair, 1)
            # Sticky bit preserves the zero/subnormal and infinity/NaN boundaries.
            low = self.op('INotEqual', self.extract(pair, 0), self.const(0), ty='%bool')
            bits = self.op('BitwiseOr', bits, self.op('Select', low, self.const(1), self.const(0)))
            inf, quiet, normal = 0x7ff00000, 0x7ff80000, 0x100000
        else:
            bits = self.op('Bitcast', x)
            inf, quiet, normal = 0x7f800000, 0x7fc00000, 0x800000
        sign = self.op('SLessThan', bits, self.const(0), ty='%bool')
        mag = self.op('BitwiseAnd', bits, self.const(0x7fffffff))
        result = self.const(2)
        for limit, negative, positive in ((quiet, 1, 1), (inf + 1, 4, 512),
                                          (inf, 8, 256), (normal, 16, 128), (1, 32, 64)):
            category = self.op('Select', sign, self.const(negative), self.const(positive))
            below = self.op('ULessThan', mag, self.const(limit), ty='%bool')
            result = self.op('Select', below, category, result)
        return self.op('INotEqual', self.op('BitwiseAnd', result, mask), self.const(0), ty='%bool')

    def call(self, v):
        name = llvm.GetValueName(llvm.GetCalledValue(v)).decode()
        if name in ('llvm.lifetime.start.p5', 'llvm.lifetime.end.p5', 'llvm.assume'):
            return
        if name == '__ockl_grid_sync' and all(
                inst == v for block in self.cfg.instructions.values() for inst in block):
            # A bare grid rendezvous cannot communicate anything.
            return
        if name in ('llvm.amdgcn.s.sleep', 'llvm.trap'):
            return
        if name in ('llvm.readsteadycounter', 'llvm.readcyclecounter',
                    'llvm.amdgcn.s.memrealtime', 'llvm.amdgcn.s.memtime'):
            # A logical clock per invocation. Keep the carry across reads,
            # including when the counter is in a nested delay loop.
            if not self.counter:
                self.counter = True
                self.declarations.extend(['%ticksPtr = OpTypePointer Function %wide',
                                          '%zeroTicks = OpConstantNull %wide'])
            old = self.op('Load', '%ticks', 'Volatile', ty='%wide')
            step = self.pair(self.const(100000), self.const(0))
            ticks = self.wide('IAdd', old, step)
            self.body.append(f'OpStore %ticks {ticks} Volatile')
            return ticks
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
        if name in ('aurora_any', 'aurora_all', 'aurora_ballot', 'llvm.amdgcn.ballot.i32',
                    'llvm.amdgcn.ballot.i64'):
            predicate = self.value(args[0])
            if 'ballot' in name:
                self.subgroup_ops |= 0x09  # BASIC | BALLOT, up to 64 lanes.
                mask = self.op('GroupNonUniformBallot', self.const(3), predicate, ty='%mask')
                if kind(v) == 'i32':
                    return self.extract(mask, 0)
                return self.pair(self.extract(mask, 0), self.extract(mask, 1))
            self.subgroup_ops |= 0x03  # BASIC | VOTE.
            op = 'GroupNonUniformAny' if name == 'aurora_any' else 'GroupNonUniformAll'
            return self.op('Select', self.op(op, self.const(3), predicate, ty='%bool'),
                           self.const(1), self.const(0))
        if name in ('__ockl_wfany_i32', '__ockl_wfall_i32'):
            self.subgroup_ops |= 0x03
            pred = self.op('INotEqual', self.value(args[0]), self.const(0), ty='%bool')
            op = 'GroupNonUniformAny' if 'any' in name else 'GroupNonUniformAll'
            result = self.op(op, self.const(3), pred, ty='%bool')
            return result if kind(v) == 'i1' else self.op('Select', result, self.const(1), self.const(0))
        if name == 'llvm.amdgcn.mbcnt.lo':
            self.subgroup_ops |= 0x11
            mask, initial = map(self.value, args)
            lane = self.op('Load', '%laneId')
            # gfx1151 uses 32-lane waves and mbcnt.lo counts preceding lanes.
            lower = self.op('ISub', self.op('ShiftLeftLogical', self.const(1), lane), self.const(1))
            return self.op('IAdd', initial, self.op('BitCount', self.op('BitwiseAnd', lower, mask)))
        if name.startswith('llvm.amdgcn.readfirstlane'):
            self.subgroup_ops |= 0x09
            return self.op('GroupNonUniformBroadcastFirst', self.const(3), self.value(args[0]),
                           ty=TYPES[kind(v)])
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
        if re.fullmatch(r'__ocml_cvtrt[nzp]_(f16_f32|f32_f64)', name):
            return self.directed_narrow(self.value(args[0]), name[12], name.endswith('_f64'))
        if re.fullmatch(r'__ocml_cvtrt[nzp]_f(32|64)_[su]64', name):
            return self.directed_wide(name, self.value(args[0]), TYPES[kind(v)])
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
        if name in ('llvm.ctpop.i64', 'llvm.ctlz.i64', 'llvm.cttz.i64', 'llvm.bitreverse.i64'):
            value = self.value(args[0])
            lo, hi = (self.extract(value, i) for i in (0, 1))
            if name == 'llvm.bitreverse.i64':
                return self.pair(self.op('BitReverse', hi), self.op('BitReverse', lo))
            if name == 'llvm.ctpop.i64':
                count = self.op('IAdd', self.op('BitCount', lo), self.op('BitCount', hi))
            else:
                if name == 'llvm.cttz.i64':
                    hi, lo = self.op('BitReverse', lo), self.op('BitReverse', hi)
                empty = self.op('IEqual', hi, self.const(0), ty='%bool')
                msb = self.op('ExtInst', '%glsl', 'FindUMsb', self.op('Select', empty, lo, hi))
                count = self.op('ISub', self.op('Select', empty, self.const(63), self.const(31)), msb)
            return self.pair(count, self.const(0))
        if name in ('llvm.ctlz.i32', 'llvm.cttz.i32'):
            bits = self.value(args[0])
            if name == 'llvm.cttz.i32':
                bits = self.op('BitReverse', bits)
            msb = self.op('ExtInst', '%glsl', 'FindUMsb', bits)
            return self.op('ISub', self.const(31), msb)
        if name in ('llvm.ctpop.i32', 'llvm.bitreverse.i32'):
            return self.op('BitCount' if name == 'llvm.ctpop.i32' else 'BitReverse',
                           self.value(args[0]))
        if name == 'llvm.copysign.f64':
            x, y = (self.op('Bitcast', self.value(a), ty='%wide') for a in args)
            hi = self.op('BitFieldInsert', self.extract(x, 1),
                         self.op('ShiftRightLogical', self.extract(y, 1), self.const(31)),
                         self.const(31), self.const(1))
            return self.op('Bitcast', self.pair(self.extract(x, 0), hi), ty='%d')
        if name in ('llvm.round.f64', 'llvm.round.f16'):
            return self.round_away(self.value(args[0]), TYPES[kind(v)])
        if name == 'llvm.is.fpclass.f64':
            return self.fpclass(*map(self.value, args), double=True)
        if name in ('__ocml_fmod_f64', '__ocml_fmod_f16'):
            return self.op('FRem', *map(self.value, args), ty=TYPES[kind(v)])
        if name.endswith(('_f64', '.f64', '_f16', '.f16')) or name == 'llvm.ldexp.f64.i32':
            base = name.replace('f64', 'f32').replace('f16', 'f32')
            op = EXT_INST.get(base)
            ty = TYPES[kind(v)]
            if base in ('__ocml_add_rte_f32', '__ocml_sub_rte_f32', '__ocml_mul_rte_f32',
                        '__ocml_div_rte_f32'):
                result = self.op('F' + base.split('_')[3].capitalize(), *map(self.value, args), ty=ty)
                self.decorations.append(f'OpDecorate {result} NoContraction')
                return result
            if op in ('FAbs', 'Fma', 'Sqrt', 'InverseSqrt', 'NMin', 'NMax', 'Floor', 'Ceil',
                      'Trunc', 'RoundEven', 'Ldexp'):
                return self.op('ExtInst', '%glsl', op, *map(self.value, args), ty=ty)
            # GLSL.std.450 restricts transcendental operations to 16/32 bits.
            # Widen the result after the FP32 approximation.
            if op:
                vals = [self.op('FConvert', self.value(a), ty='%f') for a in args]
                return self.op('FConvert', self.op('ExtInst', '%glsl', op, *vals, ty='%f'), ty=ty)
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
        self.needs_double |= ty == 'double' or any(kind(x) == 'double' for x in args)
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
            cond = self.value(args[0])
            if cond in ('%true', '%false'):
                return self.value(args[1 if cond == '%true' else 2])
            a, b = map(self.value, args[1:])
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
        if opcode == 42 and kind(args[0]) == 'ptr' and llvm.GetICmpPredicate(v) in (32, 33):
            # The runtime binds a valid allocation for every buffer argument.
            nulls = [bool(llvm.IsAConstantPointerNull(x)) for x in args]
            if any(nulls) and all(n or isinstance(self.value(x), Address)
                                  for n, x in zip(nulls, args)):
                equal = nulls[0] == nulls[1]
                return '%true' if equal == (llvm.GetICmpPredicate(v) == 32) else '%false'
        values = [self.value(x) for x in args]
        if ty == 'i1' and opcode in (23, 24, 25):
            return self.op({23: 'LogicalAnd', 24: 'LogicalOr', 25: 'LogicalNotEqual'}[opcode],
                           *values, ty='%bool')
        if opcode in BINARY and ty == 'bfloat':
            floats = [self.op('Bitcast', self.op('ShiftLeftLogical', x, self.const(16)), ty='%f')
                      for x in values]
            return self.narrow_bfloat(self.op(BINARY[opcode], *floats, ty='%f'))
        if opcode in BINARY and ty in ('i8', 'i16'):
            if opcode in (15, 18, 22):
                values = [self.cast_int(32, ty, 'i32', x) for x in values]
            return self.cast_int(30, 'i32', ty, self.op(BINARY[opcode], *values))
        if opcode in BINARY and ty in ('i32', 'i64', 'float', 'half', 'double'):
            if ty == 'i64':
                return self.wide(BINARY[opcode], *values)
            return self.op(BINARY[opcode], *values, ty=TYPES[ty])
        if opcode in (30, 31, 32) and kind(args[0]) in TYPES:
            return self.cast_int(opcode, kind(args[0]), ty, values[0])
        if opcode == 42 and kind(args[0]) == 'ptr':
            a, b = values
            if isinstance(a, Address) and isinstance(b, Address) and a.base == b.base:
                cmp = ('IEqual', 'INotEqual', 'UGreaterThan', 'UGreaterThanEqual',
                       'ULessThan', 'ULessThanEqual')[llvm.GetICmpPredicate(v) - 32]
                return self.op(cmp, a.offset, b.offset, ty='%bool')
        if opcode == 42 and kind(args[0]) in ('i8', 'i16', 'i32', 'i64'):
            cmp = ('IEqual', 'INotEqual', 'UGreaterThan', 'UGreaterThanEqual',
                   'ULessThan', 'ULessThanEqual', 'SGreaterThan', 'SGreaterThanEqual',
                   'SLessThan', 'SLessThanEqual')[llvm.GetICmpPredicate(v) - 32]
            if kind(args[0]) == 'i64':
                return self.wide_compare(cmp, *values)
            if cmp.startswith('S') and kind(args[0]) in ('i8', 'i16'):
                values = [self.cast_int(32, kind(args[0]), 'i32', x) for x in values]
            return self.op(cmp, *values, ty='%bool')
        if opcode == 43 and kind(args[0]) in ('float', 'half', 'double'):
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
            return self.narrow_bfloat(values[0])
        if opcode == 38 and ty == 'float' and kind(args[0]) == 'bfloat':
            return self.op('Bitcast', self.op('ShiftLeftLogical', values[0], self.const(16)), ty='%f')
        if opcode == 37 and ty == 'half' and kind(args[0]) == 'float':
            return self.narrow_half(values[0])
        if opcode == 38 and ty == 'float' and kind(args[0]) == 'half':
            return self.op('FConvert', values[0], ty='%f')
        if opcode in (37, 38) and 'double' in (kind(args[0]), ty):
            return self.op('FConvert', values[0], ty=TYPES[ty])
        if opcode in (35, 36) and kind(args[0]) == 'i64':
            self.needs_int64 = True
            bits = self.op('Bitcast', values[0], ty='%ulong' if opcode == 35 else '%long')
            return self.op('ConvertSToF' if opcode == 36 else 'ConvertUToF', bits, ty=TYPES[ty])
        if opcode in (33, 34) and ty == 'i64':
            self.needs_int64 = True
            val = self.op('ConvertFToS' if opcode == 34 else 'ConvertFToU', values[0],
                          ty='%ulong' if opcode == 33 else '%long')
            return self.op('Bitcast', val, ty='%wide')
        if opcode == 41 and {ty, kind(args[0])} == {'i64', 'double'}:
            return self.op('Bitcast', values[0], ty=TYPES[ty])
        if opcode in (35, 36) and kind(args[0]) in ('i1', 'i8', 'i16') and ty in ('float', 'half', 'double'):
            a = self.cast_int(32 if opcode == 36 else 31, kind(args[0]), 'i32', values[0])
            return self.op('ConvertSToF' if opcode == 36 else 'ConvertUToF', a, ty=TYPES[ty])
        if opcode in (33, 34) and ty in ('i8', 'i16') and kind(args[0]) in ('float', 'half', 'double'):
            a = self.op('ConvertFToS' if opcode == 34 else 'ConvertFToU', values[0])
            return self.cast_int(30, 'i32', ty, a)
        if opcode in (33, 34, 35, 36, 41, 66) and {kind(args[0]), ty} <= {'float', 'half', 'double', 'i32'}:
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
            elif arg.packed_size == 8 and kind(param) in ('i64', 'double'):
                self.needs_double |= kind(param) == 'double'
                bits = self.pair(word, self.push_word(slot + 1))
                self.values[param] = self.op('Bitcast', bits, ty='%d') if kind(param) == 'double' else bits
            elif kind(param) == 'i1':
                self.values[param] = self.op('INotEqual', word, self.const(0), ty='%bool')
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
                if llvm.GetInstructionOpcode(llvm.GetBasicBlockTerminator(b)) == 7:
                    self.body.append('OpUnreachable')
                    if not guarded:
                        return None
                    self.label(merge)
                    target, self.incoming = skipped, incoming
                    pending.remove(b)
                    continue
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
        # Workgroup variables must have one storage type for their entire
        # lifetime, including initialization before the first atomic access.
        for block in self.cfg.instructions.values():
            for v in block:
                opcode = llvm.GetInstructionOpcode(v)
                if opcode not in (27, 28, 56, 57) or (opcode in (27, 28) and not llvm.GetOrdering(v)):
                    continue
                access = operands(v)
                item = v if opcode == 27 else access[0 if opcode == 28 else 1]
                if kind(item) not in ('i64', 'double'):
                    continue
                todo = [access[1 if opcode == 28 else 0]]
                seen = set()
                while todo:
                    base = todo.pop()
                    if base in seen:
                        continue
                    seen.add(base)
                    if llvm.IsAGlobalVariable(base):
                        self.wide_globals.add(base)
                    elif llvm.IsAInstruction(base) or llvm.IsAConstantExpr(base):
                        todo.extend(x for x in operands(base) if kind(x) == 'ptr')
        self.incoming = {}
        self.label(self.fresh())
        self.arguments(fn, args)
        if self.region(None) is not None:
            self.body.append('OpReturn')

        if self.counter:
            self.body.insert(1, '%ticks = OpVariable %ticksPtr Function %zeroTicks')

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
        if self.needs_double:
            subgroup += 'OpCapability Float64\n'
            declarations[:0] = ['%d = OpTypeFloat 64', '%undef_d = OpUndef %d']
        if self.atomics64:
            subgroup += 'OpCapability Int64Atomics\n'
            declarations[:0] = [
                '%wg64 = OpTypePointer Workgroup %ulong',
                '%words64 = OpTypeRuntimeArray %ulong',
                '%block64 = OpTypeStruct %words64',
                '%ssbo64 = OpTypePointer StorageBuffer %block64',
                '%ptr64 = OpTypePointer StorageBuffer %ulong',
            ]
            decorations.extend(['OpDecorate %words64 ArrayStride 8',
                                'OpMemberDecorate %block64 0 Offset 0', 'OpDecorate %block64 Block'])
        if self.needs_int64:
            subgroup += 'OpCapability Int64\n'
            declarations[:0] = ['%ulong = OpTypeInt 64 0', '%long = OpTypeInt 64 1']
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


LAUNCH_TYPES = ['dim3', 'dim3', 'size_t', 'hipStream_t']


def launch_wrapper(cursor, name, args, words, info, header, specialization):
    # Register the actual public function, including overloads and explicit
    # specializations. An address of a forwarding helper is a different key.
    tag = re.sub(r'\W', '_', cursor.mangled_name)
    code = 'hip_spv_code_' + tag
    member = cursor.kind == ci.CursorKind.CXX_METHOD
    internal = cursor.storage_class == ci.StorageClass.STATIC or member
    inline = header or specialization or internal or cursor.is_function_inlined()
    linkage = ('static ' if internal and not specialization else '') + ('inline ' if inline else '')
    prefix = 'template<> ' if specialization else ''
    array = 'inline static' if member else ('inline' if inline and not internal else 'static')
    data = '\n'.join('    ' + ', '.join(f'0x{w:08x}' for w in words[i:i+8]) + ','
                     for i in range(0, len(words), 8))
    params = ''.join(', ' + a.declaration for a in args)
    setup, scalars, pointers = [], [], []
    for i, arg in enumerate(args):
        if arg.unused_object:
            setup.append(f'    (void){arg.name};')
        elif arg.pointer:
            pointers.append(f'const_cast<const void*>(static_cast<const volatile void*>({arg.name}))')
        elif arg.packed_size:
            buf = f'hip_spv_arg_{i}'
            setup.extend([
                f'    static_assert(sizeof({arg.name}) == {arg.packed_size}, "HIP layout mismatch");',
                f'    uint32_t {buf}[{arg.words}] = {{}};',
                f'    std::memcpy({buf}, &{arg.name}, sizeof({arg.name}));',
            ])
            scalars.extend(f'{buf}[{j}]' for j in range(arg.words))
        else:
            scalars.append(f'aurora::bits({arg.name})')
    if info.max_threads:
        setup.append(f'    if (!aurora::fitsLaunchBounds(hipvk_block, {info.max_threads}u))\n'
                     '        return aurora::recordError(hipErrorInvalidConfiguration);')
    shared, static_bytes = 'hipvk_shared', str(info.static_bytes)
    if info.static_bytes and not info.dynamic:
        # HIP permits a caller to reserve extra shared memory even if the
        # shader only uses static arrays. Charge it against the same limit
        # without passing a nonexistent dynamic specialization constant.
        setup.append(f'    if (hipvk_shared > SIZE_MAX - {info.static_bytes})\n'
                     '        return aurora::recordError(hipErrorInvalidConfiguration);')
        shared = '0'
        static_bytes += ' + hipvk_shared'
    dynamic, half = str(info.dynamic).lower(), str(info.needs_half).lower()
    # A single-declaration extern "C" preceding the original kernel must
    # still apply to the function, never to its shader data.
    declaration = ''
    if not member and not specialization:
        declaration = f"{linkage}hipError_t {name}({', '.join(LAUNCH_TYPES)}{params});\n"
    host = f"""{declaration}{array} constexpr uint32_t {code}[] = {{
{data}
}};
{prefix}{linkage}hipError_t {name}(dim3 hipvk_grid, dim3 hipvk_block,
    size_t hipvk_shared, hipStream_t hipvk_stream{params}) {{
{chr(10).join(setup)}
    return aurora::launch(hipvk_grid, hipvk_block, {shared}, hipvk_stream,
        {code}, sizeof({code}), {{{', '.join(pointers)}}}, {{{', '.join(scalars)}}},
        {static_bytes}, {dynamic}, true, {info.half_mask}u, {half},
        {info.subgroup_ops}u, {info.min_warp_size}u, {info.vec2_mask}u, {info.vec4_mask}u);
}}"""
    if any(a.unused_object or a.packed_size not in (0, 1, 2, 4, 8) for a in args):
        return host
    layout = ''.join('p' if a.pointer else {0:'s', 1:'b', 2:'w', 4:'s', 8:'q'}[a.packed_size]
                     for a in args) or '-'
    types = ', '.join(LAUNCH_TYPES + [a.type_name for a in args])
    return host + f"""
{array} aurora::KernelRegistration hip_spv_registration_{tag}{{
    reinterpret_cast<const void*>(static_cast<hipError_t (*)({types})>(&{name})),
    {{{code}, sizeof({code}), "{layout}", {info.static_bytes}, {dynamic}, {half},
      {info.max_threads}u, {info.half_mask}u, {info.subgroup_ops}u, {info.min_warp_size}u,
      {info.vec2_mask}u, {info.vec4_mask}u, "{name}"}}}};"""


def wrapper(module, cursor, name, header=False, specialization=False, *, emit_kernel=launch_wrapper):
    if not cursor.is_definition() and not specialization:
        types = LAUNCH_TYPES + [a.type.spelling for a in cursor.get_arguments()]
        linkage = 'static ' if cursor.storage_class == ci.StorageClass.STATIC else ''
        return f"{linkage}hipError_t {name}({', '.join(types)});"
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
                       ci.TypeKind.SHORT, ci.TypeKind.USHORT, ci.TypeKind.CHAR_S,
                       ci.TypeKind.CHAR_U, ci.TypeKind.BOOL, ci.TypeKind.DOUBLE, ci.TypeKind.ENUM):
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
                              type_name=spelling, half_buffer=half, unused_object=unused))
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
    return emit_kernel(cursor, name, args, shader.compile(), info, header, specialization)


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


def template_wrappers(module, template, instances):
    # Keep the original name for deduction and explicit template arguments.
    # Each specialization owns a uniquely named shader and registration.
    name = template.spelling
    params, args, param_types = [], LAUNCH_TYPES.copy(), []
    for c in template.get_children():
        if c.kind in (ci.CursorKind.TEMPLATE_TYPE_PARAMETER, ci.CursorKind.TEMPLATE_NON_TYPE_PARAMETER):
            params.append(' '.join(t.spelling for t in c.get_tokens()))
            param_types.append(c.type)
        elif c.kind == ci.CursorKind.PARM_DECL:
            args.append(c.type.spelling)
    linkage = 'static ' if template.storage_class == ci.StorageClass.STATIC else ''
    yield f"template<{', '.join(params)}> {linkage}hipError_t {name}({', '.join(args)});"
    for fn in instances:
        # The indexer also visits references in uninstantiated host templates.
        # Clang emits no kernel for them and the primary declaration suffices.
        if not fn.is_definition() and not llvm.GetNamedFunction(module, fn.mangled_name.encode()):
            continue
        types = []
        for j in range(fn.get_num_template_arguments()):
            kind = fn.get_template_argument_kind(j)
            if kind == ci.TemplateArgumentKind.TYPE:
                types.append(fn.get_template_argument_type(j).spelling)
            elif kind == ci.TemplateArgumentKind.INTEGRAL:
                value = str(fn.get_template_argument_value(j))
                if param_types[j].get_canonical().kind == ci.TypeKind.BOOL:
                    value = 'false' if value == '0' else 'true'
                elif param_types[j].get_canonical().kind == ci.TypeKind.ENUM:
                    value = f'static_cast<{param_types[j].spelling}>({value})'
                types.append(value)
            else:
                raise ValueError(f'unsupported template argument for {name}')
        specialization = f"{name}<{', '.join(types)}>"
        yield wrapper(module, fn, specialization, specialization=True)


def launch_pointer_types(host):
    # A callback launched through a typed function pointer needs the same
    # prefix as the wrapper. Keep matching constructor and alias declarations
    # consistent with the launched field, including variadic parameter packs.
    masked = hipvk.mask_source(host)
    launches = set(re.findall(r'\b(\w+)\s*<<<', masked))
    pointers = list(re.finditer(
        r'\bvoid\s*\(\s*\*\s*(\w*)\s*\)\s*\(([^()]*)\)', masked))
    signatures = {m[2].strip() for m in pointers if m[1] in launches}
    for m in reversed(pointers):
        explicit = re.search(r'\bhipOccupancyMax\w+\s*<\s*$', masked[:m.start()])
        if not explicit and m[2].strip() not in signatures:
            continue
        params = ', '.join(LAUNCH_TYPES)
        if m[2].strip() not in ('', 'void'):
            params += ', ' + host[m.start(2):m.end(2)]
        host = host[:m.start()] + f'hipError_t (*{m[1]})({params})' + host[m.end():]
    return host


def host_file(tu, path, module, header=False):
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
    templates = []
    for c in declarations:
        attrs = {child.kind for child in c.get_children()}
        if ci.CursorKind.CUDAGLOBAL_ATTR in attrs:
            if c.kind == ci.CursorKind.FUNCTION_TEMPLATE:
                templates.append(c)
                continue
            replacement = wrapper(module, c, c.spelling, header)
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
    host = launch_pointer_types(''.join(parts))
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
unsigned aurora_shuffle(unsigned, __attribute__((maybe_undef)) unsigned, unsigned, unsigned);
template<class T>
__device__ __forceinline__ T aurora_shuffle_value(unsigned op, __attribute__((maybe_undef)) T x, unsigned lane,
                                                  unsigned width = warpSize) {
    if constexpr (sizeof(T) == 2) {
        unsigned short bits = __builtin_bit_cast(unsigned short, x);
        bits = aurora_shuffle(op, bits, lane, width);
        return __builtin_bit_cast(T, bits);
    } else if constexpr (sizeof(T) == 8) {
        using U = unsigned long long;
        U bits = __builtin_bit_cast(U, x);
        U lo = aurora_shuffle(op, unsigned(bits), lane, width);
        U hi = aurora_shuffle(op, unsigned(bits >> 32), lane, width);
        return __builtin_bit_cast(T, (hi << 32) | lo);
    } else {
        static_assert(sizeof(T) == 4, "expected a 32- or 64-bit shuffle value");
        unsigned y = aurora_shuffle(op, __builtin_bit_cast(unsigned, x), lane, width);
        return __builtin_bit_cast(T, y);
    }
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
// The AMD inline functions normalize masks for the device compilation
// target (wave32), which need not match the Vulkan subgroup at dispatch.
using aurora_mask = unsigned long long;
__device__ __forceinline__ int aurora_all_sync(aurora_mask mask, bool test) {
    return (aurora_ballot(test) & mask) == (aurora_ballot(true) & mask);
}
template<class T>
__device__ __forceinline__ aurora_mask aurora_match(aurora_mask mask, T x) {
    // All lanes perform the same shuffles. Only consume a result for a
    // source that actually participated, even for divergent masks.
    mask &= aurora_ballot(true);
    aurora_mask result = 0;
    for (unsigned i = 0; i < aurora_wave_size(); ++i) {
        T y = aurora_shuffle_value(0, x, i);
        if (x == y) result |= 1ull << i;
    }
    return mask & result;
}
template<class T>
__device__ __forceinline__ aurora_mask aurora_match_all(aurora_mask mask, T x, int* pred) {
    aurora_mask result = aurora_match(mask, x);
    *pred = result == (mask & aurora_ballot(true));
    return *pred ? result : 0;
}
#define __match_any_sync(m,x) aurora_match(m,x)
#define __match_all_sync(m,x,p) aurora_match_all(m,x,p)
#define __ballot_sync(m,x) (aurora_ballot(bool(x)) & (m))
#define __any_sync(m,x) int(__ballot_sync(m,x) != 0)
#define __all_sync(m,x) aurora_all_sync(m,bool(x))
// Masks may be sparse and disjoint within a single subgroup. Walk sources
// in uniform order and accumulate only the lanes named by each caller.
template<unsigned Op, class T>
__device__ __forceinline__ T aurora_reduce(aurora_mask mask, T x) {
    mask &= aurora_ballot(true);
    T result = x;
    bool first = true;
    for (unsigned i = 0; i < aurora_wave_size(); ++i) {
        T y = aurora_shuffle_value(0, x, i);
        if (!(mask & (1ull << i))) continue;
        if (first) result = y;
        else if constexpr (Op == 0) result = result + y;
        else if constexpr (Op == 1) result = result < y ? result : y;
        else if constexpr (Op == 2) result = result > y ? result : y;
        else if constexpr (Op == 3) result = result & y;
        else if constexpr (Op == 4) result = result | y;
        else result = result ^ y;
        first = false;
    }
    return result;
}
#define AURORA_REDUCE(name, op) \
    template<class M, class T> __device__ __forceinline__ T name(M mask, T x) { \
        return aurora_reduce<op>(mask, x); \
    }
AURORA_REDUCE(aurora_reduce_add, 0)
AURORA_REDUCE(aurora_reduce_min, 1)
AURORA_REDUCE(aurora_reduce_max, 2)
AURORA_REDUCE(aurora_reduce_and, 3)
AURORA_REDUCE(aurora_reduce_or, 4)
AURORA_REDUCE(aurora_reduce_xor, 5)
#undef AURORA_REDUCE
#define __reduce_add_sync aurora_reduce_add
#define __reduce_min_sync aurora_reduce_min
#define __reduce_max_sync aurora_reduce_max
#define __reduce_and_sync aurora_reduce_and
#define __reduce_or_sync aurora_reduce_or
#define __reduce_xor_sync aurora_reduce_xor
// The invocation and its source must be active and named by the HIP mask.
// The mask imposes no additional lane remapping on a Vulkan shuffle.
#define __shfl_sync(mask, ...) ((void)(mask), __shfl(__VA_ARGS__))
#define __shfl_xor_sync(mask, ...) ((void)(mask), __shfl_xor(__VA_ARGS__))
#define __shfl_up_sync(mask, ...) ((void)(mask), __shfl_up(__VA_ARGS__))
#define __shfl_down_sync(mask, ...) ((void)(mask), __shfl_down(__VA_ARGS__))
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
            # A quoted "../sibling/header" still needs the including
            # directory in the mirror, even when it contains no headers.
            (header_dir / path.parent.relative_to('/')).mkdir(parents=True)
            for header, translate_header in files.items():
                dest = header_dir / Path(os.path.abspath(header)).relative_to('/')
                if dest.exists():
                    continue
                dest.parent.mkdir(parents=True, exist_ok=True)
                if translate_header:
                    dest.write_text(host_file(tu, header, module, header=True))
                else:
                    dest.symlink_to(header.resolve())
    return ('#define __device__\n#define __host__\n#include <hip/hip_runtime.h>\n'
            '#ifndef HIP_KERNEL_NAME\n#define HIP_KERNEL_NAME(...) __VA_ARGS__\n#endif\n'
            + host_file(tu, path, module))


def translate(path, clang_args=(), header_dir=None, *, emit_module=host_code):
    flags = ['-x', 'hip', '-std=c++17', '--cuda-device-only', '--offload-arch=gfx1151',
             '--rocm-path=/opt/rocm', '-nogpulib', '-fno-builtin-printf', '-O2']
    with tempfile.TemporaryDirectory() as tmp:
        shim = Path(tmp) / 'device.h'
        header = DEVICE_HEADER
        # Clang also type-checks the host half against ROCm's headers.
        source = path.read_bytes()
        # Clang pre-includes HIP before the source gets to set these switches.
        for feature in ('HIP_ENABLE_EXTRA_WARP_SYNC_TYPES', 'HIP_ENABLE_WARP_SYNC_BUILTINS'):
            if re.search(rb'^\s*#\s*define\s+' + feature.encode() + rb'\b', source, re.M):
                flags.append('-D' + feature + '=')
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
        # These two portable headers implement collectives with operations
        # the Vulkan backend can lower. Keep ROCm's other device definitions.
        overrides = Path(tmp) / 'overrides'
        sdk = Path(__file__).resolve().parent.parent / 'include'
        for name in ('hip/hip_cooperative_groups.h', 'hip/cooperative_groups/hip_reduce.h',
                     'hip/device_functions.h'):
            if (sdk / name).is_file():
                dest = overrides / name
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.symlink_to(sdk / name)
        flags.extend(['-I', str(overrides), '-I', str(headers), '-include', str(shim), *clang_args])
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
        return emit_module(tu, path, module, header_dir)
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
