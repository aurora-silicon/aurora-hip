#!/usr/bin/env python3
"""Compile HIP device code to Vulkan compute shaders and Aurora host C++.

Requires matching Clang 23, opt, Python clang.cindex and libLLVM, Aurora headers
and SPIRV-Tools. Run hip_clang_spv.py input.hip output.cpp, then build the
output as C++17 with Aurora's include path and runtime.

Handles reducible control flow, inlined C++ helpers, workgroup memory,
subgroup votes and shuffles, and integer and floating-point atomics. See docs/clang-spv.md for limits.
"""

import argparse
import hashlib
import json
import math
import ctypes as ct
import os
import platform
import re
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field, replace
from graphlib import CycleError, TopologicalSorter
from pathlib import Path
import struct
import subprocess
import sys
import tempfile

import clang.cindex as ci

sys.dont_write_bytecode = True
import hipvk  # Reuse the host launch syntax, registration and runtime ABI only.


SDK = Path(__file__).resolve().parents[1] / 'include'
USE_ROCM = os.environ.get('AURORA_HIP_USE_ROCM_HEADERS') == '1'
ROCM = Path(os.environ.get('ROCM_PATH', '/opt/rocm')) if USE_ROCM else None
# The native loader resolves each architecture's library directory. Bindings
# normally request libclang.so, but some LLVM packages only ship the soname.
if not ci.Config.loaded and not ci.Config.library_file and not ci.Config.library_path:
    try:
        ct.CDLL('libclang.so')
    except OSError:
        from ctypes.util import find_library
        clang_lib = find_library('clang-23') or find_library('clang')
        if clang_lib:
            ci.Config.set_library_file(clang_lib)

# Use the LLVM C API to walk optimized bitcode. In particular, source type
# spellings are insufficient to compute GEP strides and nested record padding.
try:
    llvm = ct.CDLL('libLLVM-23.so')
except OSError:
    llvm = ct.CDLL('libLLVM.so')
P, U, S, Q = ct.c_void_p, ct.c_uint, ct.c_char_p, ct.c_ulonglong


def bind(result, args, names):
    for name in names.split():
        fn = getattr(llvm, 'LLVM' + name)
        fn.restype, fn.argtypes = result, args
        setattr(llvm, name, fn)


bind(U, [P], 'GetFunctionCallConv CountStructElementTypes GetArrayLength GetNumIndices')
bind(P, [P], '''ConstNull GetUndef GetNextUse GetUser IsACallInst GetBasicBlockParent
    GetInstructionParent GetReturnType PrintModuleToString PrintTypeToString''')
bind(U, [P, P], 'ABIAlignmentOfType')
bind(P, [], 'ContextCreate')
bind(None, [P], 'ContextDispose DisposeMemoryBuffer DisposeModule DisposeMessage')
bind(P, [S, ct.c_size_t, S], 'CreateMemoryBufferWithMemoryRangeCopy')
bind(U, [P, P, ct.POINTER(P)], 'ParseBitcodeInContext2')
bind(P, [P, S], 'GetNamedFunction')
bind(P, [P, U, S, U], 'GetStringAttributeAtIndex')
bind(P, [P, ct.POINTER(U)], 'GetStringAttributeValue')
bind(P, [P, ct.POINTER(ct.c_size_t)], 'GetRawDataValues')
bind(P, [P], '''GetInitializer IsAConstantDataSequential IsAConstantAggregateZero GetFirstUse
    GetFirstFunction GetNextFunction GetFirstGlobal GetNextGlobal IsAInlineAsm IsAConstantVector''')
bind(P, [P, S], 'GetNamedGlobal')
bind(P, [P, ct.POINTER(ct.c_size_t)], 'GetInlineAsmAsmString')
bind(U, [P], 'IsGlobalConstant IsDeclaration GetNumMaskElements GetFastMathFlags CanValueUseFastMathFlags')
bind(ct.c_int, [P, U], 'GetMaskValue')
bind(P, [P], '''GetModuleDataLayout GetModuleContext Int64TypeInContext TypeOf GetElementType
    GetGEPSourceElementType GetAllocatedType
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
bind(ct.c_longlong, [P], 'ConstIntGetSExtValue')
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
    return type_kind(llvm.TypeOf(v))


def type_kind(ty):
    k = llvm.GetTypeKind(ty)
    if k == 13:
        element = llvm.GetElementType(ty)
        if llvm.GetTypeKind(element) == 1 and llvm.GetVectorSize(ty) == 2:
            return 'packed'
        if llvm.GetTypeKind(element) == 8:
            if (llvm.GetVectorSize(ty), llvm.GetIntTypeWidth(element)) in ((4, 8), (2, 16)):
                return 'packed'
        if scalar_kind(element) in TYPES:
            return 'vector'
    return scalar_kind(ty)


def scalar_kind(ty):
    k = llvm.GetTypeKind(ty)
    if k == 8:
        return f'i{llvm.GetIntTypeWidth(ty)}'
    return {0: 'void', 1: 'half', 2: 'float', 3: 'double', 12: 'ptr', 18: 'bfloat'}.get(k, 'unsupported')


@dataclass(frozen=True)
class Address:
    space: str
    base: str
    # Physical addresses carry the full 64-bit byte address in offset.
    # Logical allocations use a variable ID and a 32-bit byte offset.
    offset: str
    # A lane's stack and the immutable launch packet cannot communicate
    # between invocations. This describes the address, never a pointer
    # fetched from it. GEP/advance preserve it, rebuild drops it at merges.
    private: bool = False


@dataclass(frozen=True)
class Choice:
    """A pointer whose allocation is only known at run time.

    Vulkan's logical pointers cannot select between descriptors or storage
    classes. Carry an index into the possible allocations with the byte
    offset, and branch on it at each access.
    """
    bases: tuple
    tag: str
    offset: str


class Vector(tuple):
    """One SPIR-V scalar per LLVM vector element."""

    # A direct copy or bitcast can reuse the original words. Any lane
    # change or control-flow merge constructs a fresh Vector without them.
    words = None


class Words(tuple):
    """Little-endian 32-bit words of an integer wider than 64 bits."""


NULL = 'Null', '%null'
PHYSICAL = 'PhysicalStorageBuffer', ''
MAX_PUSH_BYTES = 128


def wg_shared_limit():
    raw = os.environ.get('AURORA_HIP_WG_SHARED_LIMIT')
    if raw:
        return max(0, int(raw, 0))
    # Apple Silicon (aarch64 Borealis/Metal) has 32 KiB on-chip threadgroup SRAM;
    # desktop AMD/NVIDIA GPUs have >= 48-64 KiB.
    return 32768 if platform.machine().lower() in ('aarch64', 'arm64') else 65536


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
# LLVM forms odd widths when merging the fields of a small record. They use
# the same zero-extended registers as the next larger ordinary integer.
TYPES.update({f'i{n}': '%u' if n <= 32 else '%wide' for n in range(2, 65)})


def int_width(k):
    return int(k[1:]) if re.fullmatch(r'i\d+', k) else 0


def wide_int(k):
    return 32 < int_width(k) <= 64


def pointer_roots(v):
    # Follow every path a pointer can take back to its allocations. The
    # order must not depend on which access is lowered first.
    roots, seen, todo = [], set(), [v]
    while todo:
        v = todo.pop()
        if v in seen:
            continue
        seen.add(v)
        inst = llvm.IsAInstruction(v)
        opcode = (llvm.GetInstructionOpcode(v) if inst else
                  llvm.GetConstOpcode(v) if llvm.IsAConstantExpr(v) else 0)
        if opcode in (29, 60, 68):
            todo.append(llvm.GetOperand(v, 0))
        elif opcode == 46:
            todo.extend([llvm.GetOperand(v, 2), llvm.GetOperand(v, 1)])
        elif opcode == 44:
            todo.extend(llvm.GetIncomingValue(v, i) for i in reversed(range(llvm.CountIncoming(v))))
        elif not llvm.IsUndef(v):
            roots.append(v)
    return roots


def scope_name(v):
    match = re.search(r' syncscope\("([^"]*)"\)', describe(v))
    return match[1].removesuffix('one-as').rstrip('-') if match else ''


def symbol_name(v):
    # Clang appends .managed to storage and .static.<hash> to an internal
    # variable that the host references.
    return llvm.GetValueName(v).decode().split('.')[0]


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
    '__ocml_sqrt_rte_f32': 'Sqrt', 'llvm.amdgcn.sqrt.f32': 'Sqrt', '__ocml_fma_rte_f32': 'Fma',
    'llvm.amdgcn.rsq.f32': 'InverseSqrt',
    'llvm.ldexp.f32.i32': 'Ldexp',
    **{f'__ocml_{op.lower()}_f32': op for op in
       ('Sinh', 'Cosh', 'Tanh', 'Asinh', 'Acosh', 'Atanh', 'Atan', 'Atan2', 'Tan')},
}


# GLSL.std.450 operations which also accept FP64 operands.
EXACT = ('FAbs', 'Fma', 'Sqrt', 'InverseSqrt', 'NMin', 'NMax', 'Floor', 'Ceil',
         'Trunc', 'RoundEven', 'Ldexp')
NATIVE_PREFIX = 'aurora_native'
# Defined out of line by ROCm's headers in terms of its host services.
DISCARDED = ('__assert_fail', '__assertfail')


class ControlFlow:
    """Find natural loops and order the acyclic regions between backedges."""

    def __init__(self, fn, stack=False):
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
                if (kind(v) not in TYPES and kind(v) not in ('ptr', 'vector') and
                        not int_width(kind(v)) and llvm.GetTypeKind(llvm.TypeOf(v)) not in (10, 11)):
                    raise ValueError('unsupported phi ' + describe(v))
                self.phis[b].append(v)
                for i in range(llvm.CountIncoming(v)):
                    self.copies[llvm.GetIncomingBlock(v, i)].append((v, llvm.GetIncomingValue(v, i)))

        if stack:
            return
        # Edge copies use their operands in the predecessor, which may
        # differ from both the defining block and the phi's own block.
        self.uses = {}
        for b in self.blocks:
            for v in self.instructions[b] + [llvm.GetBasicBlockTerminator(b)]:
                for arg in operands(v):
                    self.uses.setdefault(arg, set()).add(b)
            for _, arg in self.copies[b]:
                self.uses.setdefault(arg, set()).add(b)

        # Dense bitsets avoid a Python object for every block pair.
        dom = dict.fromkeys(self.blocks, (1 << len(self.blocks)) - 1)
        dom[self.blocks[0]] = 1
        changed = True
        while changed:
            changed = False
            for b in self.blocks[1:]:
                if not pred[b]:
                    raise ValueError('unreachable LLVM block')
                new = -1
                for p in pred[b]:
                    new &= dom[p]
                new |= 1 << (self.index[b] - 1)
                if dom[b] != new:
                    dom[b] = new
                    changed = True

        self.dom = dom
        self.loops = {}
        self.merged_headers = {}
        for latch in self.blocks:
            for header in self.succ[latch]:
                if dom[latch] & (1 << (self.index[header] - 1)):
                    members = self.loops.setdefault(header, {header})
                    todo = [latch]
                    while todo:
                        b = todo.pop()
                        if b not in members:
                            members.add(b)
                            todo.extend(pred[b])

        # Prevent warp deadlocks when LLVM jump-threads a divergent branch
        # across a loop header directly into an inner convergent block
        # (creating a nested loop that traps non-zero lanes while lane 0 exits
        # to the outer loop header). Merge such inner convergent headers into
        # their enclosing loop so all lanes reconverge on every iteration.
        conv_prefixes = (b'aurora_shuffle', b'aurora_ballot', b'aurora_any', b'aurora_all',
                         b'llvm.amdgcn.wave.barrier', b'llvm.amdgcn.s.barrier',
                         b'__ockl_wgred_', b'__ockl_wfany_', b'__ockl_wfall_',
                         b'llvm.amdgcn.ballot.')
        conv_blocks = set()
        for b in self.blocks:
            for v in self.instructions[b]:
                if llvm.GetInstructionOpcode(v) == 45:
                    callee = llvm.GetCalledValue(v)
                    if callee and llvm.GetValueName(callee).startswith(conv_prefixes):
                        conv_blocks.add(b)
                        break
        merged_any = True
        while merged_any:
            merged_any = False
            for h_in in list(self.loops):
                if h_in not in self.loops:
                    continue
                body_in = self.loops[h_in]
                if not (body_in & conv_blocks):
                    continue
                enclosing = [h for h, bset in self.loops.items()
                             if h != h_in and h_in in bset]
                if not enclosing:
                    continue
                h_out = min(enclosing, key=lambda h: len(self.loops[h]))
                outer_only = self.loops[h_out] - body_in
                # Also check the acyclic header prefix (blocks in h_out
                # reachable from h_out without entering h_in): an early-continue
                # jump-thread into a convergent inner header leaves the rest of
                # h_out in outer_only, making outer_only large even though the
                # skipped pre-header (`if (lane == 0) atomicAdd`) is tiny.
                # Require `prefix` to be acyclic and have no SSA definitions
                # used outside `prefix` (other than edge copies feeding h_in's
                # PHIs, whose uses live in `prefix`), because `Shader.region`
                # guards `prefix` under `target == h_out` and does not preserve
                # prefix-defined SSA values across `h_in` backedges.
                prefix = set()
                todo = [h_out]
                while todo:
                    u = todo.pop()
                    if u == h_in or u in prefix or u not in self.loops[h_out]:
                        continue
                    prefix.add(u)
                    todo.extend(self.succ[u])
                prefix_acyclic = not any(
                    self.dom[u] & (1 << (self.index[s] - 1))
                    for u in prefix for s in self.succ[u] if s in prefix)
                prefix_self_contained = not any(
                    self.uses.get(v, set()) - prefix
                    for u in prefix for v in self.phis[u] + self.instructions[u])
                if (prefix_acyclic and prefix_self_contained and
                        ((len(outer_only) <= 64 and not (outer_only & conv_blocks)) or
                         (1 < len(prefix) <= 64 and not (prefix & conv_blocks)))):
                    self.merged_headers.setdefault(h_out, set()).add(h_in)
                    self.merged_headers[h_out].update(self.merged_headers.pop(h_in, ()))
                    del self.loops[h_in]
                    merged_any = True
                    break

    def region(self, header):
        # Contract immediate children. Edges to this region's header or
        # outside it become outcomes, not dependencies in the scheduling DAG.
        members = self.loops[header] if header else set(self.blocks)
        merged = self.merged_headers.get(header, set())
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
                    if s in merged and (self.dom[b] & (1 << (self.index[s] - 1))):
                        continue  # backedge to merged inner header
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
class Symbol:
    """A device variable backed by a runtime buffer."""
    name: str
    bytes: int
    init: bytes | None  # None for a declaration defined by another object.
    managed: bool = False
    texture: bool = False

    @property
    def tag(self):
        return re.sub(r'\W', '_', self.name)


@dataclass(frozen=True)
class KernelInfo(hipvk.KernelInfo):
    symbols: tuple = ()
    null_mask: int = 0
    bda: bool = False
    arg_bytes: int = 0
    symbol_offsets: tuple = ()
    needs_double: bool = False
    atomics64: bool = False
    static_spill_bytes: int = 0
    scratch_offset: int = 0
    spill_words: tuple = ()
    spill_arg_bytes: int = 0
    spill_scratch_offset: int = 0
    spill_indirect: bool = False

    @property
    def indirect(self):
        return self.arg_bytes > MAX_PUSH_BYTES


@dataclass(frozen=True)
class Parameter(hipvk.Argument):
    type_name: str = ""
    packed_size: int = 0
    half_buffer: bool = False
    unused_object: bool = False
    offset: int = 0
    alignment: int = 1
    patches: tuple = ()

    @property
    def size(self):
        return 8 if self.pointer else self.packed_size or 4

    @property
    def words(self):
        return (self.packed_size + 3) // 4 if self.packed_size else 1


def constant_variable(cursor):
    ty = cursor.type.get_canonical()
    while ty.kind in (ci.TypeKind.CONSTANTARRAY, ci.TypeKind.INCOMPLETEARRAY):
        ty = ty.element_type
    return ty.is_const_qualified()


def device_variables(tu):
    # Namespace-scope variables by mangled name. Only these have a host
    # shadow. Function-local constants need no registration.
    if not hasattr(tu, 'aurora_device_vars'):
        result = {}
        def visit(cursor):
            for c in cursor.get_children():
                if c.kind in (ci.CursorKind.LINKAGE_SPEC, ci.CursorKind.NAMESPACE):
                    visit(c)
                elif c.kind == ci.CursorKind.VAR_DECL and device_variable(c):
                    result.setdefault(c.mangled_name, c)
        visit(tu.cursor)
        tu.aurora_device_vars = result
    return tu.aurora_device_vars


def texture_variable(cursor):
    # HIP references live in host memory. Kernels only read their handle.
    decl = cursor.type.get_canonical().get_declaration()
    return (decl.spelling == 'texture' and
            decl.semantic_parent.kind == ci.CursorKind.TRANSLATION_UNIT)


def texture_reference(cursor):
    """Default state of a module's textureReference, in its host layout."""
    decl = cursor.type.get_canonical().get_declaration()
    mode, texel, channels = decl.get_template_argument_value(2), decl.get_template_argument_type(0).get_canonical(), 1
    if texel.get_num_template_arguments() == 2:
        channels = texel.get_declaration().get_template_argument_value(1)
        texel = texel.get_template_argument_type(0).get_canonical()
    bits, kinds = 8 * texel.get_size(), ci.TypeKind
    if texel.kind in (kinds.FLOAT, kinds.HALF, kinds.FLOAT16):
        channel, driver = 2, 32 if bits == 32 else 16
    else:
        signed = texel.kind in (kinds.CHAR_S, kinds.SCHAR, kinds.SHORT, kinds.INT, kinds.LONG)
        channel, driver = int(not signed), (8 if signed else 1) + (bits > 8) + (bits > 16)
    widths = [bits if i < channels else 0 for i in range(4)]
    return struct.pack('<3i3i4ii3i3fxxxxQ2i', 0, mode, 0, 1, 1, 1, *widths, channel,
                       0, 0, 0, 0, 0, 0, 0, channels, driver)


def device_variable(cursor):
    return texture_variable(cursor) or any(a.kind in (ci.CursorKind.CUDADEVICE_ATTR, ci.CursorKind.CUDACONSTANT_ATTR)
               for a in cursor.get_children())


class NeedsPhysicalStorage(Exception):
    """A logical pointer escaped into memory or integer arithmetic."""


class Shader:
    def __init__(self, module, device_vars=None, *, bda=False, spill_dynamic=False, wg_limit=None):
        self.__dict__.pop('switch', None)
        self.bda = bda
        self.spill_dynamic = spill_dynamic
        self.wg_limit = wg_shared_limit() if wg_limit is None else wg_limit
        self.spilled_shared = {}
        self.static_spill_bytes = 0
        self.dynamic_spill_active = False
        self.uses_scratch = False
        self.scratch_offset = 0
        self.has_trampoline = False
        self.needs_private_stack = False
        self.force_spill_shared = False
        self.first_frame = 0
        self.helper_body = []
        self.stack_objects = {}
        self.stack_tables = {}
        self.sram_shared = []
        self.tagged_wg_globals = {}
        self.tagged_wg_vars = {}
        self.tagged_wg_loads = {}
        self.needs_single_thread = False
        self.narrow_atomic_globals = set()
        self.subword_written_globals = set()
        self.wg_scratch_base = None
        self.dynamic_scratch_addr = None
        self.arg_bytes = 0
        self.symbol_offsets = []
        self.physical_types = set()
        self.vector_types = {}
        self.vector_shared = {}
        self.vector_globals = {}
        self.constants64 = {}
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
        self.null_mask = 0
        self.needs_half = False
        self.needs_double = False
        self.needs_int64 = bda
        self.atomic_buffers = {}
        self.atomics64 = False
        self.wide_shared = set()
        self.wide_globals = set()
        self.counter = False
        self.wmma = None
        self.use_vmm = False
        self.vmm_sync = False
        self.device_scope = 1
        self.min_warp = 0
        self.subgroup_ops = 0
        self.native_widths = set()
        self.module = module
        self.frexp64 = False
        self.device_vars = device_vars or {}
        self.symbols = []
        self.bases = {}
        self.serial = 0

    @property
    def needs_stack(self):
        return self.has_trampoline or self.needs_private_stack

    @property
    def stack(self):
        return self.needs_stack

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

    def const64(self, n):
        n &= (1 << 64) - 1
        if n not in self.constants64:
            self.constants64[n] = f'%addr{n}'
            self.declarations.append(f'%addr{n} = OpConstant %ulong {n}')
        return self.constants64[n]

    def physical_pointer(self, address, element):
        self.physical_types.add(element)
        return self.op('ConvertUToPtr', address, ty='%physical_' + element[1:])

    def offset_type(self, address):
        if isinstance(address, Choice):
            return '%ulong' if self.bda else '%u'
        return '%ulong' if address.space == PHYSICAL[0] else '%u'

    def advance(self, address, amount):
        if not amount:
            return address
        ty = self.offset_type(address)
        delta = self.const64(amount) if ty == '%ulong' else self.const(amount)
        return replace(address, offset=self.op('IAdd', address.offset, delta, ty=ty))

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

    def mask(self, ty, value):
        # Discard bits above an odd-width integer in its register.
        width = int_width(ty)
        if width % 32 == 0 or width == 1:
            return value
        mask = self.const((1 << width % 32) - 1)
        if width < 32:
            return self.op('BitwiseAnd', value, mask)
        return self.pair(self.extract(value, 0),
                         self.op('BitwiseAnd', self.extract(value, 1), mask))

    def integer_words(self, ty, value):
        if int_width(ty) > 64:
            return list(value)
        if wide_int(ty):
            return [self.extract(value, i) for i in (0, 1)]
        if ty == 'i1':
            return [self.op('Select', value, self.const(1), self.const(0))]
        return [value]

    def integer(self, ty, words):
        width = int_width(ty)
        if width == 1:
            low = self.op('BitwiseAnd', words[0], self.const(1))
            return self.op('INotEqual', low, self.const(0), ty='%bool')
        words = list(words[:(width + 31) // 32])
        if width % 32:
            words[-1] = self.op('BitwiseAnd', words[-1], self.const((1 << width % 32) - 1))
        return (words[0] if width <= 32 else self.pair(*words) if width <= 64 else Words(words))

    def to_words(self, ty, value):
        # The in-memory representation of any register, for bitcasts and
        # accesses which cannot use a single naturally aligned load.
        k = type_kind(ty)
        if k == 'vector':
            if value.words is not None:
                return value.words
            element = llvm.GetElementType(ty)
            width = self.bits(element)
            if width > 32:
                return [w for x in value for w in self.to_words(element, x)]
            if 32 % width:
                raise ValueError('unsupported vector element layout')
            words = []
            for i, x in enumerate(value):
                word, = self.to_words(element, x)
                shift = i * width % 32
                if not shift:
                    words.append(word)
                else:
                    words[-1] = self.op('BitwiseOr', words[-1],
                                        self.op('ShiftLeftLogical', word, self.const(shift)))
            return words
        if k == 'double':
            return self.integer_words('i64', self.op('Bitcast', value, ty='%wide'))
        if k == 'float':
            return [self.op('Bitcast', value)]
        if k == 'half':
            return [self.half_bits(value)]
        return self.integer_words(k, value) if int_width(k) else [value]

    def from_words(self, ty, words):
        k = type_kind(ty)
        if k == 'vector':
            element = llvm.GetElementType(ty)
            width, count = self.bits(element), llvm.GetVectorSize(ty)
            if width > 32:
                n = width // 32
                result = Vector(self.from_words(element, words[i * n:i * n + n]) for i in range(count))
            else:
                if 32 % width:
                    raise ValueError('unsupported vector element layout')
                items = []
                for i in range(count):
                    word = words[i * width // 32]
                    if width < 32:
                        word = self.op('BitFieldUExtract', word, self.const(i * width % 32), self.const(width))
                    items.append(self.from_words(element, [word]))
                result = Vector(items)
            if width * count % 32 == 0:
                result.words = words
            return result
        if k == 'double':
            self.needs_double = True
            return self.op('Bitcast', self.pair(*words), ty='%d')
        if k == 'float':
            return self.op('Bitcast', words[0], ty='%f')
        if k == 'half':
            return self.to_half(words[0])
        return self.integer(k, words) if int_width(k) else words[0]

    def bits(self, ty):
        k = type_kind(ty)
        if k == 'vector':
            return self.bits(llvm.GetElementType(ty)) * llvm.GetVectorSize(ty)
        return int_width(k) or {'half': 16, 'bfloat': 16, 'float': 32, 'double': 64, 'packed': 32}[k]

    def words_compare(self, cmp, ty, a, b):
        if cmp in ('IEqual', 'INotEqual'):
            equal = '%true'
            for x, y in zip(a, b):
                equal = self.op('LogicalAnd', equal, self.op('IEqual', x, y, ty='%bool'), ty='%bool')
            return equal if cmp == 'IEqual' else self.op('LogicalNot', equal, ty='%bool')
        if cmp.startswith('S') and int_width(ty) % 32:
            a, b = (self.cast_int(32, ty, f'i{32 * len(x)}', x) for x in (a, b))
        result = '%true' if cmp.endswith('Equal') else '%false'
        for i, (x, y) in enumerate(zip(a, b)):
            op = (cmp if i == len(a) - 1 else 'U' + cmp[1:]).removesuffix('Equal')
            result = self.op('Select', self.op('IEqual', x, y, ty='%bool'), result,
                             self.op(op, x, y, ty='%bool'), ty='%bool')
        return result

    def words_shift(self, opcode, ty, a, count):
        # Whole words first, then the carry between neighbors. SPIR-V
        # leaves a shift by the full word width undefined.
        fill = self.const(0)
        if opcode == 'ShiftRightArithmetic':
            a = list(self.cast_int(32, ty, f'i{32 * len(a)}', a)) if int_width(ty) % 32 else a
            fill = self.op(opcode, a[-1], self.const(31))
        whole, n = divmod(count, 32)
        size = len(a)
        def at(i):
            return a[i] if 0 <= i < size else fill if i >= size else self.const(0)
        result = []
        for i in range(size):
            if opcode == 'ShiftLeftLogical':
                hi, lo, right = at(i - whole), at(i - whole - 1), 32 - n
            else:
                hi, lo, right = at(i + whole + 1), at(i + whole), n
            if not n:
                result.append(hi if opcode == 'ShiftLeftLogical' else lo)
                continue
            result.append(self.op('BitwiseOr', self.op('ShiftLeftLogical', hi, self.const(32 - right)),
                                  self.op('ShiftRightLogical', lo, self.const(right))))
        return result

    def words_binary(self, opcode, ty, a, b, count=None):
        size = len(a)
        if opcode.startswith('Bitwise'):
            result = [self.op(opcode, x, y) for x, y in zip(a, b)]
        elif opcode in ('IAdd', 'ISub'):
            carry = self.const(int(opcode == 'ISub'))
            result = []
            for x, y in zip(a, b):
                if opcode == 'ISub':
                    y = self.op('Not', y)
                first = self.op('IAddCarry', x, y, ty='%result')
                second = self.op('IAddCarry', self.extract(first, 0), carry, ty='%result')
                result.append(self.extract(second, 0))
                carry = self.op('BitwiseOr', self.extract(first, 1), self.extract(second, 1))
        elif opcode == 'IMul':
            result = [self.const(0)] * size
            for i in range(size):
                carry = self.const(0)
                for j in range(size - i):
                    product = self.op('UMulExtended', a[i], b[j], ty='%result')
                    first = self.op('IAddCarry', self.extract(product, 0), result[i + j], ty='%result')
                    second = self.op('IAddCarry', self.extract(first, 0), carry, ty='%result')
                    result[i + j] = self.extract(second, 0)
                    carry = self.op('IAdd', self.extract(product, 1),
                                    self.op('IAdd', self.extract(first, 1), self.extract(second, 1)))
        elif opcode.startswith('Shift') and count is not None:
            result = self.words_shift(opcode, ty, a, count)
        elif opcode.startswith('Shift'):
            result = a
            for bit in range((int_width(ty) - 1).bit_length()):
                shifted = self.words_shift(opcode, ty, result, 1 << bit)
                test = self.op('BitwiseAnd', b[0], self.const(1 << bit))
                test = self.op('INotEqual', test, self.const(0), ty='%bool')
                result = [self.op('Select', test, x, y) for x, y in zip(shifted, result)]
        else:
            raise ValueError(f'unsupported {ty} operation {opcode}')
        return self.integer(ty, result)

    def saturate(self, op, ty, a, b):
        # Compute in the next full register and test for a wrapped result.
        width = int_width(ty)
        signed, add = op[0] == 's', op[1:] == 'add'
        opcode = 'IAdd' if add else 'ISub'
        full = 'i64' if width > 32 else 'i32'
        if signed and width not in (32, 64):
            a, b = (self.cast_int(32, ty, full, x) for x in (a, b))
        out = '%bool'
        def arith(opcode, x, y):
            return self.wide(opcode, x, y) if width > 32 else self.op(opcode, x, y)
        def less(sign, x, y):
            if width > 32:
                return self.wide_compare(sign + 'LessThan', x, y)
            return self.op(sign + 'LessThan', x, y, ty=out)
        def number(n):
            return self.pair(self.const(n), self.const(n >> 32)) if width > 32 else self.const(n)
        def select(cond, x, y):
            return self.select('%wide' if width > 32 else '%u', cond, x, y)
        total = arith(opcode, a, b)
        if not signed:
            if add:
                over = (less('U', total, a) if width in (32, 64) else
                        less('U', number((1 << width) - 1), total))
                return select(over, number((1 << width) - 1), total)
            return select(less('U', a, b), number(0), total)
        low, high = -1 << width - 1, (1 << width - 1) - 1
        if width in (32, 64):
            limit = select(less('S', a, number(0)), number(low), number(high))
            # Overflow leaves the result ordered against a the wrong way.
            wrapped = less('S', total, a)
            negative = less('S', b, number(0)) if add else less('S', number(0), b)
            over = self.op('LogicalNotEqual', wrapped, negative, ty=out)
            return select(over, limit, total)
        total = select(less('S', total, number(low)), number(low), total)
        total = select(less('S', number(high), total), number(high), total)
        return self.mask(ty, total)

    def select(self, ty, cond, a, b):
        return self.wide_select(cond, a, b) if ty == '%wide' else self.op('Select', cond, a, b, ty=ty)

    # Phis, selects and access branches all merge registers component-wise.
    def fields(self, ty):
        if llvm.GetTypeKind(ty) == 10:
            for i in range(llvm.CountStructElementTypes(ty)):
                yield llvm.OffsetOfElement(self.layout, ty, i), llvm.StructGetTypeAtIndex(ty, i)
        else:
            elem = llvm.GetElementType(ty)
            size = llvm.ABISizeOfType(self.layout, elem)
            for i in range(llvm.GetArrayLength(ty)):
                yield i * size, elem

    def leaves(self, ty, value):
        if isinstance(value, Address):
            return [(self.offset_type(value), value.offset)]
        if isinstance(value, Choice):
            return [('%u', value.tag), (self.offset_type(value), value.offset)]
        if isinstance(value, Words):
            return [('%u', x) for x in value]
        if isinstance(value, Vector):
            return [(TYPES[type_kind(llvm.GetElementType(ty))], x) for x in value]
        if isinstance(value, tuple) and llvm.GetTypeKind(ty) in (10, 11):
            return [leaf for (_, elem), x in zip(self.fields(ty), value)
                    for leaf in self.leaves(elem, x)]
        if type_kind(ty) not in TYPES or isinstance(value, tuple):
            raise ValueError('unsupported value across control flow')
        return [(TYPES[type_kind(ty)], value)]

    def rebuild(self, value, ids):
        values = iter(ids)

        def restore(item):
            if isinstance(item, Address):
                return Address(item.space, item.base, next(values))
            if isinstance(item, Choice):
                return Choice(item.bases, next(values), next(values))
            if isinstance(item, (Vector, Words)):
                return type(item)(next(values) for _ in item)
            if isinstance(item, tuple):
                return tuple(map(restore, item))
            return next(values)
        return restore(value)

    def root_bases(self, root):
        # A loop backedge can load a new address after its header phi.
        if (self.bda and llvm.IsAInstruction(root) and
                llvm.GetInstructionOpcode(root) in (27, 40)):
            if root in self.tagged_wg_loads:
                g = self.tagged_wg_loads[root]
                return (PHYSICAL, ('Workgroup', self.values[g].base))
            return (PHYSICAL,)
        address = self.value(self.managed_storage(root) or root)
        if isinstance(address, Choice):
            return address.bases
        if not isinstance(address, Address):
            raise ValueError('pointer merge without a known allocation: ' + describe(root))
        return ((address.space, address.base),)

    def pointer_bases(self, v):
        if v not in self.bases:
            self.bases[v] = tuple(dict.fromkeys(
                base for root in pointer_roots(v) for base in self.root_bases(root)))
        return self.bases[v]

    def widen_pointer(self, value, bases):
        if isinstance(value, Address):
            base = value.space, value.base
            # A poison operand may take any of the possible allocations.
            tag = bases.index(base) if base in bases else 0
            offset = value.offset
            if self.bda and base != PHYSICAL:
                offset = '%undef_ulong' if offset == '%undef_u' else self.op('UConvert', offset, ty='%ulong')
            return Choice(bases, self.const(tag), offset)
        if value.bases == bases:
            return value
        tag = self.const(0)
        for i, base in enumerate(value.bases):
            if base in bases:
                match = self.op('IEqual', value.tag, self.const(i), ty='%bool')
                tag = self.op('Select', match, self.const(bases.index(base)), tag)
        return Choice(bases, tag, value.offset)

    def canonicalize_pointer(self, value, bases):
        if len(bases) > 1:
            return self.widen_pointer(value, bases)
        target = bases[0] if bases else (PHYSICAL if self.bda else NULL)
        if isinstance(value, Address) and (value.space, value.base) == target:
            return value
        offset = value.offset
        if self.bda:
            want_wide = target == PHYSICAL
            have_wide = isinstance(value, Choice) or value.space == PHYSICAL[0]
            if want_wide and not have_wide:
                offset = '%undef_ulong' if offset == '%undef_u' else self.op('UConvert', offset, ty='%ulong')
            elif have_wide and not want_wide:
                offset = '%undef_u' if offset == '%undef_ulong' else self.op('UConvert', offset, ty='%u')
        return Address(*target, offset)

    def unify_pointers(self, v, *values):
        if any(not isinstance(x, (Address, Choice)) for x in values):
            raise ValueError('unsupported implicit pointer merge')
        if (all(isinstance(x, Address) for x in values) and
                len({(x.space, x.base) for x in values}) == 1):
            return values
        bases = self.pointer_bases(v)
        return [self.canonicalize_pointer(x, bases) for x in values]

    def branch_pointer(self, ty, address, action):
        # Access exactly the selected allocation. Null has no storage, so
        # reaching it is undefined and needs no arm of its own.
        arms = [(i, base) for i, base in enumerate(address.bases) if base != NULL]
        if not arms:
            raise ValueError('access through a null pointer')

        def access(base):
            offset = address.offset
            if self.bda and base != PHYSICAL:
                offset = self.op('UConvert', offset)
            return action(Address(*base, offset))

        if len(arms) == 1:
            return access(arms[0][1])
        merge = self.fresh()
        labels = [self.fresh() for _ in arms]
        if len(arms) == 2:
            cond = self.op('IEqual', address.tag, self.const(arms[0][0]), ty='%bool')
            self.body.extend([f'OpSelectionMerge {merge} None',
                              f'OpBranchConditional {cond} {labels[0]} {labels[1]}'])
        else:
            choices = ' '.join(f'{i} {label}' for (i, _), label in zip(arms[1:], labels[1:]))
            self.body.extend([f'OpSelectionMerge {merge} None',
                              f'OpSwitch {address.tag} {labels[0]} {choices}'])
        results = []
        for (_, base), label in zip(arms, labels):
            self.label(label)
            value = access(base)
            results.append((value, self.leaves(ty, value) if value is not None else [], self.current))
            self.body.append(f'OpBranch {merge}')
        self.label(merge)
        if results[0][0] is None:
            return None
        merged = []
        for items in zip(*(leaves for _, leaves, _ in results)):
            pairs = [x for (_, value), (_, _, block) in zip(items, results) for x in (value, block)]
            merged.append(self.op('Phi', *pairs, ty=items[0][0]))
        return self.rebuild(results[0][0], merged)

    def constant_bytes(self, value, symbol=False):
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
        if llvm.GetTypeKind(ty) == 13 and (llvm.IsAConstantFP(value) or llvm.IsAConstantInt(value)):
            # A splat is a single scalar constant with a vector type.
            element, count = llvm.GetElementType(ty), llvm.GetVectorSize(ty)
            width = llvm.ABISizeOfType(self.layout, element)
            if llvm.IsAConstantInt(value):
                if self.bits(element) != width * 8 or width > 8:
                    raise ValueError('unsupported constant initializer ' + describe(value))
                data = llvm.ConstIntGetZExtValue(value).to_bytes(width, 'little')
            else:
                f = llvm.ConstRealGetDouble(value, ct.byref(ct.c_int()))
                data = (struct.pack('<f', f)[2:] if type_kind(element) == 'bfloat' else
                        struct.pack({2: '<e', 4: '<f', 8: '<d'}[width], f))
            return (data * count).ljust(size, b'\0')
        if llvm.IsAConstantInt(value):
            return self.constant_int(value).to_bytes(size, 'little')
        if kind(value) == 'bfloat' and llvm.IsAConstantFP(value):
            f = llvm.ConstRealGetDouble(value, ct.byref(ct.c_int()))
            return struct.pack('<f', f)[2:]
        if kind(value) in ('float', 'half', 'double') and llvm.IsAConstantFP(value):
            f = llvm.ConstRealGetDouble(value, ct.byref(ct.c_int()))
            return struct.pack({2: '<e', 4: '<f', 8: '<d'}[size], f)
        if llvm.GetTypeKind(ty) in (10, 11, 13):
            data = bytearray(size)
            for i, item in enumerate(operands(value)):
                field = self.constant_bytes(item, symbol)
                start = (llvm.OffsetOfElement(self.layout, ty, i)
                         if llvm.GetTypeKind(ty) == 10 else i * len(field))
                data[start:start + len(field)] = field
            return data
        # Runtime symbol storage starts with null pointer fields. Non-null
        # initializers would require relocations between device symbols.
        if kind(value) == 'ptr' and (symbol or llvm.IsAConstantPointerNull(value)):
            if self.bda and not llvm.IsAConstantPointerNull(value):
                raise ValueError('unsupported pointer relocation in device initializer')
            return bytes(size)
        raise ValueError('unsupported constant initializer ' + describe(value))

    def constant_int(self, value):
        width = int_width(kind(value))
        if width <= 64:
            return llvm.ConstIntGetZExtValue(value)
        return int(describe(value).split()[-1]) & (1 << width) - 1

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
        if v in self.spilled_shared:
            return self.values[v]
        size = llvm.ABISizeOfType(self.layout, llvm.GlobalGetValueType(v))
        wide = v in self.wide_globals
        if not size:
            if self.dynamic_spill_active:
                return self.dynamic_scratch_addr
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
        # Logical pointers cannot be reinterpreted. Use an array of word
        # vectors for statically aligned vector arrays, retaining component
        # indexing for scalar accesses through aliases.
        lanes = self.vector_globals.get(v)
        if lanes and llvm.GetAlignment(v) >= lanes * 4 and words % lanes == 0:
            element = '%wide' if lanes == 2 else '%mask'
            address = self.allocation('Workgroup', words // lanes, element=element)
            self.vector_shared[address.base] = lanes
            return address
        return self.allocation('Workgroup', words)

    def value(self, v):
        if v in self.values:
            return self.values[v]
        if llvm.GetTypeKind(llvm.TypeOf(v)) in (10, 11) and (llvm.IsUndef(v) or llvm.IsAConstantAggregateZero(v)):
            init = llvm.GetUndef if llvm.IsUndef(v) else llvm.ConstNull
            return tuple(self.value(init(t)) for _, t in self.fields(llvm.TypeOf(v)))
        if llvm.IsUndef(v) and kind(v) in TYPES:
            return '%undef_' + TYPES[kind(v)][1:]
        if llvm.IsUndef(v) and kind(v) == 'ptr':
            return Address(*PHYSICAL, '%undef_ulong') if self.bda else Address(*NULL, '%undef_u')
        if llvm.IsUndef(v) and int_width(kind(v)):
            return Words(['%undef_u'] * ((int_width(kind(v)) + 31) // 32))
        if llvm.IsAConstantPointerNull(v):
            return Address(*PHYSICAL, self.const64(0)) if self.bda else Address(*NULL, self.const(0))
        if kind(v) == 'vector':
            ty = llvm.TypeOf(v)
            if llvm.IsUndef(v):
                undef = '%undef_' + TYPES[type_kind(llvm.GetElementType(ty))][1:]
                return Vector([undef] * llvm.GetVectorSize(ty))
            if llvm.IsAConstantVector(v):
                return Vector(map(self.value, operands(v)))
            if (llvm.IsAConstantDataSequential(v) or llvm.IsAConstantAggregateZero(v)
                    or llvm.IsAConstantFP(v) or llvm.IsAConstantInt(v)):
                data = self.constant_bytes(v).ljust((self.bits(ty) + 31) // 32 * 4, b'\0')
                return self.from_words(ty, [self.const(w) for w, in struct.iter_unpack('<I', data)])
        if llvm.IsAConstantInt(v) and int_width(kind(v)) > 64:
            n, width = self.constant_int(v), int_width(kind(v))
            return Words(self.const(n >> i) for i in range(0, width, 32))
        if llvm.IsAConstantInt(v) and kind(v) in TYPES and kind(v) != 'packed':
            n = llvm.ConstIntGetZExtValue(v)
            if kind(v) == 'i1':
                return '%true' if n else '%false'
            if wide_int(kind(v)):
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
            elif space in (1, 4) and llvm.GetInitializer(v) and not self.mutable(v):
                data = self.constant_bytes(llvm.GetInitializer(v))
                self.values[v] = self.allocation('Private', (len(data) + 3) // 4, data)
            else:
                raise ValueError('unsupported device global ' + llvm.GetValueName(v).decode())
            return self.values[v]
        if kind(v) == 'packed' and (llvm.IsAConstantDataSequential(v) or llvm.IsAConstantVector(v)
                                    or llvm.IsAConstantFP(v) or llvm.IsAConstantInt(v)
                                    or llvm.IsAConstantAggregateZero(v)):
            return self.const(int.from_bytes(self.constant_bytes(v), 'little'))
        if self.bda and llvm.IsAConstantExpr(v) and llvm.GetConstOpcode(v) in (39, 40):
            return self.pointer_cast(v, llvm.GetConstOpcode(v))
        if llvm.IsAConstantExpr(v) and llvm.GetConstOpcode(v) == 60:
            return self.value(llvm.GetOperand(v, 0))
        if llvm.IsAConstantExpr(v) and llvm.GetConstOpcode(v) == 29:
            return self.gep(v)
        raise ValueError('unsupported operand ' + describe(v))

    def constant_table(self, v):
        # A C++ function-local static array of pointers to string literals
        # may lack LLVM's constant flag. Only materialize it privately when
        # the table itself provably cannot escape or be written.
        ty = llvm.GlobalGetValueType(v)
        if (llvm.GetTypeKind(ty) != 11 or type_kind(llvm.GetElementType(ty)) != 'ptr'
                or symbol_name(v) in self.device_vars or not llvm.GetInitializer(v)):
            return False
        todo = [v]
        while todo:
            for use in walk(llvm.GetFirstUse(todo.pop()), llvm.GetNextUse):
                user = llvm.GetUser(use)
                if not llvm.IsAInstruction(user):
                    return False
                op = llvm.GetInstructionOpcode(user)
                if op == 29:
                    todo.append(user)
                elif op != 27:
                    return False
        entries = operands(llvm.GetInitializer(v))
        if not entries:
            return False
        for ptr in entries:
            while llvm.IsAConstantExpr(ptr) and llvm.GetConstOpcode(ptr) in (29, 60):
                ptr = llvm.GetOperand(ptr, 0)
            if not llvm.IsAGlobalVariable(ptr) or not llvm.IsGlobalConstant(ptr):
                return False
        self.stack_tables[v] = entries
        return True

    def mutable(self, v):
        if v in self.stack_tables:
            return False
        # An initialized __constant__ variable is constant in LLVM, but the
        # host can still replace it between launches.
        if not llvm.GetInitializer(v):
            return True
        cursor = self.device_vars.get(symbol_name(v))
        if cursor is not None:
            # A named constant can escape through a pointer, so its address
            # must match the host symbol even when its bytes never change.
            return self.bda or not constant_variable(cursor)
        return not llvm.IsGlobalConstant(v)

    def texture(self, v, offset=0):
        if offset:
            if (not llvm.IsAConstantExpr(v) or llvm.GetConstOpcode(v) != 29 or llvm.GetNumOperands(v) != 2 or
                    llvm.ABISizeOfType(self.layout, llvm.GetGEPSourceElementType(v)) != 1 or
                    self.constant_int(llvm.GetOperand(v, 1)) != offset):
                return False
            v = llvm.GetOperand(v, 0)
        cursor = self.device_vars.get(symbol_name(v)) if llvm.IsAGlobalVariable(v) else None
        return cursor is not None and texture_variable(cursor)

    def managed_storage(self, v):
        # Clang accesses a managed variable through a pointer which HIP's
        # loader fills in. Bind the storage behind that pointer directly.
        # The object handle in a texture reference works the same way.
        if not llvm.IsAInstruction(v) or llvm.GetInstructionOpcode(v) != 27 or kind(v) != 'ptr':
            return None
        base = llvm.GetOperand(v, 0)
        if self.texture(base, 72):
            return llvm.GetOperand(base, 0)
        if not llvm.IsAGlobalVariable(base):
            return None
        return llvm.GetNamedGlobal(self.module, llvm.GetValueName(base) + b'.managed')

    def find_symbols(self):
        # Every referenced variable needs a launch argument before translation
        # starts, including those reached through constant expressions.
        symbols, seen = {}, set()

        def visit(v):
            if v in seen or llvm.IsAInstruction(v):
                return
            seen.add(v)
            if self.texture(v):
                raise ValueError('a kernel can only sample a texture reference')
            if llvm.IsAGlobalVariable(v):
                if llvm.GetPointerAddressSpace(llvm.TypeOf(v)) in (1, 4) and self.mutable(v):
                    symbols[v] = None
            elif llvm.IsAConstantExpr(v) or llvm.IsAConstantVector(v):
                for arg in operands(v):
                    visit(arg)

        for cfg in self.graphs:
            for b in cfg.blocks:
                for v in cfg.instructions[b] + [llvm.GetBasicBlockTerminator(b)]:
                    managed = self.managed_storage(v)
                    if managed and self.texture(managed):
                        symbols[managed] = None
                        continue
                    for arg in [managed] if managed else operands(v):
                        visit(arg)
                for _, v in cfg.copies[b]:
                    visit(v)
        return list(symbols)

    def pointer_cast(self, v, opcode):
        src = llvm.GetOperand(v, 0)
        value = self.value(src)
        if opcode == 39:  # ptrtoint
            if not isinstance(value, Address) or value.space != PHYSICAL[0]:
                raise NeedsPhysicalStorage('expected a device address for ptrtoint')
            bits = self.op('Bitcast', value.offset, ty='%wide')
            return bits if kind(v) == 'i64' else self.cast_int(30, 'i64', kind(v), bits)
        if llvm.GetPointerAddressSpace(llvm.TypeOf(v)) not in (0, 1, 4):
            raise ValueError('expected a global inttoptr result')
        if kind(src) != 'i64':
            value = self.cast_int(31 if int_width(kind(src)) < 64 else 30, kind(src), 'i64', value)
        return Address(*PHYSICAL, self.op('Bitcast', value, ty='%ulong'))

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
        if not isinstance(base, (Address, Choice)):
            raise ValueError('unrecognized pointer base')
        ty = llvm.GetGEPSourceElementType(v)
        offset = base.offset
        width = self.offset_type(base)
        constant = self.const64 if width == '%ulong' else self.const
        for i, index in enumerate(indices):
            if i and llvm.GetTypeKind(ty) == 10:
                field = llvm.ConstIntGetZExtValue(index)
                distance = llvm.OffsetOfElement(self.layout, ty, field)
                ty = llvm.StructGetTypeAtIndex(ty, field)
                if not distance:
                    continue
                delta = constant(distance)
            else:
                if i:
                    ty = llvm.GetElementType(ty)
                stride = llvm.ABISizeOfType(self.layout, ty)
                if llvm.IsAConstantInt(index) and int_width(kind(index)) <= 64:
                    delta = llvm.ConstIntGetSExtValue(index) * stride
                    if delta:
                        offset = self.op('IAdd', offset, constant(delta), ty=width)
                    continue
                delta = self.value(index)
                if width == '%ulong':
                    if kind(index) != 'i64':
                        delta = self.cast_int(32, kind(index), 'i64', delta)
                    delta = self.op('Bitcast', delta, ty='%ulong')
                elif kind(index) == 'i64':
                    delta = self.extract(delta, 0)
                elif kind(index) in ('i8', 'i16'):
                    delta = self.cast_int(32, kind(index), 'i32', delta)
                elif kind(index) != 'i32':
                    raise ValueError('expected 32- or 64-bit GEP index')
                if stride != 1:
                    delta = self.op('IMul', delta, constant(stride), ty=width)
            offset = self.op('IAdd', offset, delta, ty=width)
        return replace(base, offset=offset)

    def word_pointer(self, address, extra=0):
        index = self.op('ShiftRightLogical', address.offset, self.const(2))
        if extra:
            index = self.op('IAdd', index, self.const(extra))
        prefix = [address.base]
        if address.base in self.vector_shared:
            lanes = self.vector_shared[address.base]
            prefix.append(self.op('ShiftRightLogical', index, self.const(lanes.bit_length() - 1)))
            index = self.op('BitwiseAnd', index, self.const(lanes - 1))
        if address.space in ('StorageBuffer', 'PushConstant'):
            prefix.append(self.const(0))
        return self.op('AccessChain', *prefix, index, ty=f'%{address.space}Word')

    def atomic_pointer(self, address, wide):
        if address.space == PHYSICAL[0]:
            self.atomics64 |= wide
            return self.physical_pointer(address.offset, '%ulong' if wide else '%u')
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

    def narrow_compute(self, op, ty, old, arg):
        # Floating-point operations round once from an exact FP32 result.
        if ty in ('half', 'bfloat'):
            if op == 0:
                return arg
            a, b = (self.op('FConvert', x, ty='%f') if ty == 'half' else
                    self.op('Bitcast', self.op('ShiftLeftLogical', x, self.const(16)), ty='%f')
                    for x in (old, arg))
            if op in (11, 12):
                result = self.op('FAdd' if op == 11 else 'FSub', a, b, ty='%f')
            elif op in (13, 14):
                result = self.op('ExtInst', '%glsl', 'NMax' if op == 13 else 'NMin', a, b, ty='%f')
            else:
                raise ValueError('unsupported atomicrmw')
            return self.narrow_half(result) if ty == 'half' else self.narrow_bfloat(result)
        if op == 0:
            return arg
        if op == 4:
            return self.mask(ty, self.op('Not', self.op('BitwiseAnd', old, arg)))
        simple = {1: 'IAdd', 2: 'ISub', 3: 'BitwiseAnd', 5: 'BitwiseOr', 6: 'BitwiseXor'}
        if op in simple:
            return self.mask(ty, self.op(simple[op], old, arg))
        if op in (7, 8):
            a, b = (self.cast_int(32, ty, 'i32', x) for x in (old, arg))
            return self.mask(ty, self.op('ExtInst', '%glsl', 'SMax' if op == 7 else 'SMin', a, b))
        if op in (9, 10):
            return self.op('ExtInst', '%glsl', 'UMax' if op == 9 else 'UMin', old, arg)
        raise ValueError('unsupported atomicrmw')

    def narrow_atomic(self, address, ty, compute, semantics):
        # Update an 8- or 16-bit field through its aligned word. Retrying
        # preserves concurrent updates to the word's other fields.
        if address.space not in ('StorageBuffer', 'Workgroup', PHYSICAL[0]):
            raise ValueError('expected a buffer or workgroup atomic')
        if address.base in self.half_buffers or address.base in self.wide_shared:
            raise ValueError('mixed-width atomic access')
        offset = address.offset
        if address.space == PHYSICAL[0]:
            aligned = self.op('BitwiseAnd', offset, self.const64(-4), ty='%ulong')
            ptr = self.physical_pointer(aligned, '%u')
            offset = self.op('UConvert', offset)
        else:
            ptr = self.word_pointer(address)
        scope, relaxed = self.const(2 if address.space == 'Workgroup' else self.device_scope), self.const(0)
        shift = self.op('IMul', self.op('BitwiseAnd', offset, self.const(3)), self.const(8))
        width = self.const(8 if ty == 'i8' else 16)
        initial = self.op('AtomicLoad', ptr, scope, relaxed)
        header, body, latch, done = (self.fresh() for _ in range(4))
        before, observed = self.current, self.fresh()
        self.body.append(f'OpBranch {header}')
        self.label(header)
        word = self.op('Phi', initial, before, observed, latch)
        self.body.extend([f'OpLoopMerge {done} {latch} None', f'OpBranch {body}'])
        self.label(body)
        old = self.op('BitFieldUExtract', word, shift, width)
        new = compute(old)
        merged = self.op('BitFieldInsert', word, new, shift, width)
        self.body.append(f'{observed} = OpAtomicCompareExchange %u {ptr} {scope} '
                         f'{semantics} {relaxed} {merged} {word}')
        success = self.op('IEqual', observed, word, ty='%bool')
        self.body.append(f'OpBranchConditional {success} {done} {latch}')
        self.label(latch)
        self.body.append(f'OpBranch {header}')
        self.label(done)
        return old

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
                mask = self.op('BitFieldUExtract', self.const(-1), self.const(0), width)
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
        elif op == 4:  # nand
            new = self.op('Not', self.op('BitwiseAnd', old, arg, ty=bits), ty=bits)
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

    def atomic(self, v, opcode, args, address=None):
        if address is None:
            address = self.value(args[0])
        ty = kind(args[1])
        if isinstance(address, Choice):
            return self.branch_pointer(llvm.TypeOf(v), address,
                                       lambda choice: self.atomic(v, opcode, args, choice))
        if (isinstance(address, Address) and ty in ('i8', 'i16', 'half', 'bfloat')
                and llvm.GetAlignment(v) >= (1 if ty == 'i8' else 2)):
            arg = self.value(args[1])
            encode = self.half_bits if ty == 'half' else lambda x: x
            decode = self.to_half if ty == 'half' else lambda x: x
            phys_vmm = self.vmm_sync and address.space == PHYSICAL[0]
            if opcode == 57:
                op = llvm.GetAtomicRMWBinOp(v)
                ord_v = llvm.GetOrdering(v)
                if phys_vmm and ord_v in (5, 6, 7):
                    self.body.append(f'OpMemoryBarrier {self.const(self.device_scope)} {self.const(0x2044)}')
                semantics = self.semantics(ord_v, address.space)
                res = decode(self.narrow_atomic(
                    address, ty, lambda old: encode(self.narrow_compute(op, ty, decode(old), arg)),
                    semantics))
                if phys_vmm and ord_v in (4, 6, 7):
                    self.body.append(f'OpMemoryBarrier {self.const(self.device_scope)} {self.const(0x4042)}')
                return res
            ord_s = llvm.GetCmpXchgSuccessOrdering(v)
            ord_f = llvm.GetCmpXchgFailureOrdering(v)
            if phys_vmm and ord_s in (5, 6, 7):
                self.body.append(f'OpMemoryBarrier {self.const(self.device_scope)} {self.const(0x2044)}')
            expected, desired = encode(arg), encode(self.value(args[2]))
            # A mismatch writes the observed word back, so it needs no exit.
            old = self.narrow_atomic(
                address, ty, lambda old: self.op(
                    'Select', self.op('IEqual', old, expected, ty='%bool'), desired, old),
                self.semantics(ord_s, address.space))
            if phys_vmm and (ord_s in (4, 6, 7) or ord_f in (4, 6, 7)):
                self.body.append(f'OpMemoryBarrier {self.const(self.device_scope)} {self.const(0x4042)}')
            return decode(old), self.op('IEqual', old, expected, ty='%bool')
        wide = ty in ('i64', 'double')
        if (not isinstance(address, Address) or ty not in ('i32', 'i64', 'float', 'double')
                or llvm.GetAlignment(v) < (8 if wide else 4)):
            raise ValueError('expected a naturally aligned HIP atomic through 64 bits')
        ptr = self.atomic_pointer(address, wide)
        scope = self.const(2 if address.space == 'Workgroup' else self.device_scope)
        bits = '%ulong' if wide else '%u'

        def encode(x):
            return x if ty == 'i32' else self.op('Bitcast', x, ty=bits)

        def decode(x):
            return x if ty == 'i32' else self.op('Bitcast', x, ty=TYPES[ty])

        arg = self.value(args[1])
        phys_vmm = self.vmm_sync and address.space == PHYSICAL[0]
        if opcode == 57 and llvm.GetAtomicRMWBinOp(v) == 4:
            ord_v = llvm.GetOrdering(v)
            if phys_vmm and ord_v in (5, 6, 7):
                self.body.append(f'OpMemoryBarrier {scope} {self.const(0x2044)}')
            semantics = self.semantics(ord_v, address.space)
            res = decode(self.atomic_retry(ptr, scope, 4, encode(arg), wide=wide, semantics=semantics))
            if phys_vmm and ord_v in (4, 6, 7):
                self.body.append(f'OpMemoryBarrier {scope} {self.const(0x4042)}')
            return res
        if opcode == 56:  # cmpxchg returns {previous, exchanged}.
            ord_s = llvm.GetCmpXchgSuccessOrdering(v)
            ord_f = llvm.GetCmpXchgFailureOrdering(v)
            if phys_vmm and ord_s in (5, 6, 7):
                self.body.append(f'OpMemoryBarrier {scope} {self.const(0x2044)}')
            success = self.semantics(ord_s, address.space)
            failure = self.semantics(ord_f, address.space, 'load')
            expected = encode(arg)
            old = self.op('AtomicCompareExchange', ptr, scope, success, failure,
                          encode(self.value(args[2])), expected, ty=bits)
            if phys_vmm and (ord_s in (4, 6, 7) or ord_f in (4, 6, 7)):
                self.body.append(f'OpMemoryBarrier {scope} {self.const(0x4042)}')
            return decode(old), self.op('IEqual', old, expected, ty='%bool')
        op = llvm.GetAtomicRMWBinOp(v)
        ord_v = llvm.GetOrdering(v)
        if phys_vmm and ord_v in (5, 6, 7):
            self.body.append(f'OpMemoryBarrier {scope} {self.const(0x2044)}')
        semantics = self.semantics(ord_v, address.space)
        if op in (11, 12, 13, 14) or (op in (15, 16) and not wide):
            res = self.atomic_retry(ptr, scope, op, arg, wide=wide, semantics=semantics)
            if phys_vmm and ord_v in (4, 6, 7):
                self.body.append(f'OpMemoryBarrier {scope} {self.const(0x4042)}')
            return res
        operations = {0: 'Exchange', 1: 'IAdd', 2: 'ISub', 3: 'And', 5: 'Or', 6: 'Xor',
                      7: 'SMax', 8: 'SMin', 9: 'UMax', 10: 'UMin'}
        if op not in operations:
            raise ValueError('unsupported atomicrmw')
        res = decode(self.op('Atomic' + operations[op], ptr, scope, semantics, encode(arg), ty=bits))
        if phys_vmm and ord_v in (4, 6, 7):
            self.body.append(f'OpMemoryBarrier {scope} {self.const(0x4042)}')
        return res

    # Clang uses i16 for plain __half copies. Bitcast via a pair to keep
    # payload bits intact without requiring the optional shaderInt16 feature.
    def to_half(self, bits):
        self.needs_half = True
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
        self.needs_half = True
        pair = self.op('CompositeConstruct', value, value, ty='%hh')
        return self.op('BitwiseAnd', self.op('Bitcast', pair), self.const(65535))

    def vector_access(self, address, kind, count, data, align, volatile, packed=False):
        # Keep scalar registers for phis and arithmetic. Only the memory
        # boundary needs native narrow integers and 64-bit integer lanes.
        elem = {'i8': '%byte', 'i16': '%short', 'bfloat': '%short',
                'i64': '%ulong'}.get(kind, TYPES[kind])
        self.needs_half |= elem == '%h'
        self.needs_double |= elem == '%d'
        flags = 'Volatile' if volatile else ''
        if address.space == 'Workgroup':
            ty = '%wide' if count == 2 else '%mask'
            index = self.op('ShiftRightLogical', address.offset, self.const(3 if count == 2 else 4))
            ptr = self.op('AccessChain', address.base, index, ty=f'%wg_v{count}')
            elem = '%u'
            ops = (['Volatile'] if volatile else []) + (['NonPrivatePointer'] if self.use_vmm else [])
            flags = '|'.join(ops)
        else:
            ty = {('%u', 2): '%wide', ('%u', 4): '%mask',
                  ('%f', 2): '%fpair', ('%h', 2): '%hh'}.get((elem, count))
            if not ty:
                ty = f'%vec{count}_{elem[1:]}'
                self.vector_types[ty] = elem, count
            ptr = self.physical_pointer(address.offset, ty)
            npp = '|NonPrivatePointer' if self.use_vmm and not address.private else ''
            flags = ('Volatile|' if volatile else '') + f'Aligned{npp} {align}'
        reg = TYPES[kind]
        convert = 'UConvert' if elem in ('%byte', '%short') else 'Bitcast'
        if data is None:
            value = self.op('Load', ptr, flags, ty=ty)
            if packed:
                return self.op('Bitcast', value)
            items = [self.op('CompositeExtract', value, str(i), ty=elem) for i in range(count)]
            if reg != elem:
                items = [self.op(convert, x, ty=reg) for x in items]
            return Vector(items)
        if packed:
            value = self.op('Bitcast', data, ty=ty)
        else:
            if reg != elem:
                data = [self.op(convert, x, ty=elem) for x in data]
            value = self.op('CompositeConstruct', *data, ty=ty)
        self.body.append(f'OpStore {ptr} {value} {flags}')

    def memory(self, inst, address, ty, data=None, align=None):
        if isinstance(address, Choice):
            return self.branch_pointer(ty, address, lambda a: self.memory(inst, a, ty, data, align))
        k = type_kind(ty)
        self.needs_half |= k == 'half'
        self.needs_double |= k == 'double'
        align = align or llvm.GetAlignment(inst)
        if self.bda and k == 'ptr':
            # A pointer in memory (including a by-value record or a shared
            # pointer table) has the same representation as uint64_t.
            if llvm.GetPointerAddressSpace(ty) not in (0, 1, 4):
                raise ValueError('unsupported stored logical pointer')
            if data is not None:
                if isinstance(data, Address) and data.space == PHYSICAL[0]:
                    data = self.op('Bitcast', data.offset, ty='%wide')
                elif (isinstance(data, Address) and data.space == 'Workgroup' and
                      data.base in self.tagged_wg_vars):
                    data = self.pair(data.offset, self.const(self.tagged_wg_vars[data.base]))
                elif (isinstance(data, Choice) and all(
                        sp == PHYSICAL[0] or (sp, var) == NULL or
                        (sp == 'Workgroup' and var in self.tagged_wg_vars)
                        for sp, var in data.bases)):
                    bits = self.op('Bitcast', data.offset, ty='%wide')
                    lo = self.extract(bits, 0)
                    for i, (sp, var) in enumerate(data.bases):
                        if sp == 'Workgroup':
                            is_arm = self.op('IEqual', data.tag, self.const(i), ty='%bool')
                            tagged = self.pair(lo, self.const(self.tagged_wg_vars[var]))
                            bits = self.wide_select(is_arm, tagged, bits)
                    data = bits
                else:
                    raise NeedsPhysicalStorage('cannot store a logical pointer as a device address')
            bits = self.memory(inst, address, llvm.Int64TypeInContext(llvm.GetModuleContext(self.module)),
                               data, align)
            if data is not None:
                return None
            if inst in self.tagged_wg_loads:
                g = self.tagged_wg_loads[inst]
                wg_var = self.values[g].base
                tag_hi = self.tagged_wg_vars[wg_var]
                lo, hi = self.extract(bits, 0), self.extract(bits, 1)
                is_wg = self.op('IEqual', hi, self.const(tag_hi), ty='%bool')
                tag = self.op('Select', is_wg, self.const(1), self.const(0))
                clean_hi = self.op('Select', is_wg, self.const(0), hi)
                addr64 = self.op('Bitcast', self.pair(lo, clean_hi), ty='%ulong')
                return Choice((PHYSICAL, ('Workgroup', wg_var)), tag, addr64)
            return Address(*PHYSICAL, self.op('Bitcast', bits, ty='%ulong'))
        if not isinstance(address, Address):
            return self.access(inst, address, k, data, align)
        if address.space == 'Null':
            raise ValueError('access through a null pointer')

        def field(offset):
            step = offset & -offset
            return self.advance(address, offset), min(align, step) if step else align

        ordered = inst and llvm.GetOrdering(inst)
        physical = address.space == PHYSICAL[0]
        volatile = inst and llvm.GetVolatile(inst)
        if llvm.GetTypeKind(ty) in (10, 11) and not ordered:
            if physical and llvm.GetTypeKind(ty) == 10 and llvm.CountStructElementTypes(ty) in (2, 4):
                fields = list(self.fields(ty))
                element = fields[0][1]
                name = scalar_kind(element)
                if name in ('i8', 'i16', 'i32', 'i64', 'half', 'float', 'double'):
                    size = self.bits(element) // 8
                    if align >= size and all(f == (i * size, element) for i, f in enumerate(fields)):
                        value = self.vector_access(address, name, len(fields), data, align, volatile)
                        return tuple(value) if data is None else None
            result = []
            for i, (offset, element) in enumerate(self.fields(ty)):
                place, known = field(offset)
                result.append(self.memory(inst, place, element, None if data is None else data[i], known))
            return tuple(result) if data is None else None
        if k in ('vector', 'packed') and not ordered:
            element, count = llvm.GetElementType(ty), llvm.GetVectorSize(ty)
            name = type_kind(element)
            size = self.bits(element) // 8
            supported = physical and name in ('i8', 'i16', 'i32', 'i64', 'half', 'bfloat', 'float', 'double')
            native = supported and align >= size
            shared = (self.vector_shared.get(address.base) == count and name in ('i32', 'float')
                      and align >= count * 4)
            if (native or shared) and count in (2, 4):
                return self.vector_access(address, name, count, data, align, volatile, k == 'packed')
            # SPIR-V Shader has no 8/16-lane vectors. Transfer an exact
            # number of words when possible, without rounding up a tail.
            if supported and (align < size or count > 4 and size < 4) and count * size in (4, 8, 16):
                words = None if data is None else self.to_words(ty, data)
                n = count * size // 4
                if align >= 4:
                    value = self.vector_access(address, 'i32', n, words, align, volatile)
                else:
                    # An unaligned word still fits in a pair of aligned
                    # shorts or four bytes. Never overstate the alignment.
                    value = []
                    for i in range(n):
                        place, known = field(4 * i)
                        word = None if words is None else words[i]
                        value.append(self.vector_access(place, f'i{8 * known}', 4 // known, word,
                                                        known, volatile, packed=True))
                return self.from_words(ty, value) if data is None else None
            if k == 'vector' and self.bits(element) % 8 == 0:
                result = []
                i = 0
                while i < count:
                    place, known = field(i * size)
                    lanes = 4 if native and count - i >= 4 and size <= 4 else 2
                    if native and count - i >= lanes:
                        items = None if data is None else data[i:i + lanes]
                        part = self.vector_access(place, name, lanes, items, known, volatile)
                        if data is None:
                            result.extend(part)
                        i += lanes
                    else:
                        item = None if data is None else data[i]
                        result.append(self.memory(inst, place, element, item, known))
                        i += 1
                return Vector(result) if data is None else None
        natural = {'i8': 1, 'i16': 2, 'half': 2, 'bfloat': 2, 'i32': 4, 'float': 4,
                   'packed': 4, 'i64': 4, 'double': 4}
        if address.space == PHYSICAL[0]:
            # Vulkan requires Aligned to cover the largest scalar element.
            natural.update(i64=8, double=8)
        halves = address.base in self.half_buffers and k not in ('half', 'i16', 'bfloat')
        if not halves and align >= natural.get(k, 1 << 30) or ordered:
            return self.access(inst, address, k, data, align)
        if k not in TYPES and k != 'vector' and not int_width(k):
            raise ValueError(f'unsupported memory operation on {k}')
        # Split odd widths and underaligned values into the largest aligned
        # pieces. Bytes outside the value must not be read or written.
        size = (self.bits(ty) + 7) // 8
        words = [self.const(0)] * ((size + 3) // 4) if data is None else self.to_words(ty, data)
        offset = 0
        while offset < size:
            place, known = field(offset)
            piece = min(2 if halves else 4, known)
            while piece > size - offset:
                piece //= 2
            index, shift = offset // 4, self.const(8 * (offset % 4))
            name = f'i{8 * piece}'
            if data is None:
                part = self.access(inst, place, name, None, known)
                if offset % 4:
                    part = self.op('BitwiseOr', words[index], self.op('ShiftLeftLogical', part, shift))
                words[index] = part
            else:
                part = words[index]
                if piece < 4:
                    part = self.op('BitFieldUExtract', part, shift, self.const(8 * piece))
                self.access(inst, place, name, part, known)
            offset += piece
        return self.from_words(ty, words) if data is None else None

    def physical_access(self, address, ty, data, align, volatile):
        # Integer registers narrower than a word are zero-extended. Convert
        # at the memory boundary so neighboring bytes are never touched.
        element = {'i8': '%byte', 'i16': '%short', 'i64': '%ulong'}.get(ty, TYPES[ty])
        self.needs_half |= element == '%h'
        self.needs_double |= element == '%d'
        ptr = self.physical_pointer(address.offset, element)
        npp = '|NonPrivatePointer' if self.use_vmm and not address.private else ''
        flags = ('Volatile|' if volatile else '') + f'Aligned{npp} {align}'
        if data is None:
            value = self.op('Load', ptr, flags, ty=element)
            if ty in ('i8', 'i16'):
                return self.op('UConvert', value)
            return self.op('Bitcast', value, ty='%wide') if ty == 'i64' else value
        if ty in ('i8', 'i16'):
            data = self.op('UConvert', data, ty=element)
        elif ty == 'i64':
            data = self.op('Bitcast', data, ty=element)
        self.body.append(f'OpStore {ptr} {data} {flags}')

    def access(self, inst, address, ty, data, align):
        volatile = ['Volatile'] if inst and llvm.GetVolatile(inst) else []
        suffix = ' Volatile' if volatile else ''
        if isinstance(address, tuple) and ty == 'i16' and data is None:
            return self.extract('%localSize', address[1])
        if not isinstance(address, Address):
            raise ValueError('unsupported memory address')
        if ty == 'bfloat':
            ty = 'i16'
        if align < {'i8': 1, 'i16': 2, 'half': 2}.get(ty, 4):
            raise ValueError('unaligned atomic access')
        wide = ty in ('i64', 'double')
        # Only loads and stores carry an ordering. Expanded memory intrinsics
        # reach here with their plain accesses.
        ordering = llvm.GetOrdering(inst) if inst and llvm.GetInstructionOpcode(inst) in (27, 28) else 0
        if address.space == PHYSICAL[0]:
            if not ordering:
                return self.physical_access(address, ty, data, align, volatile)
            if ty in ('i8', 'i16', 'half'):
                semantics = self.semantics(ordering, address.space, 'load' if data is None else 'store')
                if data is None:
                    aligned = self.op('BitwiseAnd', address.offset, self.const64(-4), ty='%ulong')
                    word = self.op('AtomicLoad', self.physical_pointer(aligned, '%u'), self.const(self.device_scope), semantics)
                    if self.vmm_sync and ordering in (4, 6, 7):
                        self.body.append(f'OpMemoryBarrier {self.const(self.device_scope)} {self.const(0x4042)}')
                    shift = self.op('BitwiseAnd', self.op('UConvert', address.offset), self.const(3))
                    bits = self.op('BitFieldUExtract', word, self.op('IMul', shift, self.const(8)),
                                   self.const(8 if ty == 'i8' else 16))
                    return self.to_half(bits) if ty == 'half' else bits
                if self.vmm_sync and ordering in (5, 6, 7):
                    self.body.append(f'OpMemoryBarrier {self.const(self.device_scope)} {self.const(0x2044)}')
                bits = self.half_bits(data) if ty == 'half' else data
                self.narrow_atomic(address, ty, lambda old: bits, semantics)
                return
        narrow = self.const(0)
        if ordering and ty in ('i8', 'i16', 'half') and address.space in ('StorageBuffer', 'Workgroup'):
            narrow = self.semantics(ordering, address.space, 'load' if data is None else 'store')
        elif ordering:
            if ty not in ('i32', 'float', 'i64', 'double') or (wide and align < 8):
                raise ValueError('expected an aligned 32- or 64-bit atomic access')
            ptr = self.atomic_pointer(address, wide)
            scope = self.const(2 if address.space == 'Workgroup' else self.device_scope)
            order = self.semantics(ordering, address.space,
                                   'load' if data is None else 'store')
            bits = '%ulong' if wide else '%u'
            phys_vmm = self.vmm_sync and address.space == PHYSICAL[0]
            if data is None:
                result = self.op('AtomicLoad', ptr, scope, order, ty=bits)
                if phys_vmm and ordering in (4, 6, 7):
                    self.body.append(f'OpMemoryBarrier {scope} {self.const(0x4042)}')
                return result if ty == 'i32' else self.op('Bitcast', result, ty=TYPES[ty])
            if phys_vmm and ordering in (5, 6, 7):
                self.body.append(f'OpMemoryBarrier {scope} {self.const(0x2044)}')
            val = data if ty == 'i32' else self.op('Bitcast', data, ty=bits)
            self.body.append(f'OpAtomicStore {ptr} {scope} {order} {val}')
            return
        mem_ops = list(volatile)
        if self.use_vmm and address.space in ('Workgroup', 'StorageBuffer'):
            mem_ops.append('NonPrivatePointer')
        mem_flags = ['|'.join(mem_ops)] if mem_ops else []
        mem_suffix = ' ' + mem_flags[0] if mem_flags else ''
        if address.base in self.wide_shared:
            p = self.atomic_pointer(address, True)
            if wide:
                if data is None:
                    return self.op('Bitcast', self.op('Load', p, *mem_flags, ty='%ulong'), ty=TYPES[ty])
                self.body.append(f'OpStore {p} {self.op("Bitcast", data, ty="%ulong")}{mem_suffix}')
                return
            shift = self.op('IMul', self.op('BitwiseAnd', address.offset, self.const(7)), self.const(8))
            width = self.const(8 if ty == 'i8' else 16 if ty in ('i16', 'half') else 32)
            if data is None:
                word = self.op('AtomicLoad', p, self.const(2), narrow, ty='%ulong')
                bits = self.op('UConvert', self.op('ShiftRightLogical', word, shift, ty='%ulong'))
                bits = self.op('BitFieldUExtract', bits, self.const(0), width)
                return (self.to_half(bits) if ty == 'half' else
                        self.op('Bitcast', bits, ty='%f') if ty == 'float' else bits)
            if ty == 'half':
                data = self.half_bits(data)
            elif ty == 'float':
                data = self.op('Bitcast', data)
            self.atomic_retry(p, self.const(2), None, data, (shift, width), wide=True, semantics=narrow)
            return
        if address.base in self.half_buffers:
            if ty not in ('half', 'i16'):
                raise ValueError(f'unsupported {ty} access through a half buffer')
            index = self.op('ShiftRightLogical', address.offset, self.const(1))
            p = self.op('AccessChain', address.base, self.const(0), index, ty='%halfPtr')
            if data is None:
                value = self.op('Load', p, *mem_flags, ty='%h')
                return self.half_bits(value) if ty == 'i16' else value
            value = self.to_half(data) if ty == 'i16' else data
            self.body.append(f'OpStore {p} {value}{mem_suffix}')
            return
        p = self.word_pointer(address)
        if wide:
            q = self.word_pointer(address, 1)
            if data is None:
                pair = self.pair(self.op('Load', p, *mem_flags), self.op('Load', q, *mem_flags))
                return self.op('Bitcast', pair, ty='%d') if ty == 'double' else pair
            if ty == 'double':
                data = self.op('Bitcast', data, ty='%wide')
            self.body.append(f'OpStore {p} {self.extract(data, 0)}{mem_suffix}')
            self.body.append(f'OpStore {q} {self.extract(data, 1)}{mem_suffix}')
        elif ty in ('i8', 'i16', 'half'):
            shift = self.op('BitwiseAnd', address.offset, self.const(3))
            shift = self.op('IMul', shift, self.const(8))
            width = self.const(8 if ty == 'i8' else 16)
            shared = address.space in ('StorageBuffer', 'Workgroup')
            scope = self.const(2 if address.space == 'Workgroup' else self.device_scope)
            if data is None:
                if address.space == 'Workgroup' and not ordering and not volatile:
                    self.needs_single_thread = True
                    self.const(1)
                    st_lbl, mt_lbl, merge = self.fresh(), self.fresh(), self.fresh()
                    self.body.extend([f'OpSelectionMerge {merge} None',
                                      f'OpBranchConditional %singleThread {st_lbl} {mt_lbl}'])
                    self.label(st_lbl)
                    w_st = self.op('Load', p, *mem_flags)
                    self.body.append(f'OpBranch {merge}')
                    self.label(mt_lbl)
                    w_mt = self.op('AtomicLoad', p, scope, narrow)
                    self.body.append(f'OpBranch {merge}')
                    self.label(merge)
                    word = self.op('Phi', w_st, st_lbl, w_mt, mt_lbl)
                else:
                    word = (self.op('AtomicLoad', p, scope, narrow) if shared
                            else self.op('Load', p, *mem_flags))
                bits = self.op('BitFieldUExtract', word, shift, width)
                return self.to_half(bits) if ty == 'half' else bits
            bits = self.half_bits(data) if ty == 'half' else data
            if shared:
                if not ordering and not volatile and address.space == 'Workgroup':
                    self.needs_single_thread = True
                    self.const(1)
                    st_lbl, mt_lbl, merge = self.fresh(), self.fresh(), self.fresh()
                    self.body.extend([f'OpSelectionMerge {merge} None',
                                      f'OpBranchConditional %singleThread {st_lbl} {mt_lbl}'])
                    self.label(st_lbl)
                    word = self.op('BitFieldInsert', self.op('Load', p, *mem_flags), bits, shift, width)
                    self.body.extend([f'OpStore {p} {word}{mem_suffix}', f'OpBranch {merge}'])
                    self.label(mt_lbl)
                    self.atomic_retry(p, scope, None, bits, (shift, width), semantics=narrow)
                    self.body.append(f'OpBranch {merge}')
                    self.label(merge)
                else:
                    self.atomic_retry(p, scope, None, bits, (shift, width), semantics=narrow)
            elif address.space == 'Private':
                word = self.op('BitFieldInsert', self.op('Load', p), bits, shift, width)
                self.body.append(f'OpStore {p} {word}{suffix}')
            else:
                raise ValueError('store to read-only memory')
        elif ty in ('float', 'i32', 'packed'):
            if data is None:
                word = self.op('Load', p, *mem_flags)
                return self.op('Bitcast', word, ty='%f') if ty == 'float' else word
            word = self.op('Bitcast', data) if ty == 'float' else data
            self.body.append(f'OpStore {p} {word}{mem_suffix}')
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

    def lane_permute(self, name, args):
        # DPP operates on 16-lane rows. DS bitmask mode permutes each
        # 32-lane group independently, including on wave64 hardware.
        self.subgroup_ops |= 0x11
        self.min_warp = max(self.min_warp, 32)
        valid = []
        if name.endswith('swizzle'):
            value, mask = args
            mask = llvm.ConstIntGetZExtValue(mask)
            if mask & 0x8000:
                ctrl = mask & 255
            else:
                and_mask = mask & 31
                or_mask = (mask >> 5) & 31
                xor_mask = (mask >> 10) & 31
                if and_mask == 31 and or_mask == 0:
                    return self.op('GroupNonUniformShuffleXor', self.const(3),
                                   self.value(value), self.const(xor_mask))
                lane = self.op('Load', '%laneId')
                src = self.op('BitwiseAnd', lane, self.const(mask | ~31))
                src = self.op('BitwiseOr', src, self.const(or_mask))
                src = self.op('BitwiseXor', src, self.const(xor_mask))
                return self.op('GroupNonUniformShuffle', self.const(3), self.value(value), src)
        lane = self.op('Load', '%laneId')
        if not name.endswith('swizzle'):
            old, value, *imm = args
            ctrl, rows, banks, bound = map(llvm.ConstIntGetZExtValue, imm)
            for mask, shift in ((rows, 4), (banks, 0)):
                if mask != 15:
                    idx = self.op('BitFieldUExtract', lane, self.const(shift), self.const(2))
                    bit = self.op('BitFieldUExtract', self.const(mask), idx, self.const(1))
                    valid.append(self.op('INotEqual', bit, self.const(0), ty='%bool'))
        if ctrl < 256:
            idx = self.op('BitwiseAnd', lane, self.const(3))
            pos = self.op('BitFieldUExtract', self.const(ctrl), self.op('IAdd', idx, idx), self.const(2))
            src = self.op('BitFieldInsert', lane, pos, self.const(0), self.const(2))
        elif ctrl in (0x140, 0x141):
            src = self.op('BitwiseXor', lane, self.const(15 if ctrl == 0x140 else 7))
        elif 0x100 <= ctrl < 0x130:
            pos = self.op('BitwiseAnd', lane, self.const(15))
            index = self.op('IAdd' if ctrl < 0x110 else 'ISub', pos, self.const(ctrl & 15))
            if ctrl < 0x120:
                valid.append(self.op('ULessThan', index, self.const(16), ty='%bool'))
            src = self.op('BitFieldInsert', lane, index, self.const(0), self.const(4))
        else:
            raise ValueError(f'unsupported DPP control {ctrl:#x}')
        result = self.op('GroupNonUniformShuffle', self.const(3), self.value(value), src)
        for cond in reversed(valid):
            result = self.op('Select', cond, result, self.value(old))
        return result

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

    def packed_dot(self, name, args, *, signed_a=None, signed_b=None):
        # OCKL's gfx11 fallback accumulates the packed product in one
        # word, then optionally saturates the final add to the accumulator.
        # Fold constant packed lanes (e.g. 0x01010101 byte-sum in Q4_K).
        raw_x, raw_y = args[0], args[1]
        x, y, acc, saturate = map(self.value, args)
        signed = name.startswith('__ockl_s')
        sa = signed if signed_a is None else signed_a
        sb = signed if signed_b is None else signed_b
        bits = 32 // int(name[-1])
        mask = (1 << bits) - 1
        sign_bit = 1 << (bits - 1)
        cx = self.constant_int(raw_x) if llvm.IsAConstantInt(raw_x) else None
        cy = self.constant_int(raw_y) if llvm.IsAConstantInt(raw_y) else None
        dot = None
        op_a = 'BitFieldSExtract' if sa else 'BitFieldUExtract'
        op_b = 'BitFieldSExtract' if sb else 'BitFieldUExtract'
        for shift in range(0, 32, bits):
            def lane_const(c, is_signed):
                if c is None:
                    return None
                val = (c >> shift) & mask
                return val - (1 << bits) if is_signed and (val & sign_bit) else val
            ka, kb = lane_const(cx, sa), lane_const(cy, sb)
            if ka == 0 or kb == 0:
                continue
            if ka is not None and kb is not None:
                product = self.const(ka * kb)
            elif ka == 1:
                product = self.op(op_b, y, self.const(shift), self.const(bits))
            elif kb == 1:
                product = self.op(op_a, x, self.const(shift), self.const(bits))
            elif ka == -1:
                product = self.op('SNegate', self.op(op_b, y, self.const(shift), self.const(bits)))
            elif kb == -1:
                product = self.op('SNegate', self.op(op_a, x, self.const(shift), self.const(bits)))
            else:
                a = self.const(ka) if ka is not None else self.op(op_a, x, self.const(shift), self.const(bits))
                b = self.const(kb) if kb is not None else self.op(op_b, y, self.const(shift), self.const(bits))
                product = self.op('IMul', a, b)
            dot = product if dot is None else self.op('IAdd', dot, product)
        if dot is None:
            dot = self.const(0)
        if acc == self.const(0):
            return dot
        total = self.op('IAdd', dot, acc)
        if saturate == '%false':
            return total
        if sa or sb:
            # Signed overflow flips the sign relative to both operands.
            flips = self.op('BitwiseAnd', self.op('BitwiseXor', total, dot),
                            self.op('BitwiseXor', total, acc))
            overflow = self.op('SLessThan', flips, self.const(0), ty='%bool')
            limit = self.op('BitwiseXor', self.op('ShiftRightArithmetic', acc, self.const(31)),
                            self.const(0x7fffffff))
        else:
            overflow = self.op('ULessThan', total, acc, ty='%bool')
            limit = self.const(-1)
        clamp = overflow if saturate == '%true' else self.op('LogicalAnd', saturate, overflow, ty='%bool')
        return self.op('Select', clamp, limit, total)

    def workgroup_reduce(self, operation, value):
        # Reuse one scratch word even in loops. Every invocation must read
        # the result before lane zero can reset it for the next collective.
        if self.reduction is None:
            self.reduction = self.allocation('Workgroup', 1)
        p = self.word_pointer(self.reduction)
        scope, relaxed = self.const(2), self.const(0)
        barrier = f'OpControlBarrier {scope} {scope} {self.const(0x6148 if self.vmm_sync else 0x148)}'
        npp = ['NonPrivatePointer'] if self.use_vmm else []
        npp_suffix = ' NonPrivatePointer' if self.use_vmm else ''
        first = self.op('IEqual', self.op('Load', '%localIndex'), relaxed, ty='%bool')
        init, merge = self.fresh(), self.fresh()
        self.body.extend([f'OpSelectionMerge {merge} None',
                          f'OpBranchConditional {first} {init} {merge}'])
        self.label(init)
        identity = self.const(-1 if operation == 'And' else 0)
        self.body.extend([f'OpStore {p} {identity}{npp_suffix}', f'OpBranch {merge}'])
        self.label(merge)
        self.body.append(barrier)
        self.op('Atomic' + operation, p, scope, relaxed, value)
        self.body.append(barrier)
        result = self.op('Load', p, *npp)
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

    def group_id(self, axis):
        result = self.extract(self.op('Load', '%groupId', ty='%xyz'), axis)
        return self.op('IAdd', result, self.origin[axis]) if self.needs_stack else result

    def inline_assembly(self, v, callee):
        length = ct.c_size_t()
        text = ct.string_at(llvm.GetInlineAsmAsmString(callee, ct.byref(length)), length.value)
        ptx = b''.join(text.split())
        if ptx == b'mov.u32$0,%smid;' and kind(v) == 'i32' and llvm.GetNumOperands(v) == 1:
            # Vulkan does not expose an SM number. Use a stable workgroup bucket.
            return self.op('BitwiseAnd', self.group_id(0), self.const(127))
        load = ptx == b'ld.acquire.gpu.global.u32$0,[$1];'
        store = ptx == b'st.release.gpu.global.u32[$0],$1;'
        if (load or store) and self.bda:
            args = operands(v)[:-1]
            if ((load and len(args) == 1 and kind(v) == 'i32') or
                    (store and len(args) == 2 and kind(v) == 'void' and kind(args[1]) == 'i32')):
                addr = self.value(args[0])
                if kind(args[0]) == 'i64':
                    addr = Address(*PHYSICAL, self.op('Bitcast', addr, ty='%ulong'))
                if isinstance(addr, Address) and addr.space == PHYSICAL[0]:
                    ptr = self.atomic_pointer(addr, False)
                    scope = self.const(self.device_scope)
                    order = self.semantics(4 if load else 5, addr.space)
                    # Emit an explicit QueueFamily/Device memory barrier so weakly-ordered
                    # GPUs (RADV GFX11 / AGX) flush prior non-atomic BDA stores before
                    # release and invalidate L0/L1 after acquire.
                    if load:
                        res = self.op('AtomicLoad', ptr, scope, order)
                        self.body.append(f'OpMemoryBarrier {scope} {self.const(0x4042 if self.vmm_sync else 0x42)}')
                        return res
                    self.body.append(f'OpMemoryBarrier {scope} {self.const(0x2044 if self.vmm_sync else 0x44)}')
                    self.body.append(f'OpAtomicStore {ptr} {scope} {order} {self.value(args[1])}')
                    return
        if text.strip() == b'v_dot2_f32_f16 $0, $1, $2, $0' and kind(v) == 'float':
            a, b, c, _ = operands(v)
            x, y = [self.op('ExtInst', '%glsl', 'UnpackHalf2x16', self.value(t), ty='%fpair')
                    for t in (a, b)]
            return self.op('FAdd', self.op('Dot', x, y, ty='%f'), self.value(c), ty='%f')
        # An empty statement or a hardware no-op only constrains Clang's
        # scheduling, which has already happened.
        if kind(v) != 'void' or not re.fullmatch(rb'(\s|;|[sv]_nop(\s+\d+)?)*', text):
            raise ValueError('unsupported inline assembly')

    def call(self, v):
        callee = llvm.GetCalledValue(v)
        if llvm.IsAInlineAsm(callee):
            return self.inline_assembly(v, callee)
        return self.intrinsic(v, llvm.GetValueName(callee).decode(), operands(v)[:-1], kind(v))

    def widened_half(self, v, name, args, result):
        # Evaluate through FP32, whose precision exceeds twice FP16's.
        wide = []
        for arg in args:
            if kind(arg) == 'half':
                key = object()
                self.values[key] = self.op('FConvert', self.value(arg), ty='%f')
                arg = key
            wide.append(arg)
        value = self.intrinsic(v, name, wide, 'float' if result == 'half' else result)
        if isinstance(value, tuple):
            return self.narrow_half(value[0]), *value[1:]
        return self.narrow_half(value) if result == 'half' else value

    def needs_clock_barrier(self, v):
        # Only a pure delay loop (no stores, atomics, fences, barriers,
        # collectives, volatile/ordered loads, or calls) needs an explicit
        # OpMemoryBarrier to stop Mesa from optimizing away the spin loop.
        b = llvm.GetInstructionParent(v)
        enclosing = [body for body in self.cfg.loops.values() if b in body]
        if not enclosing:
            return False
        loop_body = min(enclosing, key=len)
        clock_and_noop = (
            b'llvm.readsteadycounter', b'llvm.readcyclecounter',
            b'llvm.amdgcn.s.memrealtime', b'llvm.amdgcn.s.memtime',
            b'llvm.amdgcn.s.sleep', b'llvm.lifetime.start.p5',
            b'llvm.lifetime.end.p5', b'llvm.assume',
            b'llvm.experimental.noalias.scope.decl', b'llvm.donothing',
            b'llvm.amdgcn.sched.group.barrier', b'llvm.amdgcn.sched.barrier',
        )
        for m in loop_body:
            for inst in self.cfg.instructions[m]:
                op = llvm.GetInstructionOpcode(inst)
                if op in (28, 55, 56, 57):  # store, fence, cmpxchg, atomicrmw
                    return False
                if op == 27 and (llvm.GetVolatile(inst) or llvm.GetOrdering(inst)):
                    return False
                if op == 45:  # call
                    callee = llvm.GetCalledValue(inst)
                    if llvm.IsAInlineAsm(callee):
                        return False
                    cname = llvm.GetValueName(callee) if callee else b''
                    if cname.startswith((b'__aurora_trampoline_', b'llvm.amdgcn.s.barrier',
                                         b'llvm.amdgcn.wave.barrier', b'aurora_shuffle',
                                         b'aurora_ballot', b'aurora_any', b'aurora_all',
                                         b'__ockl_wgred_', b'__ockl_grid_sync',
                                         b'__ockl_wfany_', b'__ockl_wfall_',
                                         b'llvm.amdgcn.ballot.', b'llvm.amdgcn.wmma.')):
                        return False
                    if cname not in clock_and_noop and cname.decode() not in DISCARDED:
                        # Any other call that is not a pure math intrinsic could have effects;
                        # keep the check conservative only for unknown/side-effecting calls.
                        if not (cname.startswith((b'llvm.', b'__ocml_', b'__ockl_'))):
                            return False
        return True

    def intrinsic(self, v, name, args, result):
        name = name.removeprefix(NATIVE_PREFIX)
        if name.startswith('llvm.amdgcn.wmma.'):
            if not self.wmma:
                raise ValueError('WMMA requires a native gfx1100 wave32 bundle')
            return Vector(self.wmma.lower(name, args))
        if name in ('llvm.lifetime.start.p5', 'llvm.lifetime.end.p5', 'llvm.assume',
                    'llvm.experimental.noalias.scope.decl', 'llvm.donothing'):
            return
        if name in DISCARDED:
            # Vulkan cannot abort the host. Continue as with NDEBUG.
            return
        if name == '__ockl_grid_sync' and all(
                inst == v for block in self.cfg.instructions.values() for inst in block):
            # A bare grid rendezvous cannot communicate anything.
            return
        if name in ('llvm.amdgcn.s.sleep', 'llvm.trap', 'llvm.amdgcn.sched.group.barrier',
                    'llvm.amdgcn.sched.barrier'):
            return
        if name in ('llvm.readsteadycounter', 'llvm.readcyclecounter',
                    'llvm.amdgcn.s.memrealtime', 'llvm.amdgcn.s.memtime'):
            # A logical clock per invocation. Keep the carry across reads,
            # including when the counter is in a nested delay loop.
            if not self.counter:
                self.counter = True
                storage = 'Private' if len(self.graphs) > 1 else 'Function'
                self.declarations.extend([f'%ticksPtr = OpTypePointer {storage} %wide',
                                          '%zeroTicks = OpConstantNull %wide'])
            old = self.op('Load', '%ticks', 'Volatile', ty='%wide')
            step = self.pair(self.const(100), self.const(0))
            ticks = self.wide('IAdd', old, step)
            self.body.append(f'OpStore %ticks {ticks} Volatile')
            if self.needs_clock_barrier(v):
                # Mesa removes a delay loop without side effects. A subgroup
                # AcquireRelease | UniformMemory barrier keeps it. The step holds
                # 5e9 ticks, the longest delay hip-tests asks for, to about 2 s.
                self.body.append(f'OpMemoryBarrier {self.const(3)} {self.const(0x48)}')
            return ticks
        if name == 'printf':
            return self.const(0)
        if name == 'llvm.amdgcn.implicitarg.ptr':
            return 'implicit'
        if name.startswith('__aurora_trampoline_'):
            ok = self.op('FunctionCall', '%trampoline', self.value(args[0]), self.value(args[1]),
                         *self.captures, ty='%bool')
            valid, overflow = self.fresh(), self.fresh()
            self.body.extend([f'OpSelectionMerge {valid} None', f'OpBranchConditional {ok} {valid} {overflow}'])
            self.label(overflow)
            self.body.append('OpReturn')
            self.label(valid)
            return
        if name == '__aurora_stack_base':
            return self.stack_base
        if name == '__aurora_stack_size':
            return self.stack_size
        if name == 'llvm.amdgcn.wave.barrier':
            self.subgroup_ops |= 1
            self.body.append(f'OpControlBarrier {self.const(3)} {self.const(3)} {self.const(0x6148 if self.vmm_sync else 0x148)}')
            return
        if name == 'llvm.amdgcn.s.barrier':
            # AcquireRelease | WorkgroupMemory | UniformMemory, Workgroup scope.
            # Under Vulkan memory model, make non-private BDA accesses available/visible too.
            self.body.append(f'OpControlBarrier {self.const(2)} {self.const(2)} {self.const(0x6148 if self.vmm_sync else 0x148)}')
            return
        for intrinsic, var in [('workitem', '%localId'), ('workgroup', '%groupId')]:
            if name in [f'llvm.amdgcn.{intrinsic}.id.{axis}' for axis in 'xyz']:
                axis = 'xyz'.index(name[-1])
                if intrinsic == 'workgroup':
                    return self.group_id(axis)
                return self.extract(self.op('Load', var, ty='%xyz'), axis)
        if name == '__ockl_get_num_groups':
            axis = llvm.GetOperand(v, 0)
            if llvm.IsAConstantInt(axis):
                if self.needs_stack:
                    return self.pair(self.grid[llvm.ConstIntGetZExtValue(axis)], self.const(0))
                groups = self.op('Load', '%groups', ty='%xyz')
                return self.pair(self.extract(groups, llvm.ConstIntGetZExtValue(axis)), self.const(0))
        if name in ('llvm.amdgcn.sdot4', 'llvm.amdgcn.udot4'):
            return self.packed_dot('__ockl_' + name.split('.')[-1], args)
        if name in ('llvm.amdgcn.sudot4', 'llvm.amdgcn.sudot8'):
            sa, a, sb, b, acc, sat = args
            return self.packed_dot('__ockl_sdot' + name[-1], [a, b, acc, sat],
                                   signed_a=bool(self.constant_int(sa)),
                                   signed_b=bool(self.constant_int(sb)))
        if name == 'llvm.amdgcn.alignbyte':
            hi, lo, selector = args
            hi_v, lo_v = self.value(hi), self.value(lo)
            if llvm.IsAConstantInt(selector):
                shift = (llvm.ConstIntGetZExtValue(selector) & 3) * 8
                if not shift:
                    return lo_v
                return self.op('BitwiseOr',
                               self.op('ShiftRightLogical', lo_v, self.const(shift)),
                               self.op('ShiftLeftLogical', hi_v, self.const(32 - shift)))
            sel = self.op('BitwiseAnd', self.value(selector), self.const(3))
            bits = self.op('ShiftLeftLogical', sel, self.const(3))
            combined = self.op('BitwiseOr',
                               self.op('ShiftRightLogical', lo_v, bits),
                               self.op('ShiftLeftLogical', hi_v, self.op('ISub', self.const(32), bits)))
            return self.op('Select', self.op('IEqual', sel, self.const(0), ty='%bool'), lo_v, combined)
        if name == 'llvm.amdgcn.perm':
            hi, lo, selector = args
            result = self.const(0)
            for shift in range(0, 32, 8):
                index = ((llvm.ConstIntGetZExtValue(selector) >> shift) & 255
                         if llvm.IsAConstantInt(selector) else None)
                if index is None:
                    idx = self.op('BitFieldUExtract', self.value(selector), self.const(shift), self.const(8))
                    def choose(bit, yes, no):
                        flag = self.op('BitwiseAnd', idx, self.const(bit))
                        return self.op('Select', self.op('INotEqual', flag, self.const(0), ty='%bool'), yes, no)
                    word = choose(4, self.value(hi), self.value(lo))
                    pos = self.op('ShiftLeftLogical', self.op('BitwiseAnd', idx, self.const(3)), self.const(3))
                    byte = self.op('BitFieldUExtract', word, pos, self.const(8))
                    sign = self.op('BitFieldSExtract', choose(2, self.value(hi), self.value(lo)),
                                   choose(1, self.const(31), self.const(15)), self.const(1))
                    special = self.op('Select', self.op('IEqual', idx, self.const(12), ty='%bool'),
                                      self.const(0), self.const(255))
                    special = self.op('Select', self.op('ULessThan', idx, self.const(12), ty='%bool'),
                                      sign, special)
                    byte = self.op('Select', self.op('ULessThan', idx, self.const(8), ty='%bool'),
                                   byte, special)
                elif index < 8:
                    byte = self.op('BitFieldUExtract', self.value(hi if index >= 4 else lo),
                                   self.const((index & 3) * 8), self.const(8))
                elif index < 12:
                    byte = self.op('BitFieldSExtract', self.value(hi if index >= 10 else lo),
                                   self.const(31 if index & 1 else 15), self.const(1))
                else:
                    byte = self.const(0 if index == 12 else 255)
                result = self.op('BitFieldInsert', result, byte, self.const(shift), self.const(8))
            return result
        if name in ('llvm.amdgcn.permlanex16.i32', 'llvm.amdgcn.permlane16.i32'):
            # Two packed dwords select a source column for each lane.
            # The X variant reads the neighboring row of the same wave32.
            self.subgroup_ops |= 0x11
            self.min_warp = max(self.min_warp, 32)
            lane = self.op('Load', '%laneId')
            upper = self.op('INotEqual', self.op('BitwiseAnd', lane, self.const(8)),
                            self.const(0), ty='%bool')
            table = self.op('Select', upper, self.value(args[3]), self.value(args[2]))
            shift = self.op('ShiftLeftLogical', self.op('BitwiseAnd', lane, self.const(7)), self.const(2))
            column = self.op('BitFieldUExtract', table, shift, self.const(4))
            src = self.op('BitFieldInsert', lane, column, self.const(0), self.const(4))
            if 'permlanex' in name:
                src = self.op('BitwiseXor', src, self.const(16))
            return self.op('GroupNonUniformShuffle', self.const(3), self.value(args[1]), src)
        if name in ('llvm.amdgcn.update.dpp.i32', 'llvm.amdgcn.ds.swizzle'):
            return self.lane_permute(name, args)
        if name in ('__ockl_sdot2', '__ockl_sdot4', '__ockl_sdot8',
                    '__ockl_udot2', '__ockl_udot4', '__ockl_udot8'):
            return self.packed_dot(name, args)
        if name in ('aurora_any', 'aurora_all', 'aurora_ballot', 'llvm.amdgcn.ballot.i32',
                    'llvm.amdgcn.ballot.i64'):
            predicate = self.value(args[0])
            if 'ballot' in name:
                self.subgroup_ops |= 0x09  # BASIC | BALLOT, up to 64 lanes.
                mask = self.op('GroupNonUniformBallot', self.const(3), predicate, ty='%mask')
                if result == 'i32':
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
            return result if result == 'i1' else self.op('Select', result, self.const(1), self.const(0))
        if name in ('llvm.amdgcn.mbcnt.lo', 'llvm.amdgcn.mbcnt.hi',
                    'aurora_mbcnt_lo', 'aurora_mbcnt_hi'):
            # Count preceding lanes in one half of the mask. RADV's native
            # subgroups can have 64 lanes, unlike Clang's gfx1151 target.
            self.subgroup_ops |= 0x11
            mask, initial = map(self.value, args)
            lane = self.op('Load', '%laneId')
            if name.endswith('hi'):
                lane = self.op('ISub', self.op('ExtInst', '%glsl', 'UMax', lane, self.const(32)),
                               self.const(32))
            count = self.op('ExtInst', '%glsl', 'UMin', lane, self.const(32))
            lower = self.op('BitFieldUExtract', self.const(-1), self.const(0), count)
            return self.op('IAdd', initial, self.op('BitCount', self.op('BitwiseAnd', lower, mask)))
        if name.startswith('llvm.amdgcn.readfirstlane'):
            self.subgroup_ops |= 0x09
            return self.op('GroupNonUniformBroadcastFirst', self.const(3), self.value(args[0]),
                           ty=TYPES[result])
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
        match = re.fullmatch(r'llvm\.([us](?:add|sub))\.sat\.(i\d+)', name)
        if match and name != 'llvm.usub.sat.i32' and int_width(match[2]) <= 64:
            return self.saturate(match[1], match[2], *map(self.value, args))
        match = re.fullmatch(r'llvm\.([us])(max|min)\.(i\d+)', name)
        if match and int_width(match[3]) not in (32, 64) and int_width(match[3]) <= 64:
            a, b = map(self.value, args)
            pred = match[1].upper() + ('GreaterThan' if match[2] == 'max' else 'LessThan')
            ty = match[3]
            return self.select(TYPES[ty], self.compare_int(pred, ty, a, b), a, b)
        match = re.fullmatch(r'llvm\.abs\.(i\d+)', name)
        if match and int_width(match[1]) <= 64:
            ty, value = match[1], self.value(args[0])
            zero = self.pair(self.const(0), self.const(0)) if wide_int(ty) else self.const(0)
            negative = self.compare_int('SLessThan', ty, value, zero)
            negated = (self.wide('ISub', zero, value) if wide_int(ty) else self.op('ISub', zero, value))
            return self.select(TYPES[ty], negative, self.mask(ty, negated), value)
        match = re.fullmatch(r'llvm\.([us])cmp\.(i\d+)\.(i\d+)', name)
        if match and int_width(match[2]) <= 64 and int_width(match[3]) <= 32:
            sign, (_, ty, _), (a, b) = match[1].upper(), match.groups(), map(self.value, args)
            less = self.compare_int(sign + 'LessThan', ty, a, b)
            more = self.compare_int(sign + 'GreaterThan', ty, a, b)
            return self.op('Select', less, self.mask(result, self.const(-1)),
                           self.op('Select', more, self.const(1), self.const(0)))
        match = re.fullmatch(r'llvm\.([us])(add|sub|mul)\.with\.overflow\.(i\d+)', name)
        if match and int_width(match[3]) <= 64:
            # The exact result fits twice the width.
            sign, op, ty = match.groups()
            width, full = int_width(ty), f'i{2 * int_width(ty)}'
            extend = 32 if sign == 's' else 31
            a, b = (self.integer_words(full, self.cast_int(extend, ty, full, self.value(x)))
                    for x in args)
            opcode = {'add': 'IAdd', 'sub': 'ISub', 'mul': 'IMul'}[op]
            exact = self.words_binary(opcode, full, a, b)
            low = self.cast_int(30, full, ty, exact)
            again = self.cast_int(extend, ty, full, low)
            return low, self.words_compare('INotEqual', full, self.integer_words(full, exact),
                                           self.integer_words(full, again))
        match = re.fullmatch(r'llvm\.fsh([lr])\.(i\d+)', name)
        if match and int_width(match[2]) in (8, 16, 64, 128):
            # Shift the concatenation and take one half of it.
            ty, width = match[2], int_width(match[2])
            full = f'i{2 * width}'
            a, b, count = map(self.value, args)
            pair = self.integer_words(full, self.cast_int(31, ty, full, b))
            high = self.integer_words(full, self.cast_int(31, ty, full, a))
            pair = self.words_binary('BitwiseOr', full, pair,
                                     self.words_shift('ShiftLeftLogical', full, high, width))
            count = self.integer_words(ty, count)
            count[0] = self.op('BitwiseAnd', count[0], self.const(width - 1))
            opcode = 'ShiftLeftLogical' if match[1] == 'l' else 'ShiftRightLogical'
            shifted = self.words_binary(opcode, full, self.integer_words(full, pair), count)
            if match[1] == 'l':
                shifted = self.integer(full, self.words_shift(
                    'ShiftRightLogical', full, self.integer_words(full, shifted), width))
            return self.cast_int(30, full, ty, shifted)
        match = re.fullmatch(r'llvm\.(bswap|ctpop|ctlz|cttz|bitreverse)\.(i\d+)', name)
        if match and (match[1] == 'bswap' or int_width(match[2]) < 32) and int_width(match[2]) <= 64:
            return self.bit_count(match[1], match[2], self.value(args[0]))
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
            return self.directed_wide(name, self.value(args[0]), TYPES[result])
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
        if name in ('llvm.amdgcn.rcp.f64', 'llvm.amdgcn.rcp.f16'):
            one = self.op('FConvert', self.op('Bitcast', self.const(0x3f800000), ty='%f'), ty=TYPES[result])
            return self.op('FDiv', one, self.value(args[0]), ty=TYPES[result])
        if name.startswith('llvm.canonicalize.'):
            return self.value(args[0])
        if name.startswith(('llvm.amdgcn.fract.', 'llvm.minimumnum.', 'llvm.maximumnum.',
                            'llvm.minimum.', 'llvm.maximum.')) and result in ('float', 'double', 'half'):
            ty, values = TYPES[result], list(map(self.value, args))
            if '.fract.' in name:
                return self.op('ExtInst', '%glsl', 'Fract', *values, ty=ty)
            low = 'min' in name.split('.')[1]
            value = self.op('ExtInst', '%glsl', 'NMin' if low else 'NMax', *values, ty=ty)
            if name.startswith(('llvm.minimum.', 'llvm.maximum.')):
                # Unlike the IEEE 754-2008 pair these propagate either NaN.
                nan = self.op('LogicalOr', *(self.op('IsNan', x, ty='%bool') for x in values), ty='%bool')
                value = self.op('Select', nan, self.op('FAdd', *values, ty=ty), value, ty=ty)
            return value
        if name == 'llvm.frexp.f64.i32':
            if not self.frexp64:
                self.frexp64 = True
                self.declarations.append('%frexp64 = OpTypeStruct %d %u')
            pair = self.op('ExtInst', '%glsl', 'FrexpStruct', self.value(args[0]), ty='%frexp64')
            return self.op('CompositeExtract', pair, '0', ty='%d'), self.extract(pair, 1)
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
            return self.round_away(self.value(args[0]), TYPES[result])
        if name == 'llvm.is.fpclass.f64':
            return self.fpclass(*map(self.value, args), double=True)
        if name in ('__ocml_fmod_f64', '__ocml_fmod_f16'):
            return self.op('FRem', *map(self.value, args), ty=TYPES[result])
        if name.endswith(('_f64', '.f64', '_f16', '.f16')) or name == 'llvm.ldexp.f64.i32':
            base = name.replace('f64', 'f32').replace('f16', 'f32')
            op = EXT_INST.get(base)
            ty = TYPES[result]
            if base in ('__ocml_add_rte_f32', '__ocml_sub_rte_f32', '__ocml_mul_rte_f32',
                        '__ocml_div_rte_f32'):
                result = self.op('F' + base.split('_')[3].capitalize(), *map(self.value, args), ty=ty)
                self.decorations.append(f'OpDecorate {result} NoContraction')
                return result
            if op in EXACT:
                return self.fused(name, self.op('ExtInst', '%glsl', op, *map(self.value, args), ty=ty))
            # GLSL.std.450 restricts transcendental operations to 16/32 bits.
            # Widen the result after the FP32 approximation.
            if op:
                vals = [self.op('FConvert', self.value(a), ty='%f') for a in args]
                return self.op('FConvert', self.op('ExtInst', '%glsl', op, *vals, ty='%f'), ty=ty)
        if name in EXT_INST:
            return self.fused(name, self.op('ExtInst', '%glsl', EXT_INST[name],
                                            *map(self.value, args), ty=TYPES[result]))
        if re.fullmatch(r'llvm\.[\w.]+\.f16(\.i\d+)?|__ocml_\w+_f16', name):
            return self.widened_half(v, name.replace('f16', 'f32'), args, result)
        raise ValueError(f'unsupported call to {name}')

    def cast_int(self, opcode, src, dst, a):
        width, target = int_width(src), int_width(dst)
        if width == 1:
            words = [self.op('Select', a, self.const(-1 if opcode == 32 else 1), self.const(0))]
        else:
            words = self.integer_words(src, a)
            if opcode == 32 and width % 32:
                words[-1] = self.op('BitFieldSExtract', words[-1], self.const(0), self.const(width % 32))
        if target > 32 * len(words):
            fill = self.op('ShiftRightArithmetic', words[-1], self.const(31)) if opcode == 32 else self.const(0)
            words.extend([fill] * ((target + 31) // 32 - len(words)))
        if opcode == 31 and target <= 64:  # Already zero-extended.
            return words[0] if target <= 32 else self.pair(*words[:2])
        return self.integer(dst, words)

    def compare_int(self, cmp, ty, a, b):
        width = int_width(ty)
        if width > 64:
            return self.words_compare(cmp, ty, a, b)
        if cmp.startswith('S') and width not in (32, 64):
            full = 'i64' if width > 32 else 'i32'
            a, b = (self.cast_int(32, ty, full, x) for x in (a, b))
        return self.wide_compare(cmp, a, b) if width > 32 else self.op(cmp, a, b, ty='%bool')

    def bit_count(self, op, ty, value):
        width = int_width(ty)
        words = self.integer_words(ty, value)
        if op == 'bswap':
            def swap(x):
                x = self.op('BitReverse', x)
                a = self.op('BitwiseAnd', self.op('ShiftRightLogical', x, self.const(4)), self.const(0x0f0f0f0f))
                b = self.op('ShiftLeftLogical', self.op('BitwiseAnd', x, self.const(0x0f0f0f0f)), self.const(4))
                x = self.op('BitwiseOr', a, b)
                a = self.op('BitwiseAnd', self.op('ShiftRightLogical', x, self.const(2)), self.const(0x33333333))
                b = self.op('ShiftLeftLogical', self.op('BitwiseAnd', x, self.const(0x33333333)), self.const(2))
                x = self.op('BitwiseOr', a, b)
                a = self.op('BitwiseAnd', self.op('ShiftRightLogical', x, self.const(1)), self.const(0x55555555))
                b = self.op('ShiftLeftLogical', self.op('BitwiseAnd', x, self.const(0x55555555)), self.const(1))
                return self.op('BitwiseOr', a, b)
            words = [swap(x) for x in reversed(words)]
            if width % 32:
                words = self.words_shift('ShiftRightLogical', f'i{32 * len(words)}', words, -width % 32)
            return self.integer(ty, words)
        bits, = words
        if op == 'ctpop':
            return self.op('BitCount', bits)
        if op == 'bitreverse':
            return self.op('ShiftRightLogical', self.op('BitReverse', bits), self.const(32 - width))
        if op == 'cttz':
            bits = self.op('BitReverse', bits)
            limit = self.const(width)
            msb = self.op('ExtInst', '%glsl', 'FindUMsb', bits)
            return self.op('ExtInst', '%glsl', 'UMin', self.op('ISub', self.const(31), msb), limit)
        msb = self.op('ExtInst', '%glsl', 'FindUMsb', bits)
        return self.op('ISub', self.const(width - 1), msb)

    def fence(self, v):
        # Fences order the invocation's own accesses without a rendezvous.
        # Vulkan has no sequential consistency, so use acquire-release.
        scopes = dict.fromkeys(('', 'cluster', 'agent'), self.device_scope)
        scopes.update(workgroup=2, wavefront=3)
        name = scope_name(v)
        if name == 'singlethread':
            return
        if name not in scopes:
            raise ValueError(f'unsupported fence scope {name}')
        order = {4: 2, 5: 4, 6: 8, 7: 8}[llvm.GetOrdering(v)]
        if name == 'workgroup' and order in (2, 4):
            # Clang brackets s.barrier with a release/acquire pair. Our
            # control barrier already provides both semantics at that scope.
            adjacent = llvm.GetNextInstruction(v) if order == 4 else llvm.GetPreviousInstruction(v)
            if (adjacent and llvm.GetInstructionOpcode(adjacent) == 45 and
                    llvm.GetValueName(llvm.GetCalledValue(adjacent)) == b'llvm.amdgcn.s.barrier'):
                return
        # UniformMemory | WorkgroupMemory, covering both HIP address spaces.
        # Under Vulkan memory model, include MakeAvailable/MakeVisible so non-private
        # PhysicalStorageBuffer loads/stores synchronize across workgroups.
        av = 0
        if self.vmm_sync:
            if order in (4, 8):
                av |= 0x2000  # MakeAvailable
            if order in (2, 8):
                av |= 0x4000  # MakeVisible
        self.body.append(f'OpMemoryBarrier {self.const(scopes[name])} {self.const(order | 0x140 | av)}')

    def compare_pointers(self, pred, a, b):
        cmp = ('IEqual', 'INotEqual', 'UGreaterThan', 'UGreaterThanEqual',
               'ULessThan', 'ULessThanEqual')[pred - 32]
        def bases(p):
            return p.bases if isinstance(p, Choice) else ((p.space, p.base),)
        if isinstance(a, Address) and isinstance(b, Address) and bases(a) == bases(b):
            return self.op(cmp, a.offset, b.offset, ty='%bool')
        if pred not in (32, 33):
            raise ValueError('ordered comparison across different allocations')
        # Two buffer arguments may name the same allocation. Only distinct
        # storage classes and null are known never to compare equal.
        every = tuple(dict.fromkeys(bases(a) + bases(b)))
        null = (NULL,) in (bases(a), bases(b))
        if not null and sum(space == 'StorageBuffer' for space, _ in every) > 1:
            raise ValueError('comparison of pointers to possibly aliased buffers')
        if not set(bases(a)) & set(bases(b)):
            return '%false' if pred == 32 else '%true'
        a, b = (self.widen_pointer(x, every) for x in (a, b))
        equal = self.op('IEqual', a.tag, b.tag, ty='%bool')
        if not null:
            equal = self.op('LogicalAnd', equal, self.op('IEqual', a.offset, b.offset, ty='%bool'),
                            ty='%bool')
        return equal if pred == 32 else self.op('LogicalNot', equal, ty='%bool')

    def vector_operation(self, v, opcode, ty, args):
        # LLVM has already scalarized arithmetic. What remains moves
        # elements between calls, records and control flow.
        ty = llvm.TypeOf(v)
        def elements(x):
            value = self.value(x)
            return value if isinstance(value, Vector) else self.unpack(llvm.TypeOf(x), value)
        if opcode in (50, 51):
            items, index = list(elements(args[0])), args[-1]
            if llvm.IsAConstantInt(index):
                i = llvm.ConstIntGetZExtValue(index)
                if i >= len(items):
                    raise ValueError('vector index out of range')
                if opcode == 50:
                    return items[i]
                items[i] = self.value(args[1])
                return self.pack(ty, items)
            element = TYPES[type_kind(llvm.GetElementType(llvm.TypeOf(args[0])))]
            index = self.integer_words(kind(index), self.value(index))[0]
            tests = [self.op('IEqual', index, self.const(i), ty='%bool') for i in range(len(items))]
            if opcode == 50:
                result = items[0]
                for test, item in list(zip(tests, items))[1:]:
                    result = self.select(element, test, item, result)
                return result
            item = self.value(args[1])
            return self.pack(ty, [self.select(element, t, item, x) for t, x in zip(tests, items)])
        if opcode == 52:
            pool = [x for arg in args for x in elements(arg)]
            undef = '%undef_' + TYPES[type_kind(llvm.GetElementType(ty))][1:]
            mask = [llvm.GetMaskValue(v, i) for i in range(llvm.GetNumMaskElements(v))]
            return self.pack(ty, [pool[i] if i >= 0 else undef for i in mask])
        if opcode == 41:
            return self.from_words(ty, self.to_words(llvm.TypeOf(args[0]), self.value(args[0])))
        if opcode == 68:
            return self.value(args[0]) if not llvm.IsUndef(args[0]) else self.from_words(
                ty, [self.const(0)] * ((self.bits(ty) + 31) // 32))
        if opcode == 46 and kind(args[0]) == 'i1':
            cond, a, b = self.value(args[0]), elements(args[1]), elements(args[2])
            element = TYPES[type_kind(llvm.GetElementType(ty))]
            return self.pack(ty, [self.select(element, cond, x, y) for x, y in zip(a, b)])
        raise ValueError('unsupported vector instruction')

    def unpack(self, ty, word):
        element, count = llvm.GetElementType(ty), llvm.GetVectorSize(ty)
        width = 32 // count
        return Vector(self.from_words(element, [self.op(
            'BitFieldUExtract', word, self.const(i * width), self.const(width))]) for i in range(count))

    def pack(self, ty, items):
        if type_kind(ty) == 'vector':
            return Vector(items)
        element = llvm.GetElementType(ty)
        word, width = self.const(0), 32 // len(items)
        for i, item in enumerate(items):
            item, = self.to_words(element, item)
            word = self.op('BitFieldInsert', word, item, self.const(i * width), self.const(width))
        return word

    def fused(self, name, result):
        # GLSL.std.450 lets a driver split Fma into a rounded product and a
        # sum. NoContraction makes Mesa keep the single rounding that an
        # explicit fma promises; fmuladd stays free to split.
        if '.fma.' in name or '_fma_' in name:
            self.decorations.append(f'OpDecorate {result} NoContraction')
        return result

    def exact(self, v, result):
        # Drivers may otherwise fuse or cancel terms, which destroys the
        # error-free transformations in OCML. Ordinary HIP source permits
        # contraction and keeps its optimizations.
        if llvm.CanValueUseFastMathFlags(v) and not llvm.GetFastMathFlags(v) & 0x21:
            self.decorations.append(f'OpDecorate {result} NoContraction')
        return result

    def lower(self, v, opcode):
        ty = kind(v)
        args = operands(v)
        self.needs_double |= ty == 'double' or any(kind(x) == 'double' for x in args)
        self.needs_half |= ty == 'half' or any(kind(x) == 'half' for x in args)
        if opcode == 26:
            if v in self.stack_objects:
                return self.values[v]
            if v not in self.cfg.instructions[self.cfg.blocks[0]]:
                raise ValueError('private allocation outside the entry block')
            if not llvm.IsAConstantInt(args[0]) or llvm.ConstIntGetZExtValue(args[0]) != 1:
                raise ValueError('variable-sized private allocation')
            size = llvm.ABISizeOfType(self.layout, llvm.GetAllocatedType(v))
            if not size:
                raise ValueError('empty private allocation')
            return self.allocation('Private', (size + 3) // 4)
        if opcode in (53, 54):
            result = self.value(args[0])
            parents = []
            for i in llvm.GetIndices(v)[:llvm.GetNumIndices(v)]:
                parents.append((result, i))
                result = result[i]
            if opcode == 54:
                result = self.value(args[1])
                for parent, i in reversed(parents):
                    result = parent[:i] + (result,) + parent[i+1:]
            return result
        types = {ty, *map(kind, args)}
        if ('vector' in types or opcode == 52) and opcode not in (27, 28, 45, 53):
            return self.vector_operation(v, opcode, ty, args)
        if opcode in (50, 51) and kind(args[0]) == 'packed':
            n = llvm.GetVectorSize(llvm.TypeOf(args[0]))
            width = self.const(32 // n)
            word = self.value(args[0])
            if llvm.IsAConstantInt(args[-1]):
                lane = llvm.ConstIntGetZExtValue(args[-1])
                if lane < n and type_kind(llvm.GetElementType(llvm.TypeOf(args[0]))) == 'half':
                    self.needs_half = True
                    pair = self.op('Bitcast', word, ty='%hh')
                    if opcode == 50:
                        return self.op('CompositeExtract', pair, str(lane), ty='%h')
                    pair = self.op('CompositeInsert', self.value(args[1]), pair, str(lane), ty='%hh')
                    return self.op('Bitcast', pair)
                shift = self.const(lane * (32 // n))
            else:
                index = self.value(args[-1])
                if kind(args[-1]) == 'i64':
                    index = self.extract(index, 0)
                shift = self.op('IMul', index, width)
            if opcode == 50:
                bits = self.op('BitFieldUExtract', word, shift, width)
                return self.to_half(bits) if ty == 'half' else bits
            item = self.value(args[1])
            if kind(args[1]) == 'half':
                item = self.half_bits(item)
            return self.op('BitFieldInsert', word, item, shift, width)
        if opcode == 41 and {kind(args[0]), ty} == {'bfloat', 'i16'}:
            return self.value(args[0])
        if opcode == 41 and kind(args[0]) == ty == 'packed':
            return self.value(args[0])
        if opcode == 41 and {kind(args[0]), ty} == {'packed', 'i32'}:
            return self.value(args[0])
        if opcode == 41 and {kind(args[0]), ty} == {'packed', 'float'}:
            return self.op('Bitcast', self.value(args[0]), ty=TYPES[ty])
        if opcode == 41 and {kind(args[0]), ty} == {'half', 'i16'}:
            convert = self.to_half if ty == 'half' else self.half_bits
            return convert(self.value(args[0]))
        if self.bda and opcode in (39, 40):
            return self.pointer_cast(v, opcode)
        if opcode == 68 and ty == 'ptr':
            return self.value(args[0])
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
            a, b = self.unify_pointers(v, a, b)
            ids = [self.op('Select', cond, x, y, ty=t) for (t, x), (_, y) in
                   zip(self.leaves(ty, a), self.leaves(ty, b))]
            return self.rebuild(a, ids)
        if opcode in (56, 57):
            return self.atomic(v, opcode, args)
        if opcode == 45:
            return self.call(v)
        if opcode == 29:
            return self.gep(v)
        if opcode == 27:
            managed = self.managed_storage(v)
            if managed:
                return self.value(managed)
            return self.memory(v, self.value(args[0]), llvm.TypeOf(v))
        if opcode == 28:
            return self.memory(v, self.value(args[1]), llvm.TypeOf(args[0]), self.value(args[0]))
        if opcode == 55:
            return self.fence(v)
        if ty not in TYPES and not int_width(ty):
            raise ValueError(f'unsupported result type {ty}')
        if opcode == 42 and kind(args[0]) == 'ptr':
            a, b = map(self.value, args)
            if isinstance(a, (Address, Choice)) and isinstance(b, (Address, Choice)):
                return self.compare_pointers(llvm.GetICmpPredicate(v), a, b)
        values = [self.value(x) for x in args]
        if ty == 'i1' and opcode in (23, 24, 25):
            return self.op({23: 'LogicalAnd', 24: 'LogicalOr', 25: 'LogicalNotEqual'}[opcode],
                           *values, ty='%bool')
        if opcode in BINARY and ty == 'bfloat':
            floats = [self.op('Bitcast', self.op('ShiftLeftLogical', x, self.const(16)), ty='%f')
                      for x in values]
            return self.narrow_bfloat(self.op(BINARY[opcode], *floats, ty='%f'))
        if opcode in BINARY and int_width(ty) > 64:
            count = args[1] if opcode in (20, 21, 22) and llvm.IsAConstantInt(args[1]) else None
            count = self.constant_int(count) if count is not None else None
            return self.words_binary(BINARY[opcode], ty, *values, count)
        if opcode in BINARY and wide_int(ty) and ty != 'i64':
            if opcode in (15, 18, 22):
                values = [self.cast_int(32, ty, 'i64', x) for x in values]
            return self.mask(ty, self.wide(BINARY[opcode], *values))
        if opcode in BINARY and int_width(ty) and int_width(ty) < 32:
            if opcode in (15, 18, 22):
                values = [self.cast_int(32, ty, 'i32', x) for x in values]
            return self.cast_int(30, 'i32', ty, self.op(BINARY[opcode], *values))
        if opcode in BINARY and ty in ('i32', 'i64', 'float', 'half', 'double'):
            if ty == 'i64':
                return self.wide(BINARY[opcode], *values)
            zero = opcode == 9 and llvm.IsAConstantFP(args[1])
            if (zero and not llvm.GetFastMathFlags(v) & 0x29
                    and math.copysign(1, zero_value := llvm.ConstRealGetDouble(
                        args[1], ct.byref(ct.c_int()))) > 0 and not zero_value):
                # Drivers fold x + 0.0 to x. The device library adds it to
                # turn -0 into +0 before looking at the bits.
                empty = self.op('FOrdEqual', values[0], values[1], ty='%bool')
                return self.op('Select', empty, values[1], values[0], ty=TYPES[ty])
            return self.exact(v, self.op(BINARY[opcode], *values, ty=TYPES[ty]))
        if opcode in (30, 31, 32) and int_width(kind(args[0])):
            return self.cast_int(opcode, kind(args[0]), ty, values[0])
        if opcode == 42 and int_width(kind(args[0])) > 1:
            cmp = ('IEqual', 'INotEqual', 'UGreaterThan', 'UGreaterThanEqual',
                   'ULessThan', 'ULessThanEqual', 'SGreaterThan', 'SGreaterThanEqual',
                   'SLessThan', 'SLessThanEqual')[llvm.GetICmpPredicate(v) - 32]
            return self.compare_int(cmp, kind(args[0]), *values)
        if opcode == 42 and kind(args[0]) == 'i1' and llvm.GetICmpPredicate(v) in (32, 33):
            return self.op('LogicalEqual' if llvm.GetICmpPredicate(v) == 32 else 'LogicalNotEqual',
                           *values, ty='%bool')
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
            if int_width(ty) > 64:
                return Words(self.op('Select', values[0], a, b) for a, b in zip(*values[1:]))
            return self.select(TYPES[ty], *values)
        if opcode == 37 and ty == 'bfloat' and kind(args[0]) == 'float':
            return self.narrow_bfloat(values[0])
        if opcode == 38 and ty == 'float' and kind(args[0]) == 'bfloat':
            return self.op('Bitcast', self.op('ShiftLeftLogical', values[0], self.const(16)), ty='%f')
        if opcode == 37 and ty == 'half' and kind(args[0]) == 'float':
            return self.narrow_half(values[0])
        if opcode == 38 and ty == 'float' and kind(args[0]) == 'half':
            return self.op('FConvert', values[0], ty='%f')
        if opcode in (37, 38) and 'double' in (kind(args[0]), ty):
            res = self.op('FConvert', values[0], ty=TYPES[ty])
            self.decorations.append(f'OpDecorate {res} NoContraction')
            return res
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

    def _has_subword_type(self, ty):
        tk = llvm.GetTypeKind(ty)
        if tk == 8:
            w = llvm.GetIntTypeWidth(ty)
            return 1 < w < 32
        if tk in (1, 18):  # half, bfloat
            return True
        if tk == 10:  # struct
            return any(self._has_subword_type(llvm.StructGetTypeAtIndex(ty, i))
                       for i in range(llvm.CountStructElementTypes(ty)))
        if tk == 11:  # array
            return self._has_subword_type(llvm.GetElementType(ty))
        if tk == 13:  # vector
            return self._has_subword_type(llvm.GetElementType(ty))
        return False

    def _needs_borealis_private_stack(self, fn, entry_bb):
        # Work around a Mesa Borealis (Apple G17C AGX3) backend optimizer
        # miscompilation of scratch-backed Private/Function arrays (where
        # word 0 of scratch reads back 0 under 32-bit bitfield RMW). Only
        # route non-recursive kernels onto the BDA stack when entry-block
        # private arrays totaling >= 64 B have both dynamic indexing and
        # subword (i8/i16/half/underaligned) stores.
        subword_dyn_bytes = 0
        for a in walk(llvm.GetFirstInstruction(entry_bb), llvm.GetNextInstruction):
            if llvm.GetInstructionOpcode(a) != 26:
                continue
            count = llvm.GetOperand(a, 0)
            if not llvm.IsAConstantInt(count):
                continue
            sz = (llvm.ABISizeOfType(self.layout, llvm.GetAllocatedType(a))
                  * llvm.ConstIntGetZExtValue(count))
            if sz < 4:
                continue
            has_dynamic_gep = False
            has_subword_store = False
            todo = [a]
            seen = {a}
            while todo:
                cur = todo.pop()
                for use in walk(llvm.GetFirstUse(cur), llvm.GetNextUse):
                    user = llvm.GetUser(use)
                    if not llvm.IsAInstruction(user):
                        continue
                    parent_bb = llvm.GetInstructionParent(user)
                    if not parent_bb or llvm.GetBasicBlockParent(parent_bb) != fn:
                        continue
                    op = llvm.GetInstructionOpcode(user)
                    if op == 29:  # GEP
                        for idx_i in range(1, llvm.GetNumOperands(user)):
                            if not llvm.IsAConstantInt(llvm.GetOperand(user, idx_i)):
                                has_dynamic_gep = True
                        if user not in seen:
                            seen.add(user)
                            todo.append(user)
                    elif op in (41, 44, 46, 60, 68):  # bitcast, phi, select, addrspacecast, freeze
                        if op != 41 or kind(user) == 'ptr':
                            if user not in seen:
                                seen.add(user)
                                todo.append(user)
                    elif op == 28:  # store val, ptr
                        if llvm.GetOperand(user, 1) == cur:
                            val = llvm.GetOperand(user, 0)
                            if self._has_subword_type(llvm.TypeOf(val)) or llvm.GetAlignment(user) < 4:
                                has_subword_store = True
                    elif op == 45:  # call (e.g. unexpanded mem intrinsic)
                        callee = llvm.GetCalledValue(user)
                        cname = llvm.GetValueName(callee) if callee and not llvm.IsAInlineAsm(callee) else b''
                        if cname.startswith((b'llvm.memcpy', b'llvm.memmove', b'llvm.memset')):
                            has_dynamic_gep = True
                            has_subword_store = True
            if has_dynamic_gep and has_subword_store:
                subword_dyn_bytes += sz
        return subword_dyn_bytes >= 64

    def plan_shared_spill(self, fn):
        # Collect all addrspace(3) globals referenced by this kernel (across
        # both main and trampoline). In BDA mode, run per-variable escape
        # analysis: only spill shared variables whose address escapes into
        # memory, ptrtoint, or unknown calls (or mixed-width atomics), plus
        # overflow past the target hardware SRAM limit (32 KiB on Apple Silicon).
        if not self.bda:
            return
        found, seen = {}, set()
        users = {}

        def record_const_uses(expr):
            if expr in seen:
                return
            seen.add(expr)
            if llvm.IsAGlobalVariable(expr):
                space = llvm.GetPointerAddressSpace(llvm.TypeOf(expr))
                if space == 3:
                    found[expr] = None
                elif self.needs_stack and space in (1, 4):
                    if self.constant_table(expr):
                        self.stack_objects[expr] = (8 * len(self.stack_tables[expr]), None)
                        for ptr in self.stack_tables[expr]:
                            record_const_uses(ptr)
                    elif not self.mutable(expr):
                        data = self.constant_bytes(llvm.GetInitializer(expr))
                        self.stack_objects[expr] = (len(data), data)
            elif (llvm.IsAConstantExpr(expr) or llvm.IsAConstantVector(expr) or
                  (not llvm.IsAInstruction(expr) and not llvm.IsAConstantInt(expr) and
                   not llvm.IsAConstantFP(expr) and not llvm.IsAConstantDataSequential(expr) and
                   not llvm.IsAConstantAggregateZero(expr) and not llvm.IsUndef(expr) and
                   not llvm.IsAConstantPointerNull(expr) and
                   llvm.GetTypeKind(llvm.TypeOf(expr)) in (10, 11, 13))):
                for arg in operands(expr):
                    users.setdefault(arg, []).append(expr)
                    record_const_uses(arg)

        for cfg in self.graphs:
            for b in cfg.blocks:
                for v in cfg.phis[b]:
                    for i in range(llvm.CountIncoming(v)):
                        arg = llvm.GetIncomingValue(v, i)
                        users.setdefault(arg, []).append(v)
                        if not llvm.IsAInstruction(arg):
                            record_const_uses(arg)
                for v in cfg.instructions[b] + [llvm.GetBasicBlockTerminator(b)]:
                    for arg in operands(v):
                        users.setdefault(arg, []).append(v)
                        if not llvm.IsAInstruction(arg):
                            record_const_uses(arg)
                for _, v in cfg.copies[b]:
                    if not llvm.IsAInstruction(v):
                        record_const_uses(v)

        def has_ptr_type(ty):
            tk = llvm.GetTypeKind(ty)
            if tk == 12:
                return True
            if tk == 10:
                return any(has_ptr_type(llvm.StructGetTypeAtIndex(ty, i))
                           for i in range(llvm.CountStructElementTypes(ty)))
            if tk in (11, 13):
                return has_ptr_type(llvm.GetElementType(ty))
            return False

        def is_non_escaping_call(user):
            callee = llvm.GetCalledValue(user)
            cname = (llvm.GetValueName(callee).decode()
                     if callee and not llvm.IsAInlineAsm(callee) else '')
            return (cname in ('llvm.assume', 'llvm.experimental.noalias.scope.decl',
                              'llvm.donothing', 'printf', *DISCARDED) or
                    cname.startswith(('llvm.lifetime.start.', 'llvm.lifetime.end.',
                                      'llvm.invariant.', 'llvm.memcpy.',
                                      'llvm.memmove.', 'llvm.memset.')))

        def wg_field_offset(ptr, wg, stride):
            if not stride:
                return None
            off, cur, seen_p = 0, ptr, set()
            while cur and cur not in seen_p:
                seen_p.add(cur)
                if cur == wg:
                    return off % stride
                if llvm.IsAInstruction(cur):
                    op = llvm.GetInstructionOpcode(cur)
                    if op in (41, 60, 68):
                        cur = llvm.GetOperand(cur, 0)
                        continue
                    if op == 29:
                        ty = llvm.GetGEPSourceElementType(cur)
                        for i in range(1, llvm.GetNumOperands(cur)):
                            idx = llvm.GetOperand(cur, i)
                            if i > 1 and llvm.GetTypeKind(ty) == 10:
                                field = llvm.ConstIntGetZExtValue(idx)
                                off += llvm.OffsetOfElement(self.layout, ty, field)
                                ty = llvm.StructGetTypeAtIndex(ty, field)
                            else:
                                if i > 1:
                                    ty = llvm.GetElementType(ty)
                                step = llvm.ABISizeOfType(self.layout, ty)
                                if llvm.IsAConstantInt(idx):
                                    off += llvm.ConstIntGetSExtValue(idx) * step
                                elif step % stride != 0:
                                    return None
                        cur = llvm.GetOperand(cur, 0)
                        continue
                elif llvm.IsAConstantExpr(cur):
                    cop = llvm.GetConstOpcode(cur)
                    if cop in (41, 60):
                        cur = llvm.GetOperand(cur, 0)
                        continue
                    if cop == 29:
                        ty = llvm.GetGEPSourceElementType(cur)
                        for i in range(1, llvm.GetNumOperands(cur)):
                            idx = llvm.GetOperand(cur, i)
                            if i > 1 and llvm.GetTypeKind(ty) == 10:
                                field = llvm.ConstIntGetZExtValue(idx)
                                off += llvm.OffsetOfElement(self.layout, ty, field)
                                ty = llvm.StructGetTypeAtIndex(ty, field)
                            else:
                                if i > 1:
                                    ty = llvm.GetElementType(ty)
                                step = llvm.ABISizeOfType(self.layout, ty)
                                if llvm.IsAConstantInt(idx):
                                    off += llvm.ConstIntGetSExtValue(idx) * step
                                elif step % stride != 0:
                                    return None
                        cur = llvm.GetOperand(cur, 0)
                        continue
                return None
            return None

        def shared_escapes(g):
            if self.force_spill_shared:
                return True
            if g in self.wide_globals and g in self.narrow_atomic_globals:
                return True
            todo = [g]
            visited = {g}
            while todo:
                cur = todo.pop()
                for user in users.get(cur, ()):
                    if llvm.IsAInstruction(user):
                        op = llvm.GetInstructionOpcode(user)
                        if op == 27:  # load
                            continue
                        if op == 28:  # store val, ptr
                            if llvm.GetOperand(user, 0) == cur:
                                return True
                            continue
                        if op in (56, 57):  # cmpxchg / atomicrmw
                            if any(llvm.GetOperand(user, i) == cur
                                   for i in range(1, llvm.GetNumOperands(user))):
                                return True
                            continue
                        if op in (29, 44, 46, 60, 68):  # gep, phi, select, addrspacecast, freeze
                            if user not in visited:
                                visited.add(user)
                                todo.append(user)
                            continue
                        if op == 41:  # bitcast
                            if kind(user) == 'ptr':
                                if user not in visited:
                                    visited.add(user)
                                    todo.append(user)
                                continue
                            return True
                        if op == 42:  # icmp
                            if llvm.GetICmpPredicate(user) in (32, 33):
                                continue
                            other = (llvm.GetOperand(user, 1) if llvm.GetOperand(user, 0) == cur
                                     else llvm.GetOperand(user, 0))
                            if set(pointer_roots(other)) <= {g}:
                                continue
                            return True
                        if op == 45:  # call
                            if is_non_escaping_call(user):
                                continue
                            return True
                        return True
                    elif llvm.IsAConstantExpr(user):
                        cop = llvm.GetConstOpcode(user)
                        if cop in (29, 60) or (cop == 41 and kind(user) == 'ptr'):
                            if user not in visited:
                                visited.add(user)
                                todo.append(user)
                            continue
                        return True
                    else:
                        return True
            return False

        def try_self_tagged_sram(g):
            # A Workgroup array whose address is only stored into pointer fields
            # of itself (e.g. an explicit stack frame pointing at an inline field
            # of the same frame) can stay in hardware SRAM by tagging stored
            # pointers with a reserved high-word sentinel and decoding only loads
            # from the tainted field offsets.
            if self.force_spill_shared or (g in self.wide_globals and g in self.narrow_atomic_globals):
                return None
            if g in self.wide_globals:
                return None
            gty = llvm.GlobalGetValueType(g)
            stride = (llvm.ABISizeOfType(self.layout, llvm.GetElementType(gty))
                      if llvm.GetTypeKind(gty) == 11 else llvm.ABISizeOfType(self.layout, gty))
            if not stride:
                return None
            # Reject if any aggregate load from g contains a pointer field, or
            # if a pointer load merges g with another Workgroup global.
            all_g_ptr_loads = []
            all_g_nonptr_loads = []
            for cfg in self.graphs:
                for b in cfg.blocks:
                    for v in cfg.instructions[b]:
                        if llvm.GetInstructionOpcode(v) != 27:
                            continue
                        roots = set(pointer_roots(llvm.GetOperand(v, 0)))
                        if g not in roots:
                            continue
                        if kind(v) == 'ptr':
                            if roots != {g}:
                                return None
                            all_g_ptr_loads.append(v)
                        elif has_ptr_type(llvm.TypeOf(v)):
                            return None
                        else:
                            all_g_nonptr_loads.append(v)
            all_g_ptr_loads_set = set(all_g_ptr_loads)
            tainted_offs = set()
            tainted_vals = {g}
            tainted_loads = set()
            todo = [g]
            while True:
                while todo:
                    cur = todo.pop()
                    for user in users.get(cur, ()):
                        if llvm.IsAInstruction(user):
                            op = llvm.GetInstructionOpcode(user)
                            if op == 27:  # load
                                # An indirect pointer load through a tainted
                                # pointer (e.g. node->next->next) is not rooted
                                # directly in g and would miss tag decoding.
                                if ((kind(user) == 'ptr' or has_ptr_type(llvm.TypeOf(user)))
                                        and user not in all_g_ptr_loads_set):
                                    return None
                                continue
                            if op == 28:  # store val, ptr
                                if llvm.GetOperand(user, 0) == cur:
                                    dst = llvm.GetOperand(user, 1)
                                    if set(pointer_roots(dst)) != {g}:
                                        return None
                                    off = wg_field_offset(dst, g, stride)
                                    if off is None:
                                        return None
                                    tainted_offs.add(off)
                                continue
                            if op in (56, 57):
                                if any(llvm.GetOperand(user, i) == cur
                                       for i in range(1, llvm.GetNumOperands(user))):
                                    return None
                                continue
                            if op in (29, 44, 46, 60, 68) or (op == 41 and kind(user) == 'ptr'):
                                if user not in tainted_vals:
                                    tainted_vals.add(user)
                                    todo.append(user)
                                continue
                            if op == 42:  # icmp
                                if llvm.GetICmpPredicate(user) in (32, 33):
                                    continue
                                if set(pointer_roots(cur)) <= {g}:
                                    other = (llvm.GetOperand(user, 1) if llvm.GetOperand(user, 0) == cur
                                             else llvm.GetOperand(user, 0))
                                    if set(pointer_roots(other)) <= {g}:
                                        continue
                                return None
                            if op == 45 and is_non_escaping_call(user):
                                callee = llvm.GetCalledValue(user)
                                cname = ((llvm.GetValueName(callee) or b'')
                                         if callee and not llvm.IsAInlineAsm(callee) else b'')
                                if (cname.startswith((b'llvm.memcpy.', b'llvm.memmove.'))
                                        and llvm.GetOperand(user, 1) == cur):
                                    return None
                                continue
                            return None
                        elif llvm.IsAConstantExpr(user):
                            cop = llvm.GetConstOpcode(user)
                            if cop in (29, 60) or (cop == 41 and kind(user) == 'ptr'):
                                if user not in tainted_vals:
                                    tainted_vals.add(user)
                                    todo.append(user)
                                continue
                            return None
                        else:
                            return None
                added = False
                for ld in all_g_ptr_loads:
                    if ld in tainted_vals:
                        continue
                    off = wg_field_offset(llvm.GetOperand(ld, 0), g, stride)
                    if off is None or off in tainted_offs:
                        tainted_vals.add(ld)
                        tainted_loads.add(ld)
                        todo.append(ld)
                        added = True
                if not added:
                    break
            if not tainted_offs:
                return None

            # Reject if any non-pointer scalar/vector/aggregate load directly
            # rooted in g can read bytes overlapping a tainted pointer field
            # (e.g. an SROA/MemCpyOpt-lowered i64 copy leaking sentinel bits).
            def spans(off, sz):
                if sz >= stride:
                    return [(0, stride)]
                end = off + sz
                return [(off, end)] if end <= stride else [(off, stride), (0, end - stride)]

            tainted_spans = [seg for t in tainted_offs for seg in spans(t, 8)]
            for ld in all_g_nonptr_loads:
                off = wg_field_offset(llvm.GetOperand(ld, 0), g, stride)
                if off is None:
                    return None
                sz = llvm.ABISizeOfType(self.layout, llvm.TypeOf(ld))
                if not sz:
                    return None
                for a0, a1 in spans(off, sz):
                    for b0, b1 in tainted_spans:
                        if a0 < b1 and b0 < a1:
                            return None
            return tainted_loads

        static_vars = []
        has_dynamic = False
        for v in found:
            ty = llvm.GlobalGetValueType(v)
            size = llvm.ABISizeOfType(self.layout, ty)
            if not size:
                has_dynamic = True
            else:
                words = (size + 3) // 4
                align = max(16, llvm.ABIAlignmentOfType(self.layout, ty))
                static_vars.append((words * 4, align, v))

        wmma_reserve = 0
        if self.wmma:
            key = b'amdgpu-flat-work-group-size'
            bound = llvm.GetStringAttributeAtIndex(fn, -1, key, len(key))
            if bound:
                length = U()
                limits = llvm.GetStringAttributeValue(bound, ct.byref(length))
                wmma_reserve = int(ct.string_at(limits, length.value).split(b',')[1]) * 32
            else:
                wmma_reserve = 8192
        budget = max(0, self.wg_limit - 64 - wmma_reserve)
        escaped = set()
        tagged_candidates = {}
        for _, _, v in static_vars:
            if shared_escapes(v):
                tloads = try_self_tagged_sram(v)
                if tloads is not None:
                    tagged_candidates[v] = tloads
                else:
                    escaped.add(v)
        forced_spill = [item for item in static_vars if item[2] in escaped]
        sram_candidates = [item for item in static_vars if item[2] not in escaped]

        spill_offset = 0
        for sz, align, v in forced_spill:
            spill_offset = (spill_offset + align - 1) & -align
            self.spilled_shared[v] = spill_offset
            spill_offset += sz

        total_candidates = sum(sz for sz, _, _ in sram_candidates)
        if total_candidates > budget:
            # Pack smaller non-escaping arrays into hardware SRAM first. Among
            # large arrays (>= 4 KiB), prefer word-accessed arrays over
            # subword-written ones (which use atomic RMW in Workgroup SRAM vs
            # native 8/16-bit BDA stores).
            sram_candidates = sorted(
                sram_candidates,
                key=lambda item: (item[0] >= 4096 and item[2] in self.subword_written_globals, item[0]))
        used = 0
        tag_seq = 0
        for sz, align, v in sram_candidates:
            if used + sz <= budget:
                used += sz
                self.sram_shared.append(v)
                if v in tagged_candidates:
                    if any(ld in self.tagged_wg_loads for ld in tagged_candidates[v]):
                        used -= sz
                        self.sram_shared.pop()
                        spill_offset = (spill_offset + align - 1) & -align
                        self.spilled_shared[v] = spill_offset
                        spill_offset += sz
                        continue
                    tag_seq += 1
                    self.tagged_wg_globals[v] = 0xff000000 | tag_seq
                    for ld in tagged_candidates[v]:
                        self.tagged_wg_loads[ld] = v
            else:
                spill_offset = (spill_offset + align - 1) & -align
                self.spilled_shared[v] = spill_offset
                spill_offset += sz
        self.static_spill_bytes = (spill_offset + 15) & -16

        if (self.needs_stack or self.spill_dynamic) and has_dynamic:
            self.dynamic = True
            self.dynamic_spill_active = True
        self.uses_scratch = bool(self.static_spill_bytes or self.dynamic_spill_active or self.needs_stack)

    def stack_prefix(self):
        # Constant strings and escaped private objects need stable 64-bit
        # addresses, including when selected by a PHI or passed by reference.
        size = 0
        offsets = {}
        for v, (length, _) in self.stack_objects.items():
            alignment = max(4, llvm.GetAlignment(v))
            if alignment > 256:
                raise ValueError('unsupported private object alignment')
            size = (size + alignment - 1) & -alignment
            offsets[v] = size
            size += length
        size = (size + 255) & -256
        if size + self.first_frame >= 1 << 31:
            raise ValueError('private storage exceeds device stack address range')
        valid = self.op('UGreaterThanEqual', self.stack_size, self.const(size + self.first_frame), ty='%bool')
        ok, overflow = self.fresh(), self.fresh()
        self.body.extend([f'OpSelectionMerge {ok} None', f'OpBranchConditional {valid} {ok} {overflow}'])
        self.label(overflow)
        self.body.append('OpReturn')
        self.label(ok)
        for v, (_, data) in self.stack_objects.items():
            base = self.advance(self.stack_base, offsets[v])
            self.values[v] = base
            if data:
                # The lane can publish a pointer to a copied constant global.
                # Other lanes must be able to observe its initialization.
                npp = '|NonPrivatePointer' if self.use_vmm else ''
                for i, (word,) in enumerate(struct.iter_unpack('<I', data + bytes(-len(data) % 4))):
                    ptr = self.physical_pointer(self.advance(base, 4 * i).offset, '%u')
                    self.body.append(f'OpStore {ptr} {self.const(word)} Aligned{npp} 4')
        for v, entries in self.stack_tables.items():
            for i, item in enumerate(entries):
                ptr = self.physical_pointer(self.advance(self.values[v], 8 * i).offset, '%ulong')
                self.body.append(f'OpStore {ptr} {self.value(item).offset} Aligned 8')
        self.stack_base = self.advance(self.stack_base, size)
        self.stack_size = self.op('ISub', self.stack_size, self.const(size))

    def bda_arguments(self, fn, args):
        symbols = self.find_symbols()
        end = args[-1].offset + args[-1].size if args else 0
        for v in symbols:
            end = (end + 7) & -8
            self.symbol_offsets.append(end)
            self.symbols.append(self.symbol(v))
            end += 8
        byref = llvm.GetEnumAttributeKindForName(b'byref', 5)
        if self.uses_scratch:
            if self.needs_stack and any(llvm.GetEnumAttributeAtIndex(fn, i + 1, byref) for i in range(len(args))):
                # A byref kernel parameter can escape into a recursive frame.
                end = max(end, MAX_PUSH_BYTES)
            self.scratch_offset = (end + 7) & -8
            end = self.scratch_offset + (40 if self.needs_stack else 12)
        self.arg_bytes = (end + 3) & -4
        if not self.arg_bytes:
            return
        # A word array keeps dynamically indexed record fields addressable
        # without requiring 8- or 16-bit push constant storage features.
        indirect = self.arg_bytes > MAX_PUSH_BYTES
        if indirect:
            self.declarations.extend(['%pcAddress = OpTypePointer PushConstant %ulong',
                                      '%params = OpTypeStruct %ulong'])
        else:
            self.declarations.extend([
                f'%pcArray = OpTypeArray %u {self.const(self.arg_bytes // 4)}',
                '%params = OpTypeStruct %pcArray'])
            self.decorations.append('OpDecorate %pcArray ArrayStride 4')
        self.declarations.extend(['%pcPtr = OpTypePointer PushConstant %params',
                                  '%pc = OpVariable %pcPtr PushConstant'])
        self.decorations.extend(['OpMemberDecorate %params 0 Offset 0', 'OpDecorate %params Block'])
        if indirect:
            ptr = self.op('AccessChain', '%pc', self.const(0), ty='%pcAddress')
            base = Address(*PHYSICAL, self.op('Load', ptr, ty='%ulong'), private=True)
        else:
            base = Address('PushConstant', '%pc', self.const(0))

        def address_at(offset):
            if indirect:
                bits = self.op('IAdd', base.offset, self.const64(offset), ty='%ulong')
                ptr = self.physical_pointer(bits, '%ulong')
                value = self.op('Load', ptr, 'Aligned 8', ty='%ulong')
            else:
                slot = offset // 4
                bits = self.pair(self.push_word(slot), self.push_word(slot + 1))
                value = self.op('Bitcast', bits, ty='%ulong')
            return Address(*PHYSICAL, value)

        def word_at(offset):
            if indirect:
                bits = self.op('IAdd', base.offset, self.const64(offset), ty='%ulong')
                ptr = self.physical_pointer(bits, '%u')
                return self.op('Load', ptr, 'Aligned 4', ty='%u')
            return self.push_word(offset // 4)

        for i, arg in enumerate(args):
            param = llvm.GetParam(fn, i)
            attr = llvm.GetEnumAttributeAtIndex(fn, i + 1, byref)
            ty = llvm.GetTypeAttributeValue(attr) if attr else llvm.TypeOf(param)
            if llvm.ABISizeOfType(self.layout, ty) != arg.size:
                raise ValueError(f'unsupported by-value layout for {arg.declaration}')
            if attr:
                self.values[param] = self.advance(base, arg.offset)
            elif kind(param) == 'ptr':
                self.needs_half |= arg.half_buffer
                self.values[param] = address_at(arg.offset)
            else:
                self.needs_half |= kind(param) == 'half'
                self.needs_double |= kind(param) == 'double'
                self.values[param] = self.memory(None, self.advance(base, arg.offset), ty,
                                                 align=arg.alignment)
        for v, offset in zip(symbols, self.symbol_offsets):
            self.values[v] = address_at(offset)
        if self.uses_scratch:
            scratch_base = address_at(self.scratch_offset).offset
            scratch_stride = word_at(self.scratch_offset + 8)
            gid = self.op('Load', '%groupId', ty='%xyz')
            ng = self.op('Load', '%groups', ty='%xyz')
            gx = self.op('UConvert', self.op('CompositeExtract', gid, '0', ty='%u'), ty='%ulong')
            gy = self.op('UConvert', self.op('CompositeExtract', gid, '1', ty='%u'), ty='%ulong')
            gz = self.op('UConvert', self.op('CompositeExtract', gid, '2', ty='%u'), ty='%ulong')
            nx = self.op('UConvert', self.op('CompositeExtract', ng, '0', ty='%u'), ty='%ulong')
            ny = self.op('UConvert', self.op('CompositeExtract', ng, '1', ty='%u'), ty='%ulong')
            wg = self.op('IAdd',
                         self.op('IMul',
                                 self.op('IAdd', self.op('IMul', gz, ny, ty='%ulong'), gy, ty='%ulong'),
                                 nx, ty='%ulong'),
                         gx, ty='%ulong')
            stride64 = self.op('UConvert', scratch_stride, ty='%ulong')
            self.wg_scratch_base = self.op('IAdd', scratch_base,
                                           self.op('IMul', wg, stride64, ty='%ulong'), ty='%ulong')
            if self.needs_stack:
                # StackArguments in internal.hpp. The shared spill is the
                # prefix, followed by one contiguous stack per local index.
                self.stack_size = word_at(self.scratch_offset + 12)
                self.grid = [word_at(self.scratch_offset + 16 + 4 * i) for i in range(3)]
                self.origin = [word_at(self.scratch_offset + 28 + 4 * i) for i in range(3)]
                local = self.op('Load', '%localId', ty='%xyz')
                x, y, z = (self.extract(local, i) for i in range(3))
                yz = self.op('IAdd', y, self.op('IMul', '%sy', z))
                index = self.op('IAdd', x, self.op('IMul', '%sx', yz))
                count = self.op('IMul', self.op('IMul', '%sx', '%sy'), '%sz')
                distance = self.op('IMul', self.op('ISub', count, index), self.stack_size)
                start = self.op('UConvert', self.op('ISub', scratch_stride, distance), ty='%ulong')
                self.stack_base = Address(*PHYSICAL, self.op('IAdd', self.wg_scratch_base, start,
                                                            ty='%ulong'), private=True)
                if self.stack_objects or self.first_frame:
                    self.stack_prefix()
            # Populate all spilled global addresses in the entry block so they dominate every use.
            for v, off in self.spilled_shared.items():
                ptr = (self.op('IAdd', self.wg_scratch_base, self.const64(off), ty='%ulong')
                       if off else self.wg_scratch_base)
                self.values[v] = Address(*PHYSICAL, ptr)
            if self.dynamic_spill_active:
                ptr = (self.op('IAdd', self.wg_scratch_base, self.const64(self.static_spill_bytes), ty='%ulong')
                       if self.static_spill_bytes else self.wg_scratch_base)
                self.dynamic_scratch_addr = Address(*PHYSICAL, ptr)

    def arguments(self, fn, args):
        if llvm.CountParams(fn) != len(args):
            raise ValueError('expected one LLVM argument per kernel parameter')
        if self.bda:
            return self.bda_arguments(fn, args)
        # The launch ABI packs scalar words first, then one subview offset
        # per binding. An array permits indexed loads from byref records.
        symbols = self.find_symbols()
        # A kernel may only receive null for a pointer it compares with null.
        nullable = {root for b in self.cfg.blocks for v in self.cfg.instructions[b]
                    if llvm.GetInstructionOpcode(v) == 42
                    and any(map(llvm.IsAConstantPointerNull, operands(v)))
                    for x in operands(v) for root in pointer_roots(x)}
        args = [replace(arg, half_buffer=arg.half_buffer and self.only_halves(llvm.GetParam(fn, i)))
                for i, arg in enumerate(args)]
        count = sum(arg.words for arg in args if not arg.unused_object) + len(symbols)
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
                if param in nullable and binding < 32:
                    # The runtime marks a null argument in its offset word.
                    self.null_mask |= 1 << binding
                    null = self.op('IEqual', word, self.const(-1), ty='%bool')
                    self.values[param] = Choice((('StorageBuffer', var), NULL), self.op(
                        'Select', null, self.const(1), self.const(0)), offset)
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
        # Device variables follow the explicit arguments as hidden buffers.
        for v in symbols:
            var = f'%buffer{binding}'
            self.decorations.extend([f'OpDecorate {var} DescriptorSet 0',
                                     f'OpDecorate {var} Binding {binding}'])
            self.declarations.append(f'{var} = OpVariable %ssbo StorageBuffer')
            offset = self.op('IMul', self.push_word(nscalar + binding), self.const(4))
            self.values[v] = Address('StorageBuffer', var, offset)
            self.symbols.append(self.symbol(v))
            binding += 1

    def only_halves(self, param):
        # Atomics and other access widths need the word-addressed view.
        for b in self.cfg.blocks:
            for v in self.cfg.instructions[b]:
                opcode = llvm.GetInstructionOpcode(v)
                if opcode not in (27, 28, 56, 57):
                    continue
                args = operands(v)
                item, pointer = (v, args[0]) if opcode == 27 else args[:2] if opcode == 28 else (None, args[0])
                plain = item is not None and not llvm.GetOrdering(v) and kind(item) in ('half', 'i16', 'bfloat')
                if not plain and param in pointer_roots(pointer):
                    return False
        return True

    def symbol(self, v):
        if self.texture(v):
            data = texture_reference(self.device_vars[symbol_name(v)])
            return Symbol(symbol_name(v), len(data), data, texture=True)
        initializer = llvm.GetInitializer(v)
        size = llvm.ABISizeOfType(self.layout, llvm.GlobalGetValueType(v))
        name = llvm.GetValueName(v).decode()
        return Symbol(symbol_name(v), size, bytes(self.constant_bytes(initializer, True)) if initializer else None,
                      name.endswith('.managed'))

    def label(self, name):
        self.current = name
        self.body.append(f'{name} = OpLabel')

    def merge_values(self, v, entries):
        # Multi-predecessor version of merge_value for structured branches and
        # switches. Each entry is (value_or_None, predecessor_label).
        present = [(val, lbl) for val, lbl in entries if val is not None]
        if not present:
            return None
        first_val = present[0][0]
        if len(present) == len(entries) and all(val == first_val for val, _ in present):
            return first_val
        ty = llvm.TypeOf(v)
        if kind(v) == 'ptr':
            if (len(present) == 1 and
                    (first_val == 'implicit' or
                     isinstance(first_val, tuple) and first_val[0] == 'local_size')):
                return first_val
            if any(not isinstance(val, (Address, Choice)) for val, _ in present):
                raise ValueError('unsupported implicit pointer phi')
            if len(present) > 1:
                same_addr = (isinstance(first_val, Address) and
                             all(isinstance(val, Address) and
                                 (val.space, val.base) == (first_val.space, first_val.base)
                                 for val, _ in present))
                same_choice = (isinstance(first_val, Choice) and
                               all(isinstance(val, Choice) and val.bases == first_val.bases
                                   for val, _ in present))
                if not (same_addr or same_choice):
                    raise ValueError('non-canonical pointer at merge block: ' + describe(v))
            sample = first_val
        else:
            sample = first_val
        sample_leaves = self.leaves(ty, sample)
        per_pred = [
            ([x for _, x in self.leaves(ty, val)] if val is not None else
             ['%undef_' + t[1:] for t, _ in sample_leaves], lbl)
            for val, lbl in entries
        ]
        phis = []
        for idx, (t, _) in enumerate(sample_leaves):
            pairs = [item for vals, lbl in per_pred for item in (vals[idx], lbl)]
            phis.append(self.op('Phi', *pairs, ty=t))
        return self.rebuild(sample, phis)

    def merge_value(self, v, taken, previous, before, after):
        return self.merge_values(v, [(taken, after), (previous, before)])

    def switch(self, term, targets):
        # Keep the region scheduler's single next-block value. Repeated
        # labels, fallthrough and loop exits all use the same edge copies.
        # Coalesce contiguous case ranges and lower large switches as a
        # balanced binary search tree (depth O(log N)) with branchless leaves
        # instead of a flat OpSwitch (which Mesa lowers as N sequential ifs).
        key = llvm.GetOperand(term, 0)
        cases = [llvm.GetSwitchCaseValue(term, i) for i in range(1, len(targets))]
        selector = self.value(key)
        if not 0 < int_width(kind(key)) <= 64:
            raise ValueError('unsupported switch selector ' + describe(key))
        literals = [llvm.ConstIntGetZExtValue(c) for c in cases]
        if wide_int(kind(key)):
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
        default_target = targets[0]
        pairs = sorted((n, t) for n, t in zip(literals, targets[1:]) if t != default_target)
        intervals = []
        for n, t in pairs:
            if intervals and intervals[-1][2] == t and n == intervals[-1][1] + 1:
                intervals[-1] = (intervals[-1][0], n, t)
            else:
                intervals.append((n, n, t))

        def emit_bst(items):
            if not items:
                return default_target
            if len(items) <= 4:
                res = default_target
                for lo, hi, tgt in items:
                    if lo == hi:
                        hit = self.op('IEqual', selector, self.const(lo), ty='%bool')
                    else:
                        delta = self.op('ISub', selector, self.const(lo)) if lo else selector
                        hit = self.op('ULessThanEqual', delta, self.const(hi - lo), ty='%bool')
                    res = self.op('Select', hit, tgt, res)
                return res
            mid = len(items) // 2
            left, right = items[:mid], items[mid:]
            pivot = right[0][0]
            go_left = self.op('ULessThan', selector, self.const(pivot), ty='%bool')
            lbl_l, lbl_r, merge = self.fresh(), self.fresh(), self.fresh()
            self.body.extend([f'OpSelectionMerge {merge} None',
                              f'OpBranchConditional {go_left} {lbl_l} {lbl_r}'])
            self.label(lbl_l)
            val_l = emit_bst(left)
            end_l = self.current
            self.body.append(f'OpBranch {merge}')
            self.label(lbl_r)
            val_r = emit_bst(right)
            end_r = self.current
            self.body.append(f'OpBranch {merge}')
            self.label(merge)
            return self.op('Phi', val_l, end_l, val_r, end_r)

        return emit_bst(intervals)

    def block_body(self, b):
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
            value = self.value(src)
            if isinstance(value, (Address, Choice)):
                # Agree on the possible allocations before leaving the
                # predecessor. A merge block has no room before its phis,
                # and a loop can switch allocations after its first entry.
                value = self.canonicalize_pointer(value, self.pointer_bases(dest))
            self.incoming[dest] = value

    def block(self, b):
        self.block_body(b)
        cfg = self.cfg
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
        merged = sorted(self.cfg.merged_headers.get(header, ()), key=self.cfg.index.get)
        t_pos = t_id = None
        if merged:
            t_pos = len(self.body)
            t_id = self.fresh()
            self.body.append(None)
        # Reserve the header phis until the backedge values are available.
        phis = {}
        for h in [header, *merged]:
            for v in self.cfg.phis[h]:
                if h == header:
                    initial = self.incoming[v]
                elif kind(v) == 'ptr':
                    bases = self.pointer_bases(v)
                    if len(bases) > 1:
                        initial = Choice(bases, '%undef_u', '%undef_ulong' if self.bda else '%undef_u')
                    elif len(bases) == 1:
                        initial = Address(*bases[0], '%undef_ulong' if (self.bda and bases[0] == PHYSICAL) else '%undef_u')
                    else:
                        initial = self.value(llvm.GetUndef(llvm.TypeOf(v)))
                else:
                    initial = self.value(llvm.GetUndef(llvm.TypeOf(v)))
                if kind(v) == 'ptr':
                    if not isinstance(initial, (Address, Choice)):
                        raise ValueError('unsupported implicit pointer phi')
                leaves = self.leaves(llvm.TypeOf(v), initial)
                ids = [self.fresh() for _ in leaves]
                phis[v] = (len(self.body), leaves, ids)
                self.body.extend([None] * len(leaves))
                self.incoming[v] = self.rebuild(initial, ids)
        loop_ctrl = 'DontUnroll' if self.has_trampoline else 'None'
        self.body.extend([f'OpLoopMerge {exit_block} {latch} {loop_ctrl}', f'OpBranch {body}'])
        self.label(body)
        target = self.region(header, init_target=t_id)
        if merged:
            self.body[t_pos] = f'{t_id} = OpPhi %u {self.const(self.cfg.index[header])} {before} {target} {latch}'
        for v, (pos, leaves, ids) in phis.items():
            back = self.incoming.pop(v)
            if kind(v) == 'ptr' and not isinstance(back, (Address, Choice)):
                raise ValueError('loop changes pointer allocation')
            for i, ((ty, first), dst, (_, last)) in enumerate(
                    zip(leaves, ids, self.leaves(llvm.TypeOf(v), back))):
                self.body[pos + i] = f'{dst} = OpPhi {ty} {first} {before} {last} {latch}'
        again = self.op('IEqual', target, self.const(self.cfg.index[header]), ty='%bool')
        for h in merged:
            again = self.op('LogicalOr', again,
                            self.op('IEqual', target, self.const(self.cfg.index[h]), ty='%bool'),
                            ty='%bool')
        self.body.append(f'OpBranchConditional {again} {latch} {exit_block}')
        self.label(latch)
        self.body.append(f'OpBranch {entry}')
        self.label(exit_block)
        return target

    def region(self, header, init_target=None):
        # Emit dominator-scoped structured control flow:
        # 1. Whenever a block is guarded by 'target == b', wrap the entire
        #    subgraph D(b) dominated by b in a single selection so everything
        #    inside D(b) runs unguarded with native control flow.
        # 2. For 2-way branches, wrap each successor's dominated subgraph D(s)
        #    directly inside OpSelectionMerge arms (handling pure diamonds,
        #    early loop break/continue/return, and if/else-if chains without
        #    synthetic target guards).
        # 3. Switches stay on Shader.switch()'s O(log N) balanced BST (avoiding
        #    Mesa's linear OpSwitch lowering), while (1) wraps each case arm's
        #    dominated body in a single guard.
        order = list(self.cfg.region(header))
        pos = {b: i for i, (b, _, _) in enumerate(order)}
        node_info = {b: (members, exits) for b, members, exits in order}
        merged_set = self.cfg.merged_headers.get(header, set())
        loop_header_phis = {p for h in (({header} if header else set()) | merged_set)
                            for p in self.cfg.phis[h]}
        # SubControlFlow's exit block feeds trampoline header PHIs after
        # region(None) returns, so values it uses remain live out of any arm.
        sub_exit_blocks = ({b for b in self.cfg.blocks if not self.cfg.succ[b]}
                           if header is None and type(self.cfg).__name__ == 'SubControlFlow'
                           else set())
        dag_pred = {b: set() for b, _, _ in order}
        for i, (u, _, exits) in enumerate(order):
            for s in exits:
                if s in pos and pos[s] > i:
                    dag_pred[s].add(u)

        def is_live_out(v, members):
            uses = self.cfg.uses.get(v, set())
            return bool((uses - members) or (sub_exit_blocks and (uses & sub_exit_blocks)))

        def dom_subgraph(entry, sub_order, rem, blocked):
            if entry not in rem or entry in blocked:
                return set()
            dom = {entry}
            start = pos[entry]
            for u, _, _ in sub_order:
                if pos[u] <= start or u not in rem or u in blocked or u in merged_set:
                    continue
                preds = dag_pred[u] & rem
                if preds and preds <= dom:
                    dom.add(u)
            return dom

        def members_of(nodes):
            return set().union(*(node_info[u][0] for u in nodes)) if nodes else set()

        def merge_arm_live_outs(live_arms, arm_phis):
            # live_arms: list of (target_id, exits, end_lbl, incoming_dict, arm_members)
            all_incoming_keys = set().union(*(inc.keys() for _, _, _, inc, _ in live_arms)) - arm_phis
            new_incoming = {}
            for v in sorted(all_incoming_keys, key=lambda x: self.cfg.index.get(llvm.GetInstructionParent(x), 0)):
                entries = [(inc.get(v), end_lbl) for _, _, end_lbl, inc, _ in live_arms]
                new_incoming[v] = self.merge_values(v, entries)
            self.incoming = new_incoming
            for arm_idx, (_, _, _, _, arm_members) in enumerate(live_arms):
                if not arm_members:
                    continue
                for m in sorted(arm_members, key=self.cfg.index.get):
                    for v in self.cfg.phis[m] + self.cfg.instructions[m]:
                        if v in self.values and is_live_out(v, arm_members):
                            entries = [(self.values[v] if i == arm_idx else None, end_lbl)
                                       for i, (_, _, end_lbl, _, _) in enumerate(live_arms)]
                            self.values[v] = self.merge_values(v, entries)

        def emit_seq(sub_order, active_nodes, pending, target, depth=0):
            emitted = set()
            for b, members, exits in sub_order:
                if b in emitted or b not in pending:
                    continue
                rem = active_nodes - emitted
                emitted.add(b)
                guarded = len(pending) > 1
                if guarded:
                    before, taken, merge = self.current, self.fresh(), self.fresh()
                    skipped, incoming = target, self.incoming.copy()
                    test = self.op('IEqual', target, self.const(self.cfg.index[b]), ty='%bool')
                    self.body.extend([f'OpSelectionMerge {merge} None',
                                      f'OpBranchConditional {test} {taken} {merge}'])
                    self.label(taken)
                    dom_b = dom_subgraph(b, sub_order, rem, pending - {b}) if depth < 64 else {b}
                    if len(dom_b) > 1:
                        sub_b = [item for item in sub_order if item[0] in dom_b]
                        sub_target, sub_exits = emit_seq(sub_b, dom_b, {b}, None, depth + 1)
                        if sub_target is None:
                            self.label(merge)
                            target, self.incoming = skipped, incoming
                            emitted.update(dom_b)
                            pending.remove(b)
                            continue
                        after = self.current
                        self.body.append(f'OpBranch {merge}')
                        self.label(merge)
                        target = self.op('Phi', sub_target, after, skipped, before)
                        unit_members = members_of(dom_b)
                        dom_phis = {p for m in unit_members for p in self.cfg.phis[m]} - loop_header_phis
                        for v in list(self.incoming):
                            if v in dom_phis:
                                del self.incoming[v]
                            elif self.incoming[v] != incoming.get(v):
                                self.incoming[v] = self.merge_value(
                                    v, self.incoming[v], incoming.get(v), before, after)
                        for m in sorted(unit_members, key=self.cfg.index.get):
                            for v in self.cfg.phis[m] + self.cfg.instructions[m]:
                                if v in self.values and is_live_out(v, unit_members):
                                    self.values[v] = self.merge_value(
                                        v, self.values[v], None, before, after)
                        emitted.update(dom_b)
                        pending.remove(b)
                        pending.update(sub_exits)
                        continue

                # Try direct structured 2-way branch or multi-way switch on b.
                handled = False
                rem_after = rem - {b}
                blocked = pending - {b}
                if depth < 64 and not (b != header and b in self.cfg.loops):
                    term = llvm.GetBasicBlockTerminator(b)
                    top = llvm.GetInstructionOpcode(term)
                    if top not in (1, 3, 7):
                        succs = self.cfg.succ[b]
                        if len(succs) == 2 and succs[0] != succs[1]:
                            t_blk, f_blk = succs
                            arm_t = (dom_subgraph(t_blk, sub_order, rem, blocked)
                                     if (t_blk in rem_after and t_blk not in blocked and
                                         t_blk not in merged_set and (dag_pred[t_blk] & rem) <= {b})
                                     else set())
                            arm_f = (dom_subgraph(f_blk, sub_order, rem, blocked)
                                     if (f_blk in rem_after and f_blk not in blocked and
                                         f_blk not in merged_set and (dag_pred[f_blk] & rem) <= {b})
                                     else set())
                            if arm_t or arm_f:
                                handled = True
                                self.block_body(b)
                                cond = self.value(llvm.GetCondition(term))
                                d_merge = self.fresh()
                                members_t = members_of(arm_t)
                                members_f = members_of(arm_f)
                                arm_phis = {p for m in (members_t | members_f) for p in self.cfg.phis[m]} - loop_header_phis
                                live_arms = []
                                if arm_t and arm_f:
                                    lbl_t, lbl_f = self.fresh(), self.fresh()
                                    incoming_at_b = self.incoming.copy()
                                    self.body.extend([f'OpSelectionMerge {d_merge} None',
                                                      f'OpBranchConditional {cond} {lbl_t} {lbl_f}'])
                                    self.label(lbl_t)
                                    sub_t = [item for item in sub_order if item[0] in arm_t]
                                    t_res, t_exits = emit_seq(sub_t, arm_t, {t_blk}, None, depth + 1)
                                    if t_res is not None:
                                        live_arms.append((t_res, t_exits, self.current, self.incoming, members_t))
                                        self.body.append(f'OpBranch {d_merge}')
                                    self.incoming = incoming_at_b.copy()
                                    self.label(lbl_f)
                                    sub_f = [item for item in sub_order if item[0] in arm_f]
                                    f_res, f_exits = emit_seq(sub_f, arm_f, {f_blk}, None, depth + 1)
                                    if f_res is not None:
                                        live_arms.append((f_res, f_exits, self.current, self.incoming, members_f))
                                        self.body.append(f'OpBranch {d_merge}')
                                else:
                                    arm_only = arm_t or arm_f
                                    arm_entry = t_blk if arm_t else f_blk
                                    skip_blk = f_blk if arm_t else t_blk
                                    arm_members = members_t if arm_t else members_f
                                    before_d = self.current
                                    incoming_before = self.incoming.copy()
                                    lbl_arm = self.fresh()
                                    t_lbl, f_lbl = (lbl_arm, d_merge) if arm_t else (d_merge, lbl_arm)
                                    self.body.extend([f'OpSelectionMerge {d_merge} None',
                                                      f'OpBranchConditional {cond} {t_lbl} {f_lbl}'])
                                    self.label(lbl_arm)
                                    sub_arm = [item for item in sub_order if item[0] in arm_only]
                                    arm_res, arm_exits = emit_seq(sub_arm, arm_only, {arm_entry}, None, depth + 1)
                                    if arm_res is not None:
                                        live_arms.append((arm_res, arm_exits, self.current, self.incoming, arm_members))
                                        self.body.append(f'OpBranch {d_merge}')
                                    live_arms.append((self.const(self.cfg.index[skip_blk]), {skip_blk},
                                                      before_d, incoming_before, set()))
                                self.label(d_merge)
                                emitted.update(arm_t | arm_f)
                                if not live_arms:
                                    self.body.append('OpUnreachable')
                                    if not guarded:
                                        return None, set()
                                    self.label(merge)
                                    target, self.incoming = skipped, incoming
                                    pending.remove(b)
                                    continue
                                if len(live_arms) == 1:
                                    target, unit_exits, _, inc_only, _ = live_arms[0]
                                    self.incoming = {k: v for k, v in inc_only.items() if k not in arm_phis}
                                else:
                                    unit_exits = set().union(*(ex for _, ex, _, _, _ in live_arms))
                                    if len(unit_exits) == 1:
                                        target = self.const(self.cfg.index[next(iter(unit_exits))])
                                    else:
                                        pairs = [x for t_id, _, end_l, _, _ in live_arms for x in (t_id, end_l)]
                                        target = self.op('Phi', *pairs)
                                    merge_arm_live_outs(live_arms, arm_phis)
                                unit_members = members | members_t | members_f

                if not handled:
                    if b != header and b in self.cfg.loops:
                        target = self.loop(b)
                        unit_members, unit_exits = members, exits
                    else:
                        target = self.block(b)
                        if llvm.GetInstructionOpcode(llvm.GetBasicBlockTerminator(b)) == 7:
                            self.body.append('OpUnreachable')
                            if not guarded:
                                return None, set()
                            self.label(merge)
                            target, self.incoming = skipped, incoming
                            pending.remove(b)
                            continue
                        unit_members, unit_exits = members, exits

                if guarded:
                    after = self.current
                    self.body.append(f'OpBranch {merge}')
                    self.label(merge)
                    target = self.op('Phi', target, after, skipped, before)
                    unit_phis = {p for m in unit_members for p in self.cfg.phis[m]} - loop_header_phis
                    for v in list(self.incoming):
                        if v in unit_phis:
                            del self.incoming[v]
                        elif self.incoming[v] != incoming.get(v):
                            self.incoming[v] = self.merge_value(
                                v, self.incoming[v], incoming.get(v), before, after)
                    # A guarded definition no longer dominates subsequent uses.
                    # Phi edge operands were already captured by the copies above.
                    for m in sorted(unit_members, key=self.cfg.index.get):
                        for v in self.cfg.phis[m] + self.cfg.instructions[m]:
                            if v in self.values and is_live_out(v, unit_members):
                                self.values[v] = self.merge_value(v, self.values[v], None, before, after)
                pending.remove(b)
                pending.update(unit_exits)
            if not pending:
                self.body.append('OpUnreachable')
                return None, set()
            return target, pending

        if init_target is not None:
            pending = {header, *merged_set}
            target = init_target
        else:
            pending = {header or self.cfg.blocks[0]}
            target = None
        result, _ = emit_seq(order, set(pos), pending, target)
        return result

    def function(self, fn, args, *, native=False):
        attr = llvm.GetStringAttributeAtIndex(fn, -1, b'aurora-stack', 12)
        trampoline = None
        if attr:
            length = U()
            value = llvm.GetStringAttributeValue(attr, ct.byref(length))
            self.first_frame = int(ct.string_at(value, length.value))
            trampoline = llvm.GetNamedFunction(self.module, b'__aurora_trampoline_' + llvm.GetValueName(fn))
            self.has_trampoline = True
        if not self.has_trampoline and self.bda and platform.machine().lower() in ('aarch64', 'arm64'):
            entry_bb = llvm.GetFirstBasicBlock(fn)
            if entry_bb and self._needs_borealis_private_stack(fn, entry_bb):
                self.needs_private_stack = True
        for _ in range(3):
            try:
                self.emit_function(fn, args, native, trampoline)
                return
            except NeedsPhysicalStorage as exc:
                if not self.bda or (self.needs_stack and self.force_spill_shared):
                    raise ValueError(str(exc)) from exc
                # Keep existing kernels byte-identical. Only a failed
                # translation escalates first to a private physical stack, and
                # only if still needed to spilling all shared globals.
                prev_tramp = self.has_trampoline
                prev_frame = self.first_frame
                prev_needs_stack = self.needs_stack
                self.__init__(self.module, self.device_vars, bda=True, spill_dynamic=self.spill_dynamic,
                              wg_limit=self.wg_limit)
                self.has_trampoline = prev_tramp
                self.first_frame = prev_frame
                self.needs_private_stack = not prev_tramp
                self.force_spill_shared = prev_needs_stack
                if not prev_tramp:
                    trampoline = False

    def emit_function(self, fn, args, native, trampoline):
        if self.needs_stack and not self.bda:
            raise ValueError('recursive device functions require buffer device addresses')
        self.cfg = ControlFlow(fn)
        self.graphs = [self.cfg]
        if trampoline:
            self.graphs.append(ControlFlow(trampoline, True))
        if self.needs_stack:
            for v in self.cfg.instructions[self.cfg.blocks[0]]:
                if llvm.GetInstructionOpcode(v) == 26:
                    count = llvm.GetOperand(v, 0)
                    if not llvm.IsAConstantInt(count):
                        raise ValueError('variable-sized private allocation')
                    size = llvm.ABISizeOfType(self.layout, llvm.GetAllocatedType(v))
                    self.stack_objects[v] = (size * llvm.ConstIntGetZExtValue(count), None)
        if native and os.environ.get('AURORA_HIP_WMMA') == '1' and any(
                llvm.GetInstructionOpcode(v) == 45 and
                llvm.GetValueName(llvm.GetCalledValue(v)).startswith(b'llvm.amdgcn.wmma.')
                for block in self.cfg.instructions.values() for v in block):
            from hip_spv_wmma import Wmma
            self.wmma = Wmma(self)
            self.use_vmm = True
            # Vulkan memory model without optional DeviceScope.
            self.device_scope = 5  # QueueFamily
        # Workgroup variables must have one storage type for their entire
        # lifetime, including initialization before the first atomic access.
        # Scan both main and trampoline graphs so shared storage layouts agree.
        for cfg in self.graphs:
            for block in cfg.instructions.values():
                for v in block:
                    opcode = llvm.GetInstructionOpcode(v)
                    if opcode not in (27, 28, 56, 57):
                        continue
                    access = operands(v)
                    item = v if opcode == 27 else access[0 if opcode == 28 else 1]
                    pointer = access[1 if opcode == 28 else 0]
                    if opcode in (27, 28) and not llvm.GetOrdering(v):
                        # HIP int4 arrays can be declared as records but moved
                        # as <4 x i32>. Choose the widest aligned access used.
                        if kind(item) == 'vector' and llvm.GetPointerAddressSpace(llvm.TypeOf(pointer)) == 3:
                            ty = llvm.TypeOf(item)
                            lanes = llvm.GetVectorSize(ty)
                            if (lanes in (2, 4) and llvm.GetAlignment(v) >= lanes * 4 and
                                    type_kind(llvm.GetElementType(ty)) in ('i32', 'float')):
                                for root in pointer_roots(pointer):
                                    if llvm.IsAGlobalVariable(root):
                                        self.vector_globals[root] = max(lanes, self.vector_globals.get(root, 0))
                        if opcode == 28 and (self._has_subword_type(llvm.TypeOf(item)) or llvm.GetAlignment(v) < 4):
                            for root in pointer_roots(pointer):
                                if llvm.IsAGlobalVariable(root):
                                    self.subword_written_globals.add(root)
                        continue
                    if opcode in (28, 56, 57) and kind(item) in ('i8', 'i16', 'half', 'bfloat'):
                        for root in pointer_roots(pointer):
                            if llvm.IsAGlobalVariable(root):
                                self.subword_written_globals.add(root)
                    is_wide = kind(item) in ('i64', 'double')
                    todo = [pointer]
                    seen = set()
                    while todo:
                        base = todo.pop()
                        if base in seen:
                            continue
                        seen.add(base)
                        if llvm.IsAGlobalVariable(base):
                            if is_wide:
                                self.wide_globals.add(base)
                            else:
                                self.narrow_atomic_globals.add(base)
                        elif llvm.IsAInstruction(base) or llvm.IsAConstantExpr(base):
                            todo.extend(x for x in operands(base) if kind(x) == 'ptr')
        self.incoming = {}
        self.plan_shared_spill(fn)
        if self.bda:
            # Under GLSL450, raw PhysicalStorageBuffer accesses cannot carry
            # Coherent, so Vulkan compilers (RADV/ACO, AGX) may keep BDA loads
            # cached in L0/L1 across OpMemoryBarrier/OpControlBarrier. When a
            # BDA kernel uses cross-workgroup fences, ordered non-workgroup
            # atomics, or spilled __shared__ in BDA, enable Vulkan memory model
            # availability/visibility barriers (vmm_sync) while keeping pure
            # WMMA GEMM kernels free of MakeAvailable/MakeVisible cache bypass.
            if self.spilled_shared or self.dynamic_spill_active:
                self.vmm_sync = True
            else:
                for cfg in self.graphs:
                    for block in cfg.instructions.values():
                        for v in block:
                            op = llvm.GetInstructionOpcode(v)
                            if op == 55 and scope_name(v) in ('', 'cluster', 'agent'):
                                self.vmm_sync = True
                                break
                            if op in (27, 28, 57) and llvm.GetOrdering(v) >= 4:
                                ptr_op = operands(v)[1 if op == 28 else 0]
                                if llvm.GetPointerAddressSpace(llvm.TypeOf(ptr_op)) != 3:
                                    self.vmm_sync = True
                                    break
                            if op == 56 and max(llvm.GetCmpXchgSuccessOrdering(v),
                                                llvm.GetCmpXchgFailureOrdering(v)) >= 4:
                                if llvm.GetPointerAddressSpace(llvm.TypeOf(operands(v)[0])) != 3:
                                    self.vmm_sync = True
                                    break
                            if op == 45:
                                callee = llvm.GetCalledValue(v)
                                if llvm.IsAInlineAsm(callee):
                                    length = ct.c_size_t()
                                    raw = ct.string_at(llvm.GetInlineAsmAsmString(callee, ct.byref(length)), length.value)
                                    if b''.join(raw.split()) in (b'ld.acquire.gpu.global.u32$0,[$1];',
                                                                 b'st.release.gpu.global.u32[$0],$1;'):
                                        self.vmm_sync = True
                                        break
                        if self.vmm_sync:
                            break
                    if self.vmm_sync:
                        break
            if self.vmm_sync:
                self.use_vmm = True
                self.device_scope = 5  # QueueFamily
        self.label(self.fresh())
        self.arguments(fn, args)
        for v in self.sram_shared:
            if v not in self.values:
                self.values[v] = self.shared(v)
            if v in self.tagged_wg_globals:
                self.tagged_wg_vars[self.values[v].base] = self.tagged_wg_globals[v]
        if trampoline:
            self.emit_trampoline(trampoline)
        if self.region(None) is not None:
            self.body.append('OpReturn')

        if self.needs_stack:
            self.subgroup_ops |= 1 << 31  # StackArguments tail, also preserved by v9.
        if self.counter:
            if trampoline:
                # The logical clock is shared across calls by this invocation.
                self.declarations.append('%ticks = OpVariable %ticksPtr Private %zeroTicks')
            else:
                self.body.insert(1, '%ticks = OpVariable %ticksPtr Function %zeroTicks')

    def emit_trampoline(self, fn):
        # Function-local SSA ids cannot cross an OpFunction boundary. Pass
        # the stack and any referenced physical addresses as scalar values.
        from hip_spv_recursion import dispatch_shader
        entry, current, values = self.body, self.current, self.values
        stack, limit, grid, origin = self.stack_base, self.stack_size, self.grid, self.origin
        dynamic = self.dynamic_scratch_addr
        self.cfg = self.graphs[1]
        self.body, self.values = [], {}
        self.captures = []
        params = []
        types = []

        def parameter(ty, value=None):
            if value is not None:
                self.captures.append(value)
            name = self.fresh()
            types.append(ty)
            params.append(f'{name} = OpFunctionParameter {ty}')
            return name

        def address(value):
            return replace(value, offset=parameter('%ulong', value.offset))

        self.values[llvm.GetParam(fn, 0)] = parameter('%u')
        self.values[llvm.GetParam(fn, 1)] = parameter('%u')
        self.stack_base = address(stack)
        self.stack_size = parameter('%u', limit)
        self.grid = [parameter('%u', v) for v in grid]
        self.origin = [parameter('%u', v) for v in origin]
        if dynamic:
            self.dynamic_scratch_addr = address(dynamic)
        for v, value in values.items():
            if llvm.IsAGlobalVariable(v) and isinstance(value, Address):
                self.values[v] = address(value) if value.space == PHYSICAL[0] else value
        self.label(self.fresh())
        dispatch_shader(self, llvm)
        self.declarations.append('%trampolineType = OpTypeFunction %bool ' + ' '.join(types))
        self.helper_body = ['%trampoline = OpFunction %bool DontInline %trampolineType',
                            *params, *self.body, 'OpFunctionEnd']
        self.cfg = self.graphs[0]
        self.body, self.current, self.values = entry, current, values
        self.stack_base, self.stack_size, self.grid, self.origin = stack, limit, grid, origin
        self.dynamic_scratch_addr = dynamic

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
        if self.subgroup_ops & 0xffff:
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
            if self.subgroup_ops & 16:
                subgroup += 'OpCapability GroupNonUniformShuffle\n'
            if self.subgroup_ops & 16 or self.wmma:
                interface += ' %laneId'
                decorations.append('OpDecorate %laneId BuiltIn SubgroupLocalInvocationId')
                declarations.append('%laneId = OpVariable %sgPtr Input')
        if self.needs_double:
            subgroup += 'OpCapability Float64\n'
            declarations[:0] = ['%d = OpTypeFloat 64', '%undef_d = OpUndef %d']
        if self.atomics64:
            subgroup += 'OpCapability Int64Atomics\n'
            declarations.insert(0, '%wg64 = OpTypePointer Workgroup %ulong')
        if self.atomics64 and not self.bda:
            declarations[:0] = [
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
        if self.needs_half and not self.bda:
            half = ('OpCapability StorageBuffer16BitAccess\n'
                    'OpExtension "SPV_KHR_16bit_storage"\n')
            decorations.extend(['OpDecorate %halves ArrayStride 2',
                                'OpMemberDecorate %halfBlock 0 Offset 0',
                                'OpDecorate %halfBlock Block'])
            declarations[:0] = [
                '%halves = OpTypeRuntimeArray %h',
                '%halfBlock = OpTypeStruct %halves',
                '%halfSsbo = OpTypePointer StorageBuffer %halfBlock',
                '%halfPtr = OpTypePointer StorageBuffer %h',
            ]
        if self.needs_half:
            subgroup += 'OpCapability Float16\n'
            declarations[:0] = ['%h = OpTypeFloat 16', '%hh = OpTypeVector %h 2',
                                '%undef_h = OpUndef %h']
        model = 'Logical'
        if self.bda:
            model = 'PhysicalStorageBuffer64'
            subgroup += 'OpCapability PhysicalStorageBufferAddresses\n'
            declarations.append('%undef_ulong = OpUndef %ulong')
            elements = self.physical_types | {elem for elem, _ in self.vector_types.values()}
            if '%hh' in elements:
                elements.add('%h')
            if '%byte' in elements:
                subgroup += 'OpCapability Int8\nOpCapability StorageBuffer8BitAccess\n'
                declarations.append('%byte = OpTypeInt 8 0')
            if '%short' in elements:
                subgroup += 'OpCapability Int16\n'
                declarations.append('%short = OpTypeInt 16 0')
            if elements & {'%h', '%short'}:
                subgroup += 'OpCapability StorageBuffer16BitAccess\n'
            for ty, (elem, count) in self.vector_types.items():
                declarations.append(f'{ty} = OpTypeVector {elem} {count}')
            for ty in sorted(self.physical_types):
                declarations.append(f'%physical_{ty[1:]} = OpTypePointer PhysicalStorageBuffer {ty}')
            if self.wmma:
                interface += ' %waveId'
                subgroup += self.wmma.headers(declarations)
            elif self.use_vmm:
                subgroup += 'OpCapability VulkanMemoryModel\n'
            # SPIR-V 1.4+ lists every statically used global variable.
            for declaration in declarations:
                if ' = OpVariable ' in declaration and not declaration.endswith(' Input'):
                    interface += ' ' + declaration.split()[0]
        else:
            decorations.extend(['OpDecorate %words ArrayStride 4', 'OpMemberDecorate %block 0 Offset 0',
                                'OpDecorate %block Block'])
            declarations[:0] = ['%words = OpTypeRuntimeArray %u', '%block = OpTypeStruct %words',
                                '%ssbo = OpTypePointer StorageBuffer %block',
                                '%StorageBufferWord = OpTypePointer StorageBuffer %u']
        for lanes in sorted(set(self.vector_shared.values())):
            element = '%wide' if lanes == 2 else '%mask'
            declarations.append(f'%wg_v{lanes} = OpTypePointer Workgroup {element}')
        if self.needs_single_thread:
            declarations.extend([
                f'%st_x = OpSpecConstantOp %bool IEqual %sx {self.const(1)}',
                f'%st_y = OpSpecConstantOp %bool IEqual %sy {self.const(1)}',
                f'%st_z = OpSpecConstantOp %bool IEqual %sz {self.const(1)}',
                '%st_xy = OpSpecConstantOp %bool LogicalAnd %st_x %st_y',
                '%singleThread = OpSpecConstantOp %bool LogicalAnd %st_xy %st_z',
            ])
        return f"""OpCapability Shader
{subgroup}{half}%glsl = OpExtInstImport "GLSL.std.450"
OpMemoryModel {model} {'Vulkan' if self.use_vmm else 'GLSL450'}
OpEntryPoint GLCompute %main "main" %localId %groupId %groups{interface}
OpExecutionMode %main LocalSize 1 1 1
OpDecorate %localId BuiltIn LocalInvocationId
OpDecorate %groupId BuiltIn WorkgroupId
OpDecorate %groups BuiltIn NumWorkgroups
OpDecorate %localSize BuiltIn WorkgroupSize
OpDecorate %sx SpecId 0
OpDecorate %sy SpecId 1
OpDecorate %sz SpecId 2
{chr(10).join(decorations)}
%void = OpTypeVoid
%fn = OpTypeFunction %void
%bool = OpTypeBool
%true = OpConstantTrue %bool
%false = OpConstantFalse %bool
%u = OpTypeInt 32 0
%f = OpTypeFloat 32
%wide = OpTypeVector %u 2
%mask = OpTypeVector %u 4
%undef_u = OpUndef %u
%undef_f = OpUndef %f
%undef_bool = OpUndef %bool
%undef_wide = OpUndef %wide
%result = OpTypeStruct %u %u
%fpair = OpTypeVector %f 2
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
%WorkgroupWord = OpTypePointer Workgroup %u
%PrivateWord = OpTypePointer Private %u
%PushConstantWord = OpTypePointer PushConstant %u
{chr(10).join(declarations)}
{chr(10).join(self.helper_body)}
%main = OpFunction %void None %fn
{chr(10).join(self.body)}
OpFunctionEnd
"""

    @staticmethod
    def compile_asm(data, bda, *, binary=False, stack=False):
        target = 'vulkan1.2' if bda else 'vulkan1.1'
        commands = [['spirv-as', '--target-env', target, '-o', '-']]
        # Full SPIRV-Tools optimization is prohibitively expensive on
        # multi-million-instruction state machines. LLVM already optimized
        # each arm. Always validate the final binary on both paths.
        if not stack or len(data) < 4 << 20:
            commands.append(['spirv-opt', '--target-env=' + target, '-O', '-', '-o', '-'])
        else:
            # Lightweight CFG cleanup takes ~3s on large stack shaders and cuts
            # downstream NIR/AGX compile time by >2x.
            commands.append(['spirv-opt', '--target-env=' + target,
                             '--eliminate-dead-code-aggressive', '--merge-blocks',
                             '--eliminate-dead-branches', '-', '-o', '-'])
        for cmd in commands:
            data = subprocess.run(cmd, input=data, stdout=subprocess.PIPE, check=True).stdout
        validator = os.environ.get('AURORA_HIP_SPIRV_VAL', 'spirv-val')
        for env in (('vulkan1.2',) if bda else ('vulkan1.1', 'vulkan1.2')):
            subprocess.run([validator, '--target-env', env, '-'], input=data, check=True)
        return data if binary else [w for w, in struct.iter_unpack('<I', data)]

    def compile(self):
        return Shader.compile_asm(self.assembly().encode(), self.bda, stack=self.has_trampoline)


LAUNCH_TYPES = ['dim3', 'dim3', 'size_t', 'hipStream_t']


def byte_array(name, data):
    rows = (', '.join(map(str, data[i:i + 24])) for i in range(0, len(data), 24))
    return f'static const unsigned char {name}[] = {{\n' + ',\n'.join(rows) + '};'


def qualified_name(cursor):
    parts = [cursor.spelling]
    parent = cursor.semantic_parent
    while parent and parent.kind != ci.CursorKind.TRANSLATION_UNIT:
        if parent.kind != ci.CursorKind.LINKAGE_SPEC and not parent.is_anonymous():
            parts.append(parent.spelling)
        parent = parent.semantic_parent
    return '::' + '::'.join(reversed(parts))


def symbol_definitions(module, cursors):
    """Publish each host shadow's address, and the storage its object defines."""
    storage = {}
    for v in walk(llvm.GetFirstGlobal(module), llvm.GetNextGlobal):
        if llvm.GetInitializer(v):
            storage.setdefault(symbol_name(v), v)
    shader = Shader(module)
    for cursor in cursors:
        name = cursor.mangled_name
        tag = re.sub(r'\W', '_', name)
        yield (f'#ifndef HIP_SPV_SYMBOL_{tag}\n#define HIP_SPV_SYMBOL_{tag}\n'
               f'[[maybe_unused]] static const void* hip_spv_symbol_{tag}() '
               f'{{ return (const void*)&{qualified_name(cursor)}; }}\n#endif')
        v = None if texture_variable(cursor) else storage.get(name)
        if v and cursor.is_definition() and not llvm.GetNamedGlobal(module, name.encode() + b'.managed'):
            # Optimized storage can be narrower than the source variable.
            symbol = shader.symbol(v)
            size = max(symbol.bytes, cursor.type.get_size())
            yield symbol_registration(tag, name, size, symbol.init.ljust(size, b'\0'))


def symbol_registration(tag, name, size, data):
    init, array = 'nullptr', ''
    if any(data):
        init = f'hip_spv_init_{tag}'
        array = byte_array(init, data) + '\n'
    return (f'#ifndef HIP_SPV_STORAGE_{tag}\n#define HIP_SPV_STORAGE_{tag}\n{array}'
            f'static aurora::SymbolRegistration hip_spv_storage_{tag}{{hip_spv_symbol_{tag}(), '
            f'"{name}", {size}, {init}}};\n#endif')


def managed_variable(module, cursor, path):
    # The host uses the variable itself, so make it a reference to memory
    # visible on both sides.
    name, ty = cursor.mangled_name, f'__typeof__({cursor.type.spelling})'
    v = llvm.GetNamedGlobal(module, name.encode() + b'.managed')
    if not v or not llvm.GetInitializer(v):
        return f'extern {ty}& {cursor.spelling}'
    linkage, key = '', name
    if cursor.linkage == ci.LinkageKind.INTERNAL:
        # Same-named variables in other objects own separate storage.
        linkage, key = 'static ', name + '.' + hashlib.sha256(str(path).encode()).hexdigest()[:16]
    symbol = Shader(module).symbol(v)
    init, array = 'nullptr', ''
    if any(symbol.init):
        init, array = 'init', byte_array('init', symbol.init) + ' '
    return (f'{linkage}{ty}& {cursor.spelling} = *static_cast<{ty}*>([] {{ {array}return '
            f'aurora::managedSymbol("{key}", {symbol.bytes}, {init}); }}())')


def pack_bda(args, info, hidden, setup):
    if not info.arg_bytes:
        return 'nullptr, 0, nullptr, 0'
    buf = 'hip_spv_args'
    setup.append(f'    alignas(16) uint8_t {buf}[{info.arg_bytes}]{{}};')
    tracked = []

    def patch(offset, expr=None, half=False, symbol=False):
        i = len(tracked)
        ptr, addr = f'hip_spv_ptr_{i}', f'hip_spv_addr_{i}'
        if expr:
            setup.append(f'    const void* {ptr} = {expr};')
        else:
            setup.append(f'    const void* {ptr};')
            setup.append(f'    std::memcpy(&{ptr}, {buf} + {offset}, sizeof({ptr}));')
        if symbol:
            setup.append(f'    if (!{ptr}) return hipPeekAtLastError();')
        setup.append(f'    const uint64_t {addr} = aurora::deviceAddress({ptr});')
        if half:
            # Preserve the HIP half-buffer launch diagnostic. The shader's
            # native half accesses require a two-byte-aligned address.
            setup.append(f'    if ({addr} & 1u) return aurora::recordError(hipErrorInvalidValue);')
        setup.append(f'    std::memcpy({buf} + {offset}, &{addr}, sizeof({addr}));')
        tracked.append(ptr)

    for arg in args:
        if arg.unused_object:
            # A stateless host functor has no device storage. Preserve the
            # tracked slot order used to reconstruct graph arguments.
            setup.append(f'    (void){arg.name};')
            tracked.append('nullptr')
        elif arg.pointer:
            patch(arg.offset, f'const_cast<const void*>(static_cast<const volatile void*>({arg.name}))',
                  arg.half_buffer)
        else:
            setup.append(f'    static_assert(sizeof({arg.name}) == {arg.size}, "HIP layout mismatch");')
            setup.append(f'    std::memcpy({buf} + {arg.offset}, &{arg.name}, {arg.size});')
            for offset in arg.patches:
                patch(offset)
    for offset, expr in zip(info.symbol_offsets, hidden):
        patch(offset, expr, symbol=True)
    if tracked:
        setup.append(f"    const void* const hip_spv_tracked[] = {{{', '.join(tracked)}}};")
    pointers = 'hip_spv_tracked' if tracked else 'nullptr'
    return f'{buf}, {info.arg_bytes}, {pointers}, {len(tracked)}'


def bda_tables(args, info, tag, array):
    tables = []

    def emit(label, ty, items):
        if not items:
            return 'nullptr'
        name = f'hip_spv_{label}_{tag}'
        tables.append(f"{array} constexpr {ty} {name}[] = {{{', '.join(items)}}};\n")
        return name

    specs = [f'{{{a.offset}, {a.size}, {int(a.pointer)}}}' for a in args]
    patches = [f'{{{offset}}}' for a in args for offset in a.patches]
    spec = emit('specs', 'aurora::KernelArgSpec', specs)
    patch = emit('patches', 'aurora::KernelPtrPatch', patches)
    offsets = emit('offsets', 'uint32_t', list(map(str, info.symbol_offsets)))
    spill_sym = 'nullptr'
    spill_bytes = '0u'
    if info.spill_words:
        spill_sym = f'hip_spv_spill_{tag}'
        spill_data = '\n'.join('    ' + ', '.join(f'0x{w:08x}' for w in info.spill_words[i:i+8]) + ','
                               for i in range(0, len(info.spill_words), 8))
        tables.append(f'{array} const uint32_t {spill_sym}[] = {{\n{spill_data}\n}};\n')
        spill_bytes = f'sizeof({spill_sym})'
    fields = (f', 0u, true, {int(info.indirect)}, {info.arg_bytes}, '
              f'{spec}, {len(specs)}, {patch}, {len(patches)}, {offsets}, '
              f'{int(info.needs_double)}, {int(info.atomics64)}')
    if info.static_spill_bytes or info.spill_words:
        fields += (f', {info.static_spill_bytes}u, {info.scratch_offset}u, '
                   f'{spill_sym}, {spill_bytes}, {info.spill_arg_bytes}u, '
                   f'{info.spill_scratch_offset}u, {int(info.spill_indirect)}')
    return ''.join(tables), fields, spill_sym, spill_bytes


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
    table = symbols = ''
    hidden = []
    if info.symbols:
        keys = [f'hip_spv_symbol_{x.tag}()' for x in info.symbols]
        hidden = [key if x.managed else f'aurora::symbolAddress({key})'
                  for x, key in zip(info.symbols, keys)]
        table = f"{array} const void* const hip_spv_symbols_{tag}[] = {{{', '.join(keys)}}};\n"
        symbols = f', hip_spv_symbols_{tag}, {len(keys)}u'
    events = ''
    if info.null_mask:
        symbols = (symbols or ', nullptr, 0u') + f', {info.null_mask}u'
        events = f', nullptr, nullptr, {info.null_mask}u'
    if info.bda:
        packed = pack_bda(args, info, hidden, setup)
        extra, fields, spill_sym, spill_bytes = bda_tables(args, info, tag, array)
        spill_tail = ''
        if info.static_spill_bytes or info.spill_words:
            spill_tail = (f', nullptr, nullptr, {info.static_spill_bytes}u, {info.scratch_offset}u, '
                          f'{spill_sym}, {spill_bytes}, {info.spill_arg_bytes}u, '
                          f'{info.spill_scratch_offset}u, {int(info.spill_indirect)}')
        call = f"""    return aurora::launchBda(hipvk_grid, hipvk_block, {shared}, hipvk_stream,
        {code}, sizeof({code}), {packed}, {static_bytes}, {dynamic}, {int(info.indirect)},
        {half}, {int(info.needs_double)}, {int(info.atomics64)}, {info.subgroup_ops}u, {info.min_warp_size}u{spill_tail});"""
        table += extra
        symbols = (symbols or ', nullptr, 0u') + fields
        layout = '-'
    else:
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
        pointers.extend(hidden)
        call = f"""    return aurora::launch(hipvk_grid, hipvk_block, {shared}, hipvk_stream,
        {code}, sizeof({code}), {{{', '.join(pointers)}}}, {{{', '.join(scalars)}}},
        {static_bytes}, {dynamic}, true, {info.half_mask}u, {half},
        {info.subgroup_ops}u, {info.min_warp_size}u, {info.vec2_mask}u, {info.vec4_mask}u{events});"""
        layout = None
        if all(not a.unused_object and a.packed_size in (0, 1, 2, 4, 8) for a in args):
            widths = {0: 's', 1: 'b', 2: 'w', 4: 's', 8: 'q'}
            layout = ''.join('p' if a.pointer else widths[a.packed_size] for a in args) or '-'
    # A single-declaration extern "C" preceding the original kernel must
    # still apply to the function, never to its shader data.
    declaration = ''
    if not member and not specialization:
        declaration = f"{linkage}hipError_t {name}({', '.join(LAUNCH_TYPES)}{params});\n"
    host = f"""{declaration}{array} constexpr uint32_t {code}[] = {{
{data}
}};
{table}{prefix}{linkage}hipError_t {name}(dim3 hipvk_grid, dim3 hipvk_block,
    size_t hipvk_shared, hipStream_t hipvk_stream{params}) {{
{chr(10).join(setup)}
{call}
}}"""
    if layout is None:
        return host
    types = ', '.join(LAUNCH_TYPES + [a.type_name for a in args])
    return host + f"""
{array} aurora::KernelRegistration hip_spv_registration_{tag}{{
    reinterpret_cast<const void*>(static_cast<hipError_t (*)({types})>(&{name})),
    {{{code}, sizeof({code}), "{layout}", {info.static_bytes}, {dynamic}, {half},
      {info.max_threads}u, {info.half_mask}u, {info.subgroup_ops}u, {info.min_warp_size}u,
      {info.vec2_mask}u, {info.vec4_mask}u, "{name}"{symbols}}}}};"""


def host_type_name(text):
    return re.sub(r'\baurora_half\b', '__half', text)


def host_type(ty):
    return host_type_name(ty.spelling)


def pointer_fields(ty):
    """Find pointer slots in the device layout, including arrays of records."""
    ty = ty.get_canonical()
    if ty.kind == ci.TypeKind.POINTER:
        if ty.get_size() != 8:
            raise ValueError('expected a 64-bit device pointer field')
        yield 0
    elif ty.kind == ci.TypeKind.CONSTANTARRAY:
        element = ty.element_type
        offsets = tuple(pointer_fields(element))
        if offsets:
            for i in range(ty.element_count):
                for offset in offsets:
                    yield i * element.get_size() + offset
    elif ty.kind == ci.TypeKind.RECORD:
        for member in ty.get_fields():
            for offset in pointer_fields(member.type):
                bits = member.get_field_offsetof()
                if bits < 0 or bits % 8 or ty.get_declaration().kind == ci.CursorKind.UNION_DECL:
                    raise ValueError(f'ambiguous pointer field in {ty.spelling}')
                yield bits // 8 + offset


def wrapper(module, cursor, name, header=False, specialization=False, *, emit_kernel=launch_wrapper):
    if not cursor.is_definition() and not specialization:
        types = LAUNCH_TYPES + [host_type(a.type) for a in cursor.get_arguments()]
        linkage = 'static ' if cursor.storage_class == ci.StorageClass.STATIC else ''
        return f"{linkage}hipError_t {name}({', '.join(types)});"
    fn = llvm.GetNamedFunction(module, cursor.mangled_name.encode())
    if not fn or not llvm.GetFirstBasicBlock(fn):
        raise ValueError(f'missing device function {cursor.spelling}')
    args = []
    bda = cursor.translation_unit.aurora_bda
    end = 0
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
        spelling = host_type(param.type)
        element = ty.get_pointee()
        if ty.kind in (ci.TypeKind.INCOMPLETEARRAY, ci.TypeKind.CONSTANTARRAY):
            element = ty.element_type
            spelling = host_type(element) + '*'
        half = pointer and (element.kind == ci.TypeKind.FLOAT16 or
                            element.get_declaration().spelling in ('__half', '__hip_bfloat16', 'hip_bfloat16'))
        arg_name = param.spelling or f'__hip_spv_arg_{index}'
        decl = f'{spelling} {arg_name}'
        # A stateless functor can be called through a host pointer. Only
        # omit its binding when Clang eliminated every use of the object.
        unused = (pointer and element.kind == ci.TypeKind.RECORD and element.get_size() == 1
                  and not list(element.get_fields()) and index < llvm.CountParams(fn)
                  and not llvm.GetFirstUse(llvm.GetParam(fn, index)))
        alignment = 8 if pointer else ty.get_align()
        offset = (end + alignment - 1) & -alignment
        patches = tuple(offset + x for x in pointer_fields(ty)) if bda and not pointer else ()
        arg = Parameter(decl, arg_name, '', pointer, False, packed_size=packed_size,
                        type_name=spelling, half_buffer=half, unused_object=unused,
                        offset=offset, alignment=alignment, patches=patches)
        args.append(arg)
        end = offset + arg.size
    tu = cursor.translation_unit
    shader = Shader(module, device_variables(tu), bda=bda)
    shader.function(fn, args)
    if emit_kernel is not launch_wrapper and shader.static_spill_bytes and not shader.stack:
        # The v9 text format lacks native shared-spill metadata and carries the
        # workgroup spill prefix through the stack ABI's subgroup_ops bits.
        shader = Shader(module, device_variables(tu), bda=bda)
        shader.needs_private_stack = True
        shader.function(fn, args)
    if shader.symbols and emit_kernel is not launch_wrapper and not getattr(emit_kernel, 'symbols', False):
        raise ValueError('unsupported device global ' + shader.symbols[0].name + ' in a runtime module')
    tu.aurora_used = {**getattr(tu, 'aurora_used', {}), **{x.tag: x for x in shader.symbols}}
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
    hw_static = shader.shared_bytes + (4 if shader.reduction else 0)
    static_bytes = hw_static if shader.static_spill_bytes else max(declared, shader.shared_bytes) + (4 if shader.reduction else 0)
    spill_words = ()
    spill_arg_bytes = spill_scratch_offset = 0
    spill_indirect = False
    if bda and shader.dynamic and not shader.stack and wg_shared_limit() < 65536:
        spill_shader = Shader(module, device_variables(tu), bda=True, spill_dynamic=True)
        spill_shader.function(fn, args)
        spill_words = tuple(spill_shader.compile())
        spill_arg_bytes = spill_shader.arg_bytes
        spill_scratch_offset = spill_shader.scratch_offset
        spill_indirect = spill_shader.arg_bytes > MAX_PUSH_BYTES
    if shader.stack and shader.static_spill_bytes and emit_kernel is not launch_wrapper:
        # The v9 text format lacks the native bundle's shared spill metadata.
        # Reserve the prefix in units of 512 bytes, rounding up only for v9.
        units = (shader.static_spill_bytes + 511) // 512
        if units > 255:
            raise ValueError('shared spill exceeds v9 stack encoding')
        shader.subgroup_ops |= units << 8
    info = KernelInfo(static_bytes, shader.dynamic,
                      shader.half_mask, shader.needs_half,
                      shader.subgroup_ops, shader.min_warp, 0, 0, max_threads,
                      symbols=tuple(shader.symbols), null_mask=shader.null_mask,
                      bda=bda, arg_bytes=shader.arg_bytes, symbol_offsets=tuple(shader.symbol_offsets),
                      needs_double=shader.needs_double, atomics64=shader.atomics64,
                      static_spill_bytes=shader.static_spill_bytes,
                      scratch_offset=shader.scratch_offset,
                      spill_words=spill_words, spill_arg_bytes=spill_arg_bytes,
                      spill_scratch_offset=spill_scratch_offset, spill_indirect=spill_indirect)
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
            # Everything a macro expands to shares one location, where the
            # tokens are the expansion's own or none at all.
            macro = c.extent.start.offset == template.extent.start.offset
            params.append(host_type_name(c.pretty_printed(ci.PrintingPolicy.create(c))) if macro else
                          ' '.join(t.spelling for t in c.get_tokens()))
            param_types.append(c.type)
        elif c.kind == ci.CursorKind.PARM_DECL:
            args.append(host_type(c.type))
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


def is_managed(module, cursor):
    if llvm.GetNamedGlobal(module, cursor.mangled_name.encode() + b'.managed'):
        return True
    return any(t.spelling == '__managed__' for t in cursor.get_tokens())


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
    # The original declaration stays in the host source as the shadow whose
    # address names a device variable to the runtime.
    variables, constants = [], []
    tu.aurora_used = {}
    for c in declarations:
        attrs = {child.kind for child in c.get_children()}
        if ci.CursorKind.CUDAGLOBAL_ATTR in attrs:
            if c.kind == ci.CursorKind.FUNCTION_TEMPLATE:
                templates.append(c)
                continue
            replacement = wrapper(module, c, c.spelling, header)
        elif c.kind == ci.CursorKind.VAR_DECL and is_managed(module, c):
            replacement = managed_variable(module, c, path)
            variables.append(c)
        elif c.kind == ci.CursorKind.VAR_DECL and device_variable(c):
            if constant_variable(c) and not tu.aurora_bda:
                # Kernels embed the value and the host cannot replace it.
                constants.append(c)
            else:
                variables.append(c)
            continue
        elif c.kind == ci.CursorKind.VAR_DECL and ci.CursorKind.CUDASHARED_ATTR in attrs:
            replacement = ''
        elif (ci.CursorKind.CUDACONSTANT_ATTR in attrs or
              (ci.CursorKind.CUDADEVICE_ATTR in attrs and ci.CursorKind.CUDAHOST_ATTR not in attrs)):
            replacement = ''
        else:
            continue
        edits.append((c.extent.start.offset, c.extent.end.offset, replacement))

    instances = template_instances(tu, templates)
    for template in templates:
        wrappers = template_wrappers(module, template, instances[template.get_usr()].values())
        edits.append((template.extent.start.offset, template.extent.end.offset,
                      '\n'.join(wrappers)))
    starts = [c.extent.start.offset for c in constants + variables]
    for c in constants:
        begin, end = c.extent.start.offset, c.extent.end.offset
        # Leave declarators sharing one statement or a macro expansion.
        if starts.count(begin) == 1 and re.search(rb'\b' + c.spelling.encode() + rb'\b', source[begin:end]):
            edits.append((begin, end, ''))
    parts = [''.join(f'[[maybe_unused]] static const void* hip_spv_symbol_{tag}();\n'
                     for tag in tu.aurora_used)]
    start = 0
    for begin, end, replacement in sorted(edits):
        if begin < start or end <= begin:
            raise ValueError('overlapping or macro-generated kernel reference')
        parts.extend([source[start:begin].decode(), replacement])
        start = end
    parts.append(source[start:].decode())
    if variables:
        parts.append('\n' + '\n'.join(symbol_definitions(module, variables)) + '\n')
    known = device_variables(tu)
    for tag, symbol in tu.aurora_used.items():
        if symbol.name not in known and not symbol.managed:
            # A static local in device code. Its host shadow is private.
            size = symbol.bytes
            parts.append(f'\n#ifndef HIP_SPV_SYMBOL_{tag}\n#define HIP_SPV_SYMBOL_{tag}\n'
                         f'static unsigned char hip_spv_shadow_{tag};\n'
                         f'static const void* hip_spv_symbol_{tag}() {{ return &hip_spv_shadow_{tag}; }}\n#endif\n'
                         + symbol_registration(tag, symbol.name, size, symbol.init or b'') + '\n')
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


def host_code(tu, path, module, header_dir):
    if header_dir is not None:
        # Keep pragma-once identity and quoted sibling includes intact. Mirror
        # user headers containing HIP syntax and their including directories
        # only for this compilation. Never rewrite SDK or system headers.
        files = {}
        for inc in tu.get_includes():
            header = Path(inc.include.name)
            if (not inc.source or header.is_relative_to('/usr') or
                    header.is_relative_to(SDK) or (ROCM and header.is_relative_to(ROCM)) or
                    not header.is_file()):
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
            '#define __forceinline__ inline\nusing hipLaunchParm = int;\n'
            '#undef __managed__\n#undef __constant__\n#define __managed__\n#define __constant__\n'
            '#ifndef HIP_KERNEL_NAME\n#define HIP_KERNEL_NAME(...) __VA_ARGS__\n#endif\n'
            + host_file(tu, path, module))


# Payne-Hanek reduction reads 2/pi through a hardware instruction. This is
# its documented definition with the leading 1201 bits as a table.
TWO_OVER_PI = """
extern "C" __attribute__((device, used, always_inline)) double aurora_trig_preop(double x, int segment) {
    static __attribute__((constant)) const unsigned table[] = {%s};
    unsigned hi = __builtin_bit_cast(unsigned long long, x) >> 32;
    int exponent = hi >> 20 & 0x7ff;
    int shift = (segment & 31) * 53 + (exponent > 1077 ? exponent - 1077 : 0);
    if (shift > 1200) return 0;
    // Bit zero of the first word is the leading bit, worth one half.
    unsigned word = shift / 32, bit = shift %% 32;
    unsigned long long a = (unsigned long long)table[word] << 32 | table[word + 1];
    unsigned long long b = (unsigned long long)table[word + 2] << 32;
    unsigned long long bits = (bit ? a << bit | b >> (64 - bit) : a) >> 11;
    return __builtin_ldexp(double(bits), -53 - shift + (exponent >= 1968 ? 128 : 0));
}
"""


def two_over_pi():
    # Machin's formula in integer arithmetic, with guard bits.
    bits = 1201 + 128
    def arctan(n):
        total, term, k = 0, (1 << bits) // n, 0
        while term:
            total += (-term if k % 2 else term) // (2 * k + 1)
            term //= n * n
            k += 1
        return total
    pi = 4 * (4 * arctan(5) - arctan(239))
    value = (2 << 2 * bits) // pi >> bits - 1201
    value <<= 32 * 41 - 1201
    return ', '.join(f'0x{value >> 32 * i & 0xffffffff:08x}' for i in reversed(range(41)))


def native_library_call(name):
    """Whether Shader.intrinsic lowers an OCML function itself."""
    if (name in EXT_INST or name == '__ocml_sincos_f32' or
            re.fullmatch(r'__ocml_(cvtrt[nzp]_\w+|fmod_f\d+|(add|sub|mul|div)_rte_f(32|64))', name)):
        return True
    op = EXT_INST.get(re.sub(r'f(16|64)$', 'f32', name))
    # GLSL limits transcendental functions to FP32, too little for FP64.
    return bool(op) and (name.endswith('_f16') or op in EXACT)


def inline_options(text):
    # Inline ordinary helpers before lowering the recursive call graph.
    names = re.findall(r'^define (?![^\n]*amdgpu_kernel)[^\n]*?@([\w.]+)\(', text, re.M)
    # Forcing the inliner through a mutually recursive graph can duplicate
    # huge parsers at every call site. Leave cycles and their callers for
    # the trampoline. Every helper reachable by a call-free kernel is still
    # eligible for exactly the original forceattrs pipeline.
    noinline_names = []
    if names:
        defined = set(names)
        kernels = set(re.findall(r'^define [^\n]*amdgpu_kernel[^\n]*?@([-\w.]+)\(', text, re.M))
        deps = TopologicalSorter()
        callers = {}
        callees = {}
        call_counts = {}
        fn_lines = {}
        cooperative = set()
        for match in re.finditer(r'^define [^\n]*?@([-\w.]+)\([^\n]*\{\n(.*?)^}', text, re.M | re.S):
            fname, body = match[1], match[2]
            calls = re.findall(r'\bcall [^\n]*?@([-\w.]+)\(', body)
            helper_calls = [c for c in calls if c in defined]
            callees[fname] = set(helper_calls)
            for callee in helper_calls:
                call_counts[callee] = call_counts.get(callee, 0) + 1
                callers.setdefault(callee, set()).add(fname)
            if fname in defined:
                fn_lines[fname] = body.count('\n')
                deps.add(fname, *callees[fname])
                if (any(n.startswith(('aurora_shuffle', 'aurora_ballot', 'llvm.amdgcn.s.barrier',
                                      'llvm.amdgcn.wave.barrier', '__ockl_wgred_')) for n in calls)
                        or 'fence syncscope("wavefront")' in body):
                    cooperative.add(fname)
        try:
            deps.prepare()
        except CycleError:
            acyclic = set()
            while deps.is_active():
                ready = deps.get_ready()
                acyclic.update(ready)
                deps.done(*ready)
            # A nonrecursive wrapper can call a recursive parser between
            # two collectives. Inline the whole path back to the kernel.
            todo = list(cooperative)
            while todo:
                name = todo.pop()
                for parent in callers.get(name, set()) - cooperative:
                    if parent in defined:
                        cooperative.add(parent)
                        todo.append(parent)
            # Helpers reachable from call-free (non-recursive) kernels must still
            # be force-inlined so those kernels remain trampoline-free.
            nonrec_needed = set()
            for k in kernels:
                reach = set()
                todo = list(callees.get(k, ()))
                while todo:
                    u = todo.pop()
                    if u not in reach:
                        reach.add(u)
                        todo.extend(callees.get(u, ()))
                if reach <= acyclic:
                    nonrec_needed.update(reach)
            # In modules with recursive trampolines, keep large multi-caller
            # non-cooperative acyclic helpers out-of-line so they live once in
            # the trampoline instead of being duplicated 10x-60x by alwaysinline.
            kept_out = {n for n in acyclic if n not in cooperative and n not in nonrec_needed
                        and fn_lines.get(n, 0) > 60 and call_counts.get(n, 0) >= 2}
            noinline_names = [n for n in names if n in kept_out and n not in DISCARDED]
            names = [n for n in names if (n in acyclic or n in cooperative) and n not in kept_out]
    opts = [option for name in names if name not in DISCARDED for option in
            (f'-force-remove-attribute={name}:noinline', f'-force-attribute={name}:alwaysinline')]
    opts.extend(f'-force-attribute={name}:noinline' for name in noinline_names)
    return opts


def link_library(bitcode, flags, directory):
    # OCML defines the remaining math functions in terms of operations the
    # shader compiler supports. Rename native calls first so linking
    # one library function does not replace every fast path in the program.
    text = subprocess.check_output(['llvm-dis', '-', '-o', '-'], input=bitcode).decode()
    if not USE_ROCM:
        return bitcode, inline_options(text)
    library = ROCM / 'amdgcn' / 'bitcode'
    if (library / 'ocml.bc').is_file():
        # The AMDGPU backend expands these with the same precision.
        text = re.sub(r'@llvm\.(exp|exp2|exp10|log|log2|log10|pow|sin|cos|tan|asin|acos|atan|atan2|sinh|cosh|tanh)\.f64\b',
                      r'@__ocml_\1_f64', text)
    calls = set(re.findall(r'^declare [^\n]*@(__ocml_\w+)\(', text, re.M))
    if all(map(native_library_call, calls)) or not (library / 'ocml.bc').is_file():
        return bitcode, inline_options(text)
    for name in calls:
        if native_library_call(name):
            text = re.sub(rf'@{name}\b', f'@{NATIVE_PREFIX}{name}', text)
    source = directory / 'module.ll'
    source.write_text(text)
    inputs = [library / f'{name}.bc' for name in
              ('ocml', 'oclc_isa_version_1151', 'oclc_finite_only_off', 'oclc_unsafe_math_off',
               'oclc_wavefrontsize64_off')]
    linked = subprocess.check_output(['llvm-link', '--only-needed', '--internalize',
                                      '--suppress-warnings', source, *inputs, '-o', '-'])
    text = subprocess.check_output(['llvm-dis', '-', '-o', '-'], input=linked).decode()
    options = inline_options(text)
    if '@llvm.amdgcn.trig.preop.f64' not in text:
        return linked, options
    helper = directory / 'reduction.hip'
    helper.write_text(TWO_OVER_PI % two_over_pi())
    code = subprocess.check_output(['clang++', *flags, '-O2', '-fgpu-rdc', '-emit-llvm', '-c',
                                    helper, '-o', '-'])
    (directory / 'reduction.bc').write_bytes(code)
    # Relocatable code keeps the helper visible to the linker. OCML leaves
    # the denormal mode open, which would block inlining.
    text = text.replace(' denormal_fpenv(dynamic)', '')
    source.write_text(text.replace('@llvm.amdgcn.trig.preop.f64', '@aurora_trig_preop'))
    linked = subprocess.check_output(['llvm-link', '--suppress-warnings', source,
                                      directory / 'reduction.bc', '-o', '-'])
    return linked, options


def ir_pointer_fields(layout, ty):
    """Compute pointer slots in a byref kernel parameter using the target ABI."""
    k = llvm.GetTypeKind(ty)
    if k == 12:
        yield 0
    elif k == 10:
        for i in range(llvm.CountStructElementTypes(ty)):
            offset = llvm.OffsetOfElement(layout, ty, i)
            for field in ir_pointer_fields(layout, llvm.StructGetTypeAtIndex(ty, i)):
                yield offset + field
    elif k == 11:
        elem = llvm.GetElementType(ty)
        stride = llvm.ABISizeOfType(layout, elem)
        for i in range(llvm.GetArrayLength(ty)):
            for field in ir_pointer_fields(layout, elem):
                yield i * stride + field


def prepare_native_kernel(module, fn):
    # Clang emits one argument slot per parameter, passing aggregate values
    # via a byref attribute. The host stub supplies their original addresses.
    shader = Shader(module, bda=True)
    layout = shader.layout
    args = []
    end = 0
    byref = llvm.GetEnumAttributeKindForName(b'byref', 5)
    for i in range(llvm.CountParams(fn)):
        attr = llvm.GetEnumAttributeAtIndex(fn, i + 1, byref)
        param = llvm.GetParam(fn, i)
        ty = llvm.GetTypeAttributeValue(attr) if attr else llvm.TypeOf(param)
        size = llvm.ABISizeOfType(layout, ty)
        align = llvm.ABIAlignmentOfType(layout, ty)
        offset = (end + align - 1) & -align
        patches = tuple(offset + n for n in ir_pointer_fields(layout, ty)) if attr else ()
        args.append(Parameter(str(i), str(i), '', llvm.GetTypeKind(ty) == 12, False,
                              offset=offset, alignment=align, packed_size=size, patches=patches))
        end = offset + size
    shader.function(fn, args, native=True)
    if shader.symbols:
        raise ValueError('mutable device globals require typed host wrappers')
    asm = shader.assembly().encode()
    spill_asm = None
    spill_arg_bytes = spill_scratch_offset = spill_indirect = 0
    if shader.dynamic and not shader.stack and (wg_shared_limit() < 65536 or shader.wmma):
        spill_shader = Shader(module, bda=True, spill_dynamic=True)
        spill_shader.function(fn, args, native=True)
        spill_asm = spill_shader.assembly().encode()
        spill_arg_bytes = spill_shader.arg_bytes
        spill_scratch_offset = spill_shader.scratch_offset
        spill_indirect = int(spill_shader.arg_bytes > MAX_PUSH_BYTES)
    key = b'amdgpu-flat-work-group-size'
    bound = llvm.GetStringAttributeAtIndex(fn, -1, key, len(key))
    threads = 0
    if bound:
        length = U()
        limits = llvm.GetStringAttributeValue(bound, ct.byref(length))
        threads = int(ct.string_at(limits, length.value).split(b',')[1])
    patches = [p for a in args for p in a.patches]
    raw_name = llvm.GetValueName(fn).decode()
    name = llvm.GetValueName(fn) + b'\0'
    name += bytes(-len(name) % 4)
    meta = (raw_name, name, shader.shared_bytes + (4 if shader.reduction else 0),
            shader.dynamic, shader.needs_half, threads,
            shader.subgroup_ops | (shader.wmma.required if shader.wmma else 0), shader.min_warp,
            shader.arg_bytes > MAX_PUSH_BYTES, shader.arg_bytes, shader.needs_double,
            shader.atomics64, args, patches,
            shader.static_spill_bytes, shader.scratch_offset,
            spill_arg_bytes, spill_scratch_offset, spill_indirect, asm, spill_asm)
    return meta


def assemble_native_kernel(meta):
    (raw_name, name, shared_bytes, dynamic, needs_half, threads, subgroup_ops, min_warp,
     indirect, arg_bytes, needs_double, atomics64, args, patches,
     static_spill_bytes, scratch_offset, spill_arg_bytes, spill_scratch_offset,
     spill_indirect, asm, spill_asm) = meta
    try:
        stack = bool(subgroup_ops & (1 << 31))
        code = Shader.compile_asm(asm, True, binary=True, stack=stack)
        tail = Shader.compile_asm(spill_asm, True, binary=True, stack=stack) if spill_asm is not None else b''
    except (ValueError, subprocess.CalledProcessError) as exc:
        raise ValueError(f'{raw_name}: {exc}') from exc
    fields = [len(name), len(code) // 4, shared_bytes,
              dynamic, needs_half, threads, subgroup_ops, min_warp,
              indirect, arg_bytes, needs_double, atomics64, len(args), len(patches),
              static_spill_bytes, scratch_offset, len(tail) // 4,
              spill_arg_bytes, spill_scratch_offset, spill_indirect]
    for arg in args:
        fields.extend((arg.offset, arg.size, arg.pointer))
    fields.extend(patches)
    return struct.pack(f'<{len(fields)}I', *fields) + name + code + tail


def native_bundle(tu, path, module, header_dir):
    # AMDGPU_KERNEL is calling convention 91. Using the emitted entry points
    # includes implicit instantiations and kernels reached via function pointers.
    prepared = []
    for fn in walk(llvm.GetFirstFunction(module), llvm.GetNextFunction):
        if llvm.GetFunctionCallConv(fn) != 91 or llvm.IsDeclaration(fn):
            continue
        try:
            prepared.append(prepare_native_kernel(module, fn))
        except (ValueError, subprocess.CalledProcessError) as exc:
            raise ValueError(f'{llvm.GetValueName(fn).decode()}: {exc}') from exc
    workers = min(4, len(prepared), os.cpu_count() or 1)
    if workers > 1:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            records = list(pool.map(assemble_native_kernel, prepared))
    else:
        records = [assemble_native_kernel(m) for m in prepared]
    return b'AUR2' + struct.pack('<I', len(records)) + b''.join(records)


def device_bitcode(path, flags, tmp):
    # Let Clang identify real asm constraint tokens, including in headers.
    # An overlay preserves include lookup, source positions and the host file.
    def compile_device():
        return subprocess.run(['clang++', *flags, '-fno-vectorize', '-fno-slp-vectorize',
                               '-emit-llvm', '-c', path, '-o', '-'], capture_output=True)

    result = compile_device()
    if result.returncode and b"invalid input constraint 'l'" in result.stderr:
        sources = {}
        for name, line, column in re.findall(
                rb"^(.+?):(\d+):(\d+): error: invalid input constraint 'l'", result.stderr, re.M):
            source = Path(os.fsdecode(name)).absolute()
            if not source.is_file():
                continue
            if source not in sources:
                sources[source] = source.read_bytes().splitlines(keepends=True)
            lines = sources[source]
            row, col = int(line) - 1, int(column) - 1
            if not 0 <= row < len(lines) or lines[row][col:col + 3] != b'"l"':
                continue
            prefix = b''.join(lines[row][:col].split())
            if re.search(rb'asm(?:volatile)?\("(?:ld\.acquire\.gpu\.global\.u32%0,\[%1\];":"=r"\(\w+\):'
                         rb'|st\.release\.gpu\.global\.u32\[%0\],%1;"::)$', prefix):
                lines[row] = lines[row][:col] + b'"r"' + lines[row][col + 3:]
        roots = []
        for source, lines in sources.items():
            replacement = tmp / f'ptx-{len(roots)}'
            replacement.write_bytes(b''.join(lines))
            roots.append({'type': 'file', 'name': str(source), 'external-contents': str(replacement)})
        if roots:
            overlay = tmp / 'ptx.json'
            overlay.write_text(json.dumps({'version': 0, 'use-external-names': False, 'roots': roots}))
            flags.extend(['-ivfsoverlay', str(overlay)])
            result = compile_device()
    sys.stderr.buffer.write(result.stderr)
    result.check_returncode()
    return result.stdout


def translate(path, clang_args=(), header_dir=None, *, emit_module=host_code, no_bda=False):
    flags = ['-x', 'hip', '-std=c++17', '--cuda-device-only', '--offload-arch=gfx1151',
             '-nogpulib', '-fno-builtin-printf', '-O2']
    if emit_module is native_bundle:
        if os.environ.get('AURORA_HIP_WMMA') == '1':
            flags[4] = '--offload-arch=gfx1100'
            # Retain gfx1030 sdot4/udot4 builtins. We lower their IR ourselves.
            flags.extend(['-Xclang', '-target-feature', '-Xclang', '+dot1-insts'])
        else:
            flags[4] = '--offload-arch=gfx1030'
    if USE_ROCM:
        flags.append(f'--rocm-path={ROCM}')
    library_flags = flags.copy()
    runtime = SDK / 'hip/aurora_device_runtime.h'
    with tempfile.TemporaryDirectory() as tmp:
        if not USE_ROCM:
            flags.extend(['-nogpuinc', '-I', str(SDK), '-include', str(runtime)])
        else:
            flags.append('-DAURORA_HIP_USE_ROCM_HEADERS=1')
            shim = Path(tmp) / 'device.h'
            header = f'#include "{runtime}"\n'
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
                # ROCm's conversion operator drops volatile, so host code that
                # reads volatile half values needs a scalar here. Keep a name of
                # its own, which host_type() turns back into Aurora's type.
                header += ('typedef _Float16 aurora_half;\n'
                           '#define half aurora_half\n#define __half aurora_half\n')
            for feature in ('Shuffle', 'Vote', 'Ballot'):
                if f'.has{feature}'.encode() in source:
                    header += f'#define has{feature} arch.hasWarp{feature}\n'
            shim.write_text(header)
            # An explicit -I pointing at the Aurora SDK must not shadow the
            # device headers. Keep the rest of the user's search order intact.
            headers = Path(tmp) / 'include'
            headers.mkdir()
            (headers / 'hip').symlink_to(ROCM / 'include' / 'hip', target_is_directory=True)
            # These portable headers implement collectives with operations
            # the Vulkan backend can lower. Keep ROCm's other device definitions.
            overrides = Path(tmp) / 'overrides'
            for name in ('hip/hip_cooperative_groups.h', 'hip/cooperative_groups/hip_reduce.h',
                         'hip/device_functions.h', 'hip/hip_image_functions.h'):
                if (SDK / name).is_file():
                    dest = overrides / name
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    dest.symlink_to(SDK / name)
            flags.extend(['-I', str(overrides), '-I', str(headers), '-include', str(shim)])
        flags.extend(clang_args)
        bc = device_bitcode(path, flags, Path(tmp))
        bc, linked = link_library(bc, library_flags, Path(tmp))
        # Scalarize arithmetic left by SROA, but preserve vector memory
        # operations until we know the storage class and usable alignment.
        passes = ('pre-isel-intrinsic-lowering,'
                  'function(sroa,early-cse,scalarizer,instcombine,loop-simplify)')
        opt = ['opt', '-mem-intrinsic-expand-size=0']
        if linked:
            opt.extend(['-vectorize-loops=false', '-vectorize-slp=false', *dict.fromkeys(linked)])
            passes = 'forceattrs,default<O2>,' + passes
        if next(arg for arg in reversed(flags) if arg.startswith('-O')) == '-O0':
            # Even unoptimized HIP needs inlining and stack promotion to
            # eliminate ROCm calls and private pointers before translation.
            opt.extend(['-force-remove-attribute=optnone', '-force-remove-attribute=noinline'])
            passes = 'forceattrs,default<O1>,' + passes
        bc = subprocess.check_output([*opt, '-passes=' + passes, '-o', '-'], input=bc)
        if emit_module is native_bundle:
            tu = None
        else:
            resource = subprocess.check_output(['clang++', '-print-resource-dir'], text=True).strip()
            tu = ci.Index.create().parse(str(path), args=[*flags, '-resource-dir=' + resource])
    for diag in tu.diagnostics if tu else ():
        if diag.severity >= ci.Diagnostic.Error:
            raise ValueError(str(diag))
    context = llvm.ContextCreate()
    buf = llvm.CreateMemoryBufferWithMemoryRangeCopy(bc, len(bc), b'hip')
    module = P()
    try:
        if llvm.ParseBitcodeInContext2(context, buf, ct.byref(module)):
            raise ValueError('LLVM could not read device bitcode')
        if any(not llvm.IsDeclaration(fn) and llvm.GetFunctionCallConv(fn) != 91 and
               llvm.GetFirstUse(fn) for fn in walk(llvm.GetFirstFunction(module), llvm.GetNextFunction)):
            from hip_spv_recursion import lower
            updated = lower(llvm, module)
            if updated:
                llvm.DisposeModule(module)
                llvm.DisposeMemoryBuffer(buf)
                llvm.ContextDispose(context)
                context = llvm.ContextCreate()
                module = P()
                buf = llvm.CreateMemoryBufferWithMemoryRangeCopy(updated, len(updated), b'stack')
                if llvm.ParseBitcodeInContext2(context, buf, ct.byref(module)):
                    raise ValueError('LLVM could not read lowered device bitcode')
        if tu:
            tu.aurora_bda = not no_bda and os.environ.get('AURORA_HIP_DISABLE_BDA') != '1'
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
    parser.add_argument('--no-bda', action='store_true', help='use Vulkan 1.1 storage buffers')
    parser.add_argument('--native-bundle', action='store_true', help=argparse.SUPPRESS)
    parser.add_argument('--host-headers', type=Path, help=argparse.SUPPRESS)
    parser.add_argument('--clang-arg', action='append', default=[], help='one Clang argument (repeatable)')
    options = parser.parse_intermixed_args(list(device_options(sys.argv[1:], parser)))
    try:
        if options.input.resolve() == options.output.resolve():
            raise ValueError('input and output must be different files')
        if options.native_bundle:
            options.output.write_bytes(translate(options.input.resolve(), options.clang_arg,
                                                 emit_module=native_bundle))
            return
        options.output.write_text(translate(options.input.resolve(), options.clang_arg, options.host_headers,
                                            no_bda=options.no_bda))
    except (ValueError, OSError, subprocess.CalledProcessError, ci.TranslationUnitLoadError) as exc:
        parser.exit(1, f'hip_clang_spv: {options.input}: {exc}\n')


if __name__ == '__main__':
    main()
