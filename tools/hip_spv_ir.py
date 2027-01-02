"""LLVM C bindings, type and pointer queries, and control flow for HIP lowering."""

import ctypes as ct
from graphlib import CycleError, TopologicalSorter
import re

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
