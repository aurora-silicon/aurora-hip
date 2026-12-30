# SPDX-License-Identifier: MIT
"""Keep kernel control flow native and dispatch recursive callees in one loop.

LLVM supplies types, operands, CFG edges and the target data layout. Print each
function once to retain arbitrary instruction flags and intrinsic signatures.

Two optimizations keep SPIR-V small and fast for Vulkan/NIR drivers (which
inline every OpFunctionCall in main):
  1. Single-Entry Multi-Exit (SEME) barrier-free region outlining collapses
     multiple recursive call sites inside a kernel into a single trampoline
     entry while keeping barriers, collectives and entry allocas in main.
  2. Single-Owner Region-Preserving State Splitting splits recursive callees
     only at call boundaries and multi-owner join/loop-header blocks, keeping
     all call-free branches, switches and loops as native reducible LLVM CFGs
     with register-resident SSA values and zero BDA spills on internal edges.
"""

from collections import defaultdict
from copy import copy
import ctypes as ct
from functools import lru_cache
from graphlib import CycleError, TopologicalSorter
import os
import re
import subprocess


def walk(first, following):
    while first:
        yield first
        first = following(first)


def align(n, a):
    return (n + a - 1) & -a


def defined_calls(llvm, module):
    # Most modules have no surviving helper definitions. Walk their use
    # lists instead of rescanning every instruction in every kernel.
    calls = defaultdict(dict)
    for fn in walk(llvm.GetFirstFunction(module), llvm.GetNextFunction):
        if llvm.IsDeclaration(fn) or llvm.GetFunctionCallConv(fn) == 91:
            continue
        for use in walk(llvm.GetFirstUse(fn), llvm.GetNextUse):
            v = llvm.GetUser(use)
            if llvm.IsACallInst(v) and llvm.GetCalledValue(v) == fn:
                parent = llvm.GetBasicBlockParent(llvm.GetInstructionParent(v))
                calls[parent][v] = fn
    return calls


# Avoid interpreting type names, quoted assembly or strings as SSA references.
# Quoted local identifiers (%"foo") start with % and are matched as tokens.
TOKEN = re.compile(r'%(?:"(?:[^"\\]|\\.)*"|[-a-zA-Z$._0-9]+)|"(?:[^"\\]|\\.)*"')

SKIPPED_INTRINSICS = (
    b'llvm.lifetime.',
    b'llvm.assume',
    b'llvm.experimental.noalias.scope.decl',
)

BARRIER_PREFIXES = (
    b'llvm.amdgcn.s.barrier',
    b'llvm.amdgcn.wave.barrier',
    b'llvm.amdgcn.wmma.',
    b'aurora_shuffle',
    b'aurora_ballot',
    b'aurora_any',
    b'aurora_all',
    b'__ockl_wgred_',
    b'__ockl_grid_sync',
)


def printed_value(ll, value, ty=False):
    p = (ll.PrintTypeToString if ty else ll.PrintValueToString)(value)
    try:
        return ct.string_at(p).decode()
    finally:
        ll.DisposeMessage(p)


def printed_module(ll, module):
    p = ll.PrintModuleToString(module)
    try:
        return ct.string_at(p).decode()
    finally:
        ll.DisposeMessage(p)


def module_function_texts(mod_text):
    """Map function name -> exact 'define ... }' text from printed_module().

    LLVMPrintValueToString(fn) runs a per-function SlotTracker whose #N
    attribute group numbers and !M metadata IDs can disagree with the module's
    SlotTracker in LLVMPrintModuleToString(mod), silently turning e.g. a
    side-effecting call into memory(none) when spliced back into the module.
    Always parse function bodies from the same printed_module() text we splice
    into.
    """
    return {m[1]: m[0] for m in re.finditer(
        r'^define [^\n]*?@([-\w.]+)\([^\n]*\{\n.*?^}', mod_text, flags=re.M | re.S)}


def parse_function_ir(ll, fn, text=None):
    """Parse printed LLVM IR of fn and map each basic block and instruction.

    Returns (header, blocks, bb_label, bb_insts, inst_text, val_name) where:
      - header: the 'define ... {' line without trailing '{'
      - blocks: ordered list of LLVMBasicBlockRef
      - bb_label: dict[bb] -> LLVM label string without leading '%'
      - bb_insts: dict[bb] -> list of LLVMValueRef instructions
      - inst_text: dict[inst] -> full printed instruction text (multiline for switch)
      - val_name: dict[val] -> '%name' for params and non-void instructions
    """
    if text is None:
        text = printed_value(ll, fn)
    raw_lines = text.splitlines()
    header_idx = next(i for i, line in enumerate(raw_lines) if line.startswith('define '))
    header = raw_lines[header_idx].rsplit('{', 1)[0].rstrip()

    blocks = list(walk(ll.GetFirstBasicBlock(fn), ll.GetNextBasicBlock))
    val_name = {}
    unnamed = 0
    for i in range(ll.CountParams(fn)):
        arg = ll.GetParam(fn, i)
        name = ll.GetValueName(arg).decode()
        val_name[arg] = '%' + (name or str(unnamed))
        unnamed += not name

    # Collect (label_before_or_None, inst_text) in order from the printed body.
    parsed = []
    pending_label = None
    for line in raw_lines[header_idx + 1:]:
        if line == '}':
            break
        if not line or line.startswith(';'):
            continue
        if line.startswith('    ') or line.startswith('  ]'):
            parsed[-1] = (parsed[-1][0], parsed[-1][1] + '\n' + line)
        elif line.startswith('  '):
            parsed.append((pending_label, line.strip()))
            pending_label = None
        else:
            # Strip trailing "; preds = ..." comment outside quotes, then ':'.
            in_q = False
            esc = False
            end = len(line)
            for idx, ch in enumerate(line):
                if esc:
                    esc = False
                elif ch == '\\' and in_q:
                    esc = True
                elif ch == '"':
                    in_q = not in_q
                elif ch == ';' and not in_q:
                    end = idx
                    break
            lbl = line[:end].strip()
            if lbl.endswith(':'):
                pending_label = lbl[:-1]

    it = iter(parsed)
    bb_label = {}
    bb_insts = {}
    inst_text = {}
    for b_idx, b in enumerate(blocks):
        insts = list(walk(ll.GetFirstInstruction(b), ll.GetNextInstruction))
        bb_insts[b] = insts
        for j, v in enumerate(insts):
            lbl, line = next(it)
            if j == 0:
                bb_label[b] = lbl if lbl is not None else str(unnamed)
            inst_text[v] = line
            if ll.GetTypeKind(ll.TypeOf(v)) != 0:
                val_name[v] = line.split(' = ', 1)[0]
    if next(it, None) is not None:
        raise ValueError('unexpected multiline LLVM instruction in ' + ll.GetValueName(fn).decode())
    return header, blocks, bb_label, bb_insts, inst_text, val_name


def compute_dominators(blocks, pred):
    """Dense-bitset dominator calculation on a single-entry CFG."""
    index = {b: i for i, b in enumerate(blocks)}
    full = (1 << len(blocks)) - 1
    dom = dict.fromkeys(blocks, full)
    dom[blocks[0]] = 1
    changed = True
    while changed:
        changed = False
        for b in blocks[1:]:
            ps = [p for p in pred[b] if p in index]
            if not ps:
                dom[b] = 1 << index[b]
                continue
            new = full
            for p in ps:
                new &= dom[p]
            new |= 1 << index[b]
            if dom[b] != new:
                dom[b] = new
                changed = True
    return dom, index


def fix_addrspace5_in_op(rhs, extra_decls):
    """Rewrite addrspace(5) -> addrspace(1) in a lowered callee instruction."""
    if 'addrspace(5)' not in rhs and '.p5' not in rhs:
        return rhs
    out = rhs.replace('addrspace(5)', 'addrspace(1)')
    # Avoid illegal no-op addrspacecast ptr addrspace(1) %x to ptr addrspace(1).
    out = re.sub(r'\baddrspacecast\s+ptr addrspace\(1\)\s+(\S+)\s+to\s+ptr addrspace\(1\)\b',
                 r'bitcast ptr addrspace(1) \1 to ptr addrspace(1)', out)
    # Rewrite @llvm.memcpy/memmove/memset .p5 -> .p1 and record declarations.
    if '@llvm.mem' in out and '.p5' in out:
        def repl_mem(m):
            kind, suffix = m[1], m[2]
            new_suffix = re.sub(r'\bp5\b', 'p1', suffix)
            full = f'llvm.mem{kind}.{new_suffix}'
            if full not in extra_decls:
                parts = new_suffix.split('.')
                if kind == 'set':
                    # llvm.memset.p1.i64(ptr addrspace(1), i8, i64, i1)
                    as_dst, len_ty = parts[0], parts[1]
                    p_dst = 'ptr' if as_dst == 'p0' else f'ptr addrspace({as_dst[1:]})'
                    extra_decls[full] = f'declare void @{full}({p_dst}, i8, {len_ty}, i1)'
                else:
                    # llvm.memcpy/memmove.p1.p0.i64(ptr addrspace(1), ptr, i64, i1)
                    as_dst, as_src, len_ty = parts[0], parts[1], parts[2]
                    p_dst = 'ptr' if as_dst == 'p0' else f'ptr addrspace({as_dst[1:]})'
                    p_src = 'ptr' if as_src == 'p0' else f'ptr addrspace({as_src[1:]})'
                    extra_decls[full] = f'declare void @{full}({p_dst}, {p_src}, {len_ty}, i1)'
            return '@' + full
        out = re.sub(r'@llvm\.mem(cpy|move|set)\.([a-zA-Z0-9._]+)', repl_mem, out)
    return out


# ---------------------------------------------------------------------------
# Phase 1: SEME Barrier-Free Region Outlining (eliminates multi-site calls)
# ---------------------------------------------------------------------------

def _is_barrier_inst(ll, v, text):
    op = ll.GetInstructionOpcode(v)
    if op == 45:
        callee = ll.GetCalledValue(v)
        cname = ll.GetValueName(callee) if callee else b''
        if cname.startswith(BARRIER_PREFIXES):
            return True
    if op == 55 and ('syncscope("wavefront")' in text or 'syncscope("workgroup")' in text):
        return True
    return False


def _implicit_derived(ll, blocks, bb_insts):
    """Find llvm.amdgcn.implicitarg.ptr values and derived pointer ops."""
    implicit = set()
    for b in blocks:
        for v in bb_insts[b]:
            if ll.GetInstructionOpcode(v) == 45:
                callee = ll.GetCalledValue(v)
                if callee and ll.GetValueName(callee) == b'llvm.amdgcn.implicitarg.ptr':
                    implicit.add(v)
    if not implicit:
        return implicit
    changed = True
    while changed:
        changed = False
        for b in blocks:
            for v in bb_insts[b]:
                if v in implicit:
                    continue
                op = ll.GetInstructionOpcode(v)
                # GEP (29), bitcast (41), addrspacecast (68), phi (44), select (46)
                if op in (29, 41, 44, 46, 68):
                    for i in range(ll.GetNumOperands(v)):
                        if ll.GetOperand(v, i) in implicit:
                            implicit.add(v)
                            changed = True
                            break
    return implicit


def _storable_type(ll, dl, ty):
    tk = ll.GetTypeKind(ty)
    if tk in (0, 7, 9, 14, 15, 16):  # void, label, function, metadata, x86_mmx, token
        return False
    if tk == 12:
        return True
    return ll.ABISizeOfType(dl, ty) > 0


def _type_layout(ll, dl, ty):
    if ll.GetTypeKind(ty) == 12:
        return 8, 8
    return ll.ABIAlignmentOfType(dl, ty), ll.ABISizeOfType(dl, ty)


def _format_const_or_val(ll, v, val_map, ty_fn):
    if v in val_map:
        return val_map[v]
    if ll.IsAGlobalVariable(v):
        return '@' + ll.GetValueName(v).decode()
    raw = printed_value(ll, v)
    tstr = ty_fn(ll.TypeOf(v))
    if raw.startswith(tstr + ' '):
        return raw[len(tstr) + 1:]
    # Fallback: strip printed type prefix.
    raw_ty = printed_value(ll, ll.TypeOf(v), True).split(' = type ')[0]
    if raw.startswith(raw_ty + ' '):
        return raw[len(raw_ty) + 1:]
    return raw


def _rewrite_terminator_targets(ll, term, inst_text, target_map, val_map, ty_fn):
    """Re-emit an LLVM terminator with rewritten block labels and SSA names."""
    op = ll.GetInstructionOpcode(term)
    if op == 1:
        return '  ret void'
    if op == 7:
        return '  unreachable'
    nsucc = ll.GetNumSuccessors(term)
    succs = [ll.GetSuccessor(term, i) for i in range(nsucc)]
    if op == 70 or nsucc == 1:
        return f'  br label %{target_map[succs[0]]}'
    if op == 71 or nsucc == 2:
        cond = _format_const_or_val(ll, ll.GetCondition(term), val_map, ty_fn)
        return f'  br i1 {cond}, label %{target_map[succs[0]]}, label %{target_map[succs[1]]}'
    if op == 3:
        key_v = ll.GetOperand(term, 0)
        key = _format_const_or_val(ll, key_v, val_map, ty_fn)
        kty = ty_fn(ll.TypeOf(key_v))
        cases = []
        for i in range(1, nsucc):
            lit = _format_const_or_val(ll, ll.GetSwitchCaseValue(term, i), val_map, ty_fn)
            cases.append(f'    {kty} {lit}, label %{target_map[succs[i]]}')
        return '\n'.join([f'  switch {kty} {key}, label %{target_map[succs[0]]} [', *cases, '  ]'])
    raise ValueError('unsupported terminator in SEME outlining: ' + inst_text[term])


def _cheap_base(ll, v):
    """Return the sole variable operand of a reproducible expression."""
    # Freeze, loads and variable-index GEPs must retain their chosen value.
    if ll.GetInstructionOpcode(v) not in (29, 30, 31, 32, 41, 60):
        return None
    if any(not ll.IsAConstantInt(ll.GetOperand(v, i)) for i in range(1, ll.GetNumOperands(v))):
        return None
    return ll.GetOperand(v, 0)


def _id_call(ll, v):
    return (ll.GetInstructionOpcode(v) == 45 and
            ll.GetValueName(ll.GetCalledValue(v)).startswith(
                (b'llvm.amdgcn.workitem.id.', b'llvm.amdgcn.workgroup.id.')))


def _shared_root(ll, v):
    while ll.IsAInstruction(v) or ll.IsAConstantExpr(v):
        op = ll.GetInstructionOpcode(v) if ll.IsAInstruction(v) else ll.GetConstOpcode(v)
        if op not in (29, 41, 60):
            return False
        v = ll.GetOperand(v, 0)
    return ll.IsAGlobalVariable(v) and ll.GetPointerAddressSpace(ll.TypeOf(v)) == 3


def _invocation_constant(ll, v, depth=0):
    """Only expressions reproducible from literals, shared globals and invocation IDs."""
    if depth > 8:
        return False
    if ll.IsAConstantInt(v):
        return True
    if ll.IsAGlobalVariable(v):
        return ll.GetPointerAddressSpace(ll.TypeOf(v)) == 3
    if ll.IsAInstruction(v):
        if _id_call(ll, v):
            return True
        op = ll.GetInstructionOpcode(v)
    elif ll.IsAConstantExpr(v):
        op = ll.GetConstOpcode(v)
    else:
        return False
    # No loads, freeze, PHIs, undef, or calls that depend on active lanes.
    return (op in (8, 10, 12, 20, 21, 22, 23, 24, 25, 29, 30, 31, 32, 41, 60) and
            all(_invocation_constant(ll, ll.GetOperand(v, i), depth + 1)
                for i in range(ll.GetNumOperands(v))))


def _outline_kernel(ll, dl, fn, fn_calls, fn_text=None):
    """Outline maximal barrier-free SEME regions with >= 2 calls from kernel fn.

    Returns (new_kernel_text, [outlined_fn_texts]) or None if nothing outlined.
    """
    header, blocks, bb_label, bb_insts, inst_text, val_name = parse_function_ir(ll, fn, fn_text)
    kname = ll.GetValueName(fn).decode()
    implicit = _implicit_derived(ll, blocks, bb_insts)

    @lru_cache(None)
    def ty_raw(ty):
        return printed_value(ll, ty, True).split(' = type ')[0]

    # Build CFG over blocks.
    succ = {}
    pred = {b: [] for b in blocks}
    for b in blocks:
        term = bb_insts[b][-1]
        s_list = [ll.GetSuccessor(term, i) for i in range(ll.GetNumSuccessors(term))]
        succ[b] = s_list
        for s in dict.fromkeys(s_list):
            pred[s].append(b)

    # Identify pinned blocks (cannot be outlined into trampoline).
    pinned = set()
    block_calls = {b: 0 for b in blocks}
    def_block = {}
    for b in blocks:
        for v in bb_insts[b]:
            if v in val_name:
                def_block[v] = b
            if v in fn_calls:
                block_calls[b] += 1
            op = ll.GetInstructionOpcode(v)
            if op == 26 or _is_barrier_inst(ll, v, inst_text[v]):
                pinned.add(b)
            elif v in implicit:
                pinned.add(b)
            else:
                for i in range(ll.GetNumOperands(v)):
                    if ll.GetOperand(v, i) in implicit:
                        pinned.add(b)
                        break

    # If the entry block has no barriers, we can virtually split it after its
    # last alloca / implicitarg-using instruction so call-heavy entry blocks
    # (and barrier-free kernels) can outline their entire body!
    entry = blocks[0]
    entry_has_barrier = any(_is_barrier_inst(ll, v, inst_text[v]) for v in bb_insts[entry])
    entry_split_idx = None
    if not entry_has_barrier:
        last_pin = -1
        for idx, v in enumerate(bb_insts[entry][:-1]):
            op = ll.GetInstructionOpcode(v)
            if op == 26 or v in implicit or any(
                    ll.GetOperand(v, i) in implicit for i in range(ll.GetNumOperands(v))):
                last_pin = idx
        # Only bother splitting entry if entry is pinned AND there are remaining
        # instructions (or if entry itself has calls or dominates unpinned blocks).
        if last_pin + 1 < len(bb_insts[entry]):
            entry_split_idx = last_pin + 1

    # Actually perform the virtual entry split in our CFG representation if useful:
    # create a synthetic entry_body block when entry has calls or kernel has 0 barriers.
    any_barrier = any(_is_barrier_inst(ll, v, inst_text[v]) for b in blocks for v in bb_insts[b])
    do_entry_split = (entry_split_idx is not None and
                      (not any_barrier or block_calls[entry] > 0))
    ENTRY_BODY = object()
    if do_entry_split:
        pro_insts = bb_insts[entry][:entry_split_idx]
        body_insts = bb_insts[entry][entry_split_idx:]
        bb_insts[entry] = pro_insts
        bb_insts[ENTRY_BODY] = body_insts
        bb_label[ENTRY_BODY] = '__aurora_ebody'
        blocks.insert(1, ENTRY_BODY)
        for v in body_insts:
            if v in val_name:
                def_block[v] = ENTRY_BODY
        block_calls[ENTRY_BODY] = sum(1 for v in body_insts if v in fn_calls)
        block_calls[entry] = 0
        old_succ = succ[entry]
        succ[entry] = [ENTRY_BODY]
        succ[ENTRY_BODY] = old_succ
        pred[ENTRY_BODY] = [entry]
        for s in dict.fromkeys(old_succ):
            pred[s] = [ENTRY_BODY if p == entry else p for p in pred[s]]
        pinned.add(entry)
    else:
        pinned.add(entry)

    # Filter to blocks reachable from entry.
    reach = set()
    todo = [entry]
    while todo:
        u = todo.pop()
        if u in reach:
            continue
        reach.add(u)
        todo.extend(succ[u])
    blocks = [b for b in blocks if b in reach]
    for b in blocks:
        pred[b] = [p for p in pred[b] if p in reach]

    dom, b_index = compute_dominators(blocks, pred)

    # Compute immediate dominators for top-down dominator-tree pre-order.
    dom_children = defaultdict(list)
    for b in blocks[1:]:
        strict = dom[b] & ~(1 << b_index[b])
        # idom is the unique dominator with the largest dominator bitset.
        idom = max((blocks[i] for i in range(len(blocks)) if strict & (1 << i)),
                   key=lambda d: dom[d].bit_count())
        dom_children[idom].append(b)

    preorder = []
    stack = [entry]
    while stack:
        u = stack.pop()
        preorder.append(u)
        for ch in reversed(dom_children[u]):
            stack.append(ch)

    # Pre-index PHI incoming blocks (accounting for entry split!).
    # phi_in[p] = list of (val, pred_block)
    phi_in = {}
    orig_entry = entry
    for b in blocks:
        for v in bb_insts[b]:
            if ll.GetInstructionOpcode(v) == 44:
                entries = []
                for i in range(ll.CountIncoming(v)):
                    src_bb = ll.GetIncomingBlock(v, i)
                    if do_entry_split and src_bb == orig_entry:
                        src_bb = ENTRY_BODY
                    if src_bb in reach:
                        entries.append((ll.GetIncomingValue(v, i), src_bb))
                phi_in[v] = entries

    # Select maximal disjoint barrier-free SEME regions containing >= 2 calls.
    selected = []
    claimed = set()
    for E in preorder:
        if E in pinned or E in claimed:
            continue
        e_bit = 1 << b_index[E]
        # Start with all unpinned, unclaimed blocks dominated by E and reachable
        # from E without leaving that set.
        R = set()
        todo = [E]
        while todo:
            u = todo.pop()
            if u in R or u in pinned or u in claimed or not (dom[u] & e_bit):
                continue
            R.add(u)
            todo.extend(succ[u])
        # Enforce Single-Entry: prune any x != E with a predecessor outside R.
        while True:
            bad = {x for x in R if x != E and any(p not in R for p in pred[x])}
            if not bad:
                break
            R -= bad
        # Re-verify reachability from E after pruning.
        R_reach = set()
        todo = [E]
        while todo:
            u = todo.pop()
            if u in R and u not in R_reach:
                R_reach.add(u)
                todo.extend(succ[u])
        R = R_reach
        if sum(block_calls[b] for b in R) < 2:
            continue

        # Validate live-in and live-out types before committing to outline R.
        info = _analyze_region(ll, dl, R, E, blocks, bb_insts, succ, pred, phi_in,
                               def_block, val_name, implicit, dom, b_index)
        if info is None:
            continue
        selected.append(info)
        claimed.update(R)

    if not selected:
        return None

    # Emit outlined helper functions and rewrite the kernel K.
    serial = [0]

    def fresh(prefix):
        serial[0] += 1
        return f'%{prefix}.{serial[0]}'

    # Pass 1: Emit outlined functions, allocas, and record PHI rewrites across regions.
    outlined_fns = []
    entry_allocas = []       # extra allocas inserted at top of kernel entry
    region_meta = {}         # E -> dict for emitting K's stub in Pass 2
    phi_rewrites = defaultdict(dict)      # exit_block X -> {phi_v: [(val, new_lbl), ...]}
    phi_removed_preds = defaultdict(set)  # exit_block X -> set of removed pred blocks in R

    for r_idx, info in enumerate(selected):
        R = info['R']
        E = info['E']
        r_blocks = info['r_blocks']
        exits = info['exits']
        int_preds_E = info['int_preds_E']
        ext_preds_E = info['ext_preds_E']
        e_phis = info['e_phis']
        # A barrier-free region can reference dozens of fields of the same
        # kernel object. Pass the base once and rebuild constant addresses
        # in the helper. Frame can then sink them to their actual uses.
        live_in = set()
        rebuild = {}

        def import_value(v):
            if v in live_in or v in rebuild or v not in val_name:
                return
            # Another region exports only its original live-outs. Looking
            # through one of them could import a private definition.
            if v not in def_block or def_block[v] in claimed:
                live_in.add(v)
                return
            base = _cheap_base(ll, v)
            if base is not None:
                inputs = [base]
            elif (_invocation_constant(ll, v) or
                  (ll.GetInstructionOpcode(v) == 29 and _shared_root(ll, v))):
                # A dynamic shared GEP needs only its integer indices. Rebuild
                # lane/warp indices too when their entire expression is pure.
                inputs = [ll.GetOperand(v, i) for i in range(ll.GetNumOperands(v))]
            else:
                live_in.add(v)
                return
            if any(u in implicit for u in inputs):
                live_in.add(v)
                return
            for u in inputs:
                import_value(u)
            rebuild[v] = inst_text[v].split(' = ', 1)[1]

        for v in info['live_in']:
            import_value(v)
        direct_out = info['direct_out']
        exit_phis = info['exit_phis']

        has_internal_ret = any(ll.GetInstructionOpcode(bb_insts[b][-1]) == 1 for b in r_blocks)
        need_tag = (len(exits) + (1 if has_internal_ret else 0)) > 1
        out_fn_name = f'__aurora_outlined_{kname}_{r_idx}'

        # Layout %out_struct if any live-outs exist.
        slot_off = {}
        cur_off = 0
        for v in direct_out:
            a, sz = _type_layout(ll, dl, ll.TypeOf(v))
            cur_off = align(cur_off, a)
            slot_off[('d', v)] = cur_off
            cur_off += sz
        for j, phis_j in enumerate(exit_phis):
            for p in phis_j:
                a, sz = _type_layout(ll, dl, ll.TypeOf(p))
                cur_off = align(cur_off, a)
                slot_off[('p', j, p)] = cur_off
                cur_off += sz
        out_size = align(cur_off, 16) if cur_off else 0

        out_buf = None
        if out_size:
            out_buf = fresh('ol_buf')
            entry_allocas.append(f'  {out_buf} = alloca [{out_size} x i8], align 16, addrspace(5)')

        # Map values and labels inside the outlined function.
        fn_val_map = {}
        fn_params = []
        call_args = []

        e_phi_init_param = {}
        e_phi_init_vars = {}
        if int_preds_E:
            for p in e_phis:
                init_v = fresh('ol_init')
                pty = ty_raw(ll.TypeOf(p))
                pname = f'%in.phi.{len(fn_params)}'
                fn_params.append(f'{pty} {pname}')
                call_args.append(f'{pty} {init_v}')
                e_phi_init_param[p] = pname
                e_phi_init_vars[p] = init_v

        for v in sorted(live_in, key=val_name.get):
            pname = f'%in.{len(fn_params)}'
            vty = ty_raw(ll.TypeOf(v))
            fn_params.append(f'{vty} {pname}')
            call_args.append(f'{vty} {val_name[v]}')
            fn_val_map[v] = pname
        for v in rebuild:
            fn_val_map[v] = f'%derived.{len(fn_val_map)}'

        out_param = None
        if out_size:
            out_param = '%out.buf'
            fn_params.append(f'ptr addrspace(5) {out_param}')
            call_args.append(f'ptr addrspace(5) {out_buf}')

        # Assign fresh SSA names for all instructions defined inside R.
        for b in r_blocks:
            for v in bb_insts[b]:
                if b == E and not int_preds_E and ll.GetInstructionOpcode(v) == 44:
                    continue
                if v in val_name:
                    fn_val_map[v] = f'%r.{len(fn_val_map)}'

        r_bb_lbl = {b: f'rb.{i}' for i, b in enumerate(r_blocks)}
        exit_lbl = {X: f'out.exit.{j}' for j, X in enumerate(exits)}
        target_map = {**r_bb_lbl, **exit_lbl}

        tok_map = {}
        for v, new_name in fn_val_map.items():
            if v in val_name:
                tok_map[val_name[v]] = new_name

        def sub_tokens(s):
            return TOKEN.sub(lambda m: tok_map.get(m[0], m[0]), s)

        ret_ty = 'i32' if need_tag else 'void'
        fn_lines = [f'define internal {ret_ty} @{out_fn_name}({", ".join(fn_params)}) {{']
        if int_preds_E or rebuild:
            fn_lines.append('out.entry:')
            for v, rhs in rebuild.items():
                fn_lines.append(f'  {fn_val_map[v]} = {sub_tokens(rhs)}')
            fn_lines.append(f'  br label %{r_bb_lbl[E]}')

        for b in r_blocks:
            fn_lines.append(f'{r_bb_lbl[b]}:')
            insts = bb_insts[b]
            term = insts[-1]
            for v in insts[:-1]:
                op = ll.GetInstructionOpcode(v)
                if op == 44:
                    if b == E and not int_preds_E:
                        continue
                    pty = ty_raw(ll.TypeOf(v))
                    pairs = []
                    if b == E:
                        pairs.append(f'[ {e_phi_init_param[v]}, %out.entry ]')
                    for val, pb in phi_in[v]:
                        if pb in R:
                            pairs.append(f'[ {_format_const_or_val(ll, val, fn_val_map, ty_raw)}, %{r_bb_lbl[pb]} ]')
                    fn_lines.append(f'  {fn_val_map[v]} = phi {pty} ' + ', '.join(pairs))
                    continue
                if op == 45 and ll.GetValueName(ll.GetCalledValue(v)).startswith(SKIPPED_INTRINSICS):
                    continue
                line = inst_text[v]
                if v in val_name:
                    rhs = line.split(' = ', 1)[1]
                    fn_lines.append(f'  {fn_val_map[v]} = {sub_tokens(rhs)}')
                else:
                    fn_lines.append('  ' + sub_tokens(line))
            if ll.GetInstructionOpcode(term) == 1 and need_tag:
                fn_lines.append('  br label %out.ret')
            else:
                fn_lines.append(_rewrite_terminator_targets(
                    ll, term, inst_text, target_map, fn_val_map, ty_raw))

        if has_internal_ret and need_tag:
            fn_lines.extend(['out.ret:', f'  ret i32 {len(exits)}'])

        for j, X in enumerate(exits):
            fn_lines.append(f'{exit_lbl[X]}:')
            phi_merged = {}
            for p in exit_phis[j]:
                pty = ty_raw(ll.TypeOf(p))
                mname = f'%ephi.{j}.{len(phi_merged)}'
                pairs = [
                    f'[ {_format_const_or_val(ll, val, fn_val_map, ty_raw)}, %{r_bb_lbl[pb]} ]'
                    for val, pb in phi_in[p] if pb in R
                ]
                fn_lines.append(f'  {mname} = phi {pty} ' + ', '.join(pairs))
                phi_merged[p] = mname
            x_dom = dom[X]
            for v in direct_out:
                if x_dom & (1 << b_index[def_block[v]]):
                    off = slot_off[('d', v)]
                    vty = ty_raw(ll.TypeOf(v))
                    gep = f'%gep.d.{j}.{off}'
                    fn_lines.append(f'  {gep} = getelementptr i8, ptr addrspace(5) {out_param}, i64 {off}')
                    fn_lines.append(f'  store {vty} {fn_val_map[v]}, ptr addrspace(5) {gep}')
            for p in exit_phis[j]:
                off = slot_off[('p', j, p)]
                pty = ty_raw(ll.TypeOf(p))
                gep = f'%gep.p.{j}.{off}'
                fn_lines.append(f'  {gep} = getelementptr i8, ptr addrspace(5) {out_param}, i64 {off}')
                fn_lines.append(f'  store {pty} {phi_merged[p]}, ptr addrspace(5) {gep}')
            fn_lines.append(f'  ret i32 {j}' if need_tag else '  ret void')
        fn_lines.append('}')
        outlined_fns.append('\n'.join(fn_lines))

        # Build K's post-PHI call body and dispatch blocks, recording PHI rewrites for exits.
        call_lines = []
        if need_tag:
            tag = fresh('ol_tag')
            call_lines.append(f'  {tag} = call i32 @{out_fn_name}({", ".join(call_args)})')
        else:
            call_lines.append(f'  call void @{out_fn_name}({", ".join(call_args)})')

        for v in direct_out:
            off = slot_off[('d', v)]
            vty = ty_raw(ll.TypeOf(v))
            gep = fresh('ol_gep')
            call_lines.append(f'  {gep} = getelementptr i8, ptr addrspace(5) {out_buf}, i64 {off}')
            call_lines.append(f'  {val_name[v]} = load {vty}, ptr addrspace(5) {gep}')

        disp_blocks = []
        if len(exits) == 0:
            call_lines.append('  ret void')
        elif not need_tag:
            X = exits[0]
            if not exit_phis[0]:
                call_lines.append(f'  br label %{bb_label[X]}')
                phi_removed_preds[X].update(R)
            else:
                dlbl = f'ol.disp.{r_idx}.0'
                call_lines.append(f'  br label %{dlbl}')
                dlines = [f'{dlbl}:']
                for p in exit_phis[0]:
                    off = slot_off[('p', 0, p)]
                    pty = ty_raw(ll.TypeOf(p))
                    gep = fresh('ol_pgep')
                    lv = fresh('ol_pval')
                    dlines.append(f'  {gep} = getelementptr i8, ptr addrspace(5) {out_buf}, i64 {off}')
                    dlines.append(f'  {lv} = load {pty}, ptr addrspace(5) {gep}')
                    phi_rewrites[X].setdefault(p, []).append((lv, dlbl))
                dlines.append(f'  br label %{bb_label[X]}')
                disp_blocks.append(dlines)
                phi_removed_preds[X].update(R)
        else:
            sw_cases = []
            for j, X in enumerate(exits):
                dlbl = f'ol.disp.{r_idx}.{j}'
                dlines = [f'{dlbl}:']
                for p in exit_phis[j]:
                    off = slot_off[('p', j, p)]
                    pty = ty_raw(ll.TypeOf(p))
                    gep = fresh('ol_pgep')
                    lv = fresh('ol_pval')
                    dlines.append(f'  {gep} = getelementptr i8, ptr addrspace(5) {out_buf}, i64 {off}')
                    dlines.append(f'  {lv} = load {pty}, ptr addrspace(5) {gep}')
                    phi_rewrites[X].setdefault(p, []).append((lv, dlbl))
                dlines.append(f'  br label %{bb_label[X]}')
                disp_blocks.append(dlines)
                phi_removed_preds[X].update(R)
                if j > 0:
                    sw_cases.append(f'    i32 {j}, label %{dlbl}')
            if has_internal_ret:
                rlbl = f'ol.ret.{r_idx}'
                disp_blocks.append([f'{rlbl}:', '  ret void'])
                sw_cases.append(f'    i32 {len(exits)}, label %{rlbl}')
            call_lines.extend([f'  switch i32 {tag}, label %ol.disp.{r_idx}.0 [', *sw_cases, '  ]'])

        region_meta[E] = (info, e_phi_init_vars, call_lines, disp_blocks)

    # Pass 2: Reconstruct kernel K (all phi_rewrites/phi_removed_preds are now complete).
    k_lines = [header + ' {']
    for b in blocks:
        if b in claimed and b not in region_meta:
            continue
        k_lines.append(f'{bb_label[b]}:')
        if b == entry and entry_allocas:
            k_lines.extend(entry_allocas)
        if b in region_meta:
            info, e_phi_init_vars, call_lines, disp_blocks = region_meta[b]
            removed = phi_removed_preds.get(b, set())
            for p in info['e_phis']:
                pty = ty_raw(ll.TypeOf(p))
                allowed = info['ext_preds_E'] if info['int_preds_E'] else None
                pairs = [
                    f'[ {_format_const_or_val(ll, val, val_name, ty_raw)}, %{bb_label[pb]} ]'
                    for val, pb in phi_in[p]
                    if pb not in removed and (allowed is None or pb in allowed)
                ]
                for lv, dlbl in phi_rewrites.get(b, {}).get(p, ()):
                    pairs.append(f'[ {lv}, %{dlbl} ]')
                dst_name = e_phi_init_vars[p] if info['int_preds_E'] else val_name[p]
                k_lines.append(f'  {dst_name} = phi {pty} ' + ', '.join(pairs))
            k_lines.extend(call_lines)
            for dlines in disp_blocks:
                k_lines.extend(dlines)
            continue
        insts = bb_insts[b]
        if b == entry and do_entry_split:
            for v in insts:
                k_lines.append('  ' + inst_text[v])
            k_lines.append(f'  br label %{bb_label[ENTRY_BODY]}')
            continue
        for v in insts:
            op = ll.GetInstructionOpcode(v)
            if op == 44 and (b in phi_removed_preds or do_entry_split):
                pty = ty_raw(ll.TypeOf(v))
                removed = phi_removed_preds.get(b, set())
                pairs = [
                    f'[ {_format_const_or_val(ll, val, val_name, ty_raw)}, %{bb_label[pb]} ]'
                    for val, pb in phi_in[v] if pb not in removed
                ]
                for lv, dlbl in phi_rewrites.get(b, {}).get(v, ()):
                    pairs.append(f'[ {lv}, %{dlbl} ]')
                k_lines.append(f'  {val_name[v]} = phi {pty} ' + ', '.join(pairs))
            else:
                k_lines.append('  ' + inst_text[v])
    k_lines.append('}')
    return '\n'.join(k_lines), outlined_fns


def _analyze_region(ll, dl, R, E, blocks, bb_insts, succ, pred, phi_in,
                    def_block, val_name, implicit, dom, b_index):
    """Compute live-in, direct live-out, and exit PHIs for candidate region R."""
    r_blocks = [E] + [b for b in blocks if b in R and b is not E]
    exits = []
    exit_set = set()
    for b in r_blocks:
        for s in succ[b]:
            if s not in R and s not in exit_set:
                exit_set.add(s)
                exits.append(s)

    int_preds_E = {p for p in pred[E] if p in R}
    ext_preds_E = {p for p in pred[E] if p not in R}
    e_phis = [v for v in bb_insts[E] if ll.GetInstructionOpcode(v) == 44]

    defined_in_R = set()
    for b in r_blocks:
        for v in bb_insts[b]:
            if b == E and not int_preds_E and ll.GetInstructionOpcode(v) == 44:
                continue
            if v in val_name:
                defined_in_R.add(v)

    # Find live-in values (defined in K outside defined_in_R and used inside R
    # or on edges leaving R into exit PHIs).
    live_in_set = set()

    def record_use(u):
        if u in val_name and u not in defined_in_R:
            live_in_set.add(u)

    for b in r_blocks:
        for v in bb_insts[b]:
            op = ll.GetInstructionOpcode(v)
            if op == 44:
                if b == E and not int_preds_E:
                    continue
                for val, pb in phi_in[v]:
                    if pb in R:
                        record_use(val)
                continue
            if op == 45 and ll.GetValueName(ll.GetCalledValue(v)).startswith(SKIPPED_INTRINSICS):
                continue
            for i in range(ll.GetNumOperands(v)):
                record_use(ll.GetOperand(v, i))

    exit_phis = []
    for X in exits:
        phis_j = []
        for v in bb_insts[X]:
            if ll.GetInstructionOpcode(v) != 44:
                break
            r_entries = [(val, pb) for val, pb in phi_in[v] if pb in R]
            if r_entries:
                phis_j.append(v)
                for val, _ in r_entries:
                    record_use(val)
        exit_phis.append(phis_j)

    # Find direct live-outs (defined_in_R used in K\R outside exit PHI R-edges).
    direct_out_set = set()
    for b in blocks:
        if b in R:
            continue
        for v in bb_insts[b]:
            op = ll.GetInstructionOpcode(v)
            if op == 44:
                for val, pb in phi_in[v]:
                    if pb not in R and val in defined_in_R:
                        direct_out_set.add(val)
            else:
                for i in range(ll.GetNumOperands(v)):
                    u = ll.GetOperand(v, i)
                    if u in defined_in_R:
                        direct_out_set.add(u)

    # Validate no implicitarg sentinels and all crossing types are storable.
    for v in live_in_set | direct_out_set:
        if v in implicit or not _storable_type(ll, dl, ll.TypeOf(v)):
            return None
    for phis_j in exit_phis:
        for p in phis_j:
            if p in implicit or not _storable_type(ll, dl, ll.TypeOf(p)):
                return None
    if int_preds_E:
        for p in e_phis:
            if p in implicit or not _storable_type(ll, dl, ll.TypeOf(p)):
                return None

    return {
        'R': R,
        'E': E,
        'r_blocks': r_blocks,
        'exits': exits,
        'int_preds_E': int_preds_E,
        'ext_preds_E': ext_preds_E,
        'e_phis': e_phis,
        'live_in': sorted(live_in_set, key=lambda v: val_name[v]),
        'direct_out': sorted(direct_out_set, key=lambda v: val_name[v]),
        'exit_phis': exit_phis,
    }


def _outline_module(ll, module):
    """Run SEME barrier-free outlining on any kernel with >= 2 trampoline calls."""
    calls = defined_calls(ll, module)
    multi = {ll.GetValueName(fn).decode(): fn for fn in calls
             if ll.GetFunctionCallConv(fn) == 91 and len(calls[fn]) >= 2}
    if not multi:
        return None

    # Assign unique names to all unnamed values and blocks via LLVM's instnamer
    # so rewriting kernels never breaks unnamed %0/%1 sequencing.
    named_bc = subprocess.check_output(['opt', '-passes=instnamer', '-o', '-'],
                                       input=printed_module(ll, module).encode())
    ctx = ll.ContextCreate()
    buf = ll.CreateMemoryBufferWithMemoryRangeCopy(named_bc, len(named_bc), b'named')
    mod2 = ct.c_void_p()
    try:
        if ll.ParseBitcodeInContext2(ctx, buf, ct.byref(mod2)):
            raise ValueError('LLVM could not read instnamer bitcode')
        calls2 = defined_calls(ll, mod2)
        dl2 = ll.GetModuleDataLayout(mod2)
        text = printed_module(ll, mod2)
        fn_texts = module_function_texts(text)
        rewritten = {}
        extra_fns = []
        for fn in calls2:
            if ll.GetFunctionCallConv(fn) != 91 or len(calls2[fn]) < 2:
                continue
            name = ll.GetValueName(fn).decode()
            res = _outline_kernel(ll, dl2, fn, calls2[fn], fn_texts.get(name))
            if res is not None:
                k_text, fns = res
                rewritten[name] = k_text
                extra_fns.extend(fns)
        if not rewritten:
            return None

        def repl(m):
            return rewritten[m[1]] if m[1] in rewritten else m[0]

        text = re.sub(r'^define [^\n]*?@([-\w.]+)\([^\n]*\{\n.*?^}', repl, text, flags=re.M | re.S)
        text += '\n' + '\n\n'.join(extra_fns) + '\n'
        return subprocess.check_output(
            ['opt', '-passes=mem2reg,instcombine,simplifycfg,loop-simplify,dce', '-o', '-'],
            input=text.encode())
    finally:
        if mod2:
            ll.DisposeModule(mod2)
        ll.DisposeMemoryBuffer(buf)
        ll.ContextDispose(ctx)


# ---------------------------------------------------------------------------
# Phase 2: Single-Owner Region-Preserving State Splitting
# ---------------------------------------------------------------------------

class Chunk:
    def __init__(self, idx, bb, *, resume=None):
        self.idx = idx
        self.bb = bb
        self.phis = []
        self.ops = []
        self.term = None
        self.is_call = False
        self.resume = resume
        self.succ = []       # intra-state successors (empty if is_call)
        self.live_succ = []  # liveness successors ([resume_chunk] if is_call, else succ)
        self.live_pred = []
        self.defs = set()
        self.pc = 0


def _find_irreducible_entries(states_set, owners, chunks):
    """Verify every state's owned sub-CFG is reducible; return entries to promote if not."""
    promoted = set()
    by_state = defaultdict(list)
    for c in chunks:
        o = owners.get(c)
        if o and len(o) == 1:
            by_state[next(iter(o))].append(c)
    for s, sub in by_state.items():
        if len(sub) <= 2:
            continue
        # Ensure s is first.
        if sub[0] is not s:
            sub.remove(s)
            sub.insert(0, s)
        sub_set = set(sub)
        pred = {c: [] for c in sub}
        for c in sub:
            for w in c.succ:
                if w in sub_set and w is not s:
                    pred[w].append(c)
        dom, idx = compute_dominators(sub, pred)
        # Remove dominator backedges; a single-entry CFG is reducible iff
        # the remaining edges form a DAG.
        indeg = {c: 0 for c in sub}
        fwd = {c: [] for c in sub}
        for c in sub:
            for w in c.succ:
                if w in sub_set and w is not s:
                    if dom[c] & (1 << idx[w]):
                        continue  # backedge
                    fwd[c].append(w)
                    indeg[w] += 1
        q = [c for c in sub if indeg[c] == 0]
        visited = 0
        while q:
            u = q.pop()
            visited += 1
            for w in fwd[u]:
                indeg[w] -= 1
                if indeg[w] == 0:
                    q.append(w)
        if visited < len(sub):
            rem = {c for c in sub if indeg[c] > 0}
            # Promote a cycle entry (has a predecessor outside rem, or first in rem).
            entry_cand = next((c for c in sub if c in rem and any(p not in rem for p in pred[c])),
                              next(c for c in sub if c in rem))
            promoted.add(entry_cand)
    return promoted


class Frame:
    def __init__(self, ir, fn, calls):
        self.ir, self.fn, self.calls = ir, fn, calls
        ll = ir.ll
        self.kernel = ll.GetFunctionCallConv(fn) == 91
        self.args = [ll.GetParam(fn, i) for i in range(ll.CountParams(fn))]
        self.invariants = set(self.args) & ir.invariants.keys()
        self.locations, self.allocas, self.byval = {}, {}, {}
        self.names = {}
        self.instructions = {}
        self.states = []
        self.size = 0 if self.kernel else 8  # return PC, saved relative FP
        self.alignment = 16
        self.ret = ll.GetReturnType(ll.GlobalGetValueType(fn))
        self.name = ll.GetValueName(fn).decode()
        text = ir.fn_text(fn)
        self.header = next(line for line in text.splitlines() if line.startswith('define '))
        byval = ll.GetEnumAttributeKindForName(b'byval', 5)
        unnamed = 0
        for i, arg in enumerate(self.args):
            name = ll.GetValueName(arg).decode()
            self.names[arg] = '%' + (name or str(unnamed))
            unnamed += not name
            attr = ll.GetEnumAttributeAtIndex(fn, i + 1, byval)
            if attr:
                ty = ll.GetTypeAttributeValue(attr)
                self.byval[arg] = ty
                self.allocas[arg] = self.reserve(ty)
            elif not self.kernel and arg not in self.invariants:
                self.locations[arg] = self.reserve(ll.TypeOf(arg))

        if self.kernel:
            # Keep LLVM's block labels, PHIs, intrinsic calls and branches intact.
            # Only replace the call instructions. The shader prologue allocates
            # the kernel's private objects before the first recursive frame.
            self.source = text.splitlines()
            self.sites = {}
            lines = iter((i, line.strip()) for i, line in enumerate(self.source)
                         if line.startswith('  ') and not line.startswith(('    ', '  ]')))
            for b in walk(ll.GetFirstBasicBlock(fn), ll.GetNextBasicBlock):
                for v in walk(ll.GetFirstInstruction(b), ll.GetNextInstruction):
                    i, line = next(lines)
                    if ll.GetTypeKind(ll.TypeOf(v)):
                        self.names[v] = line.split(' = ', 1)[0]
                        self.instructions[v] = line
                    if v in calls:
                        self.sites[i] = v
            return

        # 1. Split basic blocks ONLY at actual trampoline call instructions.
        lines = iter(line.strip() for line in text.splitlines() if line.startswith('  ') and
                     not line.startswith('    ') and not line.startswith('  ]'))
        chunks = []
        first_chunk = {}
        last_chunk = {}
        def_chunk = {}
        for b in walk(ll.GetFirstBasicBlock(fn), ll.GetNextBasicBlock):
            chunk = Chunk(len(chunks), b)
            chunks.append(chunk)
            first_chunk[b] = chunk
            for v in walk(ll.GetFirstInstruction(b), ll.GetNextInstruction):
                op = ll.GetInstructionOpcode(v)
                line = next(lines)
                if ll.GetTypeKind(ll.TypeOf(v)) != 0:
                    self.names[v] = line.split(' = ', 1)[0]
                    self.instructions[v] = line
                if op == 26:
                    n = ll.GetOperand(v, 0)
                    if not ll.IsAConstantInt(n):
                        raise ValueError('dynamic device stack allocation in ' + self.name)
                    self.allocas[v] = self.reserve(ll.GetAllocatedType(v), ll.GetAlignment(v),
                                                   ll.ConstIntGetZExtValue(n))
                elif op == 44:
                    chunk.phis.append(v)
                    chunk.defs.add(v)
                    def_chunk[v] = chunk
                elif v in calls:
                    chunk.term = v
                    chunk.is_call = True
                    res = Chunk(len(chunks), b, resume=v)
                    chunks.append(res)
                    chunk.live_succ = [res]
                    if ll.GetTypeKind(ll.TypeOf(v)) != 0:
                        res.defs.add(v)
                        def_chunk[v] = res
                    chunk = res
                elif v == ll.GetBasicBlockTerminator(b):
                    chunk.term = v
                elif op == 45 and ll.GetValueName(ll.GetCalledValue(v)).startswith(SKIPPED_INTRINSICS):
                    continue
                else:
                    chunk.ops.append((v, line))
                    if ll.GetTypeKind(ll.TypeOf(v)) != 0:
                        chunk.defs.add(v)
                        def_chunk[v] = chunk
            last_chunk[b] = chunk

        if next(lines, None) is not None:
            raise ValueError('unexpected multiline LLVM instruction in ' + self.name)

        for b, end in last_chunk.items():
            succ_chunks = [first_chunk[ll.GetSuccessor(end.term, i)]
                           for i in range(ll.GetNumSuccessors(end.term))]
            end.succ = succ_chunks
            end.live_succ = list(succ_chunks)

        # Keep only chunks reachable from entry in the liveness CFG.
        entry_chunk = chunks[0]
        reachable = set()
        todo = [entry_chunk]
        while todo:
            u = todo.pop()
            if u in reachable:
                continue
            reachable.add(u)
            todo.extend(u.live_succ)
        chunks = [c for c in chunks if c in reachable]
        for c in chunks:
            c.succ = [w for w in c.succ if w in reachable]
            c.live_succ = [w for w in c.live_succ if w in reachable]
            for w in c.live_succ:
                w.live_pred.append(c)

        # 2. Single-Owner Region-Preserving State Splitting fixed point.
        # Promote ONLY frontier join blocks (where two different owner sets meet),
        # never downstream blocks that merely inherit a join's multi-owner set!
        pred_intra = {c: [] for c in chunks}
        for c in chunks:
            for w in c.succ:
                pred_intra[w].append(c)

        states_set = {entry_chunk} | {c for c in chunks if c.resume is not None}
        while True:
            owners = defaultdict(set)
            for s in states_set:
                seen = {s}
                todo = [s]
                while todo:
                    u = todo.pop()
                    owners[u].add(s)
                    for w in u.succ:
                        if w in states_set:
                            continue
                        if w not in seen:
                            seen.add(w)
                            todo.append(w)
            multi = {c for c, o in owners.items() if c not in states_set and len(o) >= 2}
            if multi:
                frontier = {c for c in multi
                            if any(owners.get(p) != owners[c] for p in pred_intra[c])}
                states_set.update(frontier or {next(iter(multi))})
                continue
            irred = _find_irreducible_entries(states_set, owners, chunks)
            if irred:
                states_set.update(irred)
                continue
            break

        # Order states deterministically with entry_chunk first at self.states[0].
        self.states = [c for c in chunks if c in states_set]
        if self.states[0] is not entry_chunk:
            self.states.remove(entry_chunk)
            self.states.insert(0, entry_chunk)
        self.states_set = states_set
        self.last_chunk = last_chunk
        self.def_chunk = def_chunk
        self.state_of = {}
        self.owned = {s: [] for s in self.states}
        for c in chunks:
            o = owners.get(c)
            if not o:
                continue
            s = next(iter(o))
            self.state_of[c] = s
            self.owned[s].append(c)
        # Ensure each state s is at index 0 of self.owned[s].
        for s, sub in self.owned.items():
            if sub[0] is not s:
                sub.remove(s)
                sub.insert(0, s)

        # 3. Exact chunk-level backward liveness for cross-state values only.
        tracked = set(def_chunk.keys()) | {a for a in self.args if a not in self.byval}
        tracked -= set(self.allocas.keys())

        # Collect uses per chunk (regular ops/term) and edge uses (PHIs).
        live_in = {c: set() for c in chunks}
        live_out = {c: set() for c in chunks}
        use_chunks = defaultdict(set)
        edge_use_chunks = defaultdict(set)

        for c in chunks:
            if c not in self.state_of:
                continue
            for v, _ in c.ops:
                for u in ir.operands(v):
                    if u in tracked and def_chunk.get(u) is not c:
                        use_chunks[u].add(c)
            if c.term:
                for u in ir.operands(c.term):
                    if u in tracked and def_chunk.get(u) is not c:
                        use_chunks[u].add(c)
            for p in c.phis:
                for i in range(ll.CountIncoming(p)):
                    src_bb = ll.GetIncomingBlock(p, i)
                    src_c = last_chunk.get(src_bb)
                    if src_c is None or src_c not in self.state_of:
                        continue
                    val = ll.GetIncomingValue(p, i)
                    if val in tracked:
                        edge_use_chunks[val].add(src_c)

        for v in tracked:
            dc = def_chunk.get(v)  # None for non-byval params
            todo_in = list(use_chunks.get(v, ()))
            todo_out = list(edge_use_chunks.get(v, ()))
            while todo_in or todo_out:
                while todo_in:
                    c = todo_in.pop()
                    if v in live_in[c]:
                        continue
                    live_in[c].add(v)
                    for p in c.live_pred:
                        if v not in live_out[p]:
                            todo_out.append(p)
                while todo_out:
                    c = todo_out.pop()
                    if v in live_out[c]:
                        continue
                    live_out[c].add(v)
                    if dc is not c and v not in live_in[c]:
                        todo_in.append(c)

        self.live_in = live_in

        # Determine exact set of values requiring BDA frame slots:
        #   - non-byval params (already in self.locations)
        #   - PHIs of any state entry S in states_set
        #   - any value live-in to any state entry S in states_set
        state_phis = {p for s in self.states for p in s.phis}
        cross_state = set(self.locations.keys()) | state_phis
        for s in self.states:
            cross_state.update(live_in[s])
        # Rematerialize unary casts and constant-index addresses only when
        # the source already survives every boundary crossed by the result.
        # Extending the source's lifetime would invalidate slot coloring.
        self.remat = {}
        self.fixed = set()
        for c in chunks:
            for v, line in c.ops:
                if v not in cross_state:
                    continue
                if _invocation_constant(ll, v):
                    self.fixed.add(v)
                    continue
                base = _cheap_base(ll, v)
                if base is None:
                    continue
                if base in def_chunk and any(v in live_in[s] and base not in live_in[s]
                                             and base not in s.phis for s in self.states):
                    continue
                self.remat[v] = (base, line.split(' = ', 1)[1])
        cross_state.difference_update(self.remat)
        cross_state.difference_update(self.fixed, self.invariants)
        self.cross_state = cross_state
        self.state_phis = state_phis

        # Graph-color BDA frame slots across simultaneously-live frame values.
        interference = defaultdict(set)
        for s in self.states:
            frame_live = (live_in[s] & cross_state) | set(s.phis)
            if s is entry_chunk:
                frame_live.update(a for a in self.args if a not in self.byval)
            for v in frame_live:
                interference[v].update(frame_live)

        slots = defaultdict(list)
        to_color = [v for v in cross_state if v not in self.locations]
        for v in sorted(to_color, key=lambda v: (-len(interference[v]), self.names[v])):
            ty = ll.TypeOf(v)
            a, n = ir.layout(ty)
            used = {self.locations[x] for x in interference[v] if x in self.locations}
            offset = next((p for p in slots[a, n] if p not in used), None)
            if offset is None:
                offset = self.reserve(ty)
                slots[a, n].append(offset)
            self.locations[v] = offset

        # After a return the callee's arguments and locals are dead. Reuse
        # them for the result, without overlapping either header word.
        if ll.GetTypeKind(self.ret):
            a, n = ir.layout(self.ret)
            self.return_offset = align(8, a)
            self.size = max(self.size, self.return_offset + n)
            self.alignment = max(self.alignment, a)
        self.tokens = {name: v for v, name in self.names.items()}

    def reserve(self, ty, alignment=0, count=1):
        a, n = self.ir.layout(ty)
        a = max(a, alignment)
        self.alignment = max(self.alignment, a)
        start = align(self.size, a)
        self.size = start + n * count
        return start

    def tail_calls(self, frames):
        """Recognize direct returns and forwarding PHIs on unconditional edges."""
        # Even an integer argument can hide a pointer into a local object.
        # Without escape analysis, reuse only frames with no addressable
        # objects, and never overwrite a byval source during argument setup.
        if self.allocas:
            return
        ll = self.ir.ll
        for state in self.states:
            for c in self.owned[state]:
                if not c.is_call:
                    continue
                callee = frames[self.calls[c.term]]
                if callee.size > self.size or callee.ret != self.ret or callee.byval:
                    continue
                cur = c.live_succ[0]
                forwarded = {c.term}
                seen = set()
                while cur not in seen and not cur.ops and not cur.is_call:
                    seen.add(cur)
                    if ll.GetInstructionOpcode(cur.term) == 1:
                        args = self.ir.operands(cur.term)
                        if not args or args[0] in forwarded:
                            yield c.term
                        break
                    if len(cur.succ) != 1:
                        break
                    dst = cur.succ[0]
                    for p in dst.phis:
                        for i in range(ll.CountIncoming(p)):
                            if (ll.GetIncomingBlock(p, i) == cur.bb and
                                    ll.GetIncomingValue(p, i) in forwarded):
                                forwarded.add(p)
                    cur = dst


class Lower:
    def __init__(self, ll, module, calls, fn_texts=None):
        self.ll = ll
        self.dl = ll.GetModuleDataLayout(module)
        self.calls = calls
        self.fn_texts = fn_texts or {}
        self.frames = {}
        self.serial = 0
        self.extra_decls = {}
        self.uses_aurora_any = False

    def fn_text(self, fn):
        name = self.ll.GetValueName(fn).decode()
        return self.fn_texts.get(name) or self.printed(fn)

    def printed(self, value, ty=False):
        return printed_value(self.ll, value, ty)

    def operands(self, v):
        return [self.ll.GetOperand(v, i) for i in range(self.ll.GetNumOperands(v))]

    @lru_cache(None)
    def layout(self, ty):
        ll = self.ll
        if ll.GetTypeKind(ty) == 12:
            return 8, 8
        return ll.ABIAlignmentOfType(self.dl, ty), ll.ABISizeOfType(self.dl, ty)

    @lru_cache(None)
    def ty(self, ty):
        return self.printed(ty, True).split(' = type ')[0].replace('addrspace(5)', 'addrspace(1)')

    @lru_cache(None)
    def raw_ty(self, ty):
        return self.printed(ty, True).split(' = type ')[0]

    def emit(self, op):
        self.serial += 1
        name = '%r.' + str(self.serial)
        self.lines.append(f'  {name} = {op}')
        return name

    def ptr(self, offset, fp='%frame'):
        return self.emit(f'getelementptr i8, ptr addrspace(1) {fp}, i64 {offset}') if offset else fp

    def load(self, ty, offset, fp='%frame'):
        if ty in ('ptr addrspace(3)', 'ptr addrspace(5)'):
            ptr = self.load('ptr', offset, fp)
            return self.emit(f'addrspacecast ptr {ptr} to {ty}')
        return self.emit(f'load {ty}, ptr addrspace(1) {self.ptr(offset, fp)}')

    def store(self, ty, value, offset, fp='%frame'):
        if ty in ('ptr addrspace(3)', 'ptr addrspace(5)'):
            value = self.emit(f'addrspacecast {ty} {value} to ptr')
            ty = 'ptr'
        self.lines.append(f'  store {ty} {value}, ptr addrspace(1) {self.ptr(offset, fp)}')

    def invariant_parameters(self, graph):
        """Solve exact shared-address forwarding separately for each kernel.

        Each formal is either unseen, a unique LLVM value, or conflicting.
        Propagate conflicts too, including around recursive cycles. Distinct
        GEP instructions conservatively disagree even if they look alike.
        """
        ll = self.ll
        byval = ll.GetEnumAttributeKindForName(b'byval', 5)
        params = {}
        for fn in graph:
            if ll.GetFunctionCallConv(fn) == 91:
                continue
            for i in range(ll.CountParams(fn)):
                p = ll.GetParam(fn, i)
                if ll.GetTypeKind(ll.TypeOf(p)) == 12 and not ll.GetEnumAttributeAtIndex(fn, i + 1, byval):
                    params[fn, i] = p
        formals = set(params.values())
        forwarded = defaultdict(set)
        pending = []
        for fn in graph:
            for call, target in self.calls[fn].items():
                for i in range(ll.CountParams(target)):
                    p = params.get((target, i))
                    if p is None:
                        continue
                    arg = ll.GetOperand(call, i)
                    if arg in formals:
                        forwarded[arg].add(p)
                    else:
                        valid = _shared_root(ll, arg) and _invocation_constant(ll, arg)
                        pending.append((p, arg if valid else None))
        sources = {}
        while pending:
            p, source = pending.pop()
            if p in sources:
                if sources[p] is None or sources[p] == source:
                    continue
                source = None
            sources[p] = source
            pending.extend((dest, source) for dest in forwarded[p])
        return {p: v for p, v in sources.items() if v is not None}

    def rebuild(self, v, cache):
        """Clone a proven invocation constant without referring to local SSA."""
        ll = self.ll
        if v in cache:
            return cache[v]
        if not ll.IsAInstruction(v):
            return _format_const_or_val(ll, v, {}, self.raw_ty)
        fn = ll.GetBasicBlockParent(ll.GetInstructionParent(v))
        frame = self.frames[fn]
        names = frame.names
        inputs = {names[u]: self.rebuild(u, cache) for u in self.operands(v) if u in names}
        rhs = frame.instructions[v].split(' = ', 1)[1]
        cache[v] = self.emit(TOKEN.sub(lambda m: inputs.get(m[0], m[0]), rhs))
        return cache[v]

    def value(self, v):
        if v in self.values:
            return self.values[v]
        f, ll = self.f, self.ll
        if v in self.invariants:
            return self.invariant_values[v]
        if v in f.allocas:
            value = self.ptr(f.allocas[v])
        elif v in f.locations:
            value = self.load(self.ty(ll.TypeOf(v)), f.locations[v])
        elif v in f.names:
            raise ValueError(f'unmapped SSA value {f.names[v]} in {f.name}')
        elif ll.IsAGlobalVariable(v):
            value = '@' + ll.GetValueName(v).decode()
        else:
            raw = self.printed(v)
            raw_ty = self.printed(ll.TypeOf(v), True).split(' = type ')[0]
            if raw.startswith(raw_ty + ' '):
                value = raw[len(raw_ty) + 1:].replace('addrspace(5)', 'addrspace(1)')
            else:
                value = raw[len(self.ty(ll.TypeOf(v))) + 1:].replace('addrspace(5)', 'addrspace(1)')
            return value
        self.values[v] = value
        return value

    def replace(self, match):
        name = match[0]
        return self.value(self.f.tokens[name]) if name in self.f.tokens else name

    def arguments(self, callee, args, frame):
        ll = self.ll
        for param, arg in zip(callee.args, args, strict=True):
            if param in callee.invariants:
                continue
            value = self.value(arg)
            if self.f.kernel and self.printed(ll.TypeOf(arg), True) == 'ptr addrspace(5)':
                generic = self.emit(f'addrspacecast ptr addrspace(5) {value} to ptr')
                value = self.emit(f'addrspacecast ptr {generic} to ptr addrspace(1)')
            if param in callee.byval:
                ty = self.ty(callee.byval[param])
                copy = self.emit(f'load {ty}, {self.ty(ll.TypeOf(arg))} {value}, align 1')
                self.store(ty, copy, callee.allocas[param], frame)
            else:
                self.store(self.ty(ll.TypeOf(param)), value, callee.locations[param], frame)

    def pack_return(self, ty, value):
        if ty == 'i64':
            return value
        if ty.startswith('ptr'):
            return self.emit(f'ptrtoint {ty} {value} to i64')
        if ty == 'double':
            return self.emit(f'bitcast double {value} to i64')
        if ty == 'float':
            value = self.emit(f'bitcast float {value} to i32')
            ty = 'i32'
        return self.emit(f'zext {ty} {value} to i64')

    def unpack_return(self, ty):
        if ty == 'i64':
            return '%ret_val'
        if ty.startswith('ptr'):
            return self.emit(f'inttoptr i64 %ret_val to {ty}')
        if ty == 'double':
            return self.emit('bitcast i64 %ret_val to double')
        if ty == 'float':
            bits = self.emit('trunc i64 %ret_val to i32')
            return self.emit(f'bitcast i32 {bits} to float')
        return self.emit(f'trunc i64 %ret_val to {ty}')

    def entry(self, root, helper):
        self.f = root
        self.values = root.names.copy()
        required = max(self.frames[fn].size for fn in root.calls.values())
        header = root.header.rsplit('{', 1)[0].rstrip()
        header = re.sub(r'(?= comdat| section | ![-\w.]+ !\d+|$)',
                        f' "aurora-stack"="{required}"', header, count=1)
        root.source[root.source.index(root.header)] = header + ' {'
        for i, v in root.sites.items():
            self.lines = []
            callee = self.frames[root.calls[v]]
            frame = self.emit('call ptr addrspace(1) @__aurora_stack_base()')
            self.store('i64', 0, 0, frame)
            self.arguments(callee, self.operands(v)[:-1], frame)
            self.lines.append(f'  call void @{helper}(i32 {callee.states[0].pc}, i32 0)')
            if v in root.names:
                ptr = self.ptr(callee.return_offset, frame)
                self.lines.append(f'  {root.names[v]} = load {self.ty(callee.ret)}, ptr addrspace(1) {ptr}')
            root.source[i] = '\n'.join(self.lines)
        return '\n'.join(root.source)

    def single_call_entry(self, root, helper, alignment):
        """Lower a multi-call kernel into a warp-convergent single-call dispatcher.

        Splits main only at its remaining trampoline call sites and barrier
        convergence points, keeping barriers, collectives, and non-call loops
        native inside main while guaranteeing exactly ONE OpFunctionCall to
        %trampoline (eliminating NIR inlining multiplication).
        """
        ll = self.ll
        fn = root.fn
        fn_calls = root.calls
        header, blocks, bb_label, bb_insts, inst_text, val_name = parse_function_ir(
            ll, fn, self.fn_text(fn))
        implicit = _implicit_derived(ll, blocks, bb_insts)

        # Keep entry allocas and implicitarg-derived prologue instructions in entry:.
        entry_bb = blocks[0]
        entry_insts = bb_insts[entry_bb]
        last_pin = -1
        for idx, v in enumerate(entry_insts[:-1]):
            op = ll.GetInstructionOpcode(v)
            if op == 26 or v in implicit or any(
                    ll.GetOperand(v, i) in implicit for i in range(ll.GetNumOperands(v))):
                last_pin = idx
        pro_insts = entry_insts[:last_pin + 1]
        entry_rest = entry_insts[last_pin + 1:]
        # Unlike the local lane ID, the logical workgroup ID includes the
        # launch origin. Compute it once so the origin argument dies before
        # the outer loop, even when only the first state needs the ID.
        group_ids = [v for v in entry_rest if _id_call(ll, v) and
                     ll.GetValueName(ll.GetCalledValue(v)).startswith(b'llvm.amdgcn.workgroup.id.')]
        if group_ids:
            pro_insts.extend(group_ids)
            entry_rest = [v for v in entry_rest if v not in group_ids]

        # An entry alloca used only inside main states can be addressed
        # directly from m.base. Keep objects used by the prologue pinned.
        pinned = {u for v in pro_insts for u in self.operands(v)}
        objects = {}
        pro_val_map = {}
        for arg in root.args:
            pro_val_map[arg] = val_name[arg]
        pro_lines = []
        pro_tok_map = {val_name[arg]: val_name[arg] for arg in root.args}
        for v in pro_insts:
            if ll.GetInstructionOpcode(v) == 26 and v not in pinned:
                count = ll.GetOperand(v, 0)
                if ll.IsAConstantInt(count) and ll.GetAlignment(v) <= 256:
                    objects[v] = ll.ConstIntGetZExtValue(count)
                    continue
            line = inst_text[v]
            if v in val_name:
                self.serial += 1
                new_n = f'%pro.{self.serial}'
                rhs = line.split(' = ', 1)[1]
                rhs = TOKEN.sub(lambda m: pro_tok_map.get(m[0], m[0]), rhs)
                pro_lines.append(f'  {new_n} = {rhs}')
                pro_val_map[v] = new_n
                pro_tok_map[val_name[v]] = new_n
            else:
                pro_lines.append('  ' + TOKEN.sub(lambda m: pro_tok_map.get(m[0], m[0]), line))
        pro_defs = set(pro_val_map.keys())

        # Split blocks into chunks only at trampoline call sites.
        chunks = []
        first_chunk = {}
        last_chunk = {}
        def_chunk = {}
        for b_idx, b in enumerate(blocks):
            insts = entry_rest if b_idx == 0 else bb_insts[b]
            chunk = Chunk(len(chunks), b)
            chunk.has_barrier = False
            chunks.append(chunk)
            first_chunk[b] = chunk
            term = insts[-1]
            for v in insts:
                op = ll.GetInstructionOpcode(v)
                if op == 44:
                    chunk.phis.append(v)
                    chunk.defs.add(v)
                    def_chunk[v] = chunk
                elif v in fn_calls:
                    chunk.term = v
                    chunk.is_call = True
                    res = Chunk(len(chunks), b, resume=v)
                    res.has_barrier = False
                    chunks.append(res)
                    chunk.live_succ = [res]
                    if ll.GetTypeKind(ll.TypeOf(v)) != 0:
                        res.defs.add(v)
                        def_chunk[v] = res
                    chunk = res
                elif v == term:
                    chunk.term = v
                elif op == 45 and ll.GetValueName(ll.GetCalledValue(v)).startswith(SKIPPED_INTRINSICS):
                    continue
                else:
                    if _is_barrier_inst(ll, v, inst_text[v]):
                        chunk.has_barrier = True
                    chunk.ops.append((v, inst_text[v]))
                    if ll.GetTypeKind(ll.TypeOf(v)) != 0:
                        chunk.defs.add(v)
                        def_chunk[v] = chunk
            last_chunk[b] = chunk

        for b, end in last_chunk.items():
            succ_chunks = [first_chunk[ll.GetSuccessor(end.term, i)]
                           for i in range(ll.GetNumSuccessors(end.term))]
            end.succ = succ_chunks
            end.live_succ = list(succ_chunks)

        entry_chunk = chunks[0]
        reachable = set()
        todo = [entry_chunk]
        while todo:
            u = todo.pop()
            if u in reachable:
                continue
            reachable.add(u)
            todo.extend(u.live_succ)
        chunks = [c for c in chunks if c in reachable]
        for c in chunks:
            c.succ = [w for w in c.succ if w in reachable]
            c.live_succ = [w for w in c.live_succ if w in reachable]
            for w in c.live_succ:
                w.live_pred.append(c)

        # Identify SSA values derived from workitem.id.{x,y,z} (lane-divergent)
        # so we distinguish jump-threaded divergent loop exits (e.g. `if (lane == 0)`
        # exiting a barrier loop while sibling lanes take the backedge) from
        # uniform inner warp loops (`while (pos < end)`) that exit together.
        lane_div = set()
        for b in blocks:
            for v in bb_insts[b]:
                if ll.GetInstructionOpcode(v) == 45:
                    cn = ll.GetValueName(ll.GetCalledValue(v))
                    if cn.startswith(b'llvm.amdgcn.workitem.id.'):
                        lane_div.add(v)
        div_changed = True
        while div_changed:
            div_changed = False
            for b in blocks:
                for v in bb_insts[b]:
                    if v in lane_div:
                        continue
                    op = ll.GetInstructionOpcode(v)
                    if op in (27, 45):
                        continue
                    if any(ll.GetOperand(v, i) in lane_div for i in range(ll.GetNumOperands(v))):
                        lane_div.add(v)
                        div_changed = True

        # Single-owner state splitting + barrier convergence promotion.
        pred_intra = {c: [] for c in chunks}
        for c in chunks:
            for w in c.succ:
                pred_intra[w].append(c)

        states_set = {entry_chunk} | {c for c in chunks if c.resume is not None}
        while True:
            owners = defaultdict(set)
            for s in states_set:
                seen = {s}
                todo = [s]
                while todo:
                    u = todo.pop()
                    owners[u].add(s)
                    for w in u.succ:
                        if w in states_set:
                            continue
                        if w not in seen:
                            seen.add(w)
                            todo.append(w)
            multi = {c for c, o in owners.items() if c not in states_set and len(o) >= 2}
            if multi:
                frontier = {c for c in multi
                            if any(owners.get(p) != owners[c] for p in pred_intra[c])}
                states_set.update(frontier or {next(iter(multi))})
                continue
            # Promote barriers that could execute while sibling lanes are in
            # another state (or running a trampoline call), while keeping
            # barriers inside closed (call-free, exit-free) inner loops native:
            #   Rule A: If s does not start with a barrier, promote its first
            #     reachable non-closed-loop barrier frontier so non-barrier code
            #     stays in nb_states (<= K_nb) and never shares the > K_nb tier
            #     with a sibling barrier state.
            #   Rule B: If s starts with a barrier and owns a call or exit to
            #     another state, promote any non-closed-loop barrier c != s that
            #     is a non-closed loop header or bypassed by an exit path.
            bar_promote = set()
            by_s = defaultdict(list)
            for c in chunks:
                o = owners.get(c)
                if o and len(o) == 1:
                    by_s[next(iter(o))].append(c)
            for s, sub in by_s.items():
                if not any(c is not s and c.has_barrier for c in sub):
                    continue
                if sub[0] is not s:
                    sub.remove(s)
                    sub.insert(0, s)
                sub_set = set(sub)
                sub_pred = {c: [p for p in pred_intra[c] if p in sub_set] for c in sub}
                dom, idx = compute_dominators(sub, sub_pred)
                loop_back = defaultdict(list)
                for u in sub:
                    for w in u.succ:
                        if w in sub_set and w is not s and ((dom[u] >> idx[w]) & 1):
                            loop_back[w].append(u)
                in_closed_loop = set()
                for h, backs in loop_back.items():
                    loop = {h}
                    stack = list(backs)
                    while stack:
                        x = stack.pop()
                        if x not in loop:
                            loop.add(x)
                            for p in sub_pred[x]:
                                if p not in loop:
                                    stack.append(p)
                    if any(x.is_call or any(w in states_set for w in x.succ) for x in loop):
                        continue
                    # Also reject partial/jump-threaded loops whose lane-divergent
                    # exit path reaches a call or a non-barrier state without a
                    # barrier (e.g. `if (lane == 0)` exiting while sibling lanes
                    # take the backedge), while keeping uniform inner loops native.
                    exit_reaches_nb = False
                    ese = set(loop)
                    etodo = []
                    for x in loop:
                        if (x.term and not x.is_call
                                and ll.GetNumSuccessors(x.term) > 1
                                and ll.GetOperand(x.term, 0) in lane_div):
                            for w in x.succ:
                                if w in sub_set and w not in ese:
                                    ese.add(w)
                                    etodo.append(w)
                    while etodo and not exit_reaches_nb:
                        x = etodo.pop()
                        if x.has_barrier:
                            continue
                        if x.is_call or any(w in states_set and not w.has_barrier for w in x.succ):
                            exit_reaches_nb = True
                            break
                        for w in x.succ:
                            if w in sub_set and w not in ese:
                                ese.add(w)
                                etodo.append(w)
                    if not exit_reaches_nb:
                        in_closed_loop.update(loop)
                outer_bars = {c for c in sub
                              if c is not s and c.has_barrier and c not in in_closed_loop}
                if not outer_bars:
                    continue
                if not s.has_barrier:
                    need = outer_bars
                else:
                    exits = [u for u in sub
                             if u.is_call or any(w in states_set for w in u.succ)]
                    if not exits:
                        continue
                    need = {c for c in outer_bars
                            if c in loop_back
                            or any(not ((dom[u] >> idx[c]) & 1) for u in exits)}
                if not need:
                    continue
                seen = {s}
                todo = [s]
                while todo:
                    u = todo.pop()
                    for w in u.succ:
                        if w not in sub_set or w in seen:
                            continue
                        seen.add(w)
                        if w in need:
                            bar_promote.add(w)
                        else:
                            todo.append(w)
            if bar_promote:
                states_set.update(bar_promote)
                continue
            irred = _find_irreducible_entries(states_set, owners, chunks)
            if irred:
                states_set.update(irred)
                continue
            break

        m_states = [c for c in chunks if c in states_set]
        state_of = {}
        owned = {s: [] for s in m_states}
        for c in chunks:
            o = owners.get(c)
            if not o:
                continue
            s = next(iter(o))
            state_of[c] = s
            owned[s].append(c)
        for s, sub in owned.items():
            if sub[0] is not s:
                sub.remove(s)
                sub.insert(0, s)

        # Number non-barrier states 1..K_nb and barrier states K_nb+1..P so
        # %not_bar is a single unsigned compare (icmp ule %mpc, K_nb).
        nb_states = [s for s in m_states if not any(c.has_barrier for c in owned[s])]
        bar_states = [s for s in m_states if any(c.has_barrier for c in owned[s])]
        ordered_states = nb_states + bar_states
        k_nb = len(nb_states)
        for idx, s in enumerate(ordered_states, 1):
            s.mpc = idx

        # Exact chunk-level backward liveness for non-prologue values.
        tracked = set(def_chunk.keys())
        live_in = {c: set() for c in chunks}
        live_out = {c: set() for c in chunks}
        use_chunks = defaultdict(set)
        edge_use_chunks = defaultdict(set)
        for c in chunks:
            if c not in state_of:
                continue
            for v, _ in c.ops:
                for u in self.operands(v):
                    if u in tracked and def_chunk.get(u) is not c:
                        use_chunks[u].add(c)
            if c.term:
                for u in self.operands(c.term):
                    if u in tracked and def_chunk.get(u) is not c:
                        use_chunks[u].add(c)
            for p in c.phis:
                for i in range(ll.CountIncoming(p)):
                    src_c = last_chunk.get(ll.GetIncomingBlock(p, i))
                    if src_c is None or src_c not in state_of:
                        continue
                    val = ll.GetIncomingValue(p, i)
                    if val in tracked:
                        edge_use_chunks[val].add(src_c)

        for v in tracked:
            dc = def_chunk.get(v)
            todo_in = list(use_chunks.get(v, ()))
            todo_out = list(edge_use_chunks.get(v, ()))
            while todo_in or todo_out:
                while todo_in:
                    c = todo_in.pop()
                    if v in live_in[c]:
                        continue
                    live_in[c].add(v)
                    for p in c.live_pred:
                        if v not in live_out[p]:
                            todo_out.append(p)
                while todo_out:
                    c = todo_out.pop()
                    if v in live_out[c]:
                        continue
                    live_out[c].add(v)
                    if dc is not c and v not in live_in[c]:
                        todo_in.append(c)

        state_phis = {p for s in ordered_states for p in s.phis}
        cross_state = set(state_phis)
        for s in ordered_states:
            cross_state.update(live_in[s])

        # Safety check: if any implicitarg sentinel crosses a main state, fall back.
        if any(v in implicit for v in cross_state):
            return self.entry(root, helper)

        # Leave shared addresses as Workgroup pointers. Saving even one
        # per-lane GEP as a generic address forces its entire array to DRAM.
        # Object bases and kernel arguments have permanent slots, so their
        # constant-offset fields can also be rebuilt without extending liveness.
        fixed = set()
        derived = {}
        for v in cross_state - state_phis:
            if _invocation_constant(ll, v):
                fixed.add(v)
            else:
                base = _cheap_base(ll, v)
                if base in objects or base in pro_defs:
                    derived[v] = base
        cross_state.difference_update(fixed, derived)

        # Graph-color main's cross-state BDA frame at [0 .. main_frame_size).
        interference = defaultdict(set)
        for s in ordered_states:
            flive = (live_in[s] & cross_state) | set(s.phis)
            for v in flive:
                interference[v].update(flive)
        m_locations = {}
        m_size = 0
        slots = defaultdict(list)
        for v in sorted(cross_state, key=lambda v: (-len(interference[v]), val_name[v])):
            ty = ll.TypeOf(v)
            a, n = self.layout(ty)
            used = {m_locations[x] for x in interference[v] if x in m_locations}
            off = next((p for p in slots[a, n] if p not in used), None)
            if off is None:
                off = align(m_size, a)
                m_size = off + n
                slots[a, n].append(off)
            m_locations[v] = off
        # Ordinary cross-state SSA already has colored slots. Also shorten
        # entry live ranges: the inliner otherwise keeps all these arguments
        # and object addresses across the entire nested dispatcher.
        object_offsets = {}
        for v, count in objects.items():
            a, n = self.layout(ll.GetAllocatedType(v))
            off = align(m_size, max(a, ll.GetAlignment(v)))
            object_offsets[v] = off
            m_size = off + n * count
        self.lines = []
        for v in list(pro_val_map):
            if v in implicit or not ll.GetFirstUse(v):
                continue
            ty = ll.TypeOf(v)
            if not _storable_type(ll, self.dl, ty):
                continue
            off = align(m_size, self.layout(ty)[0])
            m_locations[v] = off
            m_size = off + self.layout(ty)[1]
            self.store(self.raw_ty(ty), pro_val_map.pop(v), off, '%m.base')
            pro_defs.remove(v)
        main_frame_size = align(m_size, alignment) if m_size else 0
        required = main_frame_size + max(self.frames[c_fn].size for c_fn in fn_calls.values())

        # Emit K with a warp-convergent outer loop and ONE trampoline call!
        self.f = root
        need_vote = bool(nb_states and bar_states)
        if need_vote:
            self.uses_aurora_any = True

        hdr = re.sub(r'(?= comdat| section | ![-\w.]+ !\d+|$)',
                     f' "aurora-stack"="{required}"', header, count=1)
        out_lines = [hdr + ' {', 'entry:', *pro_lines,
                     '  %m.base = call ptr addrspace(1) @__aurora_stack_base()',
                     *self.lines,
                     '  br label %m.loop',
                     'm.loop:',
                     f'  %mpc = phi i32 [ {entry_chunk.mpc}, %entry ], [ %m.n_mpc, %m.latch ]']
        if need_vote:
            out_lines.extend([
                f'  %m.not_bar = icmp ule i32 %mpc, {k_nb}',
                '  %m.any_i32 = call i32 @aurora_any(i1 %m.not_bar)',
                '  %m.any_nb = icmp ne i32 %m.any_i32, 0',
                '  %m.run = select i1 %m.any_nb, i1 %m.not_bar, i1 true',
                '  br i1 %m.run, label %m.dispatch, label %m.skip',
            ])
        else:
            out_lines.append('  br label %m.dispatch')

        m_cases = [f'    i32 {s.mpc}, label %m.case.{s.mpc}' for s in ordered_states]
        out_lines.extend(['m.dispatch:', '  switch i32 %mpc, label %m.done [', *m_cases, '  ]'])

        after_mpc_in = []
        after_tpc_in = []
        if need_vote:
            after_mpc_in.append('[ %mpc, %m.skip ]')
            after_tpc_in.append('[ 0, %m.skip ]')

        tok_to_val = {name: v for v, name in val_name.items()}
        self.lines = []

        def m_value(v):
            if v in self.values:
                return self.values[v]
            if v in pro_val_map:
                return pro_val_map[v]
            if ll.IsAGlobalVariable(v):
                return '@' + ll.GetValueName(v).decode()
            raw = self.printed(v)
            rty = self.raw_ty(ll.TypeOf(v))
            if raw.startswith(rty + ' '):
                return raw[len(rty) + 1:]
            return raw

        def m_replace(match):
            tok = match[0]
            if tok in tok_to_val:
                return m_value(tok_to_val[tok])
            return tok

        for s in ordered_states:
            mpc = s.mpc
            sub = owned[s]
            sub_set = set(sub)
            self.values = dict(pro_val_map)
            local_defs = set()
            for c in sub:
                if c is not s:
                    for p in c.phis:
                        self.serial += 1
                        self.values[p] = f'%r.{self.serial}'
                        local_defs.add(p)
                for v, _ in c.ops:
                    if v in val_name:
                        self.serial += 1
                        self.values[v] = f'%r.{self.serial}'
                        local_defs.add(v)
            if s.resume and ll.GetFirstUse(s.resume):
                self.serial += 1
                self.values[s.resume] = f'%r.{self.serial}'
                local_defs.add(s.resume)

            need_loads = set()
            need_objects = set()
            need_rebuild = set()

            def note_m_use(u):
                if u in local_defs or u in pro_defs:
                    return
                if u in fixed or u in derived:
                    need_rebuild.add(u)
                    if u in derived:
                        note_m_use(derived[u])
                    return
                if u in m_locations:
                    need_loads.add(u)
                if u in object_offsets:
                    need_objects.add(u)

            for c in sub:
                if c is not s:
                    for p in c.phis:
                        for i in range(ll.CountIncoming(p)):
                            src_c = last_chunk.get(ll.GetIncomingBlock(p, i))
                            if src_c in sub_set:
                                note_m_use(ll.GetIncomingValue(p, i))
                for v, _ in c.ops:
                    for u in self.operands(v):
                        note_m_use(u)
                if c.term:
                    for u in self.operands(c.term):
                        note_m_use(u)
                    if not c.is_call:
                        for dst in c.succ:
                            if dst in states_set:
                                for p in dst.phis:
                                    for i in range(ll.CountIncoming(p)):
                                        if ll.GetIncomingBlock(p, i) == c.bb:
                                            val = ll.GetIncomingValue(p, i)
                                            if val != p:
                                                note_m_use(val)
                                            break

            def clbl(c):
                return f'm.case.{mpc}' if c is s else f'm.blk.{mpc}.{c.idx}'

            def m_edge_saves(src_c, dst_s):
                to_save = [v for v in live_in[dst_s]
                           if state_of.get(def_chunk.get(v)) is s and v not in state_phis
                           and v in m_locations]
                for v in sorted(to_save, key=m_locations.get):
                    self.store(self.raw_ty(ll.TypeOf(v)), m_value(v), m_locations[v], '%m.base')
                for p in dst_s.phis:
                    for i in range(ll.CountIncoming(p)):
                        if ll.GetIncomingBlock(p, i) == src_c.bb:
                            src_v = ll.GetIncomingValue(p, i)
                            if src_v != p:
                                self.store(self.raw_ty(ll.TypeOf(p)), m_value(src_v), m_locations[p], '%m.base')
                            break

            def m_exit(cur_lbl, next_mpc_v, next_tpc_v=0):
                after_mpc_in.append(f'[ {next_mpc_v}, %{cur_lbl} ]')
                after_tpc_in.append(f'[ {next_tpc_v}, %{cur_lbl} ]')
                self.lines.append('  br label %m.after')

            self.lines.append(f'm.case.{mpc}:')
            if s.resume and ll.GetFirstUse(s.resume):
                callee = self.frames[fn_calls[s.resume]]
                rty = self.raw_ty(callee.ret)
                off = main_frame_size + callee.return_offset
                if rty in ('ptr addrspace(3)', 'ptr addrspace(5)'):
                    rawp = self.load('ptr', off, '%m.base')
                    self.lines.append(f'  {self.values[s.resume]} = addrspacecast ptr {rawp} to {rty}')
                else:
                    self.lines.append(f'  {self.values[s.resume]} = load {rty}, ptr addrspace(1) {self.ptr(off, "%m.base")}')
            for v in sorted(need_loads, key=m_locations.get):
                self.values[v] = self.load(self.raw_ty(ll.TypeOf(v)), m_locations[v], '%m.base')
            for v in sorted(need_objects, key=object_offsets.get):
                addr = self.ptr(object_offsets[v], '%m.base')
                ty = self.raw_ty(ll.TypeOf(v))
                if ty != 'ptr addrspace(1)':
                    addr = self.emit(f'addrspacecast ptr addrspace(1) {addr} to {ty}')
                self.values[v] = addr

            rebuilt = {}
            for v in sorted(need_rebuild, key=val_name.get):
                if v in fixed:
                    self.values[v] = self.rebuild(v, rebuilt)
                else:
                    rhs = inst_text[v].split(' = ', 1)[1]
                    self.values[v] = self.emit(TOKEN.sub(m_replace, rhs))

            pending_stubs = []
            for c_idx, c in enumerate(sub):
                lbl = clbl(c)
                if c_idx > 0:
                    self.lines.append(f'{lbl}:')
                    for p in c.phis:
                        pty = self.raw_ty(ll.TypeOf(p))
                        pairs = []
                        for i in range(ll.CountIncoming(p)):
                            src_c = last_chunk.get(ll.GetIncomingBlock(p, i))
                            if src_c not in sub_set:
                                continue
                            pairs.append(f'[ {m_value(ll.GetIncomingValue(p, i))}, %{clbl(src_c)} ]')
                        self.lines.append(f'  {self.values[p]} = phi {pty} ' + ', '.join(pairs))

                for v, line in c.ops:
                    rhs = line.split(' = ', 1)[1] if v in val_name else line
                    rhs = TOKEN.sub(m_replace, rhs)
                    rhs = re.sub(r', !(?:alias.scope|noalias|invariant.group|access.group) !\d+', '', rhs)
                    if v in val_name:
                        self.lines.append(f'  {self.values[v]} = {rhs}')
                    else:
                        self.lines.append('  ' + rhs)

                v = c.term
                if c.is_call:
                    callee = self.frames[fn_calls[v]]
                    res_chunk = c.live_succ[0]
                    args = self.operands(v)[:-1]
                    to_save = [u for u in live_in[res_chunk]
                               if state_of.get(def_chunk.get(u)) is s and u not in state_phis
                               and u in m_locations]
                    for u in sorted(to_save, key=m_locations.get):
                        self.store(self.raw_ty(ll.TypeOf(u)), m_value(u), m_locations[u], '%m.base')
                    cframe = self.ptr(main_frame_size, '%m.base')
                    self.store('i64', 0, 0, cframe)
                    self.arguments(callee, args, cframe)
                    m_exit(lbl, res_chunk.mpc, callee.states[0].pc)
                    continue

                op = ll.GetInstructionOpcode(v)
                if op in (1, 7):
                    m_exit(lbl, 0, 0)
                elif op == 70 or len(c.succ) == 1:
                    dst = c.succ[0]
                    if dst in states_set:
                        m_edge_saves(c, dst)
                        m_exit(lbl, dst.mpc, 0)
                    else:
                        self.lines.append(f'  br label %{clbl(dst)}')
                elif op in (3, 71) or len(c.succ) >= 2:
                    stub_for = {}

                    def mtgt(dst):
                        if dst not in states_set:
                            return clbl(dst)
                        if dst not in stub_for:
                            slbl = f'm.tramp.{mpc}.{c.idx}.{dst.mpc}'
                            stub_for[dst] = slbl
                            pending_stubs.append((slbl, c, dst))
                        return stub_for[dst]

                    if op == 3:
                        key_v = ll.GetOperand(v, 0)
                        key = m_value(key_v)
                        kty = self.raw_ty(ll.TypeOf(key_v))
                        def_lbl = mtgt(c.succ[0])
                        cases = []
                        for i in range(1, len(c.succ)):
                            lit = m_value(ll.GetSwitchCaseValue(v, i))
                            cases.append(f'    {kty} {lit}, label %{mtgt(c.succ[i])}')
                        self.lines.extend([f'  switch {kty} {key}, label %{def_lbl} [', *cases, '  ]'])
                    elif len(c.succ) == 2:
                        cond = m_value(ll.GetCondition(v))
                        self.lines.append(f'  br i1 {cond}, label %{mtgt(c.succ[0])}, label %{mtgt(c.succ[1])}')
                    else:
                        raise ValueError('unsupported kernel terminator in ' + root.name)
                else:
                    raise ValueError('unsupported kernel terminator in ' + root.name)

            for slbl, src_c, dst_s in pending_stubs:
                self.lines.append(f'{slbl}:')
                m_edge_saves(src_c, dst_s)
                m_exit(slbl, dst_s.mpc, 0)

        out_lines.extend(self.lines)
        if need_vote:
            out_lines.extend(['m.skip:', '  br label %m.after'])
        out_lines.extend([
            'm.after:',
            '  %m.n_mpc = phi i32 ' + ', '.join(after_mpc_in),
            '  %m.tpc = phi i32 ' + ', '.join(after_tpc_in),
            '  %m.docall = icmp ne i32 %m.tpc, 0',
            '  br i1 %m.docall, label %m.call, label %m.latch',
            'm.call:',
            f'  call void @{helper}(i32 %m.tpc, i32 {main_frame_size})',
            '  br label %m.latch',
            'm.latch:',
            '  %m.more = icmp ne i32 %m.n_mpc, 0',
            '  br i1 %m.more, label %m.loop, label %m.done',
            'm.done:',
            '  ret void',
            '}',
        ])
        return '\n'.join(out_lines)

    def state(self, f, s):
        """Emit state s and all native internal blocks owned by s."""
        self.f, ll = f, self.ll
        owned = f.owned[s]
        owned_set = set(owned)
        pc = s.pc

        # Pre-assign SSA names for all values defined natively inside owned(s)
        # so native PHIs in loop headers can reference values defined later.
        self.values = {}
        local_defs = set()
        for c in owned:
            if c is not s:
                for p in c.phis:
                    self.serial += 1
                    self.values[p] = f'%r.{self.serial}'
                    local_defs.add(p)
            for v, _ in c.ops:
                if v in f.names:
                    self.serial += 1
                    self.values[v] = f'%r.{self.serial}'
                    local_defs.add(v)
        if s.resume and ll.GetFirstUse(s.resume):
            local_defs.add(s.resume)

        # A PHI reads its input on the predecessor edge. In particular,
        # all sources of a parallel copy must precede the first slot write.
        demands = defaultdict(set)

        def note_use(u, block):
            while u not in local_defs:
                if u in f.remat:
                    demands[u].add(block)
                    u = f.remat[u][0]
                else:
                    if u in f.locations or u in f.allocas or u in f.fixed:
                        demands[u].add(block)
                    break

        for c in owned:
            if c is not s:
                for p in c.phis:
                    for i in range(ll.CountIncoming(p)):
                        src_c = f.last_chunk.get(ll.GetIncomingBlock(p, i))
                        if src_c in owned_set:
                            note_use(ll.GetIncomingValue(p, i), src_c)
            for v, _ in c.ops:
                for u in self.operands(v):
                    note_use(u, c)
            if c.term:
                for u in self.operands(c.term):
                    note_use(u, c)
                if not c.is_call:
                    for dst in c.succ:
                        if dst in f.states_set:
                            for p in dst.phis:
                                for i in range(ll.CountIncoming(p)):
                                    if ll.GetIncomingBlock(p, i) == c.bb:
                                        val = ll.GetIncomingValue(p, i)
                                        if val != p:
                                            note_use(val, c)
                                        break

        # Determine if this state can branch directly to %dispatch (single block,
        # no internal branches, no call) or uses a single local %exit.{pc} merge.
        direct_exit = (len(owned) == 1 and not s.is_call and
                       (ll.GetInstructionOpcode(s.term) in (1, 7) or len(s.succ) == 1))

        exit_lbl = f'exit.{pc}'
        exit_pc_in = []
        exit_fp_in = []
        exit_ret_in = []

        def emit_exit(cur_lbl, next_pc_val, next_fp_val='%fp', result=0):
            if direct_exit:
                self.next_pc.append(f'[ {next_pc_val}, %{cur_lbl} ]')
                self.next_fp.append(f'[ {next_fp_val}, %{cur_lbl} ]')
                self.next_ret.append(f'[ {result}, %{cur_lbl} ]')
                self.lines.append('  br label %dispatch')
            else:
                exit_pc_in.append(f'[ {next_pc_val}, %{cur_lbl} ]')
                exit_fp_in.append(f'[ {next_fp_val}, %{cur_lbl} ]')
                exit_ret_in.append(f'[ {result}, %{cur_lbl} ]')
                self.lines.append(f'  br label %{exit_lbl}')

        def emit_edge_saves(src_chunk, dst_state):
            # Save values defined inside owned(s) (excluding s.phis, already in frame)
            # that are live-in to dst_state.
            to_save = [v for v in f.live_in[dst_state]
                       if f.state_of.get(f.def_chunk.get(v)) is s and v not in f.state_phis
                       and v in f.locations]
            for v in sorted(to_save, key=f.locations.get):
                self.store(self.ty(ll.TypeOf(v)), self.value(v), f.locations[v])
            # All incoming frame reads dominate this edge.
            for p in dst_state.phis:
                for i in range(ll.CountIncoming(p)):
                    if ll.GetIncomingBlock(p, i) == src_chunk.bb:
                        src_v = ll.GetIncomingValue(p, i)
                        if src_v != p:
                            self.store(self.ty(ll.TypeOf(p)), self.value(src_v), f.locations[p])
                        break

        def chunk_label(c):
            return f'case.{pc}' if c is s else f'blk.{pc}.{c.idx}'

        # Prebuild each materialization in dependency order so even a
        # backedge PHI can refer to a load in a later textual block.
        prologues = defaultdict(list)
        rebuilt = defaultdict(dict)
        dom, _ = compute_dominators(owned, {c: c.live_pred for c in owned})
        saved_lines = self.lines

        def materialize(v):
            if v in self.values or v not in demands:
                return
            common = -1
            for block in demands[v]:
                common &= dom[block]
            # The common dominators form a chain, independent of block order.
            candidates = []
            while common:
                bit = common & -common
                candidates.append(owned[bit.bit_length() - 1])
                common ^= bit
            target = max(candidates, key=lambda b: dom[b].bit_count())
            if v in f.fixed:
                self.lines = prologues[target]
                self.values[v] = self.rebuild(v, rebuilt[target])
            elif v in f.remat:
                base, rhs = f.remat[v]
                materialize(base)
                self.lines = prologues[target]
                rhs = fix_addrspace5_in_op(TOKEN.sub(self.replace, rhs), self.extra_decls)
                self.values[v] = self.emit(rhs)
            else:
                self.lines = prologues[target]
                self.value(v)

        for v in sorted(demands, key=f.names.get):
            materialize(v)
        self.lines = saved_lines
        self.lines.append(f'case.{pc}:')
        if s.resume and ll.GetFirstUse(s.resume):
            callee = self.frames[f.calls[s.resume]]
            rty = self.ty(callee.ret)
            if callee in self.reg_returns:
                self.values[s.resume] = self.unpack_return(rty)
            else:
                self.values[s.resume] = self.load(rty, f.size + callee.return_offset)

        pending_stubs = []  # (stub_lbl, src_chunk, dst_state)

        for c_idx, c in enumerate(owned):
            lbl = chunk_label(c)
            if c_idx > 0:
                self.lines.append(f'{lbl}:')
                # Emit native LLVM PHIs for non-state internal blocks!
                for p in c.phis:
                    pty = self.ty(ll.TypeOf(p))
                    pairs = []
                    for i in range(ll.CountIncoming(p)):
                        src_c = f.last_chunk.get(ll.GetIncomingBlock(p, i))
                        if src_c not in owned_set:
                            continue
                        val = self.value(ll.GetIncomingValue(p, i))
                        pairs.append(f'[ {val}, %{chunk_label(src_c)} ]')
                    self.lines.append(f'  {self.values[p]} = phi {pty} ' + ', '.join(pairs))

            self.lines.extend(prologues[c])
            # Emit native instructions of chunk c.
            for v, line in c.ops:
                rhs = line.split(' = ', 1)[1] if v in f.names else line
                rhs = TOKEN.sub(self.replace, rhs)
                rhs = fix_addrspace5_in_op(rhs, self.extra_decls)
                # The original scopes describe different dynamic activations.
                rhs = re.sub(r', !(?:alias.scope|noalias|invariant.group|access.group) !\d+', '', rhs)
                if v in f.names:
                    self.lines.append(f'  {self.values[v]} = {rhs}')
                else:
                    self.lines.append('  ' + rhs)

            # Emit chunk terminator.
            v = c.term
            if c.is_call:
                callee = self.frames[f.calls[v]]
                res_chunk = c.live_succ[0]
                args = self.operands(v)[:-1]
                if v in self.tails:
                    # All inputs have been materialized before the first
                    # argument store. Leave the caller's header untouched.
                    self.arguments(callee, args, '%frame')
                    emit_exit(lbl, callee.states[0].pc)
                    continue
                # Save values defined in owned(s) that are live across the call.
                to_save = [u for u in f.live_in[res_chunk]
                           if f.state_of.get(f.def_chunk.get(u)) is s and u not in f.state_phis
                           and u in f.locations]
                for u in sorted(to_save, key=f.locations.get):
                    self.store(self.ty(ll.TypeOf(u)), self.value(u), f.locations[u])
                # Check remaining capacity via subtraction (%fp <= %limit holds
                # on entry) so large frames can never wrap unsigned i32 addition.
                need = f.size + callee.size
                if need >= (1 << 31):
                    raise ValueError('recursive frame exceeds 2 GiB lane stack limit')
                avail = self.emit('sub i32 %limit, %fp')
                fits = self.emit(f'icmp uge i32 {avail}, {need}')
                new_fp = self.emit(f'add i32 %fp, {f.size}')
                push_lbl = f'push.{pc}.{c.idx}'
                ovf_lbl = f'ovf.{pc}.{c.idx}'
                self.lines.append(f'  br i1 {fits}, label %{push_lbl}, label %{ovf_lbl}')
                self.lines.append(f'{push_lbl}:')
                frame = self.ptr(f.size)
                saved = self.emit('zext i32 %fp to i64')
                high = self.emit(f'shl i64 {saved}, 32')
                header = self.emit(f'or i64 {high}, {res_chunk.pc}')
                self.store('i64', header, 0, frame)
                self.arguments(callee, args, frame)
                emit_exit(push_lbl, callee.states[0].pc, new_fp)
                self.lines.append(f'{ovf_lbl}:')
                emit_exit(ovf_lbl, -1, 0)
                continue

            op = ll.GetInstructionOpcode(v)
            if op == 1:  # ret
                header = self.load('i64', 0)
                rpc = self.emit(f'trunc i64 {header} to i32')
                high = self.emit(f'lshr i64 {header}, 32')
                saved = self.emit(f'trunc i64 {high} to i32')
                result = 0
                if f in self.reg_returns:
                    result = self.pack_return(self.ty(f.ret), self.value(ll.GetOperand(v, 0)))
                if f in self.mem_returns:
                    # The external helper ABI returns only its success flag.
                    # A scalar needed by main crosses BDA once at depth zero.
                    if f in self.reg_returns:
                        outer = self.emit(f'icmp eq i32 {rpc}, 0')
                        self.lines.append(f'  br i1 {outer}, label %save.{lbl}, label %pop.{lbl}')
                        self.lines.append(f'save.{lbl}:')
                    self.store(self.ty(f.ret), self.value(ll.GetOperand(v, 0)), f.return_offset)
                    if f in self.reg_returns:
                        self.lines.extend([f'  br label %pop.{lbl}', f'pop.{lbl}:'])
                        lbl = f'pop.{lbl}'
                emit_exit(lbl, rpc, saved, result)
            elif op == 7:  # unreachable
                emit_exit(lbl, 0, 0)
            elif op == 70 or len(c.succ) == 1:
                dst = c.succ[0]
                if dst in f.states_set:
                    emit_edge_saves(c, dst)
                    emit_exit(lbl, dst.pc, '%fp')
                else:
                    self.lines.append(f'  br label %{chunk_label(dst)}')
            elif op in (3, 71) or len(c.succ) >= 2:
                # For edges crossing into STATES, route through a per-(c, dst) local stub.
                stub_for = {}

                def tgt_lbl(dst):
                    if dst not in f.states_set:
                        return chunk_label(dst)
                    if dst not in stub_for:
                        slbl = f'tramp.{pc}.{c.idx}.{dst.pc}'
                        stub_for[dst] = slbl
                        pending_stubs.append((slbl, c, dst))
                    return stub_for[dst]

                if op == 3:  # native LLVM switch!
                    key_v = ll.GetOperand(v, 0)
                    key = self.value(key_v)
                    kty = self.ty(ll.TypeOf(key_v))
                    def_lbl = tgt_lbl(c.succ[0])
                    cases = []
                    for i in range(1, len(c.succ)):
                        lit = self.value(ll.GetSwitchCaseValue(v, i))
                        cases.append(f'    {kty} {lit}, label %{tgt_lbl(c.succ[i])}')
                    self.lines.extend([f'  switch {kty} {key}, label %{def_lbl} [', *cases, '  ]'])
                elif len(c.succ) == 2:
                    cond = self.value(ll.GetCondition(v))
                    t_lbl, f_lbl = tgt_lbl(c.succ[0]), tgt_lbl(c.succ[1])
                    self.lines.append(f'  br i1 {cond}, label %{t_lbl}, label %{f_lbl}')
                else:
                    raise ValueError('unsupported device terminator in ' + f.name)
            else:
                raise ValueError('unsupported device terminator in ' + f.name)

        # Emit outgoing cross-state edge stubs for this state.
        for slbl, src_c, dst in pending_stubs:
            self.lines.append(f'{slbl}:')
            emit_edge_saves(src_c, dst)
            emit_exit(slbl, dst.pc, '%fp')

        # Emit single local exit merge block for multi-block states.
        if not direct_exit:
            self.lines.append(f'{exit_lbl}:')
            npc = f'%npc.{pc}'
            nfp = f'%nfp.{pc}'
            self.lines.append(f'  {npc} = phi i32 ' + ', '.join(exit_pc_in))
            self.lines.append(f'  {nfp} = phi i32 ' + ', '.join(exit_fp_in))
            if self.reg_returns:
                self.lines.append(f'  %ret.{pc} = phi i64 ' + ', '.join(exit_ret_in))
                self.next_ret.append(f'[ %ret.{pc}, %{exit_lbl} ]')
            self.lines.append('  br label %dispatch')
            self.next_pc.append(f'[ {npc}, %{exit_lbl} ]')
            self.next_fp.append(f'[ {nfp}, %{exit_lbl} ]')

    def kernel(self, fn):
        graph = {fn: None}
        todo = [fn]
        while todo:
            cur = todo.pop()
            for callee in self.calls[cur].values():
                if callee not in graph:
                    graph[callee] = None
                    todo.append(callee)
        self.invariants = self.invariant_parameters(graph)
        for cur in graph:
            prev = self.frames.get(cur)
            if prev is None or prev.invariants != self.invariants.keys() & set(prev.args):
                self.frames[cur] = Frame(self, cur, self.calls[cur])
            graph[cur] = self.frames[cur]
        self.lines = []
        cache = {}
        self.invariant_values = {p: self.rebuild(v, cache) for p, v in self.invariants.items()}
        invariant_lines = self.lines
        root = graph.pop(fn)
        alignment = max(f.alignment for f in graph.values())
        if alignment > 256:
            raise ValueError('unsupported stack alignment')
        cases = []
        for f in graph.values():
            f.size = align(f.size, alignment)
            if f.size > 1 << 30:
                raise ValueError('device frame too large in ' + f.name)
        self.tails = {v for f in graph.values() for v in f.tail_calls(graph)}
        self.reg_returns = set()
        self.mem_returns = set()
        use_ret_phi = os.environ.get('AURORA_HIP_DISPATCH_RET_PHI', '1')
        if use_ret_phi not in ('0', '1'):
            raise ValueError('AURORA_HIP_DISPATCH_RET_PHI must be 0 or 1')
        for caller in [root, *graph.values()]:
            for v, target in caller.calls.items():
                if v in self.tails or not self.ll.GetFirstUse(v):
                    continue
                callee = graph[target]
                ty = self.ty(callee.ret)
                if use_ret_phi == '1' and not caller.kernel and ty in (
                        'i1', 'i8', 'i16', 'i32', 'i64', 'float', 'double',
                        'ptr', 'ptr addrspace(1)', 'ptr addrspace(4)'):
                    self.reg_returns.add(callee)
                else:
                    self.mem_returns.add(callee)
        # A tail callee inherits the original continuation, including its
        # result convention. Propagate through mutually recursive chains.
        for required in (self.reg_returns, self.mem_returns):
            work = list(required)
            while work:
                for v, target in work.pop().calls.items():
                    if v in self.tails and graph[target] not in required:
                        required.add(graph[target])
                        work.append(graph[target])
        for f in graph.values():
            for state in f.states:
                if state.resume in self.tails:
                    continue
                state.pc = len(cases) + 1
                cases.append(f'    i32 {state.pc}, label %case.{state.pc}')
        helper = '__aurora_trampoline_' + root.name
        if len(root.sites) >= 2:
            entry = self.single_call_entry(root, helper, alignment)
        else:
            entry = self.entry(root, helper)
        self.next_pc, self.next_fp = ['[ %start, %entry ]'], ['[ %start_fp, %entry ]']
        self.next_ret = ['[ 0, %entry ]']
        self.lines = []
        for f in graph.values():
            for state in f.states:
                if state.resume not in self.tails:
                    self.state(f, state)
        ret_phi = ['  %ret_val = phi i64 ' + ', '.join(self.next_ret)] if self.reg_returns else []
        return '\n'.join([entry, f'define internal void @{helper}(i32 %start, i32 %start_fp) {{', 'entry:',
                          '  %base = call ptr addrspace(1) @__aurora_stack_base()',
                          '  %limit = call i32 @__aurora_stack_size()',
                          *invariant_lines,
                          '  br label %dispatch', 'dispatch:',
                          '  %pc = phi i32 ' + ', '.join(self.next_pc),
                          '  %fp = phi i32 ' + ', '.join(self.next_fp),
                          *ret_phi,
                          '  %fp64 = zext i32 %fp to i64',
                          '  %frame = getelementptr i8, ptr addrspace(1) %base, i64 %fp64',
                          '  switch i32 %pc, label %done [', *cases, '  ]',
                          *self.lines, 'done:', '  ret void', '}'])


def lower(ll, module):
    calls = defined_calls(ll, module)
    kernels = {ll.GetValueName(fn).decode(): fn for fn in calls if ll.GetFunctionCallConv(fn) == 91}
    if not kernels:
        return None

    # Phase 1: SEME barrier-free outlining if any kernel has >= 2 call sites.
    outlined_bc = _outline_module(ll, module)
    tmp_ctx = tmp_buf = tmp_mod = None
    active_mod = module
    try:
        if outlined_bc is not None:
            tmp_ctx = ll.ContextCreate()
            tmp_buf = ll.CreateMemoryBufferWithMemoryRangeCopy(outlined_bc, len(outlined_bc), b'outlined')
            tmp_mod = ct.c_void_p()
            if ll.ParseBitcodeInContext2(tmp_ctx, tmp_buf, ct.byref(tmp_mod)):
                raise ValueError('LLVM could not read outlined device bitcode')
            active_mod = tmp_mod
            calls = defined_calls(ll, active_mod)
            kernels = {ll.GetValueName(fn).decode(): fn for fn in calls
                       if ll.GetFunctionCallConv(fn) == 91}

        # Phase 2: Region-preserving state splitting into per-kernel trampoline.
        text = printed_module(ll, active_mod)
        ir = Lower(ll, active_mod, calls, module_function_texts(text))
        try:
            def rewrite(m):
                return ir.kernel(kernels[m[1]]) if m[1] in kernels else m[0]

            text = re.sub(r'^define [^\n]*?@([-\w.]+)\([^\n]*\{\n.*?^}', rewrite, text, flags=re.M | re.S)
            decls = [
                'declare ptr addrspace(1) @__aurora_stack_base()',
                'declare i32 @__aurora_stack_size()',
            ]
            if ir.uses_aurora_any and not re.search(r'^declare [^\n]*@aurora_any\(', text, re.M):
                decls.append('declare i32 @aurora_any(i1)')
            for name, decl in ir.extra_decls.items():
                if not re.search(rf'^declare [^\n]*@{re.escape(name)}\(', text, re.M):
                    decls.append(decl)
            text += '\n' + '\n'.join(decls) + '\n'
            # Avoid simplifycfg on the trampoline so multi-block state regions
            # keep disjoint sub-CFGs and their unique %exit.S merge blocks.
            return subprocess.check_output(['opt', '-passes=mem2reg,instcombine<no-verify-fixpoint>,dce',
                                            '-o', '-'], input=text.encode())
        finally:
            ir.ty.cache_clear()
            ir.raw_ty.cache_clear()
            ir.layout.cache_clear()
    finally:
        if tmp_mod:
            ll.DisposeModule(tmp_mod)
        if tmp_buf:
            ll.DisposeMemoryBuffer(tmp_buf)
        if tmp_ctx:
            ll.ContextDispose(tmp_ctx)


# ---------------------------------------------------------------------------
# Phase 3: SPIR-V emission of the trampoline loop with multi-block states
# ---------------------------------------------------------------------------

class SubControlFlow:
    """ControlFlow view over a single-entry, single-exit trampoline state arm."""

    def __init__(self, sub_blocks, outer_cfg, stop, header_phis_set, exit_blk, ll):
        self.blocks = sub_blocks
        self.index = {b: i for i, b in enumerate(sub_blocks, 1)}
        self.index[None] = 0
        self.succ = {}
        self.instructions = {}
        self.phis = {}
        self.copies = {}
        pred = {b: set() for b in sub_blocks}
        sub_set = set(sub_blocks)
        for b in sub_blocks:
            s_list = [s for s in outer_cfg.succ[b] if s not in stop]
            self.succ[b] = s_list
            for s in s_list:
                pred[s].add(b)
            self.instructions[b] = outer_cfg.instructions[b]
            self.phis[b] = outer_cfg.phis[b]
            self.copies[b] = [(dst, src) for dst, src in outer_cfg.copies[b]
                              if dst not in header_phis_set]

        # Track uses inside the sub-CFG plus values consumed on the exit edge.
        self.uses = {}
        for b in sub_blocks:
            for v in self.instructions[b] + [ll.GetBasicBlockTerminator(b)]:
                for i in range(ll.GetNumOperands(v)):
                    self.uses.setdefault(ll.GetOperand(v, i), set()).add(b)
            for _, arg in self.copies[b]:
                self.uses.setdefault(arg, set()).add(b)
        if exit_blk is not None:
            for dst, arg in outer_cfg.copies[exit_blk]:
                if dst in header_phis_set:
                    self.uses.setdefault(arg, set()).add(exit_blk)

        dom = dict.fromkeys(sub_blocks, (1 << len(sub_blocks)) - 1)
        dom[sub_blocks[0]] = 1
        changed = True
        while changed:
            changed = False
            for b in sub_blocks[1:]:
                if not pred[b]:
                    raise ValueError('unreachable LLVM block in device stack state')
                new = -1
                for p in pred[b]:
                    new &= dom[p]
                new |= 1 << (self.index[b] - 1)
                if dom[b] != new:
                    dom[b] = new
                    changed = True

        self.loops = {}
        self.merged_headers = {}
        for latch in sub_blocks:
            for header in self.succ[latch]:
                if dom[latch] & (1 << (self.index[header] - 1)):
                    members = self.loops.setdefault(header, {header})
                    todo = [latch]
                    while todo:
                        b = todo.pop()
                        if b not in members:
                            members.add(b)
                            todo.extend(pred[b])

    def region(self, header):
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
                        raise ValueError('irreducible loop entry in device stack state')
                    deps[s].add(b)
        try:
            order = list(TopologicalSorter(deps).static_order())
        except CycleError as exc:
            raise ValueError('irreducible control flow in device stack state') from exc
        for b in order:
            yield b, nodes[b], edges[b]


def _dispatch_mode():
    if os.environ.get('AURORA_HIP_DISPATCH_LEGACY') == '1':
        return 'legacy'
    mode = os.environ.get('AURORA_HIP_DISPATCH_MODE', 'tree')
    if mode not in ('flat2', 'bucket', 'tree', 'legacy'):
        raise ValueError('AURORA_HIP_DISPATCH_MODE must be flat2, bucket, tree or legacy')
    return mode


def _dispatch(shader, selector, choices, arm, types, stop):
    """Emit structured selections with an exact-match switch at each leaf."""
    body = shader.body

    def merge_values(incoming):
        return [args[0] if all(x == args[0] for x in args[2::2])
                else shader.op('Phi', *args, ty=ty)
                for args, ty in zip(incoming, types, strict=True)]

    def switch(key, group, emit):
        if not group:
            return list(stop)
        if len(group) == 1:
            # A single-case OpSwitch still makes Mesa spirv_to_nir allocate
            # function-scoped switch state variables that promote into
            # loop-carried PHIs; a direct equality branch emits zero OpSwitch
            # state.
            i, target = group[0]
            before = shader.current
            hit, merge = shader.fresh(), shader.fresh()
            test = shader.op('IEqual', key, shader.const(i), ty='%bool')
            body.extend([f'OpSelectionMerge {merge} None', f'OpBranchConditional {test} {hit} {merge}'])
            shader.label(hit)
            values = emit(target)
            end = shader.current
            body.append(f'OpBranch {merge}')
            shader.label(merge)
            return merge_values([[s, before, v, end] for s, v in zip(stop, values, strict=True)])
        merge, default = shader.fresh(), shader.fresh()
        cases = [(i, shader.fresh(), target) for i, target in group]
        literals = ' '.join(f'{i} {label}' for i, label, _ in cases)
        body.extend([f'OpSelectionMerge {merge} None', f'OpSwitch {key} {default} {literals}'])
        shader.label(default)
        body.append(f'OpBranch {merge}')
        incoming = [[value, default] for value in stop]
        for _, label, target in cases:
            shader.label(label)
            for args, value in zip(incoming, emit(target), strict=True):
                args.extend([value, shader.current])
            body.append(f'OpBranch {merge}')
        shader.label(merge)
        return merge_values(incoming)

    mode = _dispatch_mode()
    # Default tree leaf=1 emits pure ULessThan/IEqual selections (zero OpSwitch)
    # so spirv_to_nir does not create 4 loop-carried switch-temp PHIs per leaf.
    leaf = 512 if mode == 'legacy' else int(os.environ.get(
        'AURORA_HIP_DISPATCH_LEAF', '1' if mode == 'tree' else '32'))
    if not 1 <= leaf <= 0xffffffff:
        raise ValueError('AURORA_HIP_DISPATCH_LEAF must be a positive uint32')
    if len(choices) <= leaf:
        return switch(selector, choices, arm)
    if mode != 'tree':
        # Keep at most two selection scopes live across a state body.
        # Bucket on the original PC, never on a result from a preceding
        # case. A missing PC (including a hole in a page) must still stop.
        pages = defaultdict(list)
        for i, b in choices:
            pages[i // leaf].append((i, b))
        if leaf & (leaf - 1):
            page = shader.op('UDiv', selector, shader.const(leaf))
        else:
            page = shader.op('ShiftRightLogical', selector, shader.const(leaf.bit_length() - 1))
        if mode != 'bucket':
            return switch(page, pages.items(), lambda group: switch(selector, group, arm))

        # Sequential guards trade a wide outer switch for pairwise merges.
        result = stop
        for i, group in pages.items():
            before = shader.current
            hit, merge = shader.fresh(), shader.fresh()
            test = shader.op('IEqual', page, shader.const(i), ty='%bool')
            body.extend([f'OpSelectionMerge {merge} None', f'OpBranchConditional {test} {hit} {merge}'])
            shader.label(hit)
            values = switch(selector, group, arm)
            end = shader.current
            body.append(f'OpBranch {merge}')
            shader.label(merge)
            result = merge_values([[old, before, new, end]
                                   for old, new in zip(result, values, strict=True)])
        return result

    def tree(group):
        if len(group) <= leaf:
            return switch(selector, group, arm)
        mid = len(group) // 2
        left, right, merge = shader.fresh(), shader.fresh(), shader.fresh()
        test = shader.op('ULessThan', selector, shader.const(group[mid][0]), ty='%bool')
        body.extend([f'OpSelectionMerge {merge} None', f'OpBranchConditional {test} {left} {right}'])
        incoming = [[] for _ in types]
        for label, child in ((left, group[:mid]), (right, group[mid:])):
            shader.label(label)
            for args, value in zip(incoming, tree(child), strict=True):
                args.extend([value, shader.current])
            body.append(f'OpBranch {merge}')
        shader.label(merge)
        return merge_values(incoming)

    return tree(sorted(choices))


def _main_dispatch(shader, ll):
    """Contract m.dispatch's disjoint arms in the main region scheduler.

    Shader.switch normally selects a block number and the region scheduler
    visits every case under a separate guard. Keep that scheduler for each
    native arm, but emit the arms *inside* the tree, before reconvergence at
    m.after. Preserve the original barrier vote and the single helper call.
    """
    if _dispatch_mode() == 'legacy':
        return
    cfg = shader.graphs[0]
    dispatch = after = None
    for b in cfg.blocks:
        term = ll.GetBasicBlockTerminator(b)
        if (len(cfg.succ[b]) > 5 and ll.GetInstructionOpcode(term) == 3 and
                ll.GetValueName(ll.GetOperand(term, 0)) == b'mpc'):
            dispatch = b
        if any(ll.GetValueName(v) == b'm.n_mpc' for v in cfg.phis[b]):
            after = b
    if not dispatch or not after:
        return
    term = ll.GetBasicBlockTerminator(dispatch)
    done, *entries = cfg.succ[dispatch]
    choices = [(ll.ConstIntGetZExtValue(ll.GetSwitchCaseValue(term, i)), entry)
               for i, entry in enumerate(entries, 1)]
    arms = {}
    hidden = set()
    for entry in entries:
        members = set()
        todo = [entry]
        while todo:
            b = todo.pop()
            if b == after or b in members:
                continue
            if b in hidden or b in (done, dispatch) or not cfg.succ[b]:
                return
            members.add(b)
            todo.extend(cfg.succ[b])
        arms[entry] = members
        hidden.update(members)

    def project(blocks):
        view = copy(cfg)
        view.blocks = blocks
        members = set(blocks)
        view.loops = {h: body & members for h, body in cfg.loops.items() if h in members}
        view.merged_headers = {h: group & members for h, group in cfg.merged_headers.items()
                               if h in members}
        return view

    main = project([b for b in cfg.blocks if b not in hidden])
    main.succ = dict(cfg.succ)
    main.succ[dispatch] = [done, after]
    phis = cfg.phis[after]
    types = ['%bool' if ll.GetIntTypeWidth(ll.TypeOf(v)) == 1 else '%u' for v in phis]

    def arm(entry):
        incoming, values = shader.incoming, shader.values
        shader.incoming, shader.values = {}, values.copy()
        shader.cfg = project([entry, *sorted(arms[entry] - {entry}, key=cfg.index.get)])
        try:
            shader.region(None)
            return [shader.const(cfg.index[after]), *(shader.incoming[v] for v in phis)]
        finally:
            shader.cfg, shader.incoming, shader.values = main, incoming, values

    # The backend emits main just after dispatch_shader. Specialize only
    # this shader's generated switch and restore native switch lowering
    # before emitting any user code, including nested switches in an arm.
    native_switch = shader.switch

    def main_switch(inst, targets):
        if inst != term:
            return native_switch(inst, targets)
        del shader.switch
        stop = [shader.const(cfg.index[done]), *('%false' if t == '%bool' else shader.const(0)
                                                for t in types)]
        selector = shader.value(ll.GetOperand(term, 0))
        target, *results = _dispatch(shader, selector, choices, arm, ['%u', *types], stop)
        shader.incoming.update(zip(phis, results, strict=True))
        return target

    shader.graphs[0] = main
    shader.switch = main_switch


def dispatch_shader(shader, ll):
    """Emit the structured trampoline loop with native multi-block state arms.

    Each switch case arm is a disjoint single-entry, single-exit reducible
    sub-CFG that feeds the PC, FP and optional scalar return PHIs. Overflow is
    signaled via next_pc == 0xFFFFFFFF and returns %false after loop exit.
    """
    outer_cfg = shader.cfg
    entry, header = outer_cfg.blocks[:2]
    term = ll.GetBasicBlockTerminator(header)
    if ll.GetInstructionOpcode(term) != 3:
        raise ValueError('missing device stack dispatcher')
    done = outer_cfg.succ[header][0]
    phis = outer_cfg.phis[header]
    phis_set = set(phis)
    pc = ll.GetOperand(term, 0)
    if pc not in phis or outer_cfg.instructions[done] or outer_cfg.succ[done]:
        raise ValueError('unexpected device stack exit')
    zero = shader.const(0)
    overflow_sentinel = shader.const(0xffffffff)
    # InstCombine narrows the return PHI when all its users truncate it
    # (including an i1-only trampoline). Use the resulting register type.
    stop = [shader.value(ll.ConstNull(ll.TypeOf(v))) for v in phis]
    types = [shader.leaves(ll.TypeOf(v), value)[0][0] for v, value in zip(phis, stop)]
    stop_blocks = {header, done}
    body = shader.body

    def instructions(b):
        for v in outer_cfg.instructions[b]:
            try:
                shader.values[v] = shader.lower(v, ll.GetInstructionOpcode(v))
            except ValueError as exc:
                raise ValueError(f'{exc} in device stack state') from exc

    def edge(b):
        values = dict(outer_cfg.copies[b])
        return [shader.value(values[v]) for v in phis]

    def arm(arm_entry):
        if arm_entry == header:
            return edge(header)
        if arm_entry == done:
            return stop
        # Fast path: single-block arm exiting directly to header or done.
        if outer_cfg.succ[arm_entry] == [header]:
            instructions(arm_entry)
            return edge(arm_entry)
        if outer_cfg.succ[arm_entry] == [done]:
            instructions(arm_entry)
            return stop

        # Multi-block state arm: collect reachable sub-CFG stopping at header/done.
        sub_blocks = []
        seen = set()
        todo = [arm_entry]
        while todo:
            b = todo.pop(0)
            if b in seen or b in stop_blocks:
                continue
            seen.add(b)
            sub_blocks.append(b)
            for s in outer_cfg.succ[b]:
                if s not in seen and s not in stop_blocks:
                    todo.append(s)

        exit_blks = [b for b in sub_blocks if header in outer_cfg.succ[b]]
        if len(exit_blks) != 1 or any(done in outer_cfg.succ[b] for b in sub_blocks):
            raise ValueError('expected single exit block in device stack state')
        exit_blk = exit_blks[0]

        sub_cfg = SubControlFlow(sub_blocks, outer_cfg, stop_blocks, phis_set, exit_blk, ll)
        saved_cfg = shader.cfg
        saved_values = shader.values.copy()
        saved_incoming = shader.incoming
        try:
            shader.cfg = sub_cfg
            shader.incoming = {}
            shader.region(None)
            res = edge(exit_blk)
        finally:
            # Preserve any global-variable mappings populated lazily.
            new_globals = {k: v for k, v in shader.values.items()
                           if k not in saved_values and ll.IsAGlobalVariable(k)}
            shader.cfg = saved_cfg
            shader.values = saved_values
            shader.values.update(new_globals)
            shader.incoming = saved_incoming
        return res

    instructions(entry)
    if outer_cfg.succ[entry] != [header]:
        raise ValueError('unexpected device stack entry')
    initial, before = edge(entry), shader.current
    loop, dispatch, latch, exit_block = (shader.fresh() for _ in range(4))
    body.append(f'OpBranch {loop}')
    shader.label(loop)
    pos = len(body)
    for v in phis:
        shader.values[v] = shader.fresh()
        body.append(None)
    body.extend([f'OpLoopMerge {exit_block} {latch} DontUnroll', f'OpBranch {dispatch}'])
    shader.label(dispatch)
    instructions(header)
    selector = shader.value(pc)
    choices = [(ll.ConstIntGetZExtValue(ll.GetSwitchCaseValue(term, i)), b)
               for i, b in enumerate(outer_cfg.succ[header][1:], 1)]
    result = _dispatch(shader, selector, choices, arm, types, stop)
    for i, v in enumerate(phis):
        body[pos + i] = f'{shader.values[v]} = OpPhi {types[i]} {initial[i]} {before} {result[i]} {latch}'
    res_pc = result[phis.index(pc)]
    nonzero = shader.op('INotEqual', res_pc, zero, ty='%bool')
    no_overflow = shader.op('INotEqual', res_pc, overflow_sentinel, ty='%bool')
    more = shader.op('LogicalAnd', nonzero, no_overflow, ty='%bool')
    body.append(f'OpBranchConditional {more} {latch} {exit_block}')
    shader.label(latch)
    body.append(f'OpBranch {loop}')
    shader.label(exit_block)
    ok = shader.op('IEqual', res_pc, zero, ty='%bool')
    body.append(f'OpReturnValue {ok}')
    # emit_trampoline captures the stack base and size, then grid and
    # origin. Most recursive bodies use neither. Keep the function ABI
    # intact but let DCE discard unused loads in main before inlining.
    code = '\n'.join(body)
    for i, param in enumerate((*shader.grid, *shader.origin), 2):
        if f' {param} ' not in code and f' {param}\n' not in code:
            shader.captures[i] = zero
    _main_dispatch(shader, ll)
