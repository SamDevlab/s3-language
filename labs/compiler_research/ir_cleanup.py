"""Generic post-lowering IR cleanup (S3 V8, experimental, opt-in).

The predictive lowering (and the front-end) emit IR that is semantically clean but very
redundant: every scalar lives in a stack memory object, constants are re-materialised,
and many blocks are empty trampolines.  Mature compilers (GCC) delete most of it;
the S3 x86-64 backend currently does not.  This pass performs, per function:

1. dead-memory elimination for unread constant-index i64 memories,
2. sparse RPO forward constant propagation with checked-i64 folding, trap-free algebraic
   identities (+0, -0, *1, *0, /1), and BRANCH3 folding,
3. O(B) unreachable-block removal, trampoline threading, and linear block merging,
4. fast use-count dead pure-instruction elimination.

It knows nothing about any specific mathematical family.  It is NOT part of the certified
transformation: semantic preservation is established by differential tests
(``tests/test_s3_v8_ir_cleanup.py``) against the IR emulator, including trap behaviour.

Trap preservation rules:
* an arithmetic instruction is folded only when it provably does not trap;
* a possibly-trapping instruction (ADD/SUB/MUL/DIV/INVERT) is never deleted as dead.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

from bootstrap.s3.ir import (
    IRBasicBlock,
    IRFunction,
    IRInstruction,
    IRModule,
    IROpcode,
    IRType,
)

_I64_MIN, _I64_MAX = -(2**63), 2**63 - 1
_PURE_NONTRAPPING = frozenset(
    {
        IROpcode.CONST,
        IROpcode.MOVE,
        IROpcode.RELATE,
        IROpcode.COMPARE,
        IROpcode.CONVERT,
    }
)


@dataclass
class CleanupStats:
    instructions_before: int = 0
    instructions_after: int = 0
    blocks_before: int = 0
    blocks_after: int = 0
    promoted_memories: int = 0
    folded_constants: int = 0
    folded_branches: int = 0

    def to_dict(self) -> dict[str, int]:
        return dict(self.__dict__)


def _count(fn: IRFunction) -> tuple[int, int]:
    return len(fn.blocks), sum(len(b.instructions) for b in fn.blocks)


def _in_i64(v: int) -> bool:
    return _I64_MIN <= v <= _I64_MAX


def _div_trunc(a: int, b: int) -> int:
    q = abs(a) // abs(b)
    return -q if (a < 0) ^ (b < 0) else q


def _single_def_consts(fn: IRFunction) -> dict[int, int]:
    defs: dict[int, int] = {}
    consts: dict[int, int] = {}
    for p in fn.parameters:
        defs[p.register] = defs.get(p.register, 0) + 1
    for b in fn.blocks:
        for ins in b.instructions:
            if ins.result is not None:
                defs[ins.result] = defs.get(ins.result, 0) + 1
            for t in ins.results:
                if t != ins.result:
                    defs[t] = defs.get(t, 0) + 1
            if ins.slice_length_result is not None:
                defs[ins.slice_length_result] = defs.get(ins.slice_length_result, 0) + 1
            if (
                ins.opcode is IROpcode.CONST
                and isinstance(ins.immediate, int)
                and not isinstance(ins.immediate, bool)
                and ins.result is not None
            ):
                consts[ins.result] = ins.immediate
    return {r: v for r, v in consts.items() if defs.get(r) == 1}


def _tracked_memories(fn: IRFunction) -> tuple[frozenset[int], dict[int, int]]:
    """Scalar i64 memory objects touched only by in-bounds constant-index LOAD/STORE."""
    consts = _single_def_consts(fn)
    mem_by_idx = {m.index: m for m in fn.memory_objects}
    bad: set[int] = set()
    seen: set[int] = set()
    for b in fn.blocks:
        for ins in b.instructions:
            if ins.memory is None:
                continue
            m = mem_by_idx.get(ins.memory)
            seen.add(ins.memory)
            if (
                m is None
                or ins.opcode not in (IROpcode.LOAD, IROpcode.STORE)
                or m.element_type is not IRType.I64
                or not ins.operands
                or ins.operands[0] not in consts
                or not (0 <= consts[ins.operands[0]] < m.length)
            ):
                bad.add(ins.memory)
    return frozenset(seen - bad), consts


def _drop_dead_memories(fn: IRFunction, stats: CleanupStats) -> tuple[IRFunction, bool]:
    """Remove tracked memories that are never loaded (their stores cannot trap or be observed)."""
    tracked, _ = _tracked_memories(fn)
    if not tracked:
        return fn, False
    loaded = {ins.memory for b in fn.blocks for ins in b.instructions if ins.opcode is IROpcode.LOAD}
    dead = tracked - loaded
    if not dead:
        return fn, False
    blocks = tuple(
        replace(
            b,
            instructions=tuple(
                i for i in b.instructions if not (i.opcode is IROpcode.STORE and i.memory in dead)
            ),
        )
        for b in fn.blocks
    )
    stats.promoted_memories += len(dead)
    return (
        replace(
            fn,
            blocks=blocks,
            memory_objects=tuple(m for m in fn.memory_objects if m.index not in dead),
        ),
        True,
    )


def _successors(b: IRBasicBlock) -> tuple[str, ...]:
    if not b.instructions:
        return ()
    last = b.instructions[-1]
    return tuple(last.targets) if last.opcode in (IROpcode.JUMP, IROpcode.BRANCH3) else ()


def _rpo_order(fn: IRFunction) -> list[str]:
    blocks = {b.name: b for b in fn.blocks}
    entry = fn.blocks[0].name
    seen: set[str] = {entry}
    postorder: list[str] = []
    stack: list[tuple[str, tuple[str, ...], int]] = [(entry, _successors(blocks[entry]), 0)]
    while stack:
        name, succs, idx = stack[-1]
        if idx < len(succs):
            stack[-1] = (name, succs, idx + 1)
            nxt = succs[idx]
            if nxt in blocks and nxt not in seen:
                seen.add(nxt)
                stack.append((nxt, _successors(blocks[nxt]), 0))
        else:
            stack.pop()
            postorder.append(name)
    postorder.reverse()
    return postorder


def _transfer(
    ins: IRInstruction,
    st: dict[object, int],
    rtype: dict[int, IRType],
    tracked: frozenset[int],
    kconsts: dict[int, int],
) -> int | None:
    """Update sparse known-constant map ``st`` in place; return constant result or None."""
    op = ins.opcode
    val: int | None = None

    if op is IROpcode.CONST and isinstance(ins.immediate, int) and not isinstance(ins.immediate, bool):
        val = ins.immediate
    elif op is IROpcode.LOAD and ins.memory in tracked:
        val = st.get(("m", ins.memory, kconsts[ins.operands[0]]))
    elif op is IROpcode.STORE and ins.memory in tracked:
        mkey = ("m", ins.memory, kconsts[ins.operands[0]])
        sv = st.get(ins.operands[1])
        if sv is None:
            st.pop(mkey, None)
        else:
            st[mkey] = sv
    elif op is IROpcode.MOVE:
        val = st.get(ins.operands[0])
    elif op is IROpcode.CONVERT:
        if rtype.get(ins.operands[0]) is IRType.I64 and rtype.get(ins.result) is IRType.I64:
            val = st.get(ins.operands[0])
    elif op in (IROpcode.ADD, IROpcode.NUMERIC_DIFFERENCE, IROpcode.MULTIPLY, IROpcode.DIVIDE):
        if rtype.get(ins.result) is IRType.I64:
            a = st.get(ins.operands[0])
            b = st.get(ins.operands[1])
            if a is not None and b is not None:
                if op is IROpcode.ADD:
                    r = a + b
                elif op is IROpcode.NUMERIC_DIFFERENCE:
                    r = a - b
                elif op is IROpcode.MULTIPLY:
                    r = a * b
                else:
                    r = _div_trunc(a, b) if b != 0 and not (a == _I64_MIN and b == -1) else None
                if r is not None and _in_i64(r):
                    val = r
            elif op is IROpcode.MULTIPLY and (a == 0 or b == 0):
                val = 0
    elif op is IROpcode.INVERT:
        if rtype.get(ins.result) is IRType.I64:
            a = st.get(ins.operands[0])
            if a is not None and a != _I64_MIN:
                val = -a
    elif op is IROpcode.RELATE:
        a = st.get(ins.operands[0])
        b = st.get(ins.operands[1])
        if a is not None and b is not None and isinstance(ins.immediate, int):
            truth = (
                a == b if ins.immediate == 0 else
                a != b if ins.immediate == 1 else
                a < b if ins.immediate == 2 else
                a <= b if ins.immediate == 3 else
                a > b if ins.immediate == 4 else
                a >= b
            )
            val = -1 if truth else 0
    elif op is IROpcode.COMPARE:
        if rtype.get(ins.operands[0]) is IRType.I64:
            a = st.get(ins.operands[0])
            b = st.get(ins.operands[1])
            if a is not None and b is not None:
                val = -1 if a < b else (1 if a > b else 0)

    if ins.result is not None:
        if val is None:
            st.pop(ins.result, None)
        else:
            st[ins.result] = val
    for t in ins.results:
        if t != ins.result:
            st.pop(t, None)
    if ins.slice_length_result is not None:
        st.pop(ins.slice_length_result, None)
    return val


def _meet_sparse(a: dict[object, int], b: dict[object, int]) -> dict[object, int]:
    if not a or not b:
        return {}
    if len(a) > len(b):
        a, b = b, a
    return {k: v for k, v in a.items() if b.get(k) == v}


def _fold_and_simplify_branches(
    fn: IRFunction,
    stats: CleanupStats,
) -> tuple[IRFunction, bool]:
    """Sparse RPO constant propagation + safe algebraic identities + BRANCH3 folding."""
    rtype = {r.index: r.type for r in fn.registers}
    tracked, kconsts = _tracked_memories(fn)
    blocks = {b.name: b for b in fn.blocks}
    rpo = _rpo_order(fn)
    entry = rpo[0]

    in_state: dict[str, dict[object, int]] = {entry: {}}
    succs_map = {name: _successors(blocks[name]) for name in rpo}
    in_rpo = set(rpo)

    # Fixed-point solve in RPO order (most DAG functions settle in 1 iteration).
    for _ in range(len(rpo) + 2):
        changed = False
        for name in rpo:
            base = in_state.get(name)
            if base is None:
                continue
            st = dict(base)
            for ins in blocks[name].instructions:
                _transfer(ins, st, rtype, tracked, kconsts)
            for s in succs_map[name]:
                if s not in in_rpo:
                    continue
                prev = in_state.get(s)
                if prev is None:
                    in_state[s] = dict(st)
                    changed = True
                elif prev:
                    joined = _meet_sparse(prev, st)
                    if len(joined) != len(prev) or joined != prev:
                        in_state[s] = joined
                        changed = True
        if not changed:
            break

    new_blocks: list[IRBasicBlock] = []
    any_change = False
    for b in fn.blocks:
        base = in_state.get(b.name)
        if base is None:
            new_blocks.append(b)
            continue
        st = dict(base)
        out: list[IRInstruction] = []
        blk_changed = False
        for ins in b.instructions:
            # Capture pre-transfer operand constants for safe algebraic identity rewrites
            op = ins.opcode
            pre_a = st.get(ins.operands[0]) if len(ins.operands) >= 1 else None
            pre_b = st.get(ins.operands[1]) if len(ins.operands) >= 2 else None
            if op is IROpcode.BRANCH3 and pre_a in (-1, 0, 1):
                tgt = ins.targets[{-1: 0, 0: 1, 1: 2}[pre_a]]
                out.append(IRInstruction(opcode=IROpcode.JUMP, targets=(tgt,), location=ins.location))
                stats.folded_branches += 1
                blk_changed = True
                _transfer(ins, st, rtype, tracked, kconsts)
                continue

            val = _transfer(ins, st, rtype, tracked, kconsts)
            if (
                val is not None
                and ins.result is not None
                and op is not IROpcode.CONST
                and (
                    (rtype.get(ins.result) is IRType.I64 and op in (
                        IROpcode.MOVE, IROpcode.LOAD, IROpcode.CONVERT,
                        IROpcode.ADD, IROpcode.NUMERIC_DIFFERENCE,
                        IROpcode.MULTIPLY, IROpcode.DIVIDE, IROpcode.INVERT,
                        IROpcode.COMPARE,
                    ))
                    or (rtype.get(ins.result) is IRType.TRIT and op is IROpcode.RELATE)
                )
            ):
                out.append(IRInstruction(opcode=IROpcode.CONST, result=ins.result, immediate=val, location=ins.location))
                stats.folded_constants += 1
                blk_changed = True
                continue

            # Trap-free signed i64 identities (x + 0, x - 0, x * 1, x / 1)
            if ins.result is not None and rtype.get(ins.result) is IRType.I64:
                repl_src: int | None = None
                if op is IROpcode.ADD:
                    if pre_b == 0:
                        repl_src = ins.operands[0]
                    elif pre_a == 0:
                        repl_src = ins.operands[1]
                elif op is IROpcode.NUMERIC_DIFFERENCE and pre_b == 0:
                    repl_src = ins.operands[0]
                elif op is IROpcode.MULTIPLY:
                    if pre_b == 1:
                        repl_src = ins.operands[0]
                    elif pre_a == 1:
                        repl_src = ins.operands[1]
                elif op is IROpcode.DIVIDE and pre_b == 1:
                    repl_src = ins.operands[0]
                if repl_src is not None:
                    out.append(IRInstruction(opcode=IROpcode.MOVE, result=ins.result, operands=(repl_src,), location=ins.location))
                    stats.folded_constants += 1
                    blk_changed = True
                    continue

            out.append(ins)
        if blk_changed:
            any_change = True
            new_blocks.append(replace(b, instructions=tuple(out)))
        else:
            new_blocks.append(b)
    return (replace(fn, blocks=tuple(new_blocks)), True) if any_change else (fn, False)


def _remove_unreachable(fn: IRFunction) -> IRFunction:
    blocks = {b.name: b for b in fn.blocks}
    seen: set[str] = set()
    stack = [fn.blocks[0].name]
    while stack:
        n = stack.pop()
        if n in seen or n not in blocks:
            continue
        seen.add(n)
        stack.extend(_successors(blocks[n]))
    if len(seen) == len(fn.blocks):
        return fn
    return replace(fn, blocks=tuple(b for b in fn.blocks if b.name in seen))


def _thread_trampolines(fn: IRFunction) -> IRFunction:
    entry = fn.blocks[0].name
    fwd: dict[str, str] = {}
    for b in fn.blocks:
        if b.name != entry and len(b.instructions) == 1 and b.instructions[0].opcode is IROpcode.JUMP:
            fwd[b.name] = b.instructions[0].targets[0]
    if not fwd:
        return fn

    memo: dict[str, str] = {}

    def resolve(n: str) -> str:
        if n in memo:
            return memo[n]
        path: list[str] = []
        seen: set[str] = set()
        cur = n
        while cur in fwd and cur not in seen:
            seen.add(cur)
            path.append(cur)
            cur = fwd[cur]
        for p in path:
            memo[p] = cur
        return cur

    out: list[IRBasicBlock] = []
    changed = False
    for b in fn.blocks:
        last = b.instructions[-1]
        if last.opcode in (IROpcode.JUMP, IROpcode.BRANCH3):
            nt = tuple(resolve(t) for t in last.targets)
            if last.opcode is IROpcode.BRANCH3 and len(set(nt)) != 3:
                nt = tuple(last.targets)
            if nt != tuple(last.targets):
                b = replace(b, instructions=b.instructions[:-1] + (replace(last, targets=nt),))
                changed = True
        out.append(b)
    return replace(fn, blocks=tuple(out)) if changed else fn


def _merge_linear(fn: IRFunction) -> IRFunction:
    """Single-pass O(B) chain coalescing across unconditional unique-predecessor JUMPs."""
    preds: dict[str, int] = {}
    for b in fn.blocks:
        for s in _successors(b):
            preds[s] = preds.get(s, 0) + 1
    order = [b.name for b in fn.blocks]
    by_name: dict[str, IRBasicBlock] = {b.name: b for b in fn.blocks}
    entry = order[0]
    dead: set[str] = set()
    changed = False

    for name in order:
        if name in dead:
            continue
        cur = by_name[name]
        while cur.instructions and cur.instructions[-1].opcode is IROpcode.JUMP:
            s = cur.instructions[-1].targets[0]
            if (
                s == name
                or s == entry
                or preds.get(s) != 1
                or s not in by_name
                or s in dead
            ):
                break
            succ = by_name[s]
            cur = replace(cur, instructions=cur.instructions[:-1] + succ.instructions)
            dead.add(s)
            changed = True
        by_name[name] = cur
    if not changed:
        return fn
    return replace(fn, blocks=tuple(by_name[name] for name in order if name not in dead))


def _dce(fn: IRFunction) -> IRFunction:
    """Fast O(N) iterative use-count DCE on pure non-trapping instructions."""
    use_counts: dict[int, int] = {}
    for b in fn.blocks:
        for ins in b.instructions:
            for r in ins.operands:
                use_counts[r] = use_counts.get(r, 0) + 1

    blocks_insns = [list(b.instructions) for b in fn.blocks]
    any_removed = False
    while True:
        removed_pass = False
        for insns in blocks_insns:
            for idx in range(len(insns) - 1, -1, -1):
                ins = insns[idx]
                if ins is None:
                    continue
                if (
                    ins.opcode in _PURE_NONTRAPPING
                    and ins.result is not None
                    and use_counts.get(ins.result, 0) == 0
                    and ins.slice_length_result is None
                ):
                    for r in ins.operands:
                        use_counts[r] = max(0, use_counts.get(r, 0) - 1)
                    insns[idx] = None  # type: ignore[call-overload]
                    removed_pass = True
                    any_removed = True
        if not removed_pass:
            break

    if not any_removed:
        return fn
    return replace(
        fn,
        blocks=tuple(
            replace(b, instructions=tuple(i for i in insns if i is not None))
            for b, insns in zip(fn.blocks, blocks_insns)
        ),
    )


def _drop_unused_registers(fn: IRFunction) -> IRFunction:
    live: set[int] = {p.register for p in fn.parameters}
    for b in fn.blocks:
        for ins in b.instructions:
            live.update(ins.operands)
            if ins.result is not None:
                live.add(ins.result)
            live.update(ins.results)
            if ins.slice_length_result is not None:
                live.add(ins.slice_length_result)
    return replace(fn, registers=tuple(r for r in fn.registers if r.index in live))


def simplify_function(fn: IRFunction, stats: CleanupStats | None = None) -> IRFunction:
    stats = stats if stats is not None else CleanupStats()
    if fn.external or not fn.blocks:
        return fn
    b0, i0 = _count(fn)
    stats.blocks_before += b0
    stats.instructions_before += i0
    cur = fn
    for _ in range(4):
        cur, ch_fold = _fold_and_simplify_branches(cur, stats)
        cur = _thread_trampolines(cur)
        cur = _remove_unreachable(cur)
        cur = _merge_linear(cur)
        cur = _dce(cur)
        cur, ch_mem = _drop_dead_memories(cur, stats)
        if not (ch_fold or ch_mem):
            break
    cur = _drop_unused_registers(cur)
    b1, i1 = _count(cur)
    stats.blocks_after += b1
    stats.instructions_after += i1
    return cur


def simplify_lowered_ir(
    module: IRModule, *, functions: tuple[str, ...] | None = None
) -> tuple[IRModule, CleanupStats]:
    """Return a cleaned copy of ``module`` (only ``functions`` if given)."""
    stats = CleanupStats()
    out = []
    for fn in module.functions:
        if functions is None or fn.name in functions:
            out.append(simplify_function(fn, stats))
        else:
            out.append(fn)
    return replace(module, functions=tuple(out)), stats
