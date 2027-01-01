"""Proven high-throughput x86-64 inner-loop kernels for S3 reductions & ternary inference.

All pattern matchers operate purely on validated Assembly CFG/IR structure (never by
function name) and emit exact pre-entry safety guards (CPUID AVX2 cache, slice bounds,
trip-count limits, accumulator overflow headroom, and exact logical-instruction budget)
with guaranteed fallback to the unmodified scalar/per-instruction loop on any guard
failure or integer overflow.
"""

from __future__ import annotations

from dataclasses import dataclass

from ...assembly import (
    AssemblyBlock,
    AssemblyFunction,
    AssemblyInstruction,
    AssemblyOpcode,
    AssemblyType,
)
from .layout import FrameLayout

_SAVED_GPRS: tuple[str, ...] = (
    "rax",
    "rcx",
    "rdx",
    "rsi",
    "rdi",
    "r8",
    "r9",
    "r10",
    "r11",
    "rbx",
)
# Push order: rax first, rbx last -> rbx at [rsp+0], r11 at [rsp+8], ..., rax at [rsp+72]
_SAVED_OFFSETS: dict[str, int] = {
    reg: (len(_SAVED_GPRS) - 1 - idx) * 8 for idx, reg in enumerate(_SAVED_GPRS)
}


@dataclass(frozen=True, slots=True)
class DotKernelSpec:
    kind: str  # "i64_mul", "i64_match", "trit_tryte_mul", "trit_tryte_match"
    iv_reg: int
    bound_reg: int
    acc_reg: int
    w_ref_reg: int
    w_len_reg: int
    w_base_reg: int | None
    x_ref_reg: int
    x_len_reg: int
    w_bounds_proven: bool
    x_bounds_proven: bool


@dataclass(frozen=True, slots=True)
class Bitnet2bKernelSpec:
    k_reg: int
    bound_reg: int
    acc_reg: int
    w_ref_reg: int
    w_len_reg: int
    w_base_reg: int | None
    x_ref_reg: int
    x_len_reg: int
    w_bounds_proven: bool
    exit_label: str
    word_budget_weight: int
    cond_budget_weight: int


def _reg_location_operand(
    emitter,
    layout: FrameLayout,
    reg: int,
    *,
    xmm_save_bytes: int = 0,
) -> str:
    """Return an Intel operand referencing the pre-kernel value of ``reg``."""
    plan = emitter.current_plan
    phys = plan.physical_register(reg) if (emitter._physical_residence_active and plan is not None) else None
    if phys is not None:
        if phys in _SAVED_OFFSETS:
            off = _SAVED_OFFSETS[phys] + xmm_save_bytes
            return f"qword ptr [rsp + {off}]" if off > 0 else "qword ptr [rsp]"
        return phys
    slot = layout.register(reg)
    off = slot.value.offset
    if off < 0:
        return f"qword ptr [rbp - {-off}]"
    if off > 0:
        return f"qword ptr [rbp + {off}]"
    return "qword ptr [rbp]"


def _store_to_reg_location(
    emitter,
    layout: FrameLayout,
    reg: int,
    src_gpr: str,
    *,
    xmm_save_bytes: int = 0,
) -> str:
    op = _reg_location_operand(emitter, layout, reg, xmm_save_bytes=xmm_save_bytes)
    if op == src_gpr:
        return ""
    return f"    mov {op}, {src_gpr}"


def _live_xmms_to_preserve(emitter, max_ymm: int) -> list[str]:
    plan = emitter.current_plan
    if plan is None or not emitter._physical_residence_active:
        return []
    regs = set()
    for phys in plan.allocations.values():
        if phys is not None and phys.startswith("xmm"):
            try:
                num = int(phys[3:])
            except ValueError:
                continue
            if num <= max_ymm:
                regs.add(phys)
    return sorted(regs, key=lambda r: int(r[3:]))


def _emit_avx2_cached_check(emitter, lbl_prefix: str, fallback_lbl: str) -> list[str]:
    """Check cached AVX2 support in .bss (__s3_cpu_cap_avx2); jump to fallback_lbl if unavailable."""
    emitter._vec_cpu_cache_symbols.add("__s3_cpu_cap_avx2")
    cached_lbl = f"{lbl_prefix}_avx2_cached"
    fail_lbl = f"{lbl_prefix}_avx2_fail"
    done_lbl = f"{lbl_prefix}_avx2_done"
    return [
        "    movzx eax, byte ptr [rip + __s3_cpu_cap_avx2]",
        "    test eax, eax",
        f"    jnz {cached_lbl}",
        "    push rbx",
        "    push rcx",
        "    push rdx",
        "    mov eax, 1",
        "    cpuid",
        "    mov r10d, ecx",
        "    and r10d, 0x18000000",
        "    cmp r10d, 0x18000000",
        f"    jne {fail_lbl}",
        "    xor ecx, ecx",
        "    xgetbv",
        "    and eax, 6",
        "    cmp eax, 6",
        f"    jne {fail_lbl}",
        "    mov eax, 7",
        "    xor ecx, ecx",
        "    cpuid",
        "    test ebx, 32",
        f"    jz {fail_lbl}",
        "    mov eax, 2",
        f"    jmp {done_lbl}",
        f"{fail_lbl}:",
        "    mov eax, 1",
        f"{done_lbl}:",
        "    mov byte ptr [rip + __s3_cpu_cap_avx2], al",
        "    pop rdx",
        "    pop rcx",
        "    pop rbx",
        f"{cached_lbl}:",
        "    cmp eax, 2",
        f"    jne {fallback_lbl}",
    ]


def _unwrap_tcvt_to_i64(
    reg: int,
    defs: dict[int, AssemblyInstruction],
    function: AssemblyFunction,
) -> tuple[int, AssemblyType]:
    """Return (source_reg, source_type) unwrapping a single widening TCVT -> I64 if present."""
    ins = defs.get(reg)
    if (
        ins is not None
        and ins.opcode is AssemblyOpcode.TCVT
        and len(ins.registers) == 2
        and function.type_of(ins.registers[0]) is AssemblyType.I64
    ):
        src = ins.registers[1]
        src_t = function.type_of(src)
        if src_t in {AssemblyType.TRIT, AssemblyType.TRYTE, AssemblyType.I64}:
            return src, src_t
    return reg, function.type_of(reg) or AssemblyType.I64


def _match_affine_idx(
    idx_reg: int,
    iv_reg: int,
    defs: dict[int, AssemblyInstruction],
    written_in_loop: set[int],
    function: AssemblyFunction,
) -> tuple[bool, int | None]:
    """Return (matched, base_reg_or_None) if idx_reg is iv_reg or (base + iv_reg)."""
    if idx_reg == iv_reg:
        return True, None
    ins = defs.get(idx_reg)
    if ins is None or ins.opcode is not AssemblyOpcode.TADD or len(ins.registers) != 3:
        return False, None
    _, lhs, rhs = ins.registers
    if lhs == iv_reg and rhs not in written_in_loop and function.type_of(rhs) is AssemblyType.I64:
        return True, rhs
    if rhs == iv_reg and lhs not in written_in_loop and function.type_of(lhs) is AssemblyType.I64:
        return True, lhs
    return False, None


def match_rotated_dot_loop(
    emitter,
    function: AssemblyFunction,
    cmp_ins: AssemblyInstruction,
    body_blk: AssemblyBlock,
) -> DotKernelSpec | None:
    """Match a 1-block rotated inner loop computing acc += w[base+j] * x[j] (i64 or trit*tryte)."""
    if cmp_ins.opcode is not AssemblyOpcode.TREL or cmp_ins.immediate != 2 or len(cmp_ins.registers) != 3:
        return None
    iv_reg, bound_reg = cmp_ins.registers[1], cmp_ins.registers[2]
    if function.type_of(iv_reg) is not AssemblyType.I64 or function.type_of(bound_reg) is not AssemblyType.I64:
        return None

    insns = body_blk.instructions[:-1]
    if len(insns) < 5 or len(insns) > 14:
        return None

    defs: dict[int, AssemblyInstruction] = {}
    def_counts: dict[int, int] = {}
    written: set[int] = set()
    for ins in insns:
        if ins.opcode in {AssemblyOpcode.TCALL, AssemblyOpcode.TSTORE, AssemblyOpcode.TSSTORE, AssemblyOpcode.TREFSTORE}:
            return None
        if ins.registers:
            r0 = ins.registers[0]
            def_counts[r0] = def_counts.get(r0, 0) + 1
            defs[r0] = ins
            written.add(r0)

    # Identify acc = TADD(acc, prod) (not iv_reg)
    acc_ins: AssemblyInstruction | None = None
    iv_ins: AssemblyInstruction | None = None
    for ins in insns:
        if ins.opcode is AssemblyOpcode.TADD and len(ins.registers) == 3:
            dst, lhs, rhs = ins.registers
            if dst == iv_reg:
                if iv_ins is not None:
                    return None
                iv_ins = ins
            elif dst == lhs or dst == rhs:
                if acc_ins is not None:
                    return None
                acc_ins = ins

    if acc_ins is None or iv_ins is None:
        return None
    acc_reg = acc_ins.registers[0]
    if acc_reg == iv_reg or function.type_of(acc_reg) is not AssemblyType.I64:
        return None
    if acc_reg in emitter._initialization_tracking_registers or iv_reg in emitter._initialization_tracking_registers:
        return None

    prod_reg = acc_ins.registers[2] if acc_ins.registers[1] == acc_reg else acc_ins.registers[1]
    if def_counts.get(prod_reg) != 1:
        return None
    mul_ins = defs.get(prod_reg)
    if mul_ins is None or mul_ins.opcode is not AssemblyOpcode.TMUL or len(mul_ins.registers) != 3:
        return None

    op_a, op_b = mul_ins.registers[1], mul_ins.registers[2]
    src_a, ty_a = _unwrap_tcvt_to_i64(op_a, defs, function)
    src_b, ty_b = _unwrap_tcvt_to_i64(op_b, defs, function)
    load_a = defs.get(src_a)
    load_b = defs.get(src_b)
    if (
        load_a is None
        or load_b is None
        or load_a.opcode is not AssemblyOpcode.TSLOAD
        or load_b.opcode is not AssemblyOpcode.TSLOAD
    ):
        return None

    # Ensure no other side-effecting or external-live defs exist in body
    allowed_insns: set[int] = {id(acc_ins), id(iv_ins), id(mul_ins), id(load_a), id(load_b)}
    for r in (op_a, op_b):
        if r in defs and defs[r].opcode is AssemblyOpcode.TCVT:
            allowed_insns.add(id(defs[r]))
    for ld in (load_a, load_b):
        idx_r = ld.registers[3]
        if idx_r != iv_reg and idx_r in defs and defs[idx_r].opcode is AssemblyOpcode.TADD:
            allowed_insns.add(id(defs[idx_r]))
    for ins in insns:
        if id(ins) in allowed_insns:
            continue
        if ins.opcode is AssemblyOpcode.TCONST and ins.registers and ins.registers[0] in iv_ins.registers[1:]:
            continue
        return None

    # Classify which load is affine (w[base+j]) and which is direct (x[j])
    ok_a, base_a = _match_affine_idx(load_a.registers[3], iv_reg, defs, written, function)
    ok_b, base_b = _match_affine_idx(load_b.registers[3], iv_reg, defs, written, function)
    if not (ok_a and ok_b):
        return None
    if base_a is not None and base_b is not None:
        return None

    # Put affine load (or trit load) as w, direct load (or tryte load) as x
    if base_b is not None or (base_a is None and load_b.reference_target is AssemblyType.TRIT and load_a.reference_target is AssemblyType.TRYTE):
        w_load, w_base = load_b, base_b
        x_load = load_a
    else:
        w_load, w_base = load_a, base_a
        x_load = load_b

    w_ref, w_len = w_load.registers[1], w_load.registers[2]
    x_ref, x_len = x_load.registers[1], x_load.registers[2]
    if any(r in written or r in emitter._initialization_tracking_registers for r in (w_ref, w_len, x_ref, x_len)):
        return None
    if w_base is not None and w_base in emitter._initialization_tracking_registers:
        return None

    wt = w_load.reference_target
    xt = x_load.reference_target
    if wt is AssemblyType.I64 and xt is AssemblyType.I64:
        kind = "i64_mul"
    elif wt is AssemblyType.TRIT and xt is AssemblyType.TRYTE:
        kind = "trit_tryte_mul"
    else:
        return None

    # Only trigger when bounds are already proven by HP-03 (or we check them safely at entry)
    return DotKernelSpec(
        kind=kind,
        iv_reg=iv_reg,
        bound_reg=bound_reg,
        acc_reg=acc_reg,
        w_ref_reg=w_ref,
        w_len_reg=w_len,
        w_base_reg=w_base,
        x_ref_reg=x_ref,
        x_len_reg=x_len,
        w_bounds_proven=bool(w_load.bounds_proven),
        x_bounds_proven=bool(x_load.bounds_proven),
    )


def match_hoisted_ternary_match_loop(
    emitter,
    function: AssemblyFunction,
    cmp_ins: AssemblyInstruction,
    body_lbl: str,
    topo: list[str],
    latch_blk: AssemblyBlock,
    block_by_label: dict[str, AssemblyBlock],
) -> DotKernelSpec | None:
    """Match a 5-block hoisted loop performing 3-way balanced-ternary match w[base+j] <=> 0."""
    if cmp_ins.opcode is not AssemblyOpcode.TREL or cmp_ins.immediate != 2 or len(cmp_ins.registers) != 3:
        return None
    iv_reg, bound_reg = cmp_ins.registers[1], cmp_ins.registers[2]
    if function.type_of(iv_reg) is not AssemblyType.I64 or function.type_of(bound_reg) is not AssemblyType.I64:
        return None
    if len(topo) != 5:
        return None

    body_blk = block_by_label[body_lbl]
    if not body_blk.instructions or body_blk.instructions[-1].opcode is not AssemblyOpcode.TBR3:
        return None
    br3 = body_blk.instructions[-1]
    neg_lbl, zero_lbl, pos_lbl = br3.labels
    if len({neg_lbl, zero_lbl, pos_lbl, body_lbl, latch_blk.label}) != 5:
        return None
    if set(topo) != {body_lbl, neg_lbl, zero_lbl, pos_lbl, latch_blk.label}:
        return None

    neg_blk = block_by_label[neg_lbl]
    zero_blk = block_by_label[zero_lbl]
    pos_blk = block_by_label[pos_lbl]
    for arm in (neg_blk, zero_blk, pos_blk):
        if not arm.instructions or arm.instructions[-1].opcode is not AssemblyOpcode.TJMP or arm.instructions[-1].labels[0] != latch_blk.label:
            return None

    # Neutral arm must be a no-op (empty or TMOV acc, acc)
    zero_body = zero_blk.instructions[:-1]
    if len(zero_body) > 1:
        return None
    if len(zero_body) == 1 and not (
        zero_body[0].opcode is AssemblyOpcode.TMOV
        and len(zero_body[0].registers) == 2
        and zero_body[0].registers[0] == zero_body[0].registers[1]
    ):
        return None

    # Latch block must only increment iv_reg by 1
    latch_body = latch_blk.instructions[:-1]
    if not latch_body or len(latch_body) > 2:
        return None
    iv_inc = latch_body[-1]
    if iv_inc.opcode is not AssemblyOpcode.TADD or iv_inc.registers[0] != iv_reg:
        return None

    # Collect all written regs in loop
    written: set[int] = set()
    for lbl in topo:
        for ins in block_by_label[lbl].instructions[:-1]:
            if ins.opcode in {AssemblyOpcode.TCALL, AssemblyOpcode.TSTORE, AssemblyOpcode.TSSTORE, AssemblyOpcode.TREFSTORE}:
                return None
            if ins.registers:
                written.add(ins.registers[0])

    # Inspect body block: optional TADD(base+j), TSLOAD w, TCONST 0, TCMP(w, 0)
    body_insns = body_blk.instructions[:-1]
    body_defs = {ins.registers[0]: ins for ins in body_insns if ins.registers}
    cmp_reg = br3.registers[0]
    tcmp = body_defs.get(cmp_reg)
    if tcmp is None or tcmp.opcode is not AssemblyOpcode.TCMP or len(tcmp.registers) != 3:
        return None
    w_cmp_l, w_cmp_r = tcmp.registers[1], tcmp.registers[2]
    zero_c_ins = body_defs.get(w_cmp_r)
    if zero_c_ins is None or zero_c_ins.opcode is not AssemblyOpcode.TCONST or zero_c_ins.immediate != 0:
        return None
    w_load = body_defs.get(w_cmp_l)
    if w_load is None or w_load.opcode is not AssemblyOpcode.TSLOAD:
        return None
    ok_w, w_base = _match_affine_idx(w_load.registers[3], iv_reg, body_defs, written, function)
    if not ok_w:
        return None
    allowed_body = {id(tcmp), id(zero_c_ins), id(w_load)}
    if w_load.registers[3] != iv_reg and w_load.registers[3] in body_defs:
        allowed_body.add(id(body_defs[w_load.registers[3]]))
    if any(id(ins) not in allowed_body for ins in body_insns):
        return None

    # Inspect neg arm (TSLOAD x[j], optional TCVT, TNDIFF acc, acc, x) and pos arm (TADD acc, acc, x)
    def _parse_arm(blk: AssemblyBlock, expected_op: AssemblyOpcode):
        arm_insns = blk.instructions[:-1]
        if len(arm_insns) not in (2, 3):
            return None
        upd = arm_insns[-1]
        if upd.opcode is not expected_op or len(upd.registers) != 3 or upd.registers[0] != upd.registers[1]:
            return None
        acc_r = upd.registers[0]
        val_r = upd.registers[2]
        arm_defs = {ins.registers[0]: ins for ins in arm_insns[:-1] if ins.registers}
        src_r, _ = _unwrap_tcvt_to_i64(val_r, arm_defs, function)
        x_ld = arm_defs.get(src_r)
        if x_ld is None or x_ld.opcode is not AssemblyOpcode.TSLOAD or x_ld.registers[3] != iv_reg:
            return None
        return acc_r, x_ld

    neg_parsed = _parse_arm(neg_blk, AssemblyOpcode.TNDIFF)
    pos_parsed = _parse_arm(pos_blk, AssemblyOpcode.TADD)
    if neg_parsed is None or pos_parsed is None:
        return None
    acc_neg, x_ld_neg = neg_parsed
    acc_pos, x_ld_pos = pos_parsed
    if acc_neg != acc_pos or acc_neg == iv_reg or function.type_of(acc_neg) is not AssemblyType.I64:
        return None
    if (
        x_ld_neg.registers[1] != x_ld_pos.registers[1]
        or x_ld_neg.registers[2] != x_ld_pos.registers[2]
        or x_ld_neg.reference_target is not x_ld_pos.reference_target
    ):
        return None

    w_ref, w_len = w_load.registers[1], w_load.registers[2]
    x_ref, x_len = x_ld_neg.registers[1], x_ld_neg.registers[2]
    if any(r in written or r in emitter._initialization_tracking_registers for r in (w_ref, w_len, x_ref, x_len)):
        return None
    if acc_neg in emitter._initialization_tracking_registers or iv_reg in emitter._initialization_tracking_registers:
        return None
    if w_base is not None and w_base in emitter._initialization_tracking_registers:
        return None

    wt = w_load.reference_target
    xt = x_ld_neg.reference_target
    if wt is AssemblyType.I64 and xt is AssemblyType.I64:
        kind = "i64_match"
    elif wt is AssemblyType.TRIT and xt is AssemblyType.TRYTE:
        kind = "trit_tryte_match"
    else:
        return None

    return DotKernelSpec(
        kind=kind,
        iv_reg=iv_reg,
        bound_reg=bound_reg,
        acc_reg=acc_neg,
        w_ref_reg=w_ref,
        w_len_reg=w_len,
        w_base_reg=w_base,
        x_ref_reg=x_ref,
        x_len_reg=x_len,
        w_bounds_proven=bool(w_load.bounds_proven),
        x_bounds_proven=bool(x_ld_neg.bounds_proven and x_ld_pos.bounds_proven),
    )


def match_bitnet2b_nested_loop(
    emitter,
    function: AssemblyFunction,
    header_blk: AssemblyBlock,
    block_by_label: dict[str, AssemblyBlock],
    by_block: dict[str, list],
) -> Bitnet2bKernelSpec | None:
    """Match 2-bit packed BitNet nested loop:
    while k < words_per_row:
        word = w_packed[wbase + k]
        xbase = k * 32
        b = 0
        while b < 32:
            code = i64_and(word, 3) - 1
            acc += code * to_i64(x[xbase + b])
            word = i64_shr(word, 2)
            b += 1
        k += 1
    """
    if (
        not emitter._compact_codegen
        or not emitter._budget_register_enabled
        or not emitter._physical_residence_active
        or emitter.current_plan is None
        or emitter.recoverable_error_handler is not None
    ):
        return None
    if len(header_blk.instructions) != 2:
        return None
    cmp_ins, br_ins = header_blk.instructions
    if (
        cmp_ins.opcode is not AssemblyOpcode.TREL
        or cmp_ins.immediate != 2
        or len(cmp_ins.registers) != 3
        or br_ins.opcode is not AssemblyOpcode.TBR3
        or br_ins.registers[0] != cmp_ins.registers[0]
        or len(br_ins.labels) != 3
        or br_ins.labels[1] == br_ins.labels[0]
    ):
        return None

    k_reg, bound_reg = cmp_ins.registers[1], cmp_ins.registers[2]
    if function.type_of(k_reg) is not AssemblyType.I64 or function.type_of(bound_reg) is not AssemblyType.I64:
        return None
    if k_reg in emitter._initialization_tracking_registers or bound_reg in emitter._initialization_tracking_registers:
        return None

    outer_body_lbl = br_ins.labels[0]
    outer_exit_lbl = br_ins.labels[1]
    outer_body = block_by_label.get(outer_body_lbl)
    if outer_body is None or not outer_body.instructions or outer_body.instructions[-1].opcode is not AssemblyOpcode.TJMP:
        return None
    inner_hdr_lbl = outer_body.instructions[-1].labels[0]
    inner_hdr = block_by_label.get(inner_hdr_lbl)
    if inner_hdr is None or len(inner_hdr.instructions) != 3:
        return None

    # inner_hdr: TCONST c32=32; TREL rel, b, c32, 2; TBR3 rel, inner_body, inner_exit0, inner_exit1
    ic0, ic1, ic2 = inner_hdr.instructions
    if (
        ic0.opcode is not AssemblyOpcode.TCONST
        or ic0.immediate != 32
        or ic1.opcode is not AssemblyOpcode.TREL
        or ic1.immediate != 2
        or len(ic1.registers) != 3
        or ic1.registers[2] != ic0.registers[0]
        or ic2.opcode is not AssemblyOpcode.TBR3
        or ic2.registers[0] != ic1.registers[0]
    ):
        return None
    b_reg = ic1.registers[1]
    inner_body = block_by_label.get(ic2.labels[0])
    inner_exit0 = block_by_label.get(ic2.labels[1])
    inner_exit1 = block_by_label.get(ic2.labels[2])
    if inner_body is None or inner_exit0 is None or inner_exit1 is None:
        return None
    if (
        len(inner_exit0.instructions) != 1
        or inner_exit0.instructions[0].opcode is not AssemblyOpcode.TJMP
        or len(inner_exit1.instructions) != 1
        or inner_exit1.instructions[0].opcode is not AssemblyOpcode.TJMP
        or inner_exit0.instructions[0].labels[0] != inner_exit1.instructions[0].labels[0]
    ):
        return None
    outer_latch = block_by_label.get(inner_exit0.instructions[0].labels[0])
    if outer_latch is None or not outer_latch.instructions:
        return None
    if outer_latch.instructions[-1].opcode is not AssemblyOpcode.TJMP or outer_latch.instructions[-1].labels[0] != header_blk.label:
        return None

    # Verify outer_latch only does k = k + 1
    ol_body = outer_latch.instructions[:-1]
    if len(ol_body) != 2:
        return None
    if (
        ol_body[0].opcode is not AssemblyOpcode.TCONST
        or ol_body[0].immediate != 1
        or ol_body[1].opcode is not AssemblyOpcode.TADD
        or ol_body[1].registers != (k_reg, k_reg, ol_body[0].registers[0])
    ):
        return None

    # Inspect outer_body: word = w[wbase+k], xbase = k*32, b = 0
    ob_insns = outer_body.instructions[:-1]
    ob_defs = {ins.registers[0]: ins for ins in ob_insns if ins.registers}
    w_loads = [ins for ins in ob_insns if ins.opcode is AssemblyOpcode.TSLOAD]
    if len(w_loads) != 1:
        return None
    w_load = w_loads[0]
    if w_load.reference_target is not AssemblyType.I64:
        return None
    word_reg, w_ref, w_len, w_idx = w_load.registers
    written_all: set[int] = set()
    for blk in (outer_body, inner_hdr, inner_body, outer_latch):
        for ins in blk.instructions[:-1]:
            if ins.registers:
                written_all.add(ins.registers[0])
    ok_w, w_base = _match_affine_idx(w_idx, k_reg, ob_defs, written_all, function)
    if not ok_w:
        return None

    # Find xbase = TMUL(k, 32) and b = TCONST(0)
    xbase_mul = next((ins for ins in ob_insns if ins.opcode is AssemblyOpcode.TMUL and len(ins.registers) == 3), None)
    b_init = next((ins for ins in ob_insns if ins.opcode is AssemblyOpcode.TCONST and ins.registers == (b_reg,) and ins.immediate == 0), None)
    if xbase_mul is None or b_init is None:
        return None
    xbase_reg, ml, mr = xbase_mul.registers
    c32_ob = ob_defs.get(mr) if ml == k_reg else (ob_defs.get(ml) if mr == k_reg else None)
    if c32_ob is None or c32_ob.opcode is not AssemblyOpcode.TCONST or c32_ob.immediate != 32:
        return None

    # Inspect inner_body:
    # c3 = 3; and_r = i64_and(word, c3); c1 = 1; code = and_r - c1
    # x_idx = xbase + b; xv = TSLOAD(x_ref, x_len, x_idx) [tryte]; x64 = TCVT(xv)
    # prod = code * x64; acc = acc + prod
    # c2 = 2; shr_r = i64_shr(word, c2); word = TMOV(shr_r)
    # c1b = 1; b = b + c1b; TJMP inner_hdr
    if not inner_body.instructions or inner_body.instructions[-1].opcode is not AssemblyOpcode.TJMP or inner_body.instructions[-1].labels[0] != inner_hdr_lbl:
        return None
    ib_insns = inner_body.instructions[:-1]
    if len(ib_insns) < 12 or len(ib_insns) > 16:
        return None
    ib_defs = {ins.registers[0]: ins for ins in ib_insns if ins.registers}

    and_call = next((ins for ins in ib_insns if ins.opcode is AssemblyOpcode.TCALL and ins.callee == "i64_and"), None)
    shr_call = next((ins for ins in ib_insns if ins.opcode is AssemblyOpcode.TCALL and ins.callee == "i64_shr"), None)
    if and_call is None or shr_call is None:
        return None
    if len(and_call.registers) != 3 or and_call.registers[1] != word_reg:
        return None
    c3 = ib_defs.get(and_call.registers[2])
    if c3 is None or c3.opcode is not AssemblyOpcode.TCONST or c3.immediate != 3:
        return None
    if len(shr_call.registers) != 3 or shr_call.registers[1] != word_reg:
        return None
    c2 = ib_defs.get(shr_call.registers[2])
    if c2 is None or c2.opcode is not AssemblyOpcode.TCONST or c2.immediate != 2:
        return None
    # word updated from shr_call
    word_mov = next((ins for ins in ib_insns if ins.opcode is AssemblyOpcode.TMOV and ins.registers == (word_reg, shr_call.registers[0])), None)
    if word_mov is None and shr_call.registers[0] != word_reg:
        return None

    # code = TNDIFF(and_r, 1)
    code_sub = next((ins for ins in ib_insns if ins.opcode is AssemblyOpcode.TNDIFF and len(ins.registers) == 3 and ins.registers[1] == and_call.registers[0]), None)
    if code_sub is None:
        return None
    c1_sub = ib_defs.get(code_sub.registers[2])
    if c1_sub is None or c1_sub.opcode is not AssemblyOpcode.TCONST or c1_sub.immediate != 1:
        return None
    code_reg = code_sub.registers[0]

    # x load: TSLOAD(x_ref, x_len, xbase + b) [TRYTE] -> TCVT -> I64
    x_loads = [ins for ins in ib_insns if ins.opcode is AssemblyOpcode.TSLOAD]
    if len(x_loads) != 1 or x_loads[0].reference_target is not AssemblyType.TRYTE:
        return None
    x_load = x_loads[0]
    x_val_reg, x_ref, x_len, x_idx = x_load.registers
    x_idx_ins = ib_defs.get(x_idx)
    if x_idx_ins is None or x_idx_ins.opcode is not AssemblyOpcode.TADD or set(x_idx_ins.registers[1:]) != {xbase_reg, b_reg}:
        return None
    x_cvt = next((ins for ins in ib_insns if ins.opcode is AssemblyOpcode.TCVT and ins.registers[1] == x_val_reg and function.type_of(ins.registers[0]) is AssemblyType.I64), None)
    if x_cvt is None:
        return None

    # prod = TMUL(code, x64) and acc = TADD(acc, prod)
    prod_mul = next((ins for ins in ib_insns if ins.opcode is AssemblyOpcode.TMUL and set(ins.registers[1:]) == {code_reg, x_cvt.registers[0]}), None)
    if prod_mul is None:
        return None
    prod_reg = prod_mul.registers[0]
    acc_add = next((ins for ins in ib_insns if ins.opcode is AssemblyOpcode.TADD and ins.registers[0] != b_reg and prod_reg in ins.registers[1:]), None)
    if acc_add is None or acc_add.registers[0] not in acc_add.registers[1:]:
        return None
    acc_reg = acc_add.registers[0]
    if function.type_of(acc_reg) is not AssemblyType.I64 or acc_reg in emitter._initialization_tracking_registers:
        return None

    # b = b + 1
    b_add = next((ins for ins in ib_insns if ins.opcode is AssemblyOpcode.TADD and ins.registers[0] == b_reg and b_reg in ins.registers[1:]), None)
    if b_add is None:
        return None
    b_step_reg = b_add.registers[2] if b_add.registers[1] == b_reg else b_add.registers[1]
    c1_b = ib_defs.get(b_step_reg)
    if c1_b is None or c1_b.opcode is not AssemblyOpcode.TCONST or c1_b.immediate != 1:
        return None

    if any(r in written_all or r in emitter._initialization_tracking_registers for r in (w_ref, w_len, x_ref, x_len)):
        return None
    if w_base is not None and w_base in emitter._initialization_tracking_registers:
        return None

    # Exact logical instruction weight per outer iteration
    def _blk_w(blk: AssemblyBlock) -> int:
        segs = by_block.get(blk.label)
        return sum(s.logical_weight for s in segs) if segs else len(blk.instructions)

    w_cond = _blk_w(header_blk)
    w_word = (
        w_cond
        + _blk_w(outer_body)
        + 32 * (_blk_w(inner_hdr) + _blk_w(inner_body))
        + _blk_w(inner_hdr)
        + _blk_w(inner_exit0)
        + _blk_w(outer_latch)
    )
    return Bitnet2bKernelSpec(
        k_reg=k_reg,
        bound_reg=bound_reg,
        acc_reg=acc_reg,
        w_ref_reg=w_ref,
        w_len_reg=w_len,
        w_base_reg=w_base,
        x_ref_reg=x_ref,
        x_len_reg=x_len,
        w_bounds_proven=bool(w_load.bounds_proven),
        exit_label=outer_exit_lbl,
        word_budget_weight=w_word,
        cond_budget_weight=w_cond,
    )


def _emit_push_gprs() -> list[str]:
    return [f"    push {r}" for r in _SAVED_GPRS]


def _emit_pop_gprs() -> list[str]:
    return [f"    pop {r}" for r in reversed(_SAVED_GPRS)]


def _emit_load_common_inputs(
    emitter,
    layout: FrameLayout,
    spec: DotKernelSpec,
    elem_w_shift: int,
    elem_x_shift: int,
    *,
    xmm_save_bytes: int,
    fail_lbl: str,
) -> list[str]:
    """Load canonical registers inside pushed frame:
      rdi = &w[(w_base + iv)], rsi = &x[iv], rcx = bound - iv, rax = acc
      Verifies iv >= 0 and (if not proven) bounds on w and x; jumps to fail_lbl on any check failure.
    """
    op_iv = _reg_location_operand(emitter, layout, spec.iv_reg, xmm_save_bytes=xmm_save_bytes)
    op_bnd = _reg_location_operand(emitter, layout, spec.bound_reg, xmm_save_bytes=xmm_save_bytes)
    op_acc = _reg_location_operand(emitter, layout, spec.acc_reg, xmm_save_bytes=xmm_save_bytes)
    op_wref = _reg_location_operand(emitter, layout, spec.w_ref_reg, xmm_save_bytes=xmm_save_bytes)
    op_wlen = _reg_location_operand(emitter, layout, spec.w_len_reg, xmm_save_bytes=xmm_save_bytes)
    op_xref = _reg_location_operand(emitter, layout, spec.x_ref_reg, xmm_save_bytes=xmm_save_bytes)
    op_xlen = _reg_location_operand(emitter, layout, spec.x_len_reg, xmm_save_bytes=xmm_save_bytes)

    lines: list[str] = [
        f"    mov rdx, {op_iv}",          # rdx = iv
        "    test rdx, rdx",
        f"    js {fail_lbl}",             # require iv >= 0
        f"    mov rcx, {op_bnd}",         # rcx = bound
        "    cmp rcx, rdx",
        f"    jle {fail_lbl}",            # require bound > iv
    ]
    if not spec.x_bounds_proven:
        lines.extend((
            f"    mov r10, {op_xlen}",
            "    cmp rcx, r10",
            f"    jg {fail_lbl}",
        ))
    if spec.w_base_reg is not None:
        op_base = _reg_location_operand(emitter, layout, spec.w_base_reg, xmm_save_bytes=xmm_save_bytes)
        lines.append(f"    mov r8, {op_base}")  # r8 = base
        if not spec.w_bounds_proven:
            lines.extend((
                "    test r8, r8",
                f"    js {fail_lbl}",
                f"    mov r10, {op_wlen}",
                "    cmp r8, r10",
                f"    jg {fail_lbl}",
                "    sub r10, r8",        # r10 = w_len - base (overflow-free)
                "    cmp rcx, r10",
                f"    jg {fail_lbl}",
            ))
        lines.extend((
            "    add r8, rdx",            # r8 = base + iv
            f"    jo {fail_lbl}",
        ))
    else:
        if not spec.w_bounds_proven:
            lines.extend((
                f"    mov r10, {op_wlen}",
                "    cmp rcx, r10",
                f"    jg {fail_lbl}",
            ))
        lines.append("    mov r8, rdx")   # r8 = iv

    lines.extend((
        "    sub rcx, rdx",               # rcx = n = bound - iv (> 0)
        f"    jo {fail_lbl}",
        f"    mov rdi, {op_wref}",
        *(
            [f"    shl r8, {elem_w_shift}"] if elem_w_shift > 0 else []
        ),
        "    add rdi, r8",                # rdi = &w[base + iv]
        f"    mov rsi, {op_xref}",
        *(
            [f"    shl rdx, {elem_x_shift}"] if elem_x_shift > 0 else []
        ),
        "    add rsi, rdx",               # rsi = &x[iv]
        f"    mov rax, {op_acc}",         # rax = acc
    ))
    return lines


def emit_dot_kernel(
    emitter,
    layout: FrameLayout,
    spec: DotKernelSpec,
    *,
    exit_mangled: str,
    scalar_fallback_mangled: str,
    slow_budget_mangled: str,
) -> list[str]:
    """Emit accelerated kernel after trip-budget deduction (r11 holds deducted budget)."""
    seq = getattr(emitter, "_ternary_simd_seq", 0)
    emitter._ternary_simd_seq = seq + 1
    p = f".L__s3_tsimd_{seq}"

    is_avx2 = spec.kind in {"trit_tryte_mul", "trit_tryte_match"}
    live_xmms = _live_xmms_to_preserve(emitter, 7) if is_avx2 else []
    xmm_bytes = 16 * len(live_xmms)

    lbl_guard_fail = f"{p}_gfail"
    lbl_ovf = f"{p}_ovf"
    lbl_done = f"{p}_done"

    lines: list[str] = []
    lines.extend(_emit_push_gprs())
    if xmm_bytes > 0:
        lines.append(f"    sub rsp, {xmm_bytes}")
        for idx, xr in enumerate(live_xmms):
            off = idx * 16
            lines.append(f"    vmovdqu xmmword ptr [rsp + {off}], {xr}" if off else f"    vmovdqu xmmword ptr [rsp], {xr}")
    if is_avx2:
        lines.extend(_emit_avx2_cached_check(emitter, p, lbl_guard_fail))

    elem_w_shift = 3 if spec.kind.startswith("i64_") else 0
    elem_x_shift = 3 if spec.kind.startswith("i64_") else 1
    lines.extend(
        _emit_load_common_inputs(
            emitter,
            layout,
            spec,
            elem_w_shift,
            elem_x_shift,
            xmm_save_bytes=xmm_bytes,
            fail_lbl=lbl_guard_fail,
        )
    )

    if spec.kind == "i64_mul":
        lbl_l4 = f"{p}_l4"
        lbl_tail = f"{p}_tail"
        lbl_t1 = f"{p}_t1"
        lines.extend((
            "    cmp rcx, 4",
            f"    jb {lbl_tail}",
            "    .p2align 5, 0x90",
            f"{lbl_l4}:",
            "    mov r8, qword ptr [rdi]",
            "    imul r8, qword ptr [rsi]",
            f"    jo {lbl_ovf}",
            "    mov r9, qword ptr [rdi + 8]",
            "    imul r9, qword ptr [rsi + 8]",
            f"    jo {lbl_ovf}",
            "    mov r10, qword ptr [rdi + 16]",
            "    imul r10, qword ptr [rsi + 16]",
            f"    jo {lbl_ovf}",
            "    mov r11, qword ptr [rdi + 24]",
            "    imul r11, qword ptr [rsi + 24]",
            f"    jo {lbl_ovf}",
            "    add rax, r8",
            f"    jo {lbl_ovf}",
            "    add rax, r9",
            f"    jo {lbl_ovf}",
            "    add rax, r10",
            f"    jo {lbl_ovf}",
            "    add rax, r11",
            f"    jo {lbl_ovf}",
            "    add rdi, 32",
            "    add rsi, 32",
            "    sub rcx, 4",
            "    cmp rcx, 4",
            f"    jae {lbl_l4}",
            f"{lbl_tail}:",
            "    test rcx, rcx",
            f"    jz {lbl_done}",
            f"{lbl_t1}:",
            "    mov r8, qword ptr [rdi]",
            "    imul r8, qword ptr [rsi]",
            f"    jo {lbl_ovf}",
            "    add rax, r8",
            f"    jo {lbl_ovf}",
            "    add rdi, 8",
            "    add rsi, 8",
            "    dec rcx",
            f"    jnz {lbl_t1}",
            f"    jmp {lbl_done}",
        ))
    elif spec.kind == "i64_match":
        lbl_l4 = f"{p}_ml4"
        lbl_tail = f"{p}_mtail"
        lbl_t1 = f"{p}_mt1"

        def _branchless_delta(off: int, dst64: str, dst32: str) -> list[str]:
            w_mem = f"qword ptr [rdi + {off}]" if off else "qword ptr [rdi]"
            x_mem = f"qword ptr [rsi + {off}]" if off else "qword ptr [rsi]"
            return [
                f"    mov rdx, {x_mem}",
                "    mov r9, rdx",
                "    neg r9",
                f"    jo {lbl_ovf}",
                f"    xor {dst32}, {dst32}",
                f"    cmp {w_mem}, 0",
                f"    cmovg {dst64}, rdx",
                f"    cmovl {dst64}, r9",
            ]

        lines.extend((
            "    cmp rcx, 4",
            f"    jb {lbl_tail}",
            "    .p2align 5, 0x90",
            f"{lbl_l4}:",
            *_branchless_delta(0, "r8", "r8d"),
            *_branchless_delta(8, "r10", "r10d"),
            *_branchless_delta(16, "r11", "r11d"),
            *_branchless_delta(24, "rbx", "ebx"),
            "    add rax, r8",
            f"    jo {lbl_ovf}",
            "    add rax, r10",
            f"    jo {lbl_ovf}",
            "    add rax, r11",
            f"    jo {lbl_ovf}",
            "    add rax, rbx",
            f"    jo {lbl_ovf}",
            "    add rdi, 32",
            "    add rsi, 32",
            "    sub rcx, 4",
            "    cmp rcx, 4",
            f"    jae {lbl_l4}",
            f"{lbl_tail}:",
            "    test rcx, rcx",
            f"    jz {lbl_done}",
            f"{lbl_t1}:",
            *_branchless_delta(0, "r10", "r10d"),
            "    add rax, r10",
            f"    jo {lbl_ovf}",
            "    add rdi, 8",
            "    add rsi, 8",
            "    dec rcx",
            f"    jnz {lbl_t1}",
            f"    jmp {lbl_done}",
        ))
    else:
        # trit (1B int8) x tryte (2B int16) -> i64 via AVX2 VPMADDWD (32 elements/iter!)
        is_match = spec.kind == "trit_tryte_match"
        if is_match:
            emitter._ternary_simd_rodata_flags.add("trit_clamp")
        lbl_chunk = f"{p}_chunk"
        lbl_v32 = f"{p}_v32"
        lbl_rem16 = f"{p}_rem16"
        lbl_tail = f"{p}_ttail"
        lbl_t1 = f"{p}_tt1"

        # Overflow proof guards: n <= 2^30 and |acc| <= 2^60 -> guaranteed overflow-free i64!
        lines.extend((
            "    mov r10, 1073741824",    # 2^30
            "    cmp rcx, r10",
            f"    ja {lbl_guard_fail}",
            "    mov r10, rax",
            "    sar r10, 60",
            "    inc r10",
            "    cmp r10, 1",
            f"    ja {lbl_guard_fail}",
            "    vpxor ymm7, ymm7, ymm7", # 4 x i64 total accumulator
        ))
        if is_match:
            lines.extend((
                "    vmovdqa ymm6, ymmword ptr [rip + __s3_tsimd_neg1_i16]",
                "    vmovdqa ymm5, ymmword ptr [rip + __s3_tsimd_pos1_i16]",
            ))

        # Outer chunk loop: up to 64 * 32 = 2048 elements per i32 flush -> impossible to overflow i32
        lines.extend((
            "    mov r9, rcx",
            "    shr r9, 5",              # r9 = number of 32-element blocks
            "    test r9, r9",
            f"    jz {lbl_rem16}",
            f"{lbl_chunk}:",
            "    mov r8, r9",
            "    cmp r8, 64",
            "    mov r10d, 64",
            "    cmova r8, r10",
            "    sub r9, r8",
            "    vpxor ymm0, ymm0, ymm0",
            "    vpxor ymm1, ymm1, ymm1",
            "    .p2align 5, 0x90",
            f"{lbl_v32}:",
            "    vpmovsxbw ymm2, xmmword ptr [rdi]",
            "    vpmovsxbw ymm3, xmmword ptr [rdi + 16]",
            *(
                (
                    "    vpmaxsw ymm2, ymm2, ymm6",
                    "    vpminsw ymm2, ymm2, ymm5",
                    "    vpmaxsw ymm3, ymm3, ymm6",
                    "    vpminsw ymm3, ymm3, ymm5",
                )
                if is_match
                else ()
            ),
            "    vpmaddwd ymm2, ymm2, ymmword ptr [rsi]",
            "    vpmaddwd ymm3, ymm3, ymmword ptr [rsi + 32]",
            "    vpaddd ymm0, ymm0, ymm2",
            "    vpaddd ymm1, ymm1, ymm3",
            "    add rdi, 32",
            "    add rsi, 64",
            "    dec r8",
            f"    jnz {lbl_v32}",
            # Widen ymm0 & ymm1 (8 x i32 each) -> ymm7 (4 x i64)
            "    vpmovsxdq ymm2, xmm0",
            "    vextracti128 xmm3, ymm0, 1",
            "    vpmovsxdq ymm3, xmm3",
            "    vpaddq ymm7, ymm7, ymm2",
            "    vpaddq ymm7, ymm7, ymm3",
            "    vpmovsxdq ymm2, xmm1",
            "    vextracti128 xmm3, ymm1, 1",
            "    vpmovsxdq ymm3, xmm3",
            "    vpaddq ymm7, ymm7, ymm2",
            "    vpaddq ymm7, ymm7, ymm3",
            "    test r9, r9",
            f"    jnz {lbl_chunk}",
            f"{lbl_rem16}:",
            "    and rcx, 31",
            "    cmp rcx, 16",
            f"    jb {lbl_tail}",
            "    vpmovsxbw ymm2, xmmword ptr [rdi]",
            *(
                (
                    "    vpmaxsw ymm2, ymm2, ymm6",
                    "    vpminsw ymm2, ymm2, ymm5",
                )
                if is_match
                else ()
            ),
            "    vpmaddwd ymm2, ymm2, ymmword ptr [rsi]",
            "    vpmovsxdq ymm3, xmm2",
            "    vextracti128 xmm2, ymm2, 1",
            "    vpmovsxdq ymm2, xmm2",
            "    vpaddq ymm7, ymm7, ymm3",
            "    vpaddq ymm7, ymm7, ymm2",
            "    add rdi, 16",
            "    add rsi, 32",
            "    sub rcx, 16",
            f"{lbl_tail}:",
            # Horizontal reduce ymm7 (4 x i64) into rax
            "    vextracti128 xmm2, ymm7, 1",
            "    vpaddq xmm7, xmm7, xmm2",
            "    vpshufd xmm2, xmm7, 0x4E",
            "    vpaddq xmm7, xmm7, xmm2",
            "    vmovq rdx, xmm7",
            "    add rax, rdx",
            "    vzeroupper",
            "    test rcx, rcx",
            f"    jz {lbl_done}",
            f"{lbl_t1}:",
            "    movsx r8, byte ptr [rdi]",
            "    movsx r9, word ptr [rsi]",
            *(
                (
                    "    mov r10, r9",
                    "    neg r10",
                    "    xor r11d, r11d",
                    "    test r8, r8",
                    "    cmovg r11, r9",
                    "    cmovl r11, r10",
                    "    add rax, r11",
                )
                if is_match
                else (
                    "    imul r8, r9",
                    "    add rax, r8",
                )
            ),
            "    inc rdi",
            "    add rsi, 2",
            "    dec rcx",
            f"    jnz {lbl_t1}",
            f"    jmp {lbl_done}",
        ))

    # Normal exit: commit updated acc and iv=bound into saved locations, restore regs, jump to exit
    lines.append(f"{lbl_done}:")
    op_bnd = _reg_location_operand(emitter, layout, spec.bound_reg, xmm_save_bytes=xmm_bytes)
    lines.append(f"    mov rdx, {op_bnd}")
    st_acc = _store_to_reg_location(emitter, layout, spec.acc_reg, "rax", xmm_save_bytes=xmm_bytes)
    if st_acc:
        lines.append(st_acc)
    st_iv = _store_to_reg_location(emitter, layout, spec.iv_reg, "rdx", xmm_save_bytes=xmm_bytes)
    if st_iv:
        lines.append(st_iv)
    if xmm_bytes > 0:
        for idx, xr in enumerate(live_xmms):
            off = idx * 16
            lines.append(f"    vmovdqu {xr}, xmmword ptr [rsp + {off}]" if off else f"    vmovdqu {xr}, xmmword ptr [rsp]")
        lines.append(f"    add rsp, {xmm_bytes}")
    lines.extend(_emit_pop_gprs())
    lines.append(f"    jmp {exit_mangled}")

    # Guard fail: restore untouched registers and fall through to scalar fast loop (budget already deducted)
    lines.append(f"{lbl_guard_fail}:")
    if xmm_bytes > 0:
        for idx, xr in enumerate(live_xmms):
            off = idx * 16
            lines.append(f"    vmovdqu {xr}, xmmword ptr [rsp + {off}]" if off else f"    vmovdqu {xr}, xmmword ptr [rsp]")
        lines.append(f"    add rsp, {xmm_bytes}")
    lines.extend(_emit_pop_gprs())
    lines.append(f"    jmp {scalar_fallback_mangled}")

    # Overflow fallback (for i64 kernels): restore r15 += saved_budget ([rsp+8]), restore all regs, jump to slow loop
    if not is_avx2:
        lines.append(f"{lbl_ovf}:")
        budget_off = 8 + xmm_bytes
        lines.append(f"    add r15, qword ptr [rsp + {budget_off}]")
        if xmm_bytes > 0:
            for idx, xr in enumerate(live_xmms):
                off = idx * 16
                lines.append(f"    vmovdqu {xr}, xmmword ptr [rsp + {off}]" if off else f"    vmovdqu {xr}, xmmword ptr [rsp]")
            lines.append(f"    add rsp, {xmm_bytes}")
        lines.extend(_emit_pop_gprs())
        lines.append(f"    jmp {slow_budget_mangled}")

    return lines


def emit_bitnet2b_kernel(
    emitter,
    layout: FrameLayout,
    spec: Bitnet2bKernelSpec,
    *,
    exit_mangled: str,
    scalar_header_mangled: str,
) -> list[str]:
    """Emit pre-header fast-path for 2-bit packed BitNet (32 trits/i64 word) via AVX2."""
    seq = getattr(emitter, "_ternary_simd_seq", 0)
    emitter._ternary_simd_seq = seq + 1
    p = f".L__s3_bn2b_{seq}"
    emitter._ternary_simd_rodata_flags.add("bitnet2b")

    live_xmms = _live_xmms_to_preserve(emitter, 8)
    xmm_bytes = 16 * len(live_xmms)

    lbl_gfail = f"{p}_gfail"
    lbl_chunk = f"{p}_chunk"
    lbl_w32 = f"{p}_w32"

    lines: list[str] = []
    lines.extend(_emit_push_gprs())
    if xmm_bytes > 0:
        lines.append(f"    sub rsp, {xmm_bytes}")
        for idx, xr in enumerate(live_xmms):
            off = idx * 16
            lines.append(f"    vmovdqu xmmword ptr [rsp + {off}], {xr}" if off else f"    vmovdqu xmmword ptr [rsp], {xr}")
    lines.extend(_emit_avx2_cached_check(emitter, p, lbl_gfail))

    op_k = _reg_location_operand(emitter, layout, spec.k_reg, xmm_save_bytes=xmm_bytes)
    op_bnd = _reg_location_operand(emitter, layout, spec.bound_reg, xmm_save_bytes=xmm_bytes)
    op_acc = _reg_location_operand(emitter, layout, spec.acc_reg, xmm_save_bytes=xmm_bytes)
    op_wref = _reg_location_operand(emitter, layout, spec.w_ref_reg, xmm_save_bytes=xmm_bytes)
    op_wlen = _reg_location_operand(emitter, layout, spec.w_len_reg, xmm_save_bytes=xmm_bytes)
    op_xref = _reg_location_operand(emitter, layout, spec.x_ref_reg, xmm_save_bytes=xmm_bytes)
    op_xlen = _reg_location_operand(emitter, layout, spec.x_len_reg, xmm_save_bytes=xmm_bytes)

    # Validate: 0 <= k < bound <= 2^25, bounds on w and x (32*bound <= x_len), |acc| <= 2^60, budget sufficient
    lines.extend((
        f"    mov rdx, {op_k}",           # rdx = k
        "    test rdx, rdx",
        f"    js {lbl_gfail}",
        f"    mov rcx, {op_bnd}",         # rcx = words_per_row
        "    cmp rcx, rdx",
        f"    jle {lbl_gfail}",
        "    cmp rcx, 33554432",          # 2^25 words = 2^30 trits (guaranteed overflow-free)
        f"    ja {lbl_gfail}",
        "    mov r10, rcx",
        "    shl r10, 5",                 # r10 = 32 * bound
        f"    cmp r10, {op_xlen}",
        f"    jg {lbl_gfail}",            # require 32 * bound <= x_len
    ))
    if spec.w_base_reg is not None:
        op_base = _reg_location_operand(emitter, layout, spec.w_base_reg, xmm_save_bytes=xmm_bytes)
        lines.append(f"    mov r8, {op_base}")
        if not spec.w_bounds_proven:
            lines.extend((
                "    test r8, r8",
                f"    js {lbl_gfail}",
                f"    mov r10, {op_wlen}",
                "    cmp r8, r10",
                f"    jg {lbl_gfail}",
                "    sub r10, r8",
                "    cmp rcx, r10",
                f"    jg {lbl_gfail}",
            ))
        lines.extend((
            "    add r8, rdx",
            f"    jo {lbl_gfail}",
        ))
    else:
        if not spec.w_bounds_proven:
            lines.extend((
                f"    cmp rcx, {op_wlen}",
                f"    jg {lbl_gfail}",
            ))
        lines.append("    mov r8, rdx")

    # Remaining words n = bound - k (> 0); check exact budget r15 >= n * word_budget_weight + cond_budget_weight
    lines.extend((
        "    mov r9, rcx",
        "    sub r9, rdx",                # r9 = n_words (> 0)
        f"    mov rax, {op_acc}",         # rax = acc
        "    mov r10, rax",
        "    sar r10, 60",
        "    inc r10",
        "    cmp r10, 1",
        f"    ja {lbl_gfail}",
        f"    imul r11, r9, {spec.word_budget_weight}",
        f"    jo {lbl_gfail}",
        f"    add r11, {spec.cond_budget_weight}",
        f"    jo {lbl_gfail}",
        "    cmp r15, r11",
        f"    jl {lbl_gfail}",
        "    sub r15, r11",               # exact budget reserved!
        # Compute pointers: rdi = &w_packed[wbase + k], rsi = &x[k * 32] (tryte = 2 bytes -> k * 64)
        f"    mov rdi, {op_wref}",
        "    shl r8, 3",
        "    add rdi, r8",
        f"    mov rsi, {op_xref}",
        "    shl rdx, 6",                 # k * 32 * 2 bytes
        "    add rsi, rdx",
        # Load constant unpack vectors
        "    vmovdqa xmm4, xmmword ptr [rip + __s3_bn2b_shuf]",
        "    vmovdqa ymm5, ymmword ptr [rip + __s3_bn2b_mult]",
        "    vmovdqa ymm6, ymmword ptr [rip + __s3_bn2b_mask3]",
        "    vmovdqa ymm8, ymmword ptr [rip + __s3_bn2b_ones]",
        "    vpxor ymm7, ymm7, ymm7",
        # Outer chunk loop: up to 64 words = 2048 trits per i32 -> i64 flush
        f"{lbl_chunk}:",
        "    mov r8, r9",
        "    cmp r8, 64",
        "    mov r10d, 64",
        "    cmova r8, r10",
        "    sub r9, r8",
        "    vpxor ymm0, ymm0, ymm0",
        "    vpxor ymm1, ymm1, ymm1",
        "    .p2align 5, 0x90",
        f"{lbl_w32}:",
        "    vmovd xmm2, dword ptr [rdi]",
        "    vpshufb xmm2, xmm2, xmm4",
        "    vpmovzxbw ymm2, xmm2",
        "    vpmullw ymm2, ymm2, ymm5",
        "    vpsrlw ymm2, ymm2, 6",
        "    vpand ymm2, ymm2, ymm6",
        "    vpsubw ymm2, ymm2, ymm8",
        "    vpmaddwd ymm2, ymm2, ymmword ptr [rsi]",
        "    vpaddd ymm0, ymm0, ymm2",
        "    vmovd xmm3, dword ptr [rdi + 4]",
        "    vpshufb xmm3, xmm3, xmm4",
        "    vpmovzxbw ymm3, xmm3",
        "    vpmullw ymm3, ymm3, ymm5",
        "    vpsrlw ymm3, ymm3, 6",
        "    vpand ymm3, ymm3, ymm6",
        "    vpsubw ymm3, ymm3, ymm8",
        "    vpmaddwd ymm3, ymm3, ymmword ptr [rsi + 32]",
        "    vpaddd ymm1, ymm1, ymm3",
        "    add rdi, 8",
        "    add rsi, 64",
        "    dec r8",
        f"    jnz {lbl_w32}",
        "    vpmovsxdq ymm2, xmm0",
        "    vextracti128 xmm3, ymm0, 1",
        "    vpmovsxdq ymm3, xmm3",
        "    vpaddq ymm7, ymm7, ymm2",
        "    vpaddq ymm7, ymm7, ymm3",
        "    vpmovsxdq ymm2, xmm1",
        "    vextracti128 xmm3, ymm1, 1",
        "    vpmovsxdq ymm3, xmm3",
        "    vpaddq ymm7, ymm7, ymm2",
        "    vpaddq ymm7, ymm7, ymm3",
        "    test r9, r9",
        f"    jnz {lbl_chunk}",
        # Horizontal reduce ymm7 (4 x i64) into rax
        "    vextracti128 xmm2, ymm7, 1",
        "    vpaddq xmm7, xmm7, xmm2",
        "    vpshufd xmm2, xmm7, 0x4E",
        "    vpaddq xmm7, xmm7, xmm2",
        "    vmovq rdx, xmm7",
        "    add rax, rdx",
        "    vzeroupper",
    ))

    # Commit acc and k = bound, restore regs, jump straight to outer loop exit
    st_acc = _store_to_reg_location(emitter, layout, spec.acc_reg, "rax", xmm_save_bytes=xmm_bytes)
    if st_acc:
        lines.append(st_acc)
    st_k = _store_to_reg_location(emitter, layout, spec.k_reg, "rcx", xmm_save_bytes=xmm_bytes)
    if st_k:
        lines.append(st_k)
    if xmm_bytes > 0:
        for idx, xr in enumerate(live_xmms):
            off = idx * 16
            lines.append(f"    vmovdqu {xr}, xmmword ptr [rsp + {off}]" if off else f"    vmovdqu {xr}, xmmword ptr [rsp]")
        lines.append(f"    add rsp, {xmm_bytes}")
    lines.extend(_emit_pop_gprs())
    lines.append(f"    jmp {exit_mangled}")

    # Guard fail: untouched state & budget -> fall through to scalar header
    lines.append(f"{lbl_gfail}:")
    if xmm_bytes > 0:
        for idx, xr in enumerate(live_xmms):
            off = idx * 16
            lines.append(f"    vmovdqu {xr}, xmmword ptr [rsp + {off}]" if off else f"    vmovdqu {xr}, xmmword ptr [rsp]")
        lines.append(f"    add rsp, {xmm_bytes}")
    lines.extend(_emit_pop_gprs())
    return lines


def render_ternary_simd_rodata(flags: set[str]) -> list[str]:
    """Emit aligned .rodata constant vectors only when actually referenced."""
    if not flags:
        return []
    lines = [".section .rodata"]
    if "trit_clamp" in flags:
        lines.extend((
            ".p2align 5",
            "__s3_tsimd_neg1_i16:",
            "    .word -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1",
            ".p2align 5",
            "__s3_tsimd_pos1_i16:",
            "    .word 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1",
        ))
    if "bitnet2b" in flags:
        lines.extend((
            ".p2align 4",
            "__s3_bn2b_shuf:",
            "    .byte 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3",
            ".p2align 5",
            "__s3_bn2b_mult:",
            "    .word 64, 16, 4, 1, 64, 16, 4, 1, 64, 16, 4, 1, 64, 16, 4, 1",
            ".p2align 5",
            "__s3_bn2b_mask3:",
            "    .word 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3",
            ".p2align 5",
            "__s3_bn2b_ones:",
            "    .word 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1",
        ))
    lines.append("")
    return lines
