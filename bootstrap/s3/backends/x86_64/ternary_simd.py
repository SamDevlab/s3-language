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
from .bitnet_avx512_v180 import emit_avx512_bitnet_kernel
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


@dataclass(frozen=True, slots=True)
class Bitnet2bMatvecSpec:
    inner: Bitnet2bKernelSpec
    r_mem: int | None
    r_reg: int | None
    rows_reg: int
    w_off_reg: int | None
    y_ref_reg: int
    y_len_reg: int
    y_off_reg: int | None
    exit_label: str
    fixed_row_budget_weight: int
    exit_cond_budget_weight: int


@dataclass(frozen=True, slots=True)
class F64DotKernelSpec:
    iv_reg: int
    bound_reg: int
    acc_reg: int
    a_ref_reg: int
    a_len_reg: int
    a_base_reg: int | None
    b_ref_reg: int
    b_len_reg: int
    b_base_reg: int | None
    a_bounds_proven: bool
    b_bounds_proven: bool


@dataclass(frozen=True, slots=True)
class F64AxpyKernelSpec:
    iv_reg: int
    bound_reg: int
    c_reg: int
    o_ref_reg: int
    o_len_reg: int
    o_base_reg: int | None
    v_ref_reg: int
    v_len_reg: int
    v_base_reg: int | None
    o_bounds_proven: bool
    v_bounds_proven: bool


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


def _mem_slot_addr(offset: int) -> str:
    if offset < 0:
        return f"[rbp - {-offset}]"
    if offset > 0:
        return f"[rbp + {offset}]"
    return "[rbp]"


def match_bitnet2b_matvec_loop(
    emitter,
    function: AssemblyFunction,
    header_blk: AssemblyBlock,
    block_by_label: dict[str, AssemblyBlock],
    by_block: dict[str, list],
) -> Bitnet2bMatvecSpec | None:
    """Match 2D BitNet 2-bit MatVec outer r-loop wrapping match_bitnet2b_nested_loop:
      while r < rows:
          acc = 0
          wbase = [w_off +] r * words_per_row
          k = 0
          while k < words_per_row: ... (32 trits/word)
          y_acc[[y_off +] r] = acc
          r = r + 1
    """
    if (
        not emitter._compact_codegen
        or not emitter._budget_register_enabled
        or not emitter._physical_residence_active
        or emitter.current_plan is None
        or emitter.recoverable_error_handler is not None
    ):
        return None

    # 1. Inspect r_header: either [TCONST 0, TLOAD r_val (mem), TREL, TBR3] or [TREL, TBR3]
    h_ins = header_blk.instructions
    r_mem: int | None = None
    r_reg: int | None = None
    if len(h_ins) == 4:
        c0, ld, cmp_ins, br_ins = h_ins
        if (
            c0.opcode is not AssemblyOpcode.TCONST
            or c0.immediate != 0
            or ld.opcode is not AssemblyOpcode.TLOAD
            or ld.memory is None
            or ld.registers[1] != c0.registers[0]
            or cmp_ins.opcode is not AssemblyOpcode.TREL
            or cmp_ins.immediate != 2
            or len(cmp_ins.registers) != 3
            or cmp_ins.registers[1] != ld.registers[0]
            or br_ins.opcode is not AssemblyOpcode.TBR3
            or br_ins.registers[0] != cmp_ins.registers[0]
            or len(br_ins.labels) != 3
        ):
            return None
        r_mem = ld.memory
        rows_reg = cmp_ins.registers[2]
    elif len(h_ins) == 2:
        cmp_ins, br_ins = h_ins
        if (
            cmp_ins.opcode is not AssemblyOpcode.TREL
            or cmp_ins.immediate != 2
            or len(cmp_ins.registers) != 3
            or br_ins.opcode is not AssemblyOpcode.TBR3
            or br_ins.registers[0] != cmp_ins.registers[0]
            or len(br_ins.labels) != 3
        ):
            return None
        r_reg = cmp_ins.registers[1]
        rows_reg = cmp_ins.registers[2]
        if r_reg in emitter._initialization_tracking_registers:
            return None
    else:
        return None

    if function.type_of(rows_reg) is not AssemblyType.I64:
        return None
    if rows_reg in emitter._initialization_tracking_registers:
        return None

    r_body_lbl, r_exit0_lbl, r_exit1_lbl = br_ins.labels
    r_body = block_by_label.get(r_body_lbl)
    r_exit0 = block_by_label.get(r_exit0_lbl)
    r_exit1 = block_by_label.get(r_exit1_lbl)
    if r_body is None or r_exit0 is None or r_exit1 is None:
        return None
    if (
        len(r_exit0.instructions) != 1
        or r_exit0.instructions[0].opcode is not AssemblyOpcode.TJMP
        or len(r_exit1.instructions) != 1
        or r_exit1.instructions[0].opcode is not AssemblyOpcode.TJMP
        or r_exit0.instructions[0].labels[0] != r_exit1.instructions[0].labels[0]
    ):
        return None
    r_exit_merge_lbl = r_exit0.instructions[0].labels[0]

    # 2. Match inner k-loop header at end of r_body (walking through any pure HP-03 guard chain)
    if not r_body.instructions or r_body.instructions[-1].opcode is not AssemblyOpcode.TJMP:
        return None
    k_hdr_lbl = r_body.instructions[-1].labels[0]
    guard_chain_w = 0
    guard_seen: set[str] = set()
    while k_hdr_lbl.startswith("__hp03_guard_") and k_hdr_lbl not in guard_seen:
        guard_seen.add(k_hdr_lbl)
        gblk = block_by_label.get(k_hdr_lbl)
        if gblk is None or not gblk.instructions or gblk.instructions[-1].opcode is not AssemblyOpcode.TBR3:
            return None
        # Ensure guard block only contains pure side-effect-free guard ops
        for gins in gblk.instructions[:-1]:
            if gins.opcode not in {AssemblyOpcode.TCONST, AssemblyOpcode.TNDIFF, AssemblyOpcode.TADD, AssemblyOpcode.TREL}:
                return None
        guard_chain_w += sum(s.logical_weight for s in by_block.get(k_hdr_lbl, ()))
        k_hdr_lbl = gblk.instructions[-1].labels[0]
    k_hdr = block_by_label.get(k_hdr_lbl)
    if k_hdr is None:
        return None
    inner = match_bitnet2b_nested_loop(emitter, function, k_hdr, block_by_label, by_block)
    if inner is None or inner.w_base_reg is None:
        return None

    # 3. Verify r_body sets acc = 0, k = 0, wbase = [w_off +] r * bound_reg
    w_off_reg: int | None = None
    const_zero_regs: set[int] = set()
    r_val_regs: set[int] = {r_reg} if r_reg is not None else set()
    rw_regs: set[int] = set()
    saw_acc_zero = False
    saw_k_zero = False
    saw_wbase = False
    body_written: set[int] = set()
    for ins in r_body.instructions[:-1]:
        op = ins.opcode
        if op is AssemblyOpcode.TCONST and ins.immediate == 0:
            dst = ins.registers[0]
            body_written.add(dst)
            if dst == inner.acc_reg:
                saw_acc_zero = True
            elif dst == inner.k_reg:
                saw_k_zero = True
            else:
                const_zero_regs.add(dst)
        elif op is AssemblyOpcode.TLOAD and r_mem is not None and ins.memory == r_mem and ins.registers[1] in const_zero_regs:
            r_val_regs.add(ins.registers[0])
            body_written.add(ins.registers[0])
        elif op is AssemblyOpcode.TMUL and len(ins.registers) == 3:
            dst, a, b = ins.registers
            if (a in r_val_regs and b == inner.bound_reg) or (b in r_val_regs and a == inner.bound_reg):
                rw_regs.add(dst)
                body_written.add(dst)
                if dst == inner.w_base_reg:
                    saw_wbase = True
            else:
                return None
        elif op is AssemblyOpcode.TADD and len(ins.registers) == 3 and ins.registers[0] == inner.w_base_reg:
            dst, a, b = ins.registers
            if a in rw_regs:
                w_off_reg = b
            elif b in rw_regs:
                w_off_reg = a
            else:
                return None
            if function.type_of(w_off_reg) is not AssemblyType.I64 or w_off_reg in emitter._initialization_tracking_registers:
                return None
            body_written.add(dst)
            saw_wbase = True
        else:
            return None
    if not (saw_acc_zero and saw_k_zero and saw_wbase):
        return None

    # 4. Follow inner k-loop exit bridges to r_latch
    k_exit0 = block_by_label.get(inner.exit_label)
    if k_exit0 is None or len(k_exit0.instructions) != 1 or k_exit0.instructions[0].opcode is not AssemblyOpcode.TJMP:
        return None
    r_latch_lbl = k_exit0.instructions[0].labels[0]
    r_latch = block_by_label.get(r_latch_lbl)
    if r_latch is None or not r_latch.instructions or r_latch.instructions[-1].opcode is not AssemblyOpcode.TJMP:
        return None
    if r_latch.instructions[-1].labels[0] != header_blk.label:
        return None

    # 5. Verify r_latch stores y_acc[[y_off +] r] = acc and increments r = r + 1
    l_const0: set[int] = set()
    l_const1: set[int] = set()
    l_rvals: set[int] = {r_reg} if r_reg is not None else set()
    y_idx_regs: dict[int, int | None] = {}
    y_ref_reg: int | None = None
    y_len_reg: int | None = None
    y_off_reg: int | None = None
    r_next_regs: set[int] = set()
    saw_store = False
    saw_r_inc = False
    for ins in r_latch.instructions[:-1]:
        op = ins.opcode
        if op is AssemblyOpcode.TCONST:
            if ins.immediate == 0:
                l_const0.add(ins.registers[0])
            elif ins.immediate == 1:
                l_const1.add(ins.registers[0])
            else:
                return None
        elif op is AssemblyOpcode.TLOAD and r_mem is not None and ins.memory == r_mem and ins.registers[1] in l_const0:
            l_rvals.add(ins.registers[0])
        elif op is AssemblyOpcode.TADD and len(ins.registers) == 3:
            dst, a, b = ins.registers
            if (a in l_rvals and b in l_const1) or (b in l_rvals and a in l_const1):
                if r_reg is not None and dst == r_reg:
                    saw_r_inc = True
                else:
                    r_next_regs.add(dst)
            elif a in l_rvals:
                y_idx_regs[dst] = b
            elif b in l_rvals:
                y_idx_regs[dst] = a
            else:
                return None
        elif op is AssemblyOpcode.TSSTORE and len(ins.registers) == 4 and not saw_store:
            s_ref, s_len, s_idx, s_val = ins.registers
            if s_val != inner.acc_reg:
                return None
            if function.type_of(s_ref) is not AssemblyType.REFERENCE or function.type_of(s_len) is not AssemblyType.I64:
                return None
            if ins.reference_target is not AssemblyType.I64:
                return None
            if s_ref in emitter._initialization_tracking_registers or s_len in emitter._initialization_tracking_registers:
                return None
            if s_idx in l_rvals:
                y_off_reg = None
            elif s_idx in y_idx_regs:
                y_off_reg = y_idx_regs[s_idx]
                if y_off_reg is not None and (
                    function.type_of(y_off_reg) is not AssemblyType.I64
                    or y_off_reg in emitter._initialization_tracking_registers
                ):
                    return None
            else:
                return None
            y_ref_reg = s_ref
            y_len_reg = s_len
            saw_store = True
        elif op is AssemblyOpcode.TSTORE and r_mem is not None and ins.memory == r_mem:
            if ins.registers[0] in l_const0 and ins.registers[1] in r_next_regs:
                saw_r_inc = True
            else:
                return None
        else:
            return None

    if not (saw_store and saw_r_inc and y_ref_reg is not None and y_len_reg is not None):
        return None
    # Prevent aliasing y_acc with w_packed or x_q if same register (distinct slices expected)
    if y_ref_reg == inner.w_ref_reg or y_ref_reg == inner.x_ref_reg:
        return None

    # 6. Verify none of the inner loop registers are read after the r-loop exits (BFS from r_exit_merge)
    protected_regs = {inner.acc_reg, inner.k_reg, inner.w_base_reg} | body_written
    if r_reg is not None:
        protected_regs.discard(r_reg)
    seen_post: set[str] = set()
    stack_post = [r_exit_merge_lbl]
    while stack_post:
        lbl = stack_post.pop()
        if lbl in seen_post:
            continue
        seen_post.add(lbl)
        blk = block_by_label.get(lbl)
        if blk is None:
            continue
        for ins in blk.instructions:
            for reg in ins.registers:
                if reg in protected_regs:
                    return None
            for tgt in ins.labels:
                if tgt not in seen_post:
                    stack_post.append(tgt)

    # 7. Exact logical instruction budget weights
    r_cond_w = sum(s.logical_weight for s in by_block.get(header_blk.label, ()))
    r_body_w = sum(s.logical_weight for s in by_block.get(r_body_lbl, ()))
    k_exit_bridge_w = sum(s.logical_weight for s in by_block.get(inner.exit_label, ()))
    r_latch_w = sum(s.logical_weight for s in by_block.get(r_latch_lbl, ()))
    r_exit_bridge_w = sum(s.logical_weight for s in by_block.get(r_exit0_lbl, ()))
    fixed_row_w = r_cond_w + r_body_w + guard_chain_w + inner.cond_budget_weight + k_exit_bridge_w + r_latch_w
    exit_cond_w = r_cond_w + r_exit_bridge_w

    return Bitnet2bMatvecSpec(
        inner=inner,
        r_mem=r_mem,
        r_reg=r_reg,
        rows_reg=rows_reg,
        w_off_reg=w_off_reg,
        y_ref_reg=y_ref_reg,
        y_len_reg=y_len_reg,
        y_off_reg=y_off_reg,
        exit_label=r_exit_merge_lbl,
        fixed_row_budget_weight=fixed_row_w,
        exit_cond_budget_weight=exit_cond_w,
    )


def emit_bitnet2b_matvec_kernel(
    emitter,
    layout: FrameLayout,
    spec: Bitnet2bMatvecSpec,
    *,
    exit_mangled: str,
) -> list[str]:
    """Emit 2D 4-row register-blocked AVX2 MatVec kernel for 2-bit packed BitNet (32 trits/i64).

    Hoists CPUID, slice bounds, exact fuel, constant loads, vzeroupper, and sum(x) out of the
    row loop; eliminates vpand + vpsubw via mul[16384,4096,1024,256] >> 14 + (-sum_x); processes
    4 rows per x load with parallel 4-row vphaddd reduction and 1-row tail.
    """
    seq = getattr(emitter, "_ternary_simd_seq", 0)
    emitter._ternary_simd_seq = seq + 1
    p = f".L__s3_bn2b2d_{seq}"
    emitter._ternary_simd_rodata_flags.add("bitnet2b")
    emitter._ternary_simd_rodata_flags.add("bitnet2b_2d")
    emitter._ternary_simd_rodata_flags.add("bitnet2b_v170")
    emitter._ternary_simd_rodata_flags.add("bitnet2b_v180")

    inner = spec.inner
    live_xmms = _live_xmms_to_preserve(emitter, 15)
    xmm_bytes = 16 * len(live_xmms)

    lbl_gfail = f"{p}_gfail"
    lbl_sumx = f"{p}_sumx"
    lbl_mul14_entry = f"{p}_mul14_entry"
    lbl_row4 = f"{p}_row4"
    lbl_k4 = f"{p}_k4"
    lbl_tail_chk = f"{p}_tail_chk"
    lbl_row1 = f"{p}_row1"
    lbl_k1 = f"{p}_k1"
    lbl_done = f"{p}_done"
    lbl_tryte_path = f"{p}_tryte_path"
    lbl_deint_i8 = f"{p}_deint_i8"
    lbl_i8_row4 = f"{p}_i8_row4"
    lbl_i8_bo = f"{p}_i8_bo"
    lbl_i8_b = f"{p}_i8_b"
    lbl_deint_tryte = f"{p}_deint_tryte"
    lbl_tr_row4 = f"{p}_tr_row4"
    lbl_tr_bo = f"{p}_tr_bo"
    lbl_tr_b = f"{p}_tr_b"
    lbl_vpm_exit = f"{p}_vpm_exit"
    lbl_avx2_vpm = f"{p}_avx2_vpm"

    lines: list[str] = []
    lines.extend(_emit_push_gprs())
    if xmm_bytes > 0:
        lines.append(f"    sub rsp, {xmm_bytes}")
        for idx, xr in enumerate(live_xmms):
            off = idx * 16
            lines.append(f"    vmovdqu xmmword ptr [rsp + {off}], {xr}" if off else f"    vmovdqu xmmword ptr [rsp], {xr}")
    lines.extend(_emit_avx2_cached_check(emitter, p, lbl_gfail))

    op_rows = _reg_location_operand(emitter, layout, spec.rows_reg, xmm_save_bytes=xmm_bytes)
    op_W = _reg_location_operand(emitter, layout, inner.bound_reg, xmm_save_bytes=xmm_bytes)
    op_wref = _reg_location_operand(emitter, layout, inner.w_ref_reg, xmm_save_bytes=xmm_bytes)
    op_wlen = _reg_location_operand(emitter, layout, inner.w_len_reg, xmm_save_bytes=xmm_bytes)
    op_xref = _reg_location_operand(emitter, layout, inner.x_ref_reg, xmm_save_bytes=xmm_bytes)
    op_xlen = _reg_location_operand(emitter, layout, inner.x_len_reg, xmm_save_bytes=xmm_bytes)
    op_yref = _reg_location_operand(emitter, layout, spec.y_ref_reg, xmm_save_bytes=xmm_bytes)
    op_ylen = _reg_location_operand(emitter, layout, spec.y_len_reg, xmm_save_bytes=xmm_bytes)

    # 1. Load r (from memory slot or register), require 0 <= r < rows and 1 <= W <= 32768
    if spec.r_mem is not None:
        mslot = layout.memory(spec.r_mem)
        need_mem_init_chk = (
            spec.r_mem not in getattr(emitter, "_entry_fully_initialized_memories", ())
            and spec.r_mem not in getattr(emitter, "_unobserved_init_memories", ())
        )
        if need_mem_init_chk:
            lines.extend((
                f"    cmp byte ptr {_mem_slot_addr(mslot.initialized.offset)}, 0",
                f"    je {lbl_gfail}",
            ))
        lines.append(f"    mov rdx, qword ptr {_mem_slot_addr(mslot.data.offset)}")
    else:
        assert spec.r_reg is not None
        op_r = _reg_location_operand(emitter, layout, spec.r_reg, xmm_save_bytes=xmm_bytes)
        lines.append(f"    mov rdx, {op_r}")

    lines.extend((
        "    test rdx, rdx",
        f"    js {lbl_gfail}",              # r < 0
        f"    mov rbx, {op_rows}",          # rbx = rows
        "    cmp rbx, rdx",
        f"    jle {lbl_gfail}",             # rows <= r
        f"    mov rcx, {op_W}",             # rcx = W (words_per_row)
        "    test rcx, rcx",
        f"    jle {lbl_gfail}",             # W <= 0
        "    cmp rcx, 32768",               # W <= 32768 -> guaranteed overflow-free i32 + vphaddd
        f"    ja {lbl_gfail}",
        # x bounds: 32 * W <= x_len
        "    mov r10, rcx",
        "    shl r10, 5",
        f"    cmp r10, {op_xlen}",
        f"    jg {lbl_gfail}",
    ))

    # w bounds: w_off >= 0 and w_off + rows * W <= w_len
    lines.extend((
        "    mov r8, rbx",
        "    imul r8, rcx",                 # r8 = rows * W
        f"    jo {lbl_gfail}",
    ))
    if spec.w_off_reg is not None:
        op_woff = _reg_location_operand(emitter, layout, spec.w_off_reg, xmm_save_bytes=xmm_bytes)
        lines.extend((
            f"    mov r9, {op_woff}",       # r9 = w_off
            "    test r9, r9",
            f"    js {lbl_gfail}",
            "    mov r10, r9",
            "    add r10, r8",              # r10 = w_off + rows * W
            f"    jo {lbl_gfail}",
            f"    cmp r10, {op_wlen}",
            f"    jg {lbl_gfail}",
        ))
    else:
        lines.extend((
            "    xor r9d, r9d",             # w_off = 0
            f"    cmp r8, {op_wlen}",
            f"    jg {lbl_gfail}",
        ))

    # y bounds: y_off >= 0 and y_off + rows <= y_len
    if spec.y_off_reg is not None:
        op_yoff = _reg_location_operand(emitter, layout, spec.y_off_reg, xmm_save_bytes=xmm_bytes)
        lines.extend((
            f"    mov r10, {op_yoff}",      # r10 = y_off
            "    test r10, r10",
            f"    js {lbl_gfail}",
            "    mov r11, r10",
            "    add r11, rbx",             # y_off + rows
            f"    jo {lbl_gfail}",
            f"    cmp r11, {op_ylen}",
            f"    jg {lbl_gfail}",
        ))
    else:
        lines.extend((
            "    xor r10d, r10d",           # y_off = 0
            f"    cmp rbx, {op_ylen}",
            f"    jg {lbl_gfail}",
        ))

    # Exact budget check: n_rows = rows - r; total = n_rows * (W * word_w + fixed_row_w) + exit_cond_w
    lines.extend((
        "    sub rbx, rdx",                 # rbx = n_rows = rows - r (> 0)
        f"    imul r11, rcx, {inner.word_budget_weight}",
        f"    jo {lbl_gfail}",
        f"    add r11, {spec.fixed_row_budget_weight}",
        f"    jo {lbl_gfail}",
        "    imul r11, rbx",
        f"    jo {lbl_gfail}",
        f"    add r11, {spec.exit_cond_budget_weight}",
        f"    jo {lbl_gfail}",
        "    cmp r15, r11",
        f"    jl {lbl_gfail}",
        # Check no overlap between y_acc and w_packed/x_q? Checked via non-aliasing below:
        # Compute start pointers BEFORE touching r15 or r12..r14:
        # rdi = &w_packed[w_off + r * W]
        "    mov rax, rdx",
        "    imul rax, rcx",                # r * W
        "    add rax, r9",                  # w_off + r * W
        "    shl rax, 3",
        f"    mov rdi, {op_wref}",
        "    add rdi, rax",
        # rsi = &x_q[0]
        f"    mov rsi, {op_xref}",
        # rdx_y = &y_acc[y_off + r]
        "    add r10, rdx",                 # y_off + r
        "    shl r10, 3",
        f"    mov rdx, {op_yref}",
        "    add rdx, r10",
        # Guard against runtime aliasing y_acc == w_packed or y_acc == x_q (conservative overlap check)
        "    mov r8, rbx",
        "    shl r8, 3",                    # y_bytes = n_rows * 8
        "    lea r9, [rdx + r8]",           # y_end
        "    mov r10, rcx",
        "    shl r10, 6",                   # x_bytes = W * 64
        "    lea r10, [rsi + r10]",         # x_end
        "    cmp rdx, r10",
        f"    jae {p}_no_xy_ov",
        "    cmp rsi, r9",
        f"    jb {lbl_gfail}",
        f"{p}_no_xy_ov:",
        "    mov r10, rbx",
        "    imul r10, rcx",
        "    shl r10, 3",                   # w_bytes = n_rows * W * 8
        "    lea r10, [rdi + r10]",         # w_end
        "    cmp rdx, r10",
        f"    jae {p}_no_wy_ov",
        "    cmp rdi, r9",
        f"    jb {lbl_gfail}",
        f"{p}_no_wy_ov:",
        # All guards passed! Deduct exact budget and spill callee-saved r12..r14 for fast inner loop
        "    sub r15, r11",
        "    push r12",
        "    push r13",
        "    push r14",
        "    mov r12, rsi",                 # r12 = x_base
        "    mov r13, rdx",                 # r13 = y_ptr
        "    mov r8, rcx",
        "    shl r8, 3",                    # r8 = row_stride_bytes = W * 8
        # 2. Precompute sum_x = sum(x_q[0..32*W-1]) AND max(|x_q|) ONCE
        "    vmovdqa ymm6, ymmword ptr [rip + __s3_bn2b_ones]",
        "    vpxor ymm7, ymm7, ymm7",
        "    vpxor ymm12, ymm12, ymm12",
        "    mov rsi, r12",
        "    mov rax, rcx",
        "    .p2align 4, 0x90",
        f"{lbl_sumx}:",
        "    vmovdqu ymm2, ymmword ptr [rsi]",
        "    vmovdqu ymm3, ymmword ptr [rsi + 32]",
        "    vpmaddwd ymm0, ymm6, ymm2",
        "    vpmaddwd ymm1, ymm6, ymm3",
        "    vpabsw ymm2, ymm2",
        "    vpabsw ymm3, ymm3",
        "    vpaddd ymm7, ymm7, ymm0",
        "    vpaddd ymm7, ymm7, ymm1",
        "    vpmaxsw ymm12, ymm12, ymm2",
        "    vpmaxsw ymm12, ymm12, ymm3",
        "    add rsi, 64",
        "    dec rax",
        f"    jnz {lbl_sumx}",
        "    vextracti128 xmm0, ymm7, 1",
        "    vpaddd xmm7, xmm7, xmm0",
        "    vpshufd xmm0, xmm7, 0x4E",
        "    vpaddd xmm7, xmm7, xmm0",
        "    vpshufd xmm0, xmm7, 0xB1",
        "    vpaddd xmm7, xmm7, xmm0",
        "    vmovd eax, xmm7",
        "    movsxd r14, eax",              # r14 = sum_x (exact signed i64)
        "    vmovq xmm13, r14",
        "    vpbroadcastq ymm13, xmm13",    # ymm13 = [sum_x, sum_x, sum_x, sum_x]
        # 2b. v1.7.0 Deinterleaved vpmaddubsw fast-path (32 bytes = 128 trits/load, 0 vpmullw, 0 vpshufb!)
        # Activates when n_rows >= 4, 4 <= W <= 512 (cols in 128..16384), W % 4 == 0, and |x_q| <= 364.
        "    cmp rbx, 4",
        f"    jb {lbl_mul14_entry}",
        "    cmp rcx, 4",
        f"    jb {lbl_mul14_entry}",
        "    cmp rcx, 512",
        f"    ja {lbl_mul14_entry}",
        "    test rcx, 3",
        f"    jnz {lbl_mul14_entry}",
        "    vpcmpgtw ymm0, ymm12, ymmword ptr [rip + __s3_bn2b_364_i16]",
        "    vpmovmskb eax, ymm0",
        "    test eax, eax",
        f"    jnz {lbl_mul14_entry}",
        # v1.8.0 AVX-512BW/VNNI fast path (W % 8 == 0); falls back to AVX2 on any miss.
        *emit_avx512_bitnet_kernel(
            emitter, p=p, lbl_avx2_entry=lbl_avx2_vpm, lbl_vpm_exit=lbl_vpm_exit
        ),
        f"{lbl_avx2_vpm}:",
        # Allocate 32-byte aligned scratch: [0..255]=ah/al, [256..288]=saved state, [320..320+8*B)=xhi/xlo
        "    mov rax, rsp",
        "    mov rsi, r8",
        "    shl rsi, 3",                   # 8 * B
        "    lea r9, [rsi + 384]",
        "    sub rsp, r9",
        "    and rsp, -32",
        "    mov qword ptr [rsp + 256], rax",
        "    mov qword ptr [rsp + 264], r12",
        "    mov qword ptr [rsp + 272], r13",
        "    mov qword ptr [rsp + 280], rbx",
        "    mov qword ptr [rsp + 288], rcx",
        "    lea r12, [r8 + r8]",           # r12 = 2 * B
        "    lea r13, [r12 + r8]",          # r13 = 3 * B
        # Check if all |x_q| <= 127 -> single-pass vpmaddubsw (25+ Gtrits/s!), else 2-part tryte split!
        "    vpcmpgtw ymm0, ymm12, ymmword ptr [rip + __s3_bn2b_127_i16]",
        "    vpmovmskb eax, ymm0",
        "    test eax, eax",
        f"    jnz {lbl_tryte_path}",
        # --- FAST PATH A: |x_q| <= 127 (100% bit-exact single vpmaddubsw, deferred i16 widen) ---
        "    mov rsi, qword ptr [rsp + 264]",  # x_base
        "    lea r9, [rsp + 320]",             # x8 stream 0
        "    mov rcx, r8",                     # count = B
        "    .p2align 4, 0x90",
        f"{lbl_deint_i8}:",
        "    movzx eax, byte ptr [rsi]",
        "    mov byte ptr [r9], al",
        "    movzx eax, byte ptr [rsi + 2]",
        "    mov byte ptr [r9 + r8], al",
        "    movzx eax, byte ptr [rsi + 4]",
        "    mov byte ptr [r9 + r12], al",
        "    movzx eax, byte ptr [rsi + 6]",
        "    mov byte ptr [r9 + r13], al",
        "    inc r9",
        "    add rsi, 8",
        "    dec rcx",
        f"    jnz {lbl_deint_i8}",
        "    vmovdqa ymm4, ymmword ptr [rip + __s3_bn2b_m3_u8]",
        "    .p2align 5, 0x90",
        f"{lbl_i8_row4}:",
        "    lea r9, [rdi + r8]",
        "    lea r10, [r9 + r8]",
        "    lea r11, [r10 + r8]",
        "    vpxor ymm9, ymm9, ymm9",
        "    vpxor ymm10, ymm10, ymm10",
        "    vpxor ymm11, ymm11, ymm11",
        "    vpxor ymm12, ymm12, ymm12",
        "    xor edx, edx",                 # b = 0
        "    lea rsi, [rsp + 320]",         # x8 stream 0 + b
        f"{lbl_i8_bo}:",
        "    lea rcx, [rdx + 256]",         # bend = min(bo + 256, B)
        "    cmp rcx, r8",
        "    cmova rcx, r8",
        "    vpxor ymm0, ymm0, ymm0",
        "    vpxor ymm1, ymm1, ymm1",
        "    vpxor ymm2, ymm2, ymm2",
        "    vpxor ymm3, ymm3, ymm3",
        "    .p2align 5, 0x90",
        f"{lbl_i8_b}:",
        "    vmovdqa ymm5, ymmword ptr [rsi]",
        "    vmovdqa ymm6, ymmword ptr [rsi + r8]",
        "    vmovdqa ymm7, ymmword ptr [rsi + r12]",
        "    vmovdqa ymm8, ymmword ptr [rsi + r13]",
        # Row 0..3 (32 bytes = 128 trits per row, 512 trits total per b step!)
        *(
            line
            for rptr, sacc in (("rdi", "ymm0"), ("r9", "ymm1"), ("r10", "ymm2"), ("r11", "ymm3"))
            for line in (
                f"    vmovdqu ymm13, ymmword ptr [{rptr} + rdx]",
                "    vpand ymm14, ymm13, ymm4",
                "    vpmaddubsw ymm14, ymm14, ymm5",
                "    vpsrlw ymm13, ymm13, 2",
                "    vpand ymm15, ymm13, ymm4",
                "    vpmaddubsw ymm15, ymm15, ymm6",
                "    vpaddw ymm14, ymm14, ymm15",
                "    vpsrlw ymm13, ymm13, 2",
                "    vpand ymm15, ymm13, ymm4",
                "    vpmaddubsw ymm15, ymm15, ymm7",
                "    vpsrlw ymm13, ymm13, 2",
                "    vpand ymm13, ymm13, ymm4",
                "    vpmaddubsw ymm13, ymm13, ymm8",
                "    vpaddw ymm15, ymm15, ymm13",
                "    vpaddw ymm14, ymm14, ymm15",
                f"    vpaddw {sacc}, {sacc}, ymm14",
            )
        ),
        "    add rdx, 32",
        "    add rsi, 32",
        "    cmp rdx, rcx",
        f"    jb {lbl_i8_b}",
        # Widen 4 rows from i16 -> i32 once per 1024 trits!
        "    vmovdqa ymm14, ymmword ptr [rip + __s3_bn2b_ones]",
        "    vpmaddwd ymm0, ymm0, ymm14",
        "    vpmaddwd ymm1, ymm1, ymm14",
        "    vpmaddwd ymm2, ymm2, ymm14",
        "    vpmaddwd ymm3, ymm3, ymm14",
        "    vpaddd ymm9, ymm9, ymm0",
        "    vpaddd ymm10, ymm10, ymm1",
        "    vpaddd ymm11, ymm11, ymm2",
        "    vpaddd ymm12, ymm12, ymm3",
        "    cmp rdx, r8",
        f"    jb {lbl_i8_bo}",
        # Parallel 4-row reduction - sum_x -> single 32B store!
        "    vmovq xmm13, r14",
        "    vpbroadcastq ymm13, xmm13",
        "    vphaddd ymm9, ymm9, ymm10",
        "    vphaddd ymm11, ymm11, ymm12",
        "    vphaddd ymm9, ymm9, ymm11",
        "    vextracti128 xmm10, ymm9, 1",
        "    vpaddd xmm9, xmm9, xmm10",
        "    vpmovsxdq ymm9, xmm9",
        "    vpsubq ymm9, ymm9, ymm13",
        "    mov rax, qword ptr [rsp + 272]",
        "    vmovdqu ymmword ptr [rax], ymm9",
        "    add rax, 32",
        "    mov qword ptr [rsp + 272], rax",
        "    lea rdi, [r11 + r8]",
        "    mov rax, qword ptr [rsp + 280]",
        "    sub rax, 4",
        "    mov qword ptr [rsp + 280], rax",
        "    cmp rax, 4",
        f"    jae {lbl_i8_row4}",
        f"    jmp {lbl_vpm_exit}",
        # --- FAST PATH B: Full tryte [-364, +364] 2-part split x = 4*(x>>2) + (x&3), 100% bit-exact ---
        f"{lbl_tryte_path}:",
        "    mov rsi, qword ptr [rsp + 264]",  # x_base
        "    lea r9, [rsp + 320]",             # xhi stream 0
        "    lea r10, [r9 + r8*4]",            # xlo stream 0 = rsp + 320 + 4*B
        "    mov rcx, r8",                     # count = B
        "    .p2align 4, 0x90",
        f"{lbl_deint_tryte}:",
        *(
            line
            for off_x, dst_off in ((0, ""), (2, " + r8"), (4, " + r12"), (6, " + r13"))
            for line in (
                f"    movsx eax, word ptr [rsi + {off_x}]" if off_x else "    movsx eax, word ptr [rsi]",
                "    mov edx, eax",
                "    sar eax, 2",
                f"    mov byte ptr [r9{dst_off}], al",
                "    and edx, 3",
                f"    mov byte ptr [r10{dst_off}], dl",
            )
        ),
        "    inc r9",
        "    inc r10",
        "    add rsi, 8",
        "    dec rcx",
        f"    jnz {lbl_deint_tryte}",
        "    vmovdqa ymm8, ymmword ptr [rip + __s3_bn2b_m3_u8]",
        "    .p2align 5, 0x90",
        f"{lbl_tr_row4}:",
        "    lea r9, [rdi + r8]",
        "    lea r10, [r9 + r8]",
        "    lea r11, [r10 + r8]",
        # Zero ah0..3 ([rsp+0..127]) and al0..3 ([rsp+128..255])
        "    vpxor ymm0, ymm0, ymm0",
        "    vmovdqa ymmword ptr [rsp], ymm0",
        "    vmovdqa ymmword ptr [rsp + 32], ymm0",
        "    vmovdqa ymmword ptr [rsp + 64], ymm0",
        "    vmovdqa ymmword ptr [rsp + 96], ymm0",
        "    vmovdqa ymmword ptr [rsp + 128], ymm0",
        "    vmovdqa ymmword ptr [rsp + 160], ymm0",
        "    vmovdqa ymmword ptr [rsp + 192], ymm0",
        "    vmovdqa ymmword ptr [rsp + 224], ymm0",
        "    xor edx, edx",                 # b = 0
        "    lea rsi, [rsp + 320]",         # xhi stream 0 + b
        "    lea rax, [rsi + r8*4]",        # xlo stream 0 + b
        f"{lbl_tr_bo}:",
        "    lea rcx, [rdx + 256]",         # bend = min(bo + 256, B)
        "    cmp rcx, r8",
        "    cmova rcx, r8",
        "    vpxor ymm0, ymm0, ymm0",       # sh0
        "    vpxor ymm1, ymm1, ymm1",       # sh1
        "    vpxor ymm2, ymm2, ymm2",       # sh2
        "    vpxor ymm3, ymm3, ymm3",       # sh3
        "    vpxor ymm4, ymm4, ymm4",       # sl0
        "    vpxor ymm5, ymm5, ymm5",       # sl1
        "    vpxor ymm6, ymm6, ymm6",       # sl2
        "    vpxor ymm7, ymm7, ymm7",       # sl3
        "    .p2align 5, 0x90",
        f"{lbl_tr_b}:",
        # Load 4 rows * 32 bytes (= 512 trits!) into ymm12..ymm15 ONCE
        "    vmovdqu ymm12, ymmword ptr [rdi + rdx]",
        "    vmovdqu ymm13, ymmword ptr [r9 + rdx]",
        "    vmovdqu ymm14, ymmword ptr [r10 + rdx]",
        "    vmovdqu ymm15, ymmword ptr [r11 + rdx]",
        *(
            line
            for m_idx, soff in ((0, ""), (1, " + r8"), (2, " + r12"), (3, " + r13"))
            for line in (
                f"    vmovdqa ymm9, ymmword ptr [rsi{soff}]",
                *(
                    subline
                    for ri, rymm, sh_y, sl_y in (
                        (0, "ymm12", "ymm0", "ymm4"),
                        (1, "ymm13", "ymm1", "ymm5"),
                        (2, "ymm14", "ymm2", "ymm6"),
                        (3, "ymm15", "ymm3", "ymm7"),
                    )
                    for subline in (
                        *((f"    vpsrlw {rymm}, {rymm}, 2",) if m_idx > 0 else ()),
                        f"    vpand ymm11, {rymm}, ymm8",
                        "    vpmaddubsw ymm10, ymm11, ymm9",
                        f"    vpaddw {sh_y}, {sh_y}, ymm10",
                        f"    vpmaddubsw ymm11, ymm11, ymmword ptr [rax{soff}]",
                        f"    vpaddw {sl_y}, {sl_y}, ymm11",
                    )
                ),
            )
        ),
        "    add rdx, 32",
        "    add rsi, 32",
        "    add rax, 32",
        "    cmp rdx, rcx",
        f"    jb {lbl_tr_b}",
        # Widen sh0..3 and sl0..3 to i32 once per 1024 trits!
        "    vmovdqa ymm9, ymmword ptr [rip + __s3_bn2b_ones]",
        *(
            line
            for ym, off_s in (
                ("ymm0", 0), ("ymm1", 32), ("ymm2", 64), ("ymm3", 96),
                ("ymm4", 128), ("ymm5", 160), ("ymm6", 192), ("ymm7", 224),
            )
            for line in (
                f"    vpmaddwd {ym}, {ym}, ymm9",
                f"    vpaddd {ym}, {ym}, ymmword ptr [rsp + {off_s}]" if off_s else f"    vpaddd {ym}, {ym}, ymmword ptr [rsp]",
                f"    vmovdqa ymmword ptr [rsp + {off_s}], {ym}" if off_s else f"    vmovdqa ymmword ptr [rsp], {ym}",
            )
        ),
        "    cmp rdx, r8",
        f"    jb {lbl_tr_bo}",
        # Combine a_i = (ah_i << 2) + al_i, parallel 4-row vphaddd - sum_x -> single 32B store!
        "    vmovdqa ymm0, ymmword ptr [rsp]",
        "    vmovdqa ymm1, ymmword ptr [rsp + 32]",
        "    vmovdqa ymm2, ymmword ptr [rsp + 64]",
        "    vmovdqa ymm3, ymmword ptr [rsp + 96]",
        "    vpslld ymm0, ymm0, 2",
        "    vpslld ymm1, ymm1, 2",
        "    vpslld ymm2, ymm2, 2",
        "    vpslld ymm3, ymm3, 2",
        "    vpaddd ymm0, ymm0, ymmword ptr [rsp + 128]",
        "    vpaddd ymm1, ymm1, ymmword ptr [rsp + 160]",
        "    vpaddd ymm2, ymm2, ymmword ptr [rsp + 192]",
        "    vpaddd ymm3, ymm3, ymmword ptr [rsp + 224]",
        "    vmovq xmm13, r14",
        "    vpbroadcastq ymm13, xmm13",
        "    vphaddd ymm0, ymm0, ymm1",
        "    vphaddd ymm2, ymm2, ymm3",
        "    vphaddd ymm0, ymm0, ymm2",
        "    vextracti128 xmm1, ymm0, 1",
        "    vpaddd xmm0, xmm0, xmm1",
        "    vpmovsxdq ymm0, xmm0",
        "    vpsubq ymm0, ymm0, ymm13",
        "    mov rdx, qword ptr [rsp + 272]",
        "    vmovdqu ymmword ptr [rdx], ymm0",
        "    add rdx, 32",
        "    mov qword ptr [rsp + 272], rdx",
        "    lea rdi, [r11 + r8]",
        "    mov rdx, qword ptr [rsp + 280]",
        "    sub rdx, 4",
        "    mov qword ptr [rsp + 280], rdx",
        "    cmp rdx, 4",
        f"    jae {lbl_tr_row4}",
        # Restore state & fall through to 1-row tail (0..3 rows)!
        f"{lbl_vpm_exit}:",
        "    vzeroupper",
        "    mov r12, qword ptr [rsp + 264]",
        "    mov r13, qword ptr [rsp + 272]",
        "    mov rbx, qword ptr [rsp + 280]",
        "    mov rcx, qword ptr [rsp + 288]",
        "    mov rsp, qword ptr [rsp + 256]",
        "    vmovdqa xmm4, xmmword ptr [rip + __s3_bn2b_shuf]",
        "    vmovdqa ymm5, ymmword ptr [rip + __s3_bn2b_mul14]",
        f"    jmp {lbl_tail_chk}",
        f"{lbl_mul14_entry}:",
        # Load unpack constants ONCE for entire matrix (mul14 >> 14: ZERO vpand, ZERO vpsubw!)
        "    vmovdqa xmm4, xmmword ptr [rip + __s3_bn2b_shuf]",
        "    vmovdqa ymm5, ymmword ptr [rip + __s3_bn2b_mul14]",
        # 3. 4-row register-blocked loop
        "    cmp rbx, 4",
        f"    jb {lbl_tail_chk}",
        "    .p2align 5, 0x90",
        f"{lbl_row4}:",
        "    lea r9, [rdi + r8]",           # row r+1
        "    lea r10, [r9 + r8]",           # row r+2
        "    lea r11, [r10 + r8]",          # row r+3
        "    vpxor ymm8, ymm8, ymm8",
        "    vpxor ymm9, ymm9, ymm9",
        "    vpxor ymm10, ymm10, ymm10",
        "    vpxor ymm11, ymm11, ymm11",
        "    mov rsi, r12",
        "    xor edx, edx",
        "    mov rax, rcx",
        "    .p2align 5, 0x90",
        f"{lbl_k4}:",
        "    vmovdqu ymm14, ymmword ptr [rsi]",
        "    vmovdqu ymm15, ymmword ptr [rsi + 32]",
        # Low 16 trits across 4 rows (interleaved for ILP, zero vpand/vpsubw)
        "    vmovd xmm0, dword ptr [rdi + rdx]",
        "    vmovd xmm1, dword ptr [r9 + rdx]",
        "    vmovd xmm2, dword ptr [r10 + rdx]",
        "    vmovd xmm3, dword ptr [r11 + rdx]",
        "    vpshufb xmm0, xmm0, xmm4",
        "    vpshufb xmm1, xmm1, xmm4",
        "    vpshufb xmm2, xmm2, xmm4",
        "    vpshufb xmm3, xmm3, xmm4",
        "    vpmovzxbw ymm0, xmm0",
        "    vpmovzxbw ymm1, xmm1",
        "    vpmovzxbw ymm2, xmm2",
        "    vpmovzxbw ymm3, xmm3",
        "    vpmullw ymm0, ymm0, ymm5",
        "    vpmullw ymm1, ymm1, ymm5",
        "    vpmullw ymm2, ymm2, ymm5",
        "    vpmullw ymm3, ymm3, ymm5",
        "    vpsrlw ymm0, ymm0, 14",
        "    vpsrlw ymm1, ymm1, 14",
        "    vpsrlw ymm2, ymm2, 14",
        "    vpsrlw ymm3, ymm3, 14",
        "    vpmaddwd ymm0, ymm0, ymm14",
        "    vpmaddwd ymm1, ymm1, ymm14",
        "    vpmaddwd ymm2, ymm2, ymm14",
        "    vpmaddwd ymm3, ymm3, ymm14",
        "    vpaddd ymm8, ymm8, ymm0",
        "    vpaddd ymm9, ymm9, ymm1",
        "    vpaddd ymm10, ymm10, ymm2",
        "    vpaddd ymm11, ymm11, ymm3",
        # High 16 trits across 4 rows
        "    vmovd xmm0, dword ptr [rdi + rdx + 4]",
        "    vmovd xmm1, dword ptr [r9 + rdx + 4]",
        "    vmovd xmm2, dword ptr [r10 + rdx + 4]",
        "    vmovd xmm3, dword ptr [r11 + rdx + 4]",
        "    vpshufb xmm0, xmm0, xmm4",
        "    vpshufb xmm1, xmm1, xmm4",
        "    vpshufb xmm2, xmm2, xmm4",
        "    vpshufb xmm3, xmm3, xmm4",
        "    vpmovzxbw ymm0, xmm0",
        "    vpmovzxbw ymm1, xmm1",
        "    vpmovzxbw ymm2, xmm2",
        "    vpmovzxbw ymm3, xmm3",
        "    vpmullw ymm0, ymm0, ymm5",
        "    vpmullw ymm1, ymm1, ymm5",
        "    vpmullw ymm2, ymm2, ymm5",
        "    vpmullw ymm3, ymm3, ymm5",
        "    vpsrlw ymm0, ymm0, 14",
        "    vpsrlw ymm1, ymm1, 14",
        "    vpsrlw ymm2, ymm2, 14",
        "    vpsrlw ymm3, ymm3, 14",
        "    vpmaddwd ymm0, ymm0, ymm15",
        "    vpmaddwd ymm1, ymm1, ymm15",
        "    vpmaddwd ymm2, ymm2, ymm15",
        "    vpmaddwd ymm3, ymm3, ymm15",
        "    vpaddd ymm8, ymm8, ymm0",
        "    vpaddd ymm9, ymm9, ymm1",
        "    vpaddd ymm10, ymm10, ymm2",
        "    vpaddd ymm11, ymm11, ymm3",
        "    add rdx, 8",
        "    add rsi, 64",
        "    dec rax",
        f"    jnz {lbl_k4}",
        # Parallel 4-row horizontal i32 -> i64 reduction - sum_x -> single 32B store!
        "    vphaddd ymm8, ymm8, ymm9",
        "    vphaddd ymm10, ymm10, ymm11",
        "    vphaddd ymm8, ymm8, ymm10",
        "    vextracti128 xmm9, ymm8, 1",
        "    vpaddd xmm8, xmm8, xmm9",
        "    vpmovsxdq ymm8, xmm8",
        "    vpsubq ymm8, ymm8, ymm13",
        "    vmovdqu ymmword ptr [r13], ymm8",
        "    lea rdi, [r11 + r8]",
        "    add r13, 32",
        "    sub rbx, 4",
        "    cmp rbx, 4",
        f"    jae {lbl_row4}",
        # 4. 1-row tail loop for remaining 0..3 rows
        f"{lbl_tail_chk}:",
        "    test rbx, rbx",
        f"    jz {lbl_done}",
        f"{lbl_row1}:",
        "    vpxor ymm8, ymm8, ymm8",
        "    vpxor ymm9, ymm9, ymm9",
        "    mov rsi, r12",
        "    xor edx, edx",
        "    mov rax, rcx",
        f"{lbl_k1}:",
        "    vmovd xmm0, dword ptr [rdi + rdx]",
        "    vpshufb xmm0, xmm0, xmm4",
        "    vpmovzxbw ymm0, xmm0",
        "    vpmullw ymm0, ymm0, ymm5",
        "    vpsrlw ymm0, ymm0, 14",
        "    vpmaddwd ymm0, ymm0, ymmword ptr [rsi]",
        "    vpaddd ymm8, ymm8, ymm0",
        "    vmovd xmm1, dword ptr [rdi + rdx + 4]",
        "    vpshufb xmm1, xmm1, xmm4",
        "    vpmovzxbw ymm1, xmm1",
        "    vpmullw ymm1, ymm1, ymm5",
        "    vpsrlw ymm1, ymm1, 14",
        "    vpmaddwd ymm1, ymm1, ymmword ptr [rsi + 32]",
        "    vpaddd ymm9, ymm9, ymm1",
        "    add rdx, 8",
        "    add rsi, 64",
        "    dec rax",
        f"    jnz {lbl_k1}",
        "    vpaddd ymm8, ymm8, ymm9",
        "    vextracti128 xmm9, ymm8, 1",
        "    vpaddd xmm8, xmm8, xmm9",
        "    vpshufd xmm9, xmm8, 0x4E",
        "    vpaddd xmm8, xmm8, xmm9",
        "    vpshufd xmm9, xmm8, 0xB1",
        "    vpaddd xmm8, xmm8, xmm9",
        "    vmovd eax, xmm8",
        "    movsxd rax, eax",
        "    sub rax, r14",
        "    mov qword ptr [r13], rax",
        "    add rdi, r8",
        "    add r13, 8",
        "    dec rbx",
        f"    jnz {lbl_row1}",
        f"{lbl_done}:",
        "    vzeroupper",
        "    pop r14",
        "    pop r13",
        "    pop r12",
        f"    mov rax, {op_rows}",
    ))

    # Commit r = rows, restore XMMs & GPRs, jump to merged exit
    if spec.r_mem is not None:
        mslot = layout.memory(spec.r_mem)
        lines.append(f"    mov qword ptr {_mem_slot_addr(mslot.data.offset)}, rax")
        if (
            spec.r_mem not in getattr(emitter, "_entry_fully_initialized_memories", ())
            and spec.r_mem not in getattr(emitter, "_unobserved_init_memories", ())
        ):
            lines.append(f"    mov byte ptr {_mem_slot_addr(mslot.initialized.offset)}, 1")
    else:
        assert spec.r_reg is not None
        st_r = _store_to_reg_location(emitter, layout, spec.r_reg, "rax", xmm_save_bytes=xmm_bytes)
        if st_r:
            lines.append(st_r)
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


def _emit_load_f64_reg(
    emitter,
    layout: FrameLayout,
    reg: int,
    target_xmm: str,
    live_xmms: list[str],
) -> str:
    plan = emitter.current_plan
    phys = plan.physical_register(reg) if (emitter._physical_residence_active and plan is not None) else None
    if phys is not None and phys.startswith("xmm"):
        if phys in live_xmms:
            off = live_xmms.index(phys) * 16
            return f"    vmovsd {target_xmm}, qword ptr [rsp + {off}]" if off else f"    vmovsd {target_xmm}, qword ptr [rsp]"
        return f"    vmovapd {target_xmm}, {phys}"
    slot = layout.register(reg)
    return f"    vmovsd {target_xmm}, qword ptr {_mem_slot_addr(slot.value.offset)}"


def _emit_store_f64_reg(
    emitter,
    layout: FrameLayout,
    reg: int,
    src_xmm: str,
    live_xmms: list[str],
) -> str:
    plan = emitter.current_plan
    phys = plan.physical_register(reg) if (emitter._physical_residence_active and plan is not None) else None
    if phys is not None and phys.startswith("xmm"):
        if phys in live_xmms:
            off = live_xmms.index(phys) * 16
            return f"    vmovsd qword ptr [rsp + {off}], {src_xmm}" if off else f"    vmovsd qword ptr [rsp], {src_xmm}"
        return f"    vmovapd {phys}, {src_xmm}"
    slot = layout.register(reg)
    return f"    vmovsd qword ptr {_mem_slot_addr(slot.value.offset)}, {src_xmm}"


def match_rotated_f64_dot_loop(
    emitter,
    function: AssemblyFunction,
    cmp_ins: AssemblyInstruction,
    body_blk: AssemblyBlock,
) -> F64DotKernelSpec | None:
    """Match a 1-block rotated inner loop computing acc += a[[ba+]i] * b[[bb+]i] in f64 (incl. v*v)."""
    if (
        not emitter._compact_codegen
        or not emitter._budget_register_enabled
        or not emitter._physical_residence_active
        or emitter.current_plan is None
        or emitter.recoverable_error_handler is not None
    ):
        return None
    if cmp_ins.opcode is not AssemblyOpcode.TREL or cmp_ins.immediate != 2 or len(cmp_ins.registers) != 3:
        return None
    iv_reg, bound_reg = cmp_ins.registers[1], cmp_ins.registers[2]
    if function.type_of(iv_reg) is not AssemblyType.I64 or function.type_of(bound_reg) is not AssemblyType.I64:
        return None
    if iv_reg in emitter._initialization_tracking_registers or bound_reg in emitter._initialization_tracking_registers:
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
    if acc_reg == iv_reg or function.type_of(acc_reg) is not AssemblyType.F64:
        return None
    if acc_reg in emitter._initialization_tracking_registers:
        return None

    # Verify iv_ins is iv = iv + 1
    iv_other = iv_ins.registers[2] if iv_ins.registers[1] == iv_reg else (iv_ins.registers[1] if iv_ins.registers[2] == iv_reg else -1)
    c1_ins = defs.get(iv_other)
    if c1_ins is None or c1_ins.opcode is not AssemblyOpcode.TCONST or c1_ins.immediate != 1:
        return None

    prod_reg = acc_ins.registers[2] if acc_ins.registers[1] == acc_reg else acc_ins.registers[1]
    if def_counts.get(prod_reg) != 1:
        return None
    mul_ins = defs.get(prod_reg)
    if mul_ins is None or mul_ins.opcode is not AssemblyOpcode.TMUL or len(mul_ins.registers) != 3:
        return None

    op_a, op_b = mul_ins.registers[1], mul_ins.registers[2]
    load_a = defs.get(op_a)
    load_b = defs.get(op_b)
    if (
        load_a is None
        or load_b is None
        or load_a.opcode is not AssemblyOpcode.TSLOAD
        or load_b.opcode is not AssemblyOpcode.TSLOAD
        or load_a.reference_target is not AssemblyType.F64
        or load_b.reference_target is not AssemblyType.F64
    ):
        return None

    allowed_ids = {id(acc_ins), id(iv_ins), id(c1_ins), id(mul_ins), id(load_a), id(load_b)}
    for ld in (load_a, load_b):
        idx_r = ld.registers[3]
        if idx_r != iv_reg and idx_r in defs and defs[idx_r].opcode is AssemblyOpcode.TADD:
            allowed_ids.add(id(defs[idx_r]))
    for ins in insns:
        if id(ins) not in allowed_ids:
            return None

    _, a_ref, a_len, a_idx = load_a.registers
    _, b_ref, b_len, b_idx = load_b.registers
    ok_a, a_base = _match_affine_idx(a_idx, iv_reg, defs, written, function)
    ok_b, b_base = _match_affine_idx(b_idx, iv_reg, defs, written, function)
    if not (ok_a and ok_b):
        return None
    for req in (a_ref, a_len, b_ref, b_len):
        if req in written or req in emitter._initialization_tracking_registers:
            return None
    for opt in (a_base, b_base):
        if opt is not None and (opt in written or opt in emitter._initialization_tracking_registers):
            return None

    return F64DotKernelSpec(
        iv_reg=iv_reg,
        bound_reg=bound_reg,
        acc_reg=acc_reg,
        a_ref_reg=a_ref,
        a_len_reg=a_len,
        a_base_reg=a_base,
        b_ref_reg=b_ref,
        b_len_reg=b_len,
        b_base_reg=b_base,
        a_bounds_proven=bool(load_a.bounds_proven),
        b_bounds_proven=bool(load_b.bounds_proven),
    )


def emit_f64_dot_kernel(
    emitter,
    layout: FrameLayout,
    spec: F64DotKernelSpec,
    *,
    exit_mangled: str,
    scalar_fallback_mangled: str,
) -> list[str]:
    """Emit AVX2 f64x4 (8-wide unrolled) dot-product kernel for rotated single-block f64 loops."""
    seq = getattr(emitter, "_ternary_simd_seq", 0)
    emitter._ternary_simd_seq = seq + 1
    p = f".L__s3_f64dot_{seq}"

    live_xmms = _live_xmms_to_preserve(emitter, 4)
    xmm_bytes = 16 * len(live_xmms)

    lbl_gfail = f"{p}_gfail"
    lbl_v8 = f"{p}_v8"
    lbl_v4_chk = f"{p}_v4_chk"
    lbl_red = f"{p}_red"
    lbl_tail = f"{p}_tail"
    lbl_done = f"{p}_done"

    lines: list[str] = []
    lines.extend(_emit_push_gprs())
    if xmm_bytes > 0:
        lines.append(f"    sub rsp, {xmm_bytes}")
        for idx, xr in enumerate(live_xmms):
            off = idx * 16
            lines.append(f"    vmovdqu xmmword ptr [rsp + {off}], {xr}" if off else f"    vmovdqu xmmword ptr [rsp], {xr}")
    lines.extend(_emit_avx2_cached_check(emitter, p, lbl_gfail))

    op_iv = _reg_location_operand(emitter, layout, spec.iv_reg, xmm_save_bytes=xmm_bytes)
    op_bnd = _reg_location_operand(emitter, layout, spec.bound_reg, xmm_save_bytes=xmm_bytes)
    op_aref = _reg_location_operand(emitter, layout, spec.a_ref_reg, xmm_save_bytes=xmm_bytes)
    op_alen = _reg_location_operand(emitter, layout, spec.a_len_reg, xmm_save_bytes=xmm_bytes)
    op_bref = _reg_location_operand(emitter, layout, spec.b_ref_reg, xmm_save_bytes=xmm_bytes)
    op_blen = _reg_location_operand(emitter, layout, spec.b_len_reg, xmm_save_bytes=xmm_bytes)

    lines.extend((
        f"    mov rdx, {op_iv}",
        "    test rdx, rdx",
        f"    js {lbl_gfail}",
        f"    mov rcx, {op_bnd}",
        "    cmp rcx, rdx",
        f"    jle {lbl_gfail}",
    ))
    # Bounds & start pointer for slice a -> rdi
    if spec.a_base_reg is not None:
        op_ab = _reg_location_operand(emitter, layout, spec.a_base_reg, xmm_save_bytes=xmm_bytes)
        lines.append(f"    mov r8, {op_ab}")
        if not spec.a_bounds_proven:
            lines.extend((
                "    test r8, r8",
                f"    js {lbl_gfail}",
                f"    mov r10, {op_alen}",
                "    cmp r8, r10",
                f"    jg {lbl_gfail}",
                "    sub r10, r8",
                "    cmp rcx, r10",
                f"    jg {lbl_gfail}",
            ))
        lines.extend(("    add r8, rdx", f"    jo {lbl_gfail}"))
    else:
        if not spec.a_bounds_proven:
            lines.extend((f"    cmp rcx, {op_alen}", f"    jg {lbl_gfail}"))
        lines.append("    mov r8, rdx")

    # Bounds & start pointer for slice b -> rsi
    if spec.b_base_reg is not None:
        op_bb = _reg_location_operand(emitter, layout, spec.b_base_reg, xmm_save_bytes=xmm_bytes)
        lines.append(f"    mov r9, {op_bb}")
        if not spec.b_bounds_proven:
            lines.extend((
                "    test r9, r9",
                f"    js {lbl_gfail}",
                f"    mov r10, {op_blen}",
                "    cmp r9, r10",
                f"    jg {lbl_gfail}",
                "    sub r10, r9",
                "    cmp rcx, r10",
                f"    jg {lbl_gfail}",
            ))
        lines.extend(("    add r9, rdx", f"    jo {lbl_gfail}"))
    else:
        if not spec.b_bounds_proven:
            lines.extend((f"    cmp rcx, {op_blen}", f"    jg {lbl_gfail}"))
        lines.append("    mov r9, rdx")

    lines.extend((
        "    mov rbx, rcx",                # save bound in rbx
        "    sub rcx, rdx",                # n = bound - iv (> 0)
        f"    jo {lbl_gfail}",
        f"    mov rdi, {op_aref}",
        "    shl r8, 3",
        "    add rdi, r8",
        f"    mov rsi, {op_bref}",
        "    shl r9, 3",
        "    add rsi, r9",
        _emit_load_f64_reg(emitter, layout, spec.acc_reg, "xmm0", live_xmms),
        "    cmp rcx, 8",
        f"    jb {lbl_v4_chk}",
        "    .p2align 4, 0x90",
        f"{lbl_v8}:",
        "    vmovupd ymm2, ymmword ptr [rdi]",
        "    vmulpd ymm2, ymm2, ymmword ptr [rsi]",
        "    vaddsd xmm0, xmm0, xmm2",
        "    vunpckhpd xmm3, xmm2, xmm2",
        "    vaddsd xmm0, xmm0, xmm3",
        "    vextractf128 xmm2, ymm2, 1",
        "    vaddsd xmm0, xmm0, xmm2",
        "    vunpckhpd xmm3, xmm2, xmm2",
        "    vaddsd xmm0, xmm0, xmm3",
        "    vmovupd ymm2, ymmword ptr [rdi + 32]",
        "    vmulpd ymm2, ymm2, ymmword ptr [rsi + 32]",
        "    vaddsd xmm0, xmm0, xmm2",
        "    vunpckhpd xmm3, xmm2, xmm2",
        "    vaddsd xmm0, xmm0, xmm3",
        "    vextractf128 xmm2, ymm2, 1",
        "    vaddsd xmm0, xmm0, xmm2",
        "    vunpckhpd xmm3, xmm2, xmm2",
        "    vaddsd xmm0, xmm0, xmm3",
        "    add rdi, 64",
        "    add rsi, 64",
        "    sub rcx, 8",
        "    cmp rcx, 8",
        f"    jae {lbl_v8}",
        f"{lbl_v4_chk}:",
        "    cmp rcx, 4",
        f"    jb {lbl_red}",
        "    vmovupd ymm2, ymmword ptr [rdi]",
        "    vmulpd ymm2, ymm2, ymmword ptr [rsi]",
        "    vaddsd xmm0, xmm0, xmm2",
        "    vunpckhpd xmm3, xmm2, xmm2",
        "    vaddsd xmm0, xmm0, xmm3",
        "    vextractf128 xmm2, ymm2, 1",
        "    vaddsd xmm0, xmm0, xmm2",
        "    vunpckhpd xmm3, xmm2, xmm2",
        "    vaddsd xmm0, xmm0, xmm3",
        "    add rdi, 32",
        "    add rsi, 32",
        "    sub rcx, 4",
        f"{lbl_red}:",
        "    test rcx, rcx",
        f"    jz {lbl_done}",
        f"{lbl_tail}:",
        "    vmovsd xmm2, qword ptr [rdi]",
        "    vmulsd xmm2, xmm2, qword ptr [rsi]",
        "    vaddsd xmm0, xmm0, xmm2",
        "    add rdi, 8",
        "    add rsi, 8",
        "    dec rcx",
        f"    jnz {lbl_tail}",
        f"{lbl_done}:",
        _emit_store_f64_reg(emitter, layout, spec.acc_reg, "xmm0", live_xmms),
        "    vzeroupper",
    ))

    st_iv = _store_to_reg_location(emitter, layout, spec.iv_reg, "rbx", xmm_save_bytes=xmm_bytes)
    if st_iv:
        lines.append(st_iv)
    if xmm_bytes > 0:
        for idx, xr in enumerate(live_xmms):
            off = idx * 16
            lines.append(f"    vmovdqu {xr}, xmmword ptr [rsp + {off}]" if off else f"    vmovdqu {xr}, xmmword ptr [rsp]")
        lines.append(f"    add rsp, {xmm_bytes}")
    lines.extend(_emit_pop_gprs())
    lines.append(f"    jmp {exit_mangled}")

    lines.append(f"{lbl_gfail}:")
    if xmm_bytes > 0:
        for idx, xr in enumerate(live_xmms):
            off = idx * 16
            lines.append(f"    vmovdqu {xr}, xmmword ptr [rsp + {off}]" if off else f"    vmovdqu {xr}, xmmword ptr [rsp]")
        lines.append(f"    add rsp, {xmm_bytes}")
    lines.extend(_emit_pop_gprs())
    lines.append(f"    jmp {scalar_fallback_mangled}")
    return lines


def match_rotated_f64_axpy_loop(
    emitter,
    function: AssemblyFunction,
    cmp_ins: AssemblyInstruction,
    body_blk: AssemblyBlock,
) -> F64AxpyKernelSpec | None:
    """Match a 1-block rotated inner loop computing out[[bo+]i] = out[[bo+]i] + c * v[[bv+]i] in f64."""
    if (
        not emitter._compact_codegen
        or not emitter._budget_register_enabled
        or not emitter._physical_residence_active
        or emitter.current_plan is None
        or emitter.recoverable_error_handler is not None
    ):
        return None
    if cmp_ins.opcode is not AssemblyOpcode.TREL or cmp_ins.immediate != 2 or len(cmp_ins.registers) != 3:
        return None
    iv_reg, bound_reg = cmp_ins.registers[1], cmp_ins.registers[2]
    if function.type_of(iv_reg) is not AssemblyType.I64 or function.type_of(bound_reg) is not AssemblyType.I64:
        return None
    if iv_reg in emitter._initialization_tracking_registers or bound_reg in emitter._initialization_tracking_registers:
        return None

    insns = body_blk.instructions[:-1]
    if len(insns) < 6 or len(insns) > 16:
        return None

    defs: dict[int, AssemblyInstruction] = {}
    written: set[int] = set()
    stores: list[AssemblyInstruction] = []
    for ins in insns:
        if ins.opcode in {AssemblyOpcode.TCALL, AssemblyOpcode.TSTORE, AssemblyOpcode.TREFSTORE}:
            return None
        if ins.opcode is AssemblyOpcode.TSSTORE:
            stores.append(ins)
            continue
        if ins.registers:
            defs[ins.registers[0]] = ins
            written.add(ins.registers[0])

    if len(stores) != 1:
        return None
    st_ins = stores[0]
    if st_ins.reference_target is not AssemblyType.F64 or len(st_ins.registers) != 4:
        return None
    o_ref, o_len, o_idx_st, st_val = st_ins.registers

    # Find iv = iv + 1
    iv_ins = defs.get(iv_reg)
    if iv_ins is None or iv_ins.opcode is not AssemblyOpcode.TADD or len(iv_ins.registers) != 3:
        return None
    iv_other = iv_ins.registers[2] if iv_ins.registers[1] == iv_reg else (iv_ins.registers[1] if iv_ins.registers[2] == iv_reg else -1)
    c1_ins = defs.get(iv_other)
    if c1_ins is None or c1_ins.opcode is not AssemblyOpcode.TCONST or c1_ins.immediate != 1:
        return None

    # st_val = TADD(o_val, prod) where o_val = TSLOAD(o_ref, o_len, o_idx_ld) and prod = TMUL(c_reg, v_val)
    add_ins = defs.get(st_val)
    if add_ins is None or add_ins.opcode is not AssemblyOpcode.TADD or len(add_ins.registers) != 3:
        return None
    a1, a2 = add_ins.registers[1], add_ins.registers[2]
    d1, d2 = defs.get(a1), defs.get(a2)
    if d1 is not None and d1.opcode is AssemblyOpcode.TSLOAD and d2 is not None and d2.opcode is AssemblyOpcode.TMUL:
        o_load, mul_ins = d1, d2
    elif d2 is not None and d2.opcode is AssemblyOpcode.TSLOAD and d1 is not None and d1.opcode is AssemblyOpcode.TMUL:
        o_load, mul_ins = d2, d1
    else:
        return None
    if o_load.reference_target is not AssemblyType.F64 or o_load.registers[1] != o_ref or o_load.registers[2] != o_len:
        return None

    ok_o1, o_base1 = _match_affine_idx(o_idx_st, iv_reg, defs, written, function)
    ok_o2, o_base2 = _match_affine_idx(o_load.registers[3], iv_reg, defs, written, function)
    if not (ok_o1 and ok_o2 and o_base1 == o_base2):
        return None

    m1, m2 = mul_ins.registers[1], mul_ins.registers[2]
    dm1, dm2 = defs.get(m1), defs.get(m2)
    if dm1 is not None and dm1.opcode is AssemblyOpcode.TSLOAD and m2 not in written:
        v_load, c_reg = dm1, m2
    elif dm2 is not None and dm2.opcode is AssemblyOpcode.TSLOAD and m1 not in written:
        v_load, c_reg = dm2, m1
    else:
        return None
    if v_load.reference_target is not AssemblyType.F64 or function.type_of(c_reg) is not AssemblyType.F64:
        return None
    if c_reg in emitter._initialization_tracking_registers:
        return None

    _, v_ref, v_len, v_idx = v_load.registers
    ok_v, v_base = _match_affine_idx(v_idx, iv_reg, defs, written, function)
    if not ok_v:
        return None

    allowed_ids = {id(st_ins), id(iv_ins), id(c1_ins), id(add_ins), id(o_load), id(mul_ins), id(v_load)}
    for idx_r in (o_idx_st, o_load.registers[3], v_idx):
        if idx_r != iv_reg and idx_r in defs and defs[idx_r].opcode is AssemblyOpcode.TADD:
            allowed_ids.add(id(defs[idx_r]))
    for ins in insns:
        if id(ins) not in allowed_ids:
            return None

    for req in (o_ref, o_len, v_ref, v_len):
        if req in written or req in emitter._initialization_tracking_registers:
            return None
    for opt in (o_base1, v_base):
        if opt is not None and (opt in written or opt in emitter._initialization_tracking_registers):
            return None

    return F64AxpyKernelSpec(
        iv_reg=iv_reg,
        bound_reg=bound_reg,
        c_reg=c_reg,
        o_ref_reg=o_ref,
        o_len_reg=o_len,
        o_base_reg=o_base1,
        v_ref_reg=v_ref,
        v_len_reg=v_len,
        v_base_reg=v_base,
        o_bounds_proven=bool(o_load.bounds_proven and st_ins.bounds_proven),
        v_bounds_proven=bool(v_load.bounds_proven),
    )


def emit_f64_axpy_kernel(
    emitter,
    layout: FrameLayout,
    spec: F64AxpyKernelSpec,
    *,
    exit_mangled: str,
    scalar_fallback_mangled: str,
) -> list[str]:
    """Emit AVX2 f64x4 (8-wide unrolled) AXPY kernel for rotated single-block f64 loops."""
    seq = getattr(emitter, "_ternary_simd_seq", 0)
    emitter._ternary_simd_seq = seq + 1
    p = f".L__s3_f64axpy_{seq}"

    live_xmms = _live_xmms_to_preserve(emitter, 4)
    xmm_bytes = 16 * len(live_xmms)

    lbl_gfail = f"{p}_gfail"
    lbl_no_ov = f"{p}_no_ov"
    lbl_v8 = f"{p}_v8"
    lbl_v4_chk = f"{p}_v4_chk"
    lbl_tail_chk = f"{p}_tail_chk"
    lbl_tail = f"{p}_tail"
    lbl_done = f"{p}_done"

    lines: list[str] = []
    lines.extend(_emit_push_gprs())
    if xmm_bytes > 0:
        lines.append(f"    sub rsp, {xmm_bytes}")
        for idx, xr in enumerate(live_xmms):
            off = idx * 16
            lines.append(f"    vmovdqu xmmword ptr [rsp + {off}], {xr}" if off else f"    vmovdqu xmmword ptr [rsp], {xr}")
    lines.extend(_emit_avx2_cached_check(emitter, p, lbl_gfail))

    op_iv = _reg_location_operand(emitter, layout, spec.iv_reg, xmm_save_bytes=xmm_bytes)
    op_bnd = _reg_location_operand(emitter, layout, spec.bound_reg, xmm_save_bytes=xmm_bytes)
    op_oref = _reg_location_operand(emitter, layout, spec.o_ref_reg, xmm_save_bytes=xmm_bytes)
    op_olen = _reg_location_operand(emitter, layout, spec.o_len_reg, xmm_save_bytes=xmm_bytes)
    op_vref = _reg_location_operand(emitter, layout, spec.v_ref_reg, xmm_save_bytes=xmm_bytes)
    op_vlen = _reg_location_operand(emitter, layout, spec.v_len_reg, xmm_save_bytes=xmm_bytes)

    lines.extend((
        f"    mov rdx, {op_iv}",
        "    test rdx, rdx",
        f"    js {lbl_gfail}",
        f"    mov rcx, {op_bnd}",
        "    cmp rcx, rdx",
        f"    jle {lbl_gfail}",
    ))
    if spec.o_base_reg is not None:
        op_ob = _reg_location_operand(emitter, layout, spec.o_base_reg, xmm_save_bytes=xmm_bytes)
        lines.append(f"    mov r8, {op_ob}")
        if not spec.o_bounds_proven:
            lines.extend((
                "    test r8, r8",
                f"    js {lbl_gfail}",
                f"    mov r10, {op_olen}",
                "    cmp r8, r10",
                f"    jg {lbl_gfail}",
                "    sub r10, r8",
                "    cmp rcx, r10",
                f"    jg {lbl_gfail}",
            ))
        lines.extend(("    add r8, rdx", f"    jo {lbl_gfail}"))
    else:
        if not spec.o_bounds_proven:
            lines.extend((f"    cmp rcx, {op_olen}", f"    jg {lbl_gfail}"))
        lines.append("    mov r8, rdx")

    if spec.v_base_reg is not None:
        op_vb = _reg_location_operand(emitter, layout, spec.v_base_reg, xmm_save_bytes=xmm_bytes)
        lines.append(f"    mov r9, {op_vb}")
        if not spec.v_bounds_proven:
            lines.extend((
                "    test r9, r9",
                f"    js {lbl_gfail}",
                f"    mov r10, {op_vlen}",
                "    cmp r9, r10",
                f"    jg {lbl_gfail}",
                "    sub r10, r9",
                "    cmp rcx, r10",
                f"    jg {lbl_gfail}",
            ))
        lines.extend(("    add r9, rdx", f"    jo {lbl_gfail}"))
    else:
        if not spec.v_bounds_proven:
            lines.extend((f"    cmp rcx, {op_vlen}", f"    jg {lbl_gfail}"))
        lines.append("    mov r9, rdx")

    lines.extend((
        "    mov rbx, rcx",                # save bound in rbx
        "    sub rcx, rdx",                # n = bound - iv (> 0)
        f"    jo {lbl_gfail}",
        f"    mov rdi, {op_oref}",
        "    shl r8, 3",
        "    add rdi, r8",                 # out ptr
        f"    mov rsi, {op_vref}",
        "    shl r9, 3",
        "    add rsi, r9",                 # v ptr
        # Aliasing check: allow exact same ptr or disjoint ranges
        "    cmp rdi, rsi",
        f"    je {lbl_no_ov}",
        "    mov r10, rcx",
        "    shl r10, 3",
        "    lea r11, [rdi + r10]",        # o_end
        "    lea r10, [rsi + r10]",        # v_end
        "    cmp rdi, r10",
        f"    jae {lbl_no_ov}",
        "    cmp rsi, r11",
        f"    jb {lbl_gfail}",
        f"{lbl_no_ov}:",
        _emit_load_f64_reg(emitter, layout, spec.c_reg, "xmm4", live_xmms),
        "    vbroadcastsd ymm4, xmm4",
        "    cmp rcx, 8",
        f"    jb {lbl_v4_chk}",
        "    .p2align 4, 0x90",
        f"{lbl_v8}:",
        "    vmovupd ymm0, ymmword ptr [rdi]",
        "    vmulpd ymm2, ymm4, ymmword ptr [rsi]",
        "    vaddpd ymm0, ymm0, ymm2",
        "    vmovupd ymmword ptr [rdi], ymm0",
        "    vmovupd ymm1, ymmword ptr [rdi + 32]",
        "    vmulpd ymm3, ymm4, ymmword ptr [rsi + 32]",
        "    vaddpd ymm1, ymm1, ymm3",
        "    vmovupd ymmword ptr [rdi + 32], ymm1",
        "    add rdi, 64",
        "    add rsi, 64",
        "    sub rcx, 8",
        "    cmp rcx, 8",
        f"    jae {lbl_v8}",
        f"{lbl_v4_chk}:",
        "    cmp rcx, 4",
        f"    jb {lbl_tail_chk}",
        "    vmovupd ymm0, ymmword ptr [rdi]",
        "    vmulpd ymm2, ymm4, ymmword ptr [rsi]",
        "    vaddpd ymm0, ymm0, ymm2",
        "    vmovupd ymmword ptr [rdi], ymm0",
        "    add rdi, 32",
        "    add rsi, 32",
        "    sub rcx, 4",
        f"{lbl_tail_chk}:",
        "    test rcx, rcx",
        f"    jz {lbl_done}",
        f"{lbl_tail}:",
        "    vmovsd xmm0, qword ptr [rsi]",
        "    vmulsd xmm0, xmm0, xmm4",
        "    vaddsd xmm0, xmm0, qword ptr [rdi]",
        "    vmovsd qword ptr [rdi], xmm0",
        "    add rdi, 8",
        "    add rsi, 8",
        "    dec rcx",
        f"    jnz {lbl_tail}",
        f"{lbl_done}:",
        "    vzeroupper",
    ))

    st_iv = _store_to_reg_location(emitter, layout, spec.iv_reg, "rbx", xmm_save_bytes=xmm_bytes)
    if st_iv:
        lines.append(st_iv)
    if xmm_bytes > 0:
        for idx, xr in enumerate(live_xmms):
            off = idx * 16
            lines.append(f"    vmovdqu {xr}, xmmword ptr [rsp + {off}]" if off else f"    vmovdqu {xr}, xmmword ptr [rsp]")
        lines.append(f"    add rsp, {xmm_bytes}")
    lines.extend(_emit_pop_gprs())
    lines.append(f"    jmp {exit_mangled}")

    lines.append(f"{lbl_gfail}:")
    if xmm_bytes > 0:
        for idx, xr in enumerate(live_xmms):
            off = idx * 16
            lines.append(f"    vmovdqu {xr}, xmmword ptr [rsp + {off}]" if off else f"    vmovdqu {xr}, xmmword ptr [rsp]")
        lines.append(f"    add rsp, {xmm_bytes}")
    lines.extend(_emit_pop_gprs())
    lines.append(f"    jmp {scalar_fallback_mangled}")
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
    if "bitnet2b_2d" in flags:
        lines.extend((
            ".p2align 5",
            "__s3_bn2b_mul14:",
            "    .word 16384, 4096, 1024, 256, 16384, 4096, 1024, 256, 16384, 4096, 1024, 256, 16384, 4096, 1024, 256",
        ))
    if "bitnet2b_v170" in flags:
        lines.extend((
            ".p2align 5",
            "__s3_bn2b_m3_u8:",
            "    .byte " + ", ".join(["3"] * 32),
            ".p2align 5",
            "__s3_bn2b_127_i16:",
            "    .word " + ", ".join(["127"] * 16),
            ".p2align 5",
            "__s3_bn2b_364_i16:",
            "    .word " + ", ".join(["364"] * 16),
        ))
    if "bitnet2b_v180" in flags:
        from .bitnet_avx512_v180 import render_v180_simd_rodata
        lines.extend(render_v180_simd_rodata())
    if "f64_v170" in flags:
        from .vector_kernels_v170 import render_v170_simd_rodata
        lines.extend(render_v170_simd_rodata(flags))
    lines.append("")
    return lines
