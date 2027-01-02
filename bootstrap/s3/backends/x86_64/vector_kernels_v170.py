"""S3 v1.7.0 structural x86-64 AVX2/FMA3 vector kernels.

Accelerates the remaining non-BitNet Transformer & scientific hot loops:
  1. 2D 4-row register-blocked FMA3 f64 MatVec (lm_head_tied_off)
  2. 8-wide branchless f64 AbsMax reduction (f64_abs + f64_max)
  3. 8-wide branchless f64 -> tryte quantization (f64_copysign + min/max + vcvttpd2dq + vpackssdw)
  4. 8-wide f64 RMSNorm scale-mul (out = x * s * g)
  5. 4-wide i64 -> f64 scale-store & FMA3 scale-add (exact i32 fast-path + 64-bit fallback)
  6. 4-wide branchless i64 -> f64 ReLU^2 gate (exact i32 fast-path + 64-bit fallback)

All kernels preserve exact S3 instruction-budget accounting, slice bounds, aliasing
semantics, NaN/Inf trap behavior, and scalar fallback when AVX2/FMA3 is absent.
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
from .ternary_simd import (
    _emit_avx2_cached_check,
    _emit_load_f64_reg,
    _emit_pop_gprs,
    _emit_push_gprs,
    _emit_store_f64_reg,
    _live_xmms_to_preserve,
    _match_affine_idx,
    _mem_slot_addr,
    _reg_location_operand,
    _store_to_reg_location,
    match_rotated_f64_dot_loop,
)


def emit_fma_cached_check(emitter, lbl_prefix: str, fallback_lbl: str) -> list[str]:
    """Check cached AVX2+FMA3 support in .bss (__s3_cpu_cap_fma); jump to fallback_lbl if absent."""
    emitter._vec_cpu_cache_symbols.add("__s3_cpu_cap_fma")
    cached_lbl = f"{lbl_prefix}_fma_cached"
    fail_lbl = f"{lbl_prefix}_fma_fail"
    done_lbl = f"{lbl_prefix}_fma_done"
    return [
        "    movzx eax, byte ptr [rip + __s3_cpu_cap_fma]",
        "    test eax, eax",
        f"    jnz {cached_lbl}",
        "    push rbx",
        "    push rcx",
        "    push rdx",
        "    mov eax, 1",
        "    cpuid",
        "    mov r10d, ecx",
        "    and r10d, 0x18001000",
        "    cmp r10d, 0x18001000",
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
        "    mov byte ptr [rip + __s3_cpu_cap_fma], al",
        "    pop rdx",
        "    pop rcx",
        "    pop rbx",
        f"{cached_lbl}:",
        "    cmp eax, 2",
        f"    jne {fallback_lbl}",
    ]


def _check_rotated_loop_preconditions(
    emitter,
    function: AssemblyFunction,
    cmp_ins: AssemblyInstruction,
) -> tuple[int, int] | None:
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
    return iv_reg, bound_reg


def _match_iv_inc_by_1(iv_reg: int, defs: dict[int, AssemblyInstruction]) -> tuple[AssemblyInstruction, AssemblyInstruction] | None:
    iv_ins = defs.get(iv_reg)
    if iv_ins is None or iv_ins.opcode is not AssemblyOpcode.TADD or len(iv_ins.registers) != 3:
        return None
    iv_other = (
        iv_ins.registers[2]
        if iv_ins.registers[1] == iv_reg
        else (iv_ins.registers[1] if iv_ins.registers[2] == iv_reg else -1)
    )
    c1_ins = defs.get(iv_other)
    if c1_ins is None or c1_ins.opcode is not AssemblyOpcode.TCONST or c1_ins.immediate != 1:
        return None
    return iv_ins, c1_ins


def _emit_bounds_and_ptr(
    emitter,
    layout: FrameLayout,
    ref_reg: int,
    len_reg: int,
    base_reg: int | None,
    bounds_proven: bool,
    *,
    ptr_gpr: str,
    elem_shift: int,
    lbl_gfail: str,
    xmm_bytes: int,
    scratch_idx_gpr: str = "r8",
) -> list[str]:
    """Emit slice bounds check (rdx=iv, rcx=bound) and compute ptr_gpr = &slice[(base+)iv]."""
    op_ref = _reg_location_operand(emitter, layout, ref_reg, xmm_save_bytes=xmm_bytes)
    op_len = _reg_location_operand(emitter, layout, len_reg, xmm_save_bytes=xmm_bytes)
    out: list[str] = []
    if base_reg is not None:
        op_b = _reg_location_operand(emitter, layout, base_reg, xmm_save_bytes=xmm_bytes)
        out.append(f"    mov {scratch_idx_gpr}, {op_b}")
        if not bounds_proven:
            out.extend((
                f"    test {scratch_idx_gpr}, {scratch_idx_gpr}",
                f"    js {lbl_gfail}",
                f"    mov r10, {op_len}",
                f"    cmp {scratch_idx_gpr}, r10",
                f"    jg {lbl_gfail}",
                f"    sub r10, {scratch_idx_gpr}",
                "    cmp rcx, r10",
                f"    jg {lbl_gfail}",
            ))
        out.extend((f"    add {scratch_idx_gpr}, rdx", f"    jo {lbl_gfail}"))
    else:
        if not bounds_proven:
            out.extend((f"    cmp rcx, {op_len}", f"    jg {lbl_gfail}"))
        out.append(f"    mov {scratch_idx_gpr}, rdx")
    out.append(f"    mov {ptr_gpr}, {op_ref}")
    if elem_shift > 0:
        out.append(f"    shl {scratch_idx_gpr}, {elem_shift}")
    out.append(f"    add {ptr_gpr}, {scratch_idx_gpr}")
    return out


def _emit_non_overlap_guard(
    dst_ptr: str,
    src_ptr: str,
    byte_len_expr_gpr: str,
    lbl_ok: str,
    lbl_fail: str,
    *,
    allow_equal: bool,
) -> list[str]:
    """Jump to lbl_fail if [dst_ptr, dst_ptr+len) overlaps [src_ptr, src_ptr+len)."""
    out: list[str] = []
    if allow_equal:
        out.extend((f"    cmp {dst_ptr}, {src_ptr}", f"    je {lbl_ok}"))
    out.extend((
        f"    lea r11, [{dst_ptr} + {byte_len_expr_gpr}]",
        f"    lea r10, [{src_ptr} + {byte_len_expr_gpr}]",
        f"    cmp {dst_ptr}, r10",
        f"    jae {lbl_ok}",
        f"    cmp {src_ptr}, r11",
        f"    jb {lbl_fail}",
        f"{lbl_ok}:",
    ))
    return out


def _emit_epilogue_and_gfail(
    emitter,
    layout: FrameLayout,
    iv_reg: int,
    live_xmms: list[str],
    xmm_bytes: int,
    exit_mangled: str,
    scalar_fallback_mangled: str,
    lbl_gfail: str,
    *,
    extra_commit_lines: list[str] | None = None,
) -> list[str]:
    lines: list[str] = []
    if extra_commit_lines:
        lines.extend(extra_commit_lines)
    lines.append("    vzeroupper")
    st_iv = _store_to_reg_location(emitter, layout, iv_reg, "rbx", xmm_save_bytes=xmm_bytes)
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


# =============================================================================
# 1. 2D 4-Row FMA3 f64 MatVec (lm_head_tied_off)
# =============================================================================


@dataclass(frozen=True, slots=True)
class F64MatvecSpec:
    r_reg: int
    rows_reg: int
    cols_reg: int
    x_ref_reg: int
    x_len_reg: int
    x_off_reg: int | None
    w_ref_reg: int
    w_len_reg: int
    w_off_reg: int | None
    y_ref_reg: int
    y_len_reg: int
    y_off_reg: int | None
    exit_label: str
    inner_iter_weight: int
    fixed_row_weight: int
    exit_cond_weight: int


def match_f64_matvec_loop(
    emitter,
    function: AssemblyFunction,
    r_cond_blk: AssemblyBlock,
    block_by_label: dict[str, AssemblyBlock],
    by_block: dict[str, int],
) -> F64MatvecSpec | None:
    """Match 2D f64 MatVec: for r in 0..rows: y[[yo+]r] = dot(x[[xo+]0..cols], w[[wo+]r*cols..])."""
    if (
        not emitter._compact_codegen
        or not emitter._budget_register_enabled
        or not emitter._physical_residence_active
        or emitter.current_plan is None
        or emitter.recoverable_error_handler is not None
    ):
        return None
    if len(r_cond_blk.instructions) != 2:
        return None
    r_cmp, r_br = r_cond_blk.instructions
    if r_cmp.opcode is not AssemblyOpcode.TREL or r_cmp.immediate != 2 or len(r_cmp.registers) != 3:
        return None
    if r_br.opcode is not AssemblyOpcode.TBR3 or len(r_br.labels) != 3:
        return None
    r_reg, rows_reg = r_cmp.registers[1], r_cmp.registers[2]
    if function.type_of(r_reg) is not AssemblyType.I64 or function.type_of(rows_reg) is not AssemblyType.I64:
        return None
    if r_reg in emitter._initialization_tracking_registers or rows_reg in emitter._initialization_tracking_registers:
        return None

    r_body_lbl, r_ex0, r_ex1 = r_br.labels
    # Resolve merged outer exit
    def _follow_jmp(lbl: str) -> str:
        b = block_by_label.get(lbl)
        if b is not None and len(b.instructions) == 1 and b.instructions[0].opcode is AssemblyOpcode.TJMP:
            return b.instructions[0].labels[0]
        return lbl

    r_exit_lbl = _follow_jmp(r_ex0)
    if _follow_jmp(r_ex1) != r_exit_lbl:
        return None
    r_body = block_by_label.get(r_body_lbl)
    if r_body is None or not r_body.instructions or r_body.instructions[-1].opcode is not AssemblyOpcode.TJMP:
        return None

    # Parse outer body: eb = [w_off +] r * cols; acc = 0.0; k = 0; jmp (guard_chain ->) k_cond
    eb_reg: int | None = None
    cols_reg: int | None = None
    w_off_reg: int | None = None
    acc_reg: int | None = None
    k_reg: int | None = None
    mul_defs: dict[int, tuple[int, int]] = {}
    for ins in r_body.instructions[:-1]:
        if ins.opcode is AssemblyOpcode.TMUL and len(ins.registers) == 3:
            dst, a, b = ins.registers
            if a == r_reg:
                mul_defs[dst] = (a, b)
                eb_reg, cols_reg = dst, b
            elif b == r_reg:
                mul_defs[dst] = (b, a)
                eb_reg, cols_reg = dst, a
            else:
                return None
        elif ins.opcode is AssemblyOpcode.TADD and len(ins.registers) == 3:
            dst, a, b = ins.registers
            if a in mul_defs:
                eb_reg, w_off_reg = dst, b
            elif b in mul_defs:
                eb_reg, w_off_reg = dst, a
            else:
                return None
        elif ins.opcode is AssemblyOpcode.TCONST and len(ins.registers) == 1:
            dst = ins.registers[0]
            ty = function.type_of(dst)
            if ty is AssemblyType.F64 and ins.immediate == 0.0:
                acc_reg = dst
            elif ty is AssemblyType.I64 and ins.immediate == 0:
                k_reg = dst
            else:
                return None
        elif ins.opcode is AssemblyOpcode.TMOV and len(ins.registers) == 2:
            dst, src = ins.registers
            if src == eb_reg:
                eb_reg = dst
            else:
                return None
        else:
            return None

    if eb_reg is None or cols_reg is None or acc_reg is None or k_reg is None:
        return None

    # Walk optional __hp03_guard_* chain to k_cond
    def _blk_w(lbl: str) -> int:
        return sum(seg.logical_weight for seg in by_block.get(lbl, ()))

    guard_w = 0
    cur_lbl = r_body.instructions[-1].labels[0]
    visited: set[str] = set()
    while cur_lbl.startswith("__hp03_guard_") and cur_lbl not in visited:
        visited.add(cur_lbl)
        gblk = block_by_label.get(cur_lbl)
        if gblk is None or not gblk.instructions or gblk.instructions[-1].opcode is not AssemblyOpcode.TBR3:
            return None
        guard_w += _blk_w(cur_lbl)
        cur_lbl = gblk.instructions[-1].labels[0]

    k_cond = block_by_label.get(cur_lbl)
    if k_cond is None or len(k_cond.instructions) != 2:
        return None
    k_cmp, k_br = k_cond.instructions
    if k_cmp.opcode is not AssemblyOpcode.TREL or k_cmp.immediate != 2 or len(k_cmp.registers) != 3:
        return None
    if k_cmp.registers[1] != k_reg or k_cmp.registers[2] != cols_reg:
        return None
    if k_br.opcode is not AssemblyOpcode.TBR3 or len(k_br.labels) != 3:
        return None
    k_body_lbl, k_ex0, k_ex1 = k_br.labels
    k_body = block_by_label.get(k_body_lbl)
    if k_body is None or not k_body.instructions or k_body.instructions[-1].opcode is not AssemblyOpcode.TJMP:
        return None
    if k_body.instructions[-1].labels[0] != cur_lbl:
        return None

    dot_spec = match_rotated_f64_dot_loop(emitter, function, k_cmp, k_body)
    if dot_spec is None or dot_spec.acc_reg != acc_reg or dot_spec.iv_reg != k_reg or dot_spec.bound_reg != cols_reg:
        return None

    # Identify which operand of dot uses eb_reg (matrix row) vs invariant x_off (vector)
    if dot_spec.b_base_reg == eb_reg and dot_spec.a_base_reg != eb_reg:
        x_ref, x_len, x_off = dot_spec.a_ref_reg, dot_spec.a_len_reg, dot_spec.a_base_reg
        w_ref, w_len = dot_spec.b_ref_reg, dot_spec.b_len_reg
    elif dot_spec.a_base_reg == eb_reg and dot_spec.b_base_reg != eb_reg:
        x_ref, x_len, x_off = dot_spec.b_ref_reg, dot_spec.b_len_reg, dot_spec.b_base_reg
        w_ref, w_len = dot_spec.a_ref_reg, dot_spec.a_len_reg
    else:
        return None

    # Check inner exit -> outer latch: y[[y_off+]r] = acc; r = r + 1; jmp r_cond
    latch_lbl = _follow_jmp(k_ex0)
    if _follow_jmp(k_ex1) != latch_lbl:
        return None
    latch_blk = block_by_label.get(latch_lbl)
    if latch_blk is None or not latch_blk.instructions or latch_blk.instructions[-1].opcode is not AssemblyOpcode.TJMP:
        return None
    if latch_blk.instructions[-1].labels[0] != r_cond_blk.label:
        return None

    latch_defs: dict[int, AssemblyInstruction] = {}
    st_ins: AssemblyInstruction | None = None
    for ins in latch_blk.instructions[:-1]:
        if ins.opcode is AssemblyOpcode.TSSTORE:
            if st_ins is not None:
                return None
            st_ins = ins
        elif ins.opcode in {AssemblyOpcode.TCONST, AssemblyOpcode.TADD} and ins.registers:
            latch_defs[ins.registers[0]] = ins
        else:
            return None
    if st_ins is None or st_ins.reference_target is not AssemblyType.F64 or len(st_ins.registers) != 4:
        return None
    y_ref, y_len, y_idx, y_val = st_ins.registers
    if y_val != acc_reg:
        return None
    ok_y, y_off = _match_affine_idx(y_idx, r_reg, latch_defs, {r_reg}, function)
    if not ok_y:
        return None
    if _match_iv_inc_by_1(r_reg, latch_defs) is None:
        return None

    for req in (cols_reg, x_ref, x_len, w_ref, w_len, y_ref, y_len):
        if req in emitter._initialization_tracking_registers:
            return None
    for opt in (x_off, w_off_reg, y_off):
        if opt is not None and opt in emitter._initialization_tracking_registers:
            return None

    # Ensure acc_reg, k_reg, eb_reg are NOT used after outer loop exit (BFS from r_exit_lbl)
    dead_after = {acc_reg, k_reg, eb_reg}
    seen_exit: set[str] = set()
    stack = [r_exit_lbl]
    while stack:
        lbl = stack.pop()
        if lbl in seen_exit:
            continue
        seen_exit.add(lbl)
        blk = block_by_label.get(lbl)
        if blk is None:
            continue
        for ins in blk.instructions:
            if any(r in dead_after for r in ins.registers):
                return None
            for nxt in ins.labels:
                if nxt not in seen_exit:
                    stack.append(nxt)

    inner_iter_w = _blk_w(cur_lbl) + _blk_w(k_body_lbl)
    k_exit_w = _blk_w(cur_lbl) + _blk_w(k_ex0)
    fixed_row_w = (
        _blk_w(r_cond_blk.label)
        + _blk_w(r_body_lbl)
        + guard_w
        + k_exit_w
        + _blk_w(latch_lbl)
    )
    exit_cond_w = _blk_w(r_cond_blk.label) + _blk_w(r_ex0)
    return F64MatvecSpec(
        r_reg=r_reg,
        rows_reg=rows_reg,
        cols_reg=cols_reg,
        x_ref_reg=x_ref,
        x_len_reg=x_len,
        x_off_reg=x_off,
        w_ref_reg=w_ref,
        w_len_reg=w_len,
        w_off_reg=w_off_reg,
        y_ref_reg=y_ref,
        y_len_reg=y_len,
        y_off_reg=y_off,
        exit_label=r_exit_lbl,
        inner_iter_weight=inner_iter_w,
        fixed_row_weight=fixed_row_w,
        exit_cond_weight=exit_cond_w,
    )


def emit_f64_matvec_kernel(
    emitter,
    layout: FrameLayout,
    spec: F64MatvecSpec,
    *,
    exit_mangled: str,
) -> list[str]:
    """Emit 2D 4-row register-blocked FMA3 f64 MatVec kernel with hoisted bounds & exact budget."""
    seq = getattr(emitter, "_ternary_simd_seq", 0)
    emitter._ternary_simd_seq = seq + 1
    p = f".L__s3_f64mv_{seq}"

    live_xmms = _live_xmms_to_preserve(emitter, 7)
    xmm_bytes = 16 * len(live_xmms)

    lbl_gfail = f"{p}_gfail"
    lbl_row4 = f"{p}_row4"
    lbl_k4 = f"{p}_k4"
    lbl_k4_tail_chk = f"{p}_k4_tchk"
    lbl_k4_tail = f"{p}_k4_t"
    lbl_k4_red = f"{p}_k4_red"
    lbl_tail_chk = f"{p}_tail_chk"
    lbl_row1 = f"{p}_row1"
    lbl_k1 = f"{p}_k1"
    lbl_k1_tchk = f"{p}_k1_tchk"
    lbl_k1_tail = f"{p}_k1_t"
    lbl_k1_red = f"{p}_k1_red"
    lbl_done = f"{p}_done"

    lines: list[str] = []
    lines.extend(_emit_push_gprs())
    if xmm_bytes > 0:
        lines.append(f"    sub rsp, {xmm_bytes}")
        for idx, xr in enumerate(live_xmms):
            off = idx * 16
            lines.append(f"    vmovdqu xmmword ptr [rsp + {off}], {xr}" if off else f"    vmovdqu xmmword ptr [rsp], {xr}")
    lines.extend(emit_fma_cached_check(emitter, p, lbl_gfail))

    op_r = _reg_location_operand(emitter, layout, spec.r_reg, xmm_save_bytes=xmm_bytes)
    op_rows = _reg_location_operand(emitter, layout, spec.rows_reg, xmm_save_bytes=xmm_bytes)
    op_cols = _reg_location_operand(emitter, layout, spec.cols_reg, xmm_save_bytes=xmm_bytes)
    op_xref = _reg_location_operand(emitter, layout, spec.x_ref_reg, xmm_save_bytes=xmm_bytes)
    op_xlen = _reg_location_operand(emitter, layout, spec.x_len_reg, xmm_save_bytes=xmm_bytes)
    op_wref = _reg_location_operand(emitter, layout, spec.w_ref_reg, xmm_save_bytes=xmm_bytes)
    op_wlen = _reg_location_operand(emitter, layout, spec.w_len_reg, xmm_save_bytes=xmm_bytes)
    op_yref = _reg_location_operand(emitter, layout, spec.y_ref_reg, xmm_save_bytes=xmm_bytes)
    op_ylen = _reg_location_operand(emitter, layout, spec.y_len_reg, xmm_save_bytes=xmm_bytes)

    lines.extend((
        f"    mov rdx, {op_r}",
        "    test rdx, rdx",
        f"    js {lbl_gfail}",
        f"    mov rbx, {op_rows}",
        "    cmp rbx, rdx",
        f"    jle {lbl_gfail}",
        f"    mov rcx, {op_cols}",
        "    test rcx, rcx",
        f"    jle {lbl_gfail}",
    ))
    # x bounds: x_off + cols <= x_len
    if spec.x_off_reg is not None:
        op_xo = _reg_location_operand(emitter, layout, spec.x_off_reg, xmm_save_bytes=xmm_bytes)
        lines.extend((
            f"    mov r8, {op_xo}",
            "    test r8, r8",
            f"    js {lbl_gfail}",
            "    mov r10, r8",
            "    add r10, rcx",
            f"    jo {lbl_gfail}",
            f"    cmp r10, {op_xlen}",
            f"    jg {lbl_gfail}",
        ))
    else:
        lines.extend(("    xor r8d, r8d", f"    cmp rcx, {op_xlen}", f"    jg {lbl_gfail}"))
    # w bounds: w_off + rows * cols <= w_len
    lines.extend(("    mov rax, rbx", "    imul rax, rcx", f"    jo {lbl_gfail}"))
    if spec.w_off_reg is not None:
        op_wo = _reg_location_operand(emitter, layout, spec.w_off_reg, xmm_save_bytes=xmm_bytes)
        lines.extend((
            f"    mov r9, {op_wo}",
            "    test r9, r9",
            f"    js {lbl_gfail}",
            "    mov r10, r9",
            "    add r10, rax",
            f"    jo {lbl_gfail}",
            f"    cmp r10, {op_wlen}",
            f"    jg {lbl_gfail}",
        ))
    else:
        lines.extend(("    xor r9d, r9d", f"    cmp rax, {op_wlen}", f"    jg {lbl_gfail}"))
    # y bounds: y_off + rows <= y_len
    if spec.y_off_reg is not None:
        op_yo = _reg_location_operand(emitter, layout, spec.y_off_reg, xmm_save_bytes=xmm_bytes)
        lines.extend((
            f"    mov r10, {op_yo}",
            "    test r10, r10",
            f"    js {lbl_gfail}",
            "    mov r11, r10",
            "    add r11, rbx",
            f"    jo {lbl_gfail}",
            f"    cmp r11, {op_ylen}",
            f"    jg {lbl_gfail}",
        ))
    else:
        lines.extend(("    xor r10d, r10d", f"    cmp rbx, {op_ylen}", f"    jg {lbl_gfail}"))

    # Budget check: n_rows = rows - r
    lines.extend((
        "    sub rbx, rdx",
        f"    imul r11, rcx, {spec.inner_iter_weight}",
        f"    jo {lbl_gfail}",
        f"    add r11, {spec.fixed_row_weight}",
        f"    jo {lbl_gfail}",
        "    imul r11, rbx",
        f"    jo {lbl_gfail}",
        f"    add r11, {spec.exit_cond_weight}",
        f"    jo {lbl_gfail}",
        "    cmp r15, r11",
        f"    jl {lbl_gfail}",
        # Start pointers: rsi = &x[x_off], rdi = &w[w_off + r*cols], rdx_y = &y[y_off + r]
        f"    mov rsi, {op_xref}",
        "    shl r8, 3",
        "    add rsi, r8",
        "    mov rax, rdx",
        "    imul rax, rcx",
        "    add rax, r9",
        "    shl rax, 3",
        f"    mov rdi, {op_wref}",
        "    add rdi, rax",
        "    add r10, rdx",
        "    shl r10, 3",
        f"    mov rdx, {op_yref}",
        "    add rdx, r10",
        # Overlap guards: y vs x, y vs w
        "    mov r8, rbx",
        "    shl r8, 3",
        "    lea r9, [rdx + r8]",
        "    mov r10, rcx",
        "    shl r10, 3",
        "    lea r10, [rsi + r10]",
        "    cmp rdx, r10",
        f"    jae {p}_no_xy",
        "    cmp rsi, r9",
        f"    jb {lbl_gfail}",
        f"{p}_no_xy:",
        "    mov r10, rbx",
        "    imul r10, rcx",
        "    shl r10, 3",
        "    lea r10, [rdi + r10]",
        "    cmp rdx, r10",
        f"    jae {p}_no_wy",
        "    cmp rdi, r9",
        f"    jb {lbl_gfail}",
        f"{p}_no_wy:",
        # Commit budget & spill r12..r13 for x_base / y_ptr
        "    sub r15, r11",
        "    push r12",
        "    push r13",
        "    mov r12, rsi",            # r12 = x_base
        "    mov r13, rdx",            # r13 = y_ptr
        "    mov r8, rcx",
        "    shl r8, 3",               # r8 = row_stride_bytes = cols * 8
        "    cmp rbx, 4",
        f"    jb {lbl_tail_chk}",
        "    .p2align 5, 0x90",
        f"{lbl_row4}:",
        "    lea r9, [rdi + r8]",
        "    lea r10, [r9 + r8]",
        "    lea r11, [r10 + r8]",
        "    vxorpd ymm0, ymm0, ymm0",
        "    vxorpd ymm1, ymm1, ymm1",
        "    vxorpd ymm2, ymm2, ymm2",
        "    vxorpd ymm3, ymm3, ymm3",
        "    xor edx, edx",            # byte offset = 0
        "    mov rax, rcx",            # rem cols
        "    cmp rax, 4",
        f"    jb {lbl_k4_tail_chk}",
        "    .p2align 4, 0x90",
        f"{lbl_k4}:",
        "    vmovupd ymm4, ymmword ptr [r12 + rdx]",
        "    vfmadd231pd ymm0, ymm4, ymmword ptr [rdi + rdx]",
        "    vfmadd231pd ymm1, ymm4, ymmword ptr [r9 + rdx]",
        "    vfmadd231pd ymm2, ymm4, ymmword ptr [r10 + rdx]",
        "    vfmadd231pd ymm3, ymm4, ymmword ptr [r11 + rdx]",
        "    add rdx, 32",
        "    sub rax, 4",
        "    cmp rax, 4",
        f"    jae {lbl_k4}",
        f"{lbl_k4_tail_chk}:",
        # Reduce ymm0..ymm3 BEFORE any scalar VEX op (scalar vfmadd231sd zeroes upper 128 bits!)
        "    vhaddpd ymm0, ymm0, ymm1",       # [r0_0+r0_1, r1_0+r1_1 | r0_2+r0_3, r1_2+r1_3]
        "    vhaddpd ymm2, ymm2, ymm3",       # [r2_0+r2_1, r3_0+r3_1 | r2_2+r2_3, r3_2+r3_3]
        "    vextractf128 xmm4, ymm0, 1",
        "    vextractf128 xmm5, ymm2, 1",
        "    vaddpd xmm0, xmm0, xmm4",        # [r0_sum, r1_sum]
        "    vaddpd xmm2, xmm2, xmm5",        # [r2_sum, r3_sum]
        "    test rax, rax",
        f"    jz {lbl_k4_red}",
        "    vunpckhpd xmm1, xmm0, xmm0",     # r1_sum
        "    vunpckhpd xmm3, xmm2, xmm2",     # r3_sum
        f"{lbl_k4_tail}:",
        "    vmovsd xmm4, qword ptr [r12 + rdx]",
        "    vfmadd231sd xmm0, xmm4, qword ptr [rdi + rdx]",
        "    vfmadd231sd xmm1, xmm4, qword ptr [r9 + rdx]",
        "    vfmadd231sd xmm2, xmm4, qword ptr [r10 + rdx]",
        "    vfmadd231sd xmm3, xmm4, qword ptr [r11 + rdx]",
        "    add rdx, 8",
        "    dec rax",
        f"    jnz {lbl_k4_tail}",
        "    vunpcklpd xmm0, xmm0, xmm1",     # [r0_sum, r1_sum]
        "    vunpcklpd xmm2, xmm2, xmm3",     # [r2_sum, r3_sum]
        f"{lbl_k4_red}:",
        "    vmovupd xmmword ptr [r13], xmm0",
        "    vmovupd xmmword ptr [r13 + 16], xmm2",
        "    lea rdi, [r11 + r8]",
        "    add r13, 32",
        "    sub rbx, 4",
        "    cmp rbx, 4",
        f"    jae {lbl_row4}",
        f"{lbl_tail_chk}:",
        "    test rbx, rbx",
        f"    jz {lbl_done}",
        f"{lbl_row1}:",
        "    vxorpd ymm0, ymm0, ymm0",
        "    xor edx, edx",
        "    mov rax, rcx",
        "    cmp rax, 4",
        f"    jb {lbl_k1_tchk}",
        f"{lbl_k1}:",
        "    vmovupd ymm4, ymmword ptr [r12 + rdx]",
        "    vfmadd231pd ymm0, ymm4, ymmword ptr [rdi + rdx]",
        "    add rdx, 32",
        "    sub rax, 4",
        "    cmp rax, 4",
        f"    jae {lbl_k1}",
        f"{lbl_k1_tchk}:",
        "    vextractf128 xmm4, ymm0, 1",
        "    vaddpd xmm0, xmm0, xmm4",
        "    vunpckhpd xmm4, xmm0, xmm0",
        "    vaddsd xmm0, xmm0, xmm4",
        "    test rax, rax",
        f"    jz {lbl_k1_red}",
        f"{lbl_k1_tail}:",
        "    vmovsd xmm4, qword ptr [r12 + rdx]",
        "    vfmadd231sd xmm0, xmm4, qword ptr [rdi + rdx]",
        "    add rdx, 8",
        "    dec rax",
        f"    jnz {lbl_k1_tail}",
        f"{lbl_k1_red}:",
        "    vmovsd qword ptr [r13], xmm0",
        "    add rdi, r8",
        "    add r13, 8",
        "    dec rbx",
        f"    jnz {lbl_row1}",
        f"{lbl_done}:",
        "    vzeroupper",
        "    pop r13",
        "    pop r12",
        f"    mov rax, {op_rows}",
    ))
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
    lines.append(f"{lbl_gfail}:")
    if xmm_bytes > 0:
        for idx, xr in enumerate(live_xmms):
            off = idx * 16
            lines.append(f"    vmovdqu {xr}, xmmword ptr [rsp + {off}]" if off else f"    vmovdqu {xr}, xmmword ptr [rsp]")
        lines.append(f"    add rsp, {xmm_bytes}")
    lines.extend(_emit_pop_gprs())
    return lines


# =============================================================================
# 2. 8-Wide f64 AbsMax Reduction: absmax = f64_max(absmax, f64_abs(x[[xb+]i]))
# =============================================================================


@dataclass(frozen=True, slots=True)
class F64AbsmaxKernelSpec:
    iv_reg: int
    bound_reg: int
    acc_reg: int
    x_ref_reg: int
    x_len_reg: int
    x_base_reg: int | None
    x_bounds_proven: bool


def match_rotated_f64_absmax_loop(
    emitter,
    function: AssemblyFunction,
    cmp_ins: AssemblyInstruction,
    body_blk: AssemblyBlock,
) -> F64AbsmaxKernelSpec | None:
    pre = _check_rotated_loop_preconditions(emitter, function, cmp_ins)
    if pre is None:
        return None
    iv_reg, bound_reg = pre
    insns = body_blk.instructions[:-1]
    if len(insns) < 5 or len(insns) > 12:
        return None
    defs: dict[int, AssemblyInstruction] = {}
    written: set[int] = set()
    max_ins: AssemblyInstruction | None = None
    for ins in insns:
        if ins.opcode in {AssemblyOpcode.TSTORE, AssemblyOpcode.TSSTORE, AssemblyOpcode.TREFSTORE}:
            return None
        if ins.opcode is AssemblyOpcode.TCALL:
            if ins.callee not in {"f64_abs", "f64_max"}:
                return None
            if ins.callee == "f64_max":
                if max_ins is not None:
                    return None
                max_ins = ins
        if ins.registers:
            defs[ins.registers[0]] = ins
            written.add(ins.registers[0])
    if max_ins is None or len(max_ins.registers) != 3:
        return None
    iv_pair = _match_iv_inc_by_1(iv_reg, defs)
    if iv_pair is None:
        return None
    iv_ins, c1_ins = iv_pair

    # Find acc update: either max_ins dst == acc, or TMOV(acc, max_dst)
    max_dst, m_lhs, m_rhs = max_ins.registers
    mov_ins: AssemblyInstruction | None = None
    acc_reg = max_dst
    for ins in insns:
        if ins.opcode is AssemblyOpcode.TMOV and len(ins.registers) == 2 and ins.registers[1] == max_dst:
            mov_ins = ins
            acc_reg = ins.registers[0]
            break
    if acc_reg == iv_reg or function.type_of(acc_reg) is not AssemblyType.F64:
        return None
    if acc_reg in emitter._initialization_tracking_registers:
        return None
    if m_lhs == acc_reg:
        abs_reg = m_rhs
    elif m_rhs == acc_reg:
        abs_reg = m_lhs
    else:
        return None
    abs_ins = defs.get(abs_reg)
    if abs_ins is None or abs_ins.opcode is not AssemblyOpcode.TCALL or abs_ins.callee != "f64_abs" or len(abs_ins.registers) != 2:
        return None
    load_ins = defs.get(abs_ins.registers[1])
    if load_ins is None or load_ins.opcode is not AssemblyOpcode.TSLOAD or load_ins.reference_target is not AssemblyType.F64:
        return None
    _, x_ref, x_len, x_idx = load_ins.registers
    ok_x, x_base = _match_affine_idx(x_idx, iv_reg, defs, written, function)
    if not ok_x:
        return None

    allowed = {id(iv_ins), id(c1_ins), id(max_ins), id(abs_ins), id(load_ins)}
    if mov_ins is not None:
        allowed.add(id(mov_ins))
    if x_idx != iv_reg and x_idx in defs and defs[x_idx].opcode is AssemblyOpcode.TADD:
        allowed.add(id(defs[x_idx]))
    if any(id(ins) not in allowed for ins in insns):
        return None
    for req in (x_ref, x_len):
        if req in written or req in emitter._initialization_tracking_registers:
            return None
    if x_base is not None and (x_base in written or x_base in emitter._initialization_tracking_registers):
        return None
    return F64AbsmaxKernelSpec(
        iv_reg=iv_reg,
        bound_reg=bound_reg,
        acc_reg=acc_reg,
        x_ref_reg=x_ref,
        x_len_reg=x_len,
        x_base_reg=x_base,
        x_bounds_proven=bool(load_ins.bounds_proven),
    )


def emit_f64_absmax_kernel(
    emitter,
    layout: FrameLayout,
    spec: F64AbsmaxKernelSpec,
    *,
    exit_mangled: str,
    scalar_fallback_mangled: str,
) -> list[str]:
    seq = getattr(emitter, "_ternary_simd_seq", 0)
    emitter._ternary_simd_seq = seq + 1
    p = f".L__s3_f64absmax_{seq}"
    emitter._ternary_simd_rodata_flags.add("f64_v170")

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
    lines.extend((
        f"    mov rdx, {op_iv}",
        "    test rdx, rdx",
        f"    js {lbl_gfail}",
        f"    mov rcx, {op_bnd}",
        "    cmp rcx, rdx",
        f"    jle {lbl_gfail}",
        *_emit_bounds_and_ptr(
            emitter, layout, spec.x_ref_reg, spec.x_len_reg, spec.x_base_reg, spec.x_bounds_proven,
            ptr_gpr="rdi", elem_shift=3, lbl_gfail=lbl_gfail, xmm_bytes=xmm_bytes,
        ),
        "    mov rbx, rcx",
        "    sub rcx, rdx",
        f"    jo {lbl_gfail}",
        _emit_load_f64_reg(emitter, layout, spec.acc_reg, "xmm0", live_xmms),
        "    vbroadcastsd ymm0, xmm0",
        "    vmovapd ymm1, ymm0",
        "    vmovapd ymm4, ymmword ptr [rip + __s3_f64_abs_mask]",
        "    cmp rcx, 8",
        f"    jb {lbl_v4_chk}",
        "    .p2align 4, 0x90",
        f"{lbl_v8}:",
        "    vandpd ymm2, ymm4, ymmword ptr [rdi]",
        "    vandpd ymm3, ymm4, ymmword ptr [rdi + 32]",
        "    vmaxpd ymm0, ymm0, ymm2",
        "    vmaxpd ymm1, ymm1, ymm3",
        "    add rdi, 64",
        "    sub rcx, 8",
        "    cmp rcx, 8",
        f"    jae {lbl_v8}",
        f"{lbl_v4_chk}:",
        "    cmp rcx, 4",
        f"    jb {lbl_red}",
        "    vandpd ymm2, ymm4, ymmword ptr [rdi]",
        "    vmaxpd ymm0, ymm0, ymm2",
        "    add rdi, 32",
        "    sub rcx, 4",
        f"{lbl_red}:",
        "    vmaxpd ymm0, ymm0, ymm1",
        "    vextractf128 xmm1, ymm0, 1",
        "    vmaxpd xmm0, xmm0, xmm1",
        "    vunpckhpd xmm1, xmm0, xmm0",
        "    vmaxsd xmm0, xmm0, xmm1",
        "    test rcx, rcx",
        f"    jz {lbl_done}",
        f"{lbl_tail}:",
        "    vmovsd xmm2, qword ptr [rdi]",
        "    vandpd xmm2, xmm2, xmm4",
        "    vmaxsd xmm0, xmm0, xmm2",
        "    add rdi, 8",
        "    dec rcx",
        f"    jnz {lbl_tail}",
        f"{lbl_done}:",
    ))
    lines.extend(
        _emit_epilogue_and_gfail(
            emitter, layout, spec.iv_reg, live_xmms, xmm_bytes, exit_mangled, scalar_fallback_mangled, lbl_gfail,
            extra_commit_lines=[_emit_store_f64_reg(emitter, layout, spec.acc_reg, "xmm0", live_xmms)],
        )
    )
    return lines


# =============================================================================
# 3. 8-Wide Branchless f64 -> tryte Quantization (vcvttpd2dq + vpackssdw)
# =============================================================================


@dataclass(frozen=True, slots=True)
class F64QuantTryteKernelSpec:
    iv_reg: int
    bound_reg: int
    scale_reg: int
    x_ref_reg: int
    x_len_reg: int
    x_base_reg: int | None
    q_ref_reg: int
    q_len_reg: int
    q_base_reg: int | None
    x_bounds_proven: bool
    q_bounds_proven: bool


def match_rotated_f64_quant_tryte_loop(
    emitter,
    function: AssemblyFunction,
    cmp_ins: AssemblyInstruction,
    body_blk: AssemblyBlock,
) -> F64QuantTryteKernelSpec | None:
    """Match: s=x[i]*inv_s; r=f64_min(f64_max(s+f64_copysign(0.5,s), -364.0), 364.0); q[i]=to_tryte(f64_trunc_i64(r))."""
    pre = _check_rotated_loop_preconditions(emitter, function, cmp_ins)
    if pre is None:
        return None
    iv_reg, bound_reg = pre
    insns = body_blk.instructions[:-1]
    if len(insns) < 12 or len(insns) > 20:
        return None
    defs: dict[int, AssemblyInstruction] = {}
    written: set[int] = set()
    stores: list[AssemblyInstruction] = []
    for ins in insns:
        if ins.opcode in {AssemblyOpcode.TSTORE, AssemblyOpcode.TREFSTORE}:
            return None
        if ins.opcode is AssemblyOpcode.TSSTORE:
            stores.append(ins)
            continue
        if ins.opcode is AssemblyOpcode.TCALL and ins.callee not in {"f64_copysign", "f64_max", "f64_min", "f64_trunc_i64"}:
            return None
        if ins.registers:
            defs[ins.registers[0]] = ins
            written.add(ins.registers[0])
    if len(stores) != 1:
        return None
    st_ins = stores[0]
    if st_ins.reference_target is not AssemblyType.TRYTE or len(st_ins.registers) != 4:
        return None
    q_ref, q_len, q_idx, q_val = st_ins.registers
    iv_pair = _match_iv_inc_by_1(iv_reg, defs)
    if iv_pair is None:
        return None
    iv_ins, c1_ins = iv_pair

    cvt_ins = defs.get(q_val)
    if cvt_ins is None or cvt_ins.opcode is not AssemblyOpcode.TCVT or len(cvt_ins.registers) != 2:
        return None
    trunc_ins = defs.get(cvt_ins.registers[1])
    if trunc_ins is None or trunc_ins.opcode is not AssemblyOpcode.TCALL or trunc_ins.callee != "f64_trunc_i64":
        return None
    min_ins = defs.get(trunc_ins.registers[1])
    if min_ins is None or min_ins.opcode is not AssemblyOpcode.TCALL or min_ins.callee != "f64_min":
        return None
    # min(max_val, 364.0)
    c_pos = defs.get(min_ins.registers[2])
    if c_pos is not None and c_pos.opcode is AssemblyOpcode.TCONST and c_pos.immediate == 364.0:
        max_ins = defs.get(min_ins.registers[1])
    else:
        c_pos = defs.get(min_ins.registers[1])
        if c_pos is None or c_pos.opcode is not AssemblyOpcode.TCONST or c_pos.immediate != 364.0:
            return None
        max_ins = defs.get(min_ins.registers[2])
    if max_ins is None or max_ins.opcode is not AssemblyOpcode.TCALL or max_ins.callee != "f64_max":
        return None
    c_neg = defs.get(max_ins.registers[2])
    if c_neg is not None and c_neg.opcode is AssemblyOpcode.TCONST and c_neg.immediate == -364.0:
        add_ins = defs.get(max_ins.registers[1])
    else:
        c_neg = defs.get(max_ins.registers[1])
        if c_neg is None or c_neg.opcode is not AssemblyOpcode.TCONST or c_neg.immediate != -364.0:
            return None
        add_ins = defs.get(max_ins.registers[2])
    if add_ins is None or add_ins.opcode is not AssemblyOpcode.TADD or len(add_ins.registers) != 3:
        return None
    a1, a2 = add_ins.registers[1], add_ins.registers[2]
    d1, d2 = defs.get(a1), defs.get(a2)
    if d2 is not None and d2.opcode is AssemblyOpcode.TCALL and d2.callee == "f64_copysign":
        cs_ins, s_reg = d2, a1
    elif d1 is not None and d1.opcode is AssemblyOpcode.TCALL and d1.callee == "f64_copysign":
        cs_ins, s_reg = d1, a2
    else:
        return None
    c_half = defs.get(cs_ins.registers[1])
    if c_half is None or c_half.opcode is not AssemblyOpcode.TCONST or c_half.immediate != 0.5 or cs_ins.registers[2] != s_reg:
        return None
    mul_ins = defs.get(s_reg)
    if mul_ins is None or mul_ins.opcode is not AssemblyOpcode.TMUL or len(mul_ins.registers) != 3:
        return None
    m1, m2 = mul_ins.registers[1], mul_ins.registers[2]
    dm1, dm2 = defs.get(m1), defs.get(m2)
    if dm1 is not None and dm1.opcode is AssemblyOpcode.TSLOAD and m2 not in written:
        x_load, scale_reg = dm1, m2
    elif dm2 is not None and dm2.opcode is AssemblyOpcode.TSLOAD and m1 not in written:
        x_load, scale_reg = dm2, m1
    else:
        return None
    if x_load.reference_target is not AssemblyType.F64 or function.type_of(scale_reg) is not AssemblyType.F64:
        return None
    _, x_ref, x_len, x_idx = x_load.registers
    ok_x, x_base = _match_affine_idx(x_idx, iv_reg, defs, written, function)
    ok_q, q_base = _match_affine_idx(q_idx, iv_reg, defs, written, function)
    if not (ok_x and ok_q):
        return None

    allowed = {
        id(st_ins), id(iv_ins), id(c1_ins), id(cvt_ins), id(trunc_ins),
        id(min_ins), id(c_pos), id(max_ins), id(c_neg), id(add_ins),
        id(cs_ins), id(c_half), id(mul_ins), id(x_load),
    }
    for idx_r in (x_idx, q_idx):
        if idx_r != iv_reg and idx_r in defs and defs[idx_r].opcode is AssemblyOpcode.TADD:
            allowed.add(id(defs[idx_r]))
    if any(id(ins) not in allowed for ins in insns):
        return None
    for req in (scale_reg, x_ref, x_len, q_ref, q_len):
        if req in written or req in emitter._initialization_tracking_registers:
            return None
    for opt in (x_base, q_base):
        if opt is not None and (opt in written or opt in emitter._initialization_tracking_registers):
            return None
    return F64QuantTryteKernelSpec(
        iv_reg=iv_reg, bound_reg=bound_reg, scale_reg=scale_reg,
        x_ref_reg=x_ref, x_len_reg=x_len, x_base_reg=x_base,
        q_ref_reg=q_ref, q_len_reg=q_len, q_base_reg=q_base,
        x_bounds_proven=bool(x_load.bounds_proven),
        q_bounds_proven=bool(st_ins.bounds_proven),
    )


def emit_f64_quant_tryte_kernel(
    emitter,
    layout: FrameLayout,
    spec: F64QuantTryteKernelSpec,
    *,
    exit_mangled: str,
    scalar_fallback_mangled: str,
) -> list[str]:
    """Emit 8-wide branchless AVX2 f64 -> tryte quantization (vcvttpd2dq + vpackssdw -> 16B store)."""
    seq = getattr(emitter, "_ternary_simd_seq", 0)
    emitter._ternary_simd_seq = seq + 1
    p = f".L__s3_f64qtr_{seq}"
    emitter._ternary_simd_rodata_flags.add("f64_v170")

    live_xmms = _live_xmms_to_preserve(emitter, 9)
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
    lines.extend((
        f"    mov rdx, {op_iv}",
        "    test rdx, rdx",
        f"    js {lbl_gfail}",
        f"    mov rcx, {op_bnd}",
        "    cmp rcx, rdx",
        f"    jle {lbl_gfail}",
        *_emit_bounds_and_ptr(
            emitter, layout, spec.x_ref_reg, spec.x_len_reg, spec.x_base_reg, spec.x_bounds_proven,
            ptr_gpr="rsi", elem_shift=3, lbl_gfail=lbl_gfail, xmm_bytes=xmm_bytes, scratch_idx_gpr="r8",
        ),
        *_emit_bounds_and_ptr(
            emitter, layout, spec.q_ref_reg, spec.q_len_reg, spec.q_base_reg, spec.q_bounds_proven,
            ptr_gpr="rdi", elem_shift=1, lbl_gfail=lbl_gfail, xmm_bytes=xmm_bytes, scratch_idx_gpr="r9",
        ),
        "    mov rbx, rcx",
        "    sub rcx, rdx",
        f"    jo {lbl_gfail}",
        # Guard no overlap between q_out (rcx*2 bytes) and x (rcx*8 bytes)
        "    lea r11, [rdi + rcx*2]",
        "    lea r10, [rsi + rcx*8]",
        "    cmp rdi, r10",
        f"    jae {lbl_no_ov}",
        "    cmp rsi, r11",
        f"    jb {lbl_gfail}",
        f"{lbl_no_ov}:",
        # Quick finite check on inv_scale (if NaN/Inf, fall back to scalar so f64_trunc_i64 traps cleanly)
        _emit_load_f64_reg(emitter, layout, spec.scale_reg, "xmm4", live_xmms),
        "    vbroadcastsd ymm4, xmm4",
        "    vmovapd ymm5, ymmword ptr [rip + __s3_f64_sign_mask]",
        "    vmovapd ymm6, ymmword ptr [rip + __s3_f64_half]",
        "    vmovapd ymm7, ymmword ptr [rip + __s3_f64_neg364]",
        "    vmovapd ymm8, ymmword ptr [rip + __s3_f64_pos364]",
        "    vcmppd ymm9, ymm4, ymm4, 3",      # unordered (NaN) check on scale
        "    vmovmskpd eax, ymm9",
        "    test eax, eax",
        f"    jnz {lbl_gfail}",
        # Guard s = x * inv_scale finite (catches NaN in x and 0.0 * Inf = NaN)
        "    mov r8, rsi",
        "    mov r9, rcx",
        "    cmp r9, 8",
        f"    jb {p}_fin_tail",
        f"{p}_fin8:",
        "    vmulpd ymm0, ymm4, ymmword ptr [r8]",
        "    vmulpd ymm1, ymm4, ymmword ptr [r8 + 32]",
        "    vcmppd ymm0, ymm0, ymm0, 3",
        "    vcmppd ymm1, ymm1, ymm1, 3",
        "    vorpd ymm0, ymm0, ymm1",
        "    vmovmskpd eax, ymm0",
        "    test eax, eax",
        f"    jnz {lbl_gfail}",
        "    add r8, 64",
        "    sub r9, 8",
        "    cmp r9, 8",
        f"    jae {p}_fin8",
        f"{p}_fin_tail:",
        "    test r9, r9",
        f"    jz {p}_fin_ok",
        f"{p}_fin1:",
        "    vmulsd xmm0, xmm4, qword ptr [r8]",
        "    vucomisd xmm0, xmm0",
        f"    jp {lbl_gfail}",
        "    add r8, 8",
        "    dec r9",
        f"    jnz {p}_fin1",
        f"{p}_fin_ok:",
        # Main 8-wide branchless vector quantization loop!
        "    cmp rcx, 8",
        f"    jb {lbl_v4_chk}",
        "    .p2align 4, 0x90",
        f"{lbl_v8}:",
        "    vmulpd ymm0, ymm4, ymmword ptr [rsi]",
        "    vmulpd ymm1, ymm4, ymmword ptr [rsi + 32]",
        "    vandpd ymm2, ymm0, ymm5",
        "    vandpd ymm3, ymm1, ymm5",
        "    vorpd ymm2, ymm2, ymm6",
        "    vorpd ymm3, ymm3, ymm6",
        "    vaddpd ymm0, ymm0, ymm2",
        "    vaddpd ymm1, ymm1, ymm3",
        "    vmaxpd ymm0, ymm0, ymm7",
        "    vmaxpd ymm1, ymm1, ymm7",
        "    vminpd ymm0, ymm0, ymm8",
        "    vminpd ymm1, ymm1, ymm8",
        "    vcvttpd2dq xmm0, ymm0",
        "    vcvttpd2dq xmm1, ymm1",
        "    vpackssdw xmm0, xmm0, xmm1",
        "    vmovdqu xmmword ptr [rdi], xmm0",
        "    add rsi, 64",
        "    add rdi, 16",
        "    sub rcx, 8",
        "    cmp rcx, 8",
        f"    jae {lbl_v8}",
        f"{lbl_v4_chk}:",
        "    cmp rcx, 4",
        f"    jb {lbl_tail_chk}",
        "    vmulpd ymm0, ymm4, ymmword ptr [rsi]",
        "    vandpd ymm2, ymm0, ymm5",
        "    vorpd ymm2, ymm2, ymm6",
        "    vaddpd ymm0, ymm0, ymm2",
        "    vmaxpd ymm0, ymm0, ymm7",
        "    vminpd ymm0, ymm0, ymm8",
        "    vcvttpd2dq xmm0, ymm0",
        "    vpackssdw xmm0, xmm0, xmm0",
        "    vmovq qword ptr [rdi], xmm0",
        "    add rsi, 32",
        "    add rdi, 8",
        "    sub rcx, 4",
        f"{lbl_tail_chk}:",
        "    test rcx, rcx",
        f"    jz {lbl_done}",
        f"{lbl_tail}:",
        "    vmulsd xmm0, xmm4, qword ptr [rsi]",
        "    vandpd xmm2, xmm0, xmm5",
        "    vorpd xmm2, xmm2, xmm6",
        "    vaddsd xmm0, xmm0, xmm2",
        "    vmaxsd xmm0, xmm0, xmm7",
        "    vminsd xmm0, xmm0, xmm8",
        "    vcvttsd2si eax, xmm0",
        "    mov word ptr [rdi], ax",
        "    add rsi, 8",
        "    add rdi, 2",
        "    dec rcx",
        f"    jnz {lbl_tail}",
        f"{lbl_done}:",
    ))
    lines.extend(_emit_epilogue_and_gfail(emitter, layout, spec.iv_reg, live_xmms, xmm_bytes, exit_mangled, scalar_fallback_mangled, lbl_gfail))
    return lines


# =============================================================================
# 4. 8-Wide f64 RMSNorm Scale-Mul: out[o+j] = x[x+j] * s * g[g+j]
# =============================================================================


@dataclass(frozen=True, slots=True)
class F64ScaleMulKernelSpec:
    iv_reg: int
    bound_reg: int
    scale_reg: int
    x_ref_reg: int
    x_len_reg: int
    x_base_reg: int | None
    g_ref_reg: int
    g_len_reg: int
    g_base_reg: int | None
    o_ref_reg: int
    o_len_reg: int
    o_base_reg: int | None
    x_bounds_proven: bool
    g_bounds_proven: bool
    o_bounds_proven: bool


def match_rotated_f64_scale_mul_loop(
    emitter,
    function: AssemblyFunction,
    cmp_ins: AssemblyInstruction,
    body_blk: AssemblyBlock,
) -> F64ScaleMulKernelSpec | None:
    pre = _check_rotated_loop_preconditions(emitter, function, cmp_ins)
    if pre is None:
        return None
    iv_reg, bound_reg = pre
    insns = body_blk.instructions[:-1]
    if len(insns) < 7 or len(insns) > 16:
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
    o_ref, o_len, o_idx, st_val = st_ins.registers
    iv_pair = _match_iv_inc_by_1(iv_reg, defs)
    if iv_pair is None:
        return None
    iv_ins, c1_ins = iv_pair

    mul2 = defs.get(st_val)
    if mul2 is None or mul2.opcode is not AssemblyOpcode.TMUL or len(mul2.registers) != 3:
        return None
    a1, a2 = mul2.registers[1], mul2.registers[2]
    d1, d2 = defs.get(a1), defs.get(a2)
    if d1 is not None and d1.opcode is AssemblyOpcode.TMUL and d2 is not None and d2.opcode is AssemblyOpcode.TSLOAD:
        mul1, g_load = d1, d2
    elif d2 is not None and d2.opcode is AssemblyOpcode.TMUL and d1 is not None and d1.opcode is AssemblyOpcode.TSLOAD:
        mul1, g_load = d2, d1
    else:
        return None
    b1, b2 = mul1.registers[1], mul1.registers[2]
    db1, db2 = defs.get(b1), defs.get(b2)
    if db1 is not None and db1.opcode is AssemblyOpcode.TSLOAD and b2 not in written:
        x_load, scale_reg = db1, b2
    elif db2 is not None and db2.opcode is AssemblyOpcode.TSLOAD and b1 not in written:
        x_load, scale_reg = db2, b1
    else:
        return None
    if (
        x_load.reference_target is not AssemblyType.F64
        or g_load.reference_target is not AssemblyType.F64
        or function.type_of(scale_reg) is not AssemblyType.F64
    ):
        return None
    _, x_ref, x_len, x_idx = x_load.registers
    _, g_ref, g_len, g_idx = g_load.registers
    ok_x, x_base = _match_affine_idx(x_idx, iv_reg, defs, written, function)
    ok_g, g_base = _match_affine_idx(g_idx, iv_reg, defs, written, function)
    ok_o, o_base = _match_affine_idx(o_idx, iv_reg, defs, written, function)
    if not (ok_x and ok_g and ok_o):
        return None
    allowed = {id(st_ins), id(iv_ins), id(c1_ins), id(mul2), id(mul1), id(x_load), id(g_load)}
    for idx_r in (x_idx, g_idx, o_idx):
        if idx_r != iv_reg and idx_r in defs and defs[idx_r].opcode is AssemblyOpcode.TADD:
            allowed.add(id(defs[idx_r]))
    if any(id(ins) not in allowed for ins in insns):
        return None
    for req in (scale_reg, x_ref, x_len, g_ref, g_len, o_ref, o_len):
        if req in written or req in emitter._initialization_tracking_registers:
            return None
    for opt in (x_base, g_base, o_base):
        if opt is not None and (opt in written or opt in emitter._initialization_tracking_registers):
            return None
    return F64ScaleMulKernelSpec(
        iv_reg=iv_reg, bound_reg=bound_reg, scale_reg=scale_reg,
        x_ref_reg=x_ref, x_len_reg=x_len, x_base_reg=x_base,
        g_ref_reg=g_ref, g_len_reg=g_len, g_base_reg=g_base,
        o_ref_reg=o_ref, o_len_reg=o_len, o_base_reg=o_base,
        x_bounds_proven=bool(x_load.bounds_proven),
        g_bounds_proven=bool(g_load.bounds_proven),
        o_bounds_proven=bool(st_ins.bounds_proven),
    )


def emit_f64_scale_mul_kernel(
    emitter,
    layout: FrameLayout,
    spec: F64ScaleMulKernelSpec,
    *,
    exit_mangled: str,
    scalar_fallback_mangled: str,
) -> list[str]:
    seq = getattr(emitter, "_ternary_simd_seq", 0)
    emitter._ternary_simd_seq = seq + 1
    p = f".L__s3_f64smul_{seq}"

    live_xmms = _live_xmms_to_preserve(emitter, 4)
    xmm_bytes = 16 * len(live_xmms)
    lbl_gfail = f"{p}_gfail"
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
    lines.extend((
        f"    mov rdx, {op_iv}",
        "    test rdx, rdx",
        f"    js {lbl_gfail}",
        f"    mov rcx, {op_bnd}",
        "    cmp rcx, rdx",
        f"    jle {lbl_gfail}",
        *_emit_bounds_and_ptr(
            emitter, layout, spec.x_ref_reg, spec.x_len_reg, spec.x_base_reg, spec.x_bounds_proven,
            ptr_gpr="rsi", elem_shift=3, lbl_gfail=lbl_gfail, xmm_bytes=xmm_bytes, scratch_idx_gpr="r8",
        ),
        *_emit_bounds_and_ptr(
            emitter, layout, spec.g_ref_reg, spec.g_len_reg, spec.g_base_reg, spec.g_bounds_proven,
            ptr_gpr="r9", elem_shift=3, lbl_gfail=lbl_gfail, xmm_bytes=xmm_bytes, scratch_idx_gpr="r8",
        ),
        *_emit_bounds_and_ptr(
            emitter, layout, spec.o_ref_reg, spec.o_len_reg, spec.o_base_reg, spec.o_bounds_proven,
            ptr_gpr="rdi", elem_shift=3, lbl_gfail=lbl_gfail, xmm_bytes=xmm_bytes, scratch_idx_gpr="r8",
        ),
        "    mov rbx, rcx",
        "    sub rcx, rdx",
        f"    jo {lbl_gfail}",
        "    mov r8, rcx",
        "    shl r8, 3",
        *_emit_non_overlap_guard("rdi", "rsi", "r8", f"{p}_no_ox", lbl_gfail, allow_equal=True),
        *_emit_non_overlap_guard("rdi", "r9", "r8", f"{p}_no_og", lbl_gfail, allow_equal=True),
        _emit_load_f64_reg(emitter, layout, spec.scale_reg, "xmm4", live_xmms),
        "    vbroadcastsd ymm4, xmm4",
        "    cmp rcx, 8",
        f"    jb {lbl_v4_chk}",
        "    .p2align 4, 0x90",
        f"{lbl_v8}:",
        "    vmulpd ymm0, ymm4, ymmword ptr [rsi]",
        "    vmulpd ymm1, ymm4, ymmword ptr [rsi + 32]",
        "    vmulpd ymm0, ymm0, ymmword ptr [r9]",
        "    vmulpd ymm1, ymm1, ymmword ptr [r9 + 32]",
        "    vmovupd ymmword ptr [rdi], ymm0",
        "    vmovupd ymmword ptr [rdi + 32], ymm1",
        "    add rsi, 64",
        "    add r9, 64",
        "    add rdi, 64",
        "    sub rcx, 8",
        "    cmp rcx, 8",
        f"    jae {lbl_v8}",
        f"{lbl_v4_chk}:",
        "    cmp rcx, 4",
        f"    jb {lbl_tail_chk}",
        "    vmulpd ymm0, ymm4, ymmword ptr [rsi]",
        "    vmulpd ymm0, ymm0, ymmword ptr [r9]",
        "    vmovupd ymmword ptr [rdi], ymm0",
        "    add rsi, 32",
        "    add r9, 32",
        "    add rdi, 32",
        "    sub rcx, 4",
        f"{lbl_tail_chk}:",
        "    test rcx, rcx",
        f"    jz {lbl_done}",
        f"{lbl_tail}:",
        "    vmulsd xmm0, xmm4, qword ptr [rsi]",
        "    vmulsd xmm0, xmm0, qword ptr [r9]",
        "    vmovsd qword ptr [rdi], xmm0",
        "    add rsi, 8",
        "    add r9, 8",
        "    add rdi, 8",
        "    dec rcx",
        f"    jnz {lbl_tail}",
        f"{lbl_done}:",
    ))
    lines.extend(_emit_epilogue_and_gfail(emitter, layout, spec.iv_reg, live_xmms, xmm_bytes, exit_mangled, scalar_fallback_mangled, lbl_gfail))
    return lines


# =============================================================================
# 5. 4-Wide i64 -> f64 Scale-Store & FMA3 Scale-Add
# =============================================================================


@dataclass(frozen=True, slots=True)
class I64ScaleLinearKernelSpec:
    iv_reg: int
    bound_reg: int
    scale_reg: int
    a_ref_reg: int
    a_len_reg: int
    a_base_reg: int | None
    o_ref_reg: int
    o_len_reg: int
    o_base_reg: int | None
    # Optional src slice for add mode: out[o+i] = src[s+i] + to_f64(acc[a+i]) * scale
    s_ref_reg: int | None
    s_len_reg: int | None
    s_base_reg: int | None
    a_bounds_proven: bool
    o_bounds_proven: bool
    s_bounds_proven: bool


def match_rotated_i64_scale_linear_loop(
    emitter,
    function: AssemblyFunction,
    cmp_ins: AssemblyInstruction,
    body_blk: AssemblyBlock,
) -> I64ScaleLinearKernelSpec | None:
    pre = _check_rotated_loop_preconditions(emitter, function, cmp_ins)
    if pre is None:
        return None
    iv_reg, bound_reg = pre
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
    o_ref, o_len, o_idx, st_val = st_ins.registers
    iv_pair = _match_iv_inc_by_1(iv_reg, defs)
    if iv_pair is None:
        return None
    iv_ins, c1_ins = iv_pair

    top_ins = defs.get(st_val)
    if top_ins is None:
        return None
    s_load: AssemblyInstruction | None = None
    add_ins: AssemblyInstruction | None = None
    if top_ins.opcode is AssemblyOpcode.TADD and len(top_ins.registers) == 3:
        add_ins = top_ins
        a1, a2 = top_ins.registers[1], top_ins.registers[2]
        d1, d2 = defs.get(a1), defs.get(a2)
        if d1 is not None and d1.opcode is AssemblyOpcode.TSLOAD and d2 is not None and d2.opcode is AssemblyOpcode.TMUL:
            s_load, mul_ins = d1, d2
        elif d2 is not None and d2.opcode is AssemblyOpcode.TSLOAD and d1 is not None and d1.opcode is AssemblyOpcode.TMUL:
            s_load, mul_ins = d2, d1
        else:
            return None
        if s_load.reference_target is not AssemblyType.F64:
            return None
    elif top_ins.opcode is AssemblyOpcode.TMUL and len(top_ins.registers) == 3:
        mul_ins = top_ins
    else:
        return None

    m1, m2 = mul_ins.registers[1], mul_ins.registers[2]
    dm1, dm2 = defs.get(m1), defs.get(m2)
    if dm1 is not None and dm1.opcode is AssemblyOpcode.TCVT and m2 not in written:
        cvt_ins, scale_reg = dm1, m2
    elif dm2 is not None and dm2.opcode is AssemblyOpcode.TCVT and m1 not in written:
        cvt_ins, scale_reg = dm2, m1
    else:
        return None
    if function.type_of(scale_reg) is not AssemblyType.F64 or len(cvt_ins.registers) != 2:
        return None
    a_load = defs.get(cvt_ins.registers[1])
    if a_load is None or a_load.opcode is not AssemblyOpcode.TSLOAD or a_load.reference_target is not AssemblyType.I64:
        return None

    _, a_ref, a_len, a_idx = a_load.registers
    ok_a, a_base = _match_affine_idx(a_idx, iv_reg, defs, written, function)
    ok_o, o_base = _match_affine_idx(o_idx, iv_reg, defs, written, function)
    if not (ok_a and ok_o):
        return None

    s_ref = s_len = s_base = None
    s_idx: int | None = None
    if s_load is not None:
        _, s_ref, s_len, s_idx = s_load.registers
        ok_s, s_base = _match_affine_idx(s_idx, iv_reg, defs, written, function)
        if not ok_s:
            return None

    allowed = {id(st_ins), id(iv_ins), id(c1_ins), id(mul_ins), id(cvt_ins), id(a_load)}
    if add_ins is not None:
        allowed.add(id(add_ins))
    if s_load is not None:
        allowed.add(id(s_load))
    for idx_r in (a_idx, o_idx, s_idx):
        if idx_r is not None and idx_r != iv_reg and idx_r in defs and defs[idx_r].opcode is AssemblyOpcode.TADD:
            allowed.add(id(defs[idx_r]))
    if any(id(ins) not in allowed for ins in insns):
        return None
    reqs = [scale_reg, a_ref, a_len, o_ref, o_len]
    if s_ref is not None and s_len is not None:
        reqs.extend((s_ref, s_len))
    for req in reqs:
        if req in written or req in emitter._initialization_tracking_registers:
            return None
    for opt in (a_base, o_base, s_base):
        if opt is not None and (opt in written or opt in emitter._initialization_tracking_registers):
            return None
    return I64ScaleLinearKernelSpec(
        iv_reg=iv_reg, bound_reg=bound_reg, scale_reg=scale_reg,
        a_ref_reg=a_ref, a_len_reg=a_len, a_base_reg=a_base,
        o_ref_reg=o_ref, o_len_reg=o_len, o_base_reg=o_base,
        s_ref_reg=s_ref, s_len_reg=s_len, s_base_reg=s_base,
        a_bounds_proven=bool(a_load.bounds_proven),
        o_bounds_proven=bool(st_ins.bounds_proven),
        s_bounds_proven=bool(s_load.bounds_proven) if s_load is not None else True,
    )


def _emit_4xi64_to_f64_checked(
    src_ptr: str,
    dst_ymm: str,
    tmp_xmm_a: str,
    tmp_xmm_b: str,
    slow_lbl: str,
    cont_lbl: str,
) -> tuple[list[str], list[str]]:
    """Emit fast 4x i64 -> f64 via vcvtdq2pd with exact 64-bit fallback chunk."""
    fast = [
        f"    vmovdqu {dst_ymm}, ymmword ptr [{src_ptr}]",
        f"    vextracti128 {tmp_xmm_b}, {dst_ymm}, 1",
        f"    vshufps {tmp_xmm_a}, xmm{dst_ymm[3:]}, {tmp_xmm_b}, 0x88",
        f"    vshufps {tmp_xmm_b}, xmm{dst_ymm[3:]}, {tmp_xmm_b}, 0xDD",
        f"    vpsrad xmm{dst_ymm[3:]}, {tmp_xmm_a}, 31",
        f"    vpcmpeqd xmm{dst_ymm[3:]}, xmm{dst_ymm[3:]}, {tmp_xmm_b}",
        f"    vpmovmskb eax, xmm{dst_ymm[3:]}",
        "    cmp eax, 0xFFFF",
        f"    jne {slow_lbl}",
        f"    vcvtdq2pd {dst_ymm}, {tmp_xmm_a}",
        f"{cont_lbl}:",
    ]
    # Slow path converts 4 exact i64s into dst_ymm via vcvtsi2sd + vinsertf128
    slow = [
        f"{slow_lbl}:",
        f"    vcvtsi2sd {tmp_xmm_a}, {tmp_xmm_a}, qword ptr [{src_ptr}]",
        f"    vcvtsi2sd {tmp_xmm_b}, {tmp_xmm_b}, qword ptr [{src_ptr} + 8]",
        f"    vunpcklpd {tmp_xmm_a}, {tmp_xmm_a}, {tmp_xmm_b}",
        f"    vcvtsi2sd xmm{dst_ymm[3:]}, xmm{dst_ymm[3:]}, qword ptr [{src_ptr} + 16]",
        f"    vcvtsi2sd {tmp_xmm_b}, {tmp_xmm_b}, qword ptr [{src_ptr} + 24]",
        f"    vunpcklpd xmm{dst_ymm[3:]}, xmm{dst_ymm[3:]}, {tmp_xmm_b}",
        f"    vinsertf128 {dst_ymm}, ymm{tmp_xmm_a[3:]}, xmm{dst_ymm[3:]}, 1",
        f"    jmp {cont_lbl}",
    ]
    return fast, slow


def emit_i64_scale_linear_kernel(
    emitter,
    layout: FrameLayout,
    spec: I64ScaleLinearKernelSpec,
    *,
    exit_mangled: str,
    scalar_fallback_mangled: str,
) -> list[str]:
    seq = getattr(emitter, "_ternary_simd_seq", 0)
    emitter._ternary_simd_seq = seq + 1
    p = f".L__s3_i64slin_{seq}"
    is_add = spec.s_ref_reg is not None

    live_xmms = _live_xmms_to_preserve(emitter, 4)
    xmm_bytes = 16 * len(live_xmms)
    lbl_gfail = f"{p}_gfail"
    lbl_v4 = f"{p}_v4"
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
    lines.extend(emit_fma_cached_check(emitter, p, lbl_gfail) if is_add else _emit_avx2_cached_check(emitter, p, lbl_gfail))

    op_iv = _reg_location_operand(emitter, layout, spec.iv_reg, xmm_save_bytes=xmm_bytes)
    op_bnd = _reg_location_operand(emitter, layout, spec.bound_reg, xmm_save_bytes=xmm_bytes)
    lines.extend((
        f"    mov rdx, {op_iv}",
        "    test rdx, rdx",
        f"    js {lbl_gfail}",
        f"    mov rcx, {op_bnd}",
        "    cmp rcx, rdx",
        f"    jle {lbl_gfail}",
        *_emit_bounds_and_ptr(
            emitter, layout, spec.a_ref_reg, spec.a_len_reg, spec.a_base_reg, spec.a_bounds_proven,
            ptr_gpr="rsi", elem_shift=3, lbl_gfail=lbl_gfail, xmm_bytes=xmm_bytes, scratch_idx_gpr="r8",
        ),
        *_emit_bounds_and_ptr(
            emitter, layout, spec.o_ref_reg, spec.o_len_reg, spec.o_base_reg, spec.o_bounds_proven,
            ptr_gpr="rdi", elem_shift=3, lbl_gfail=lbl_gfail, xmm_bytes=xmm_bytes, scratch_idx_gpr="r8",
        ),
    ))
    if is_add:
        assert spec.s_ref_reg is not None and spec.s_len_reg is not None
        lines.extend(
            _emit_bounds_and_ptr(
                emitter, layout, spec.s_ref_reg, spec.s_len_reg, spec.s_base_reg, spec.s_bounds_proven,
                ptr_gpr="r9", elem_shift=3, lbl_gfail=lbl_gfail, xmm_bytes=xmm_bytes, scratch_idx_gpr="r8",
            )
        )
    lines.extend((
        "    mov rbx, rcx",
        "    sub rcx, rdx",
        f"    jo {lbl_gfail}",
        "    mov r8, rcx",
        "    shl r8, 3",
        *_emit_non_overlap_guard("rdi", "rsi", "r8", f"{p}_no_oa", lbl_gfail, allow_equal=False),
        *(_emit_non_overlap_guard("rdi", "r9", "r8", f"{p}_no_os", lbl_gfail, allow_equal=True) if is_add else ()),
        _emit_load_f64_reg(emitter, layout, spec.scale_reg, "xmm4", live_xmms),
        "    vbroadcastsd ymm4, xmm4",
        "    cmp rcx, 4",
        f"    jb {lbl_tail_chk}",
        "    .p2align 4, 0x90",
        f"{lbl_v4}:",
    ))
    fast_cvt, slow_cvt = _emit_4xi64_to_f64_checked("rsi", "ymm0", "xmm1", "xmm2", f"{p}_slow4", f"{p}_cont4")
    lines.extend(fast_cvt)
    use_fma = bool(getattr(emitter.program, "allow_fp_reassociation", False))
    if is_add:
        if use_fma:
            lines.extend((
                "    vmovupd ymm1, ymmword ptr [r9]",
                "    vfmadd231pd ymm1, ymm0, ymm4",
                "    vmovupd ymmword ptr [rdi], ymm1",
                "    add r9, 32",
            ))
        else:
            lines.extend((
                "    vmulpd ymm0, ymm0, ymm4",
                "    vaddpd ymm1, ymm0, ymmword ptr [r9]",
                "    vmovupd ymmword ptr [rdi], ymm1",
                "    add r9, 32",
            ))
    else:
        lines.extend((
            "    vmulpd ymm0, ymm0, ymm4",
            "    vmovupd ymmword ptr [rdi], ymm0",
        ))
    lines.extend((
        "    add rsi, 32",
        "    add rdi, 32",
        "    sub rcx, 4",
        "    cmp rcx, 4",
        f"    jae {lbl_v4}",
        f"{lbl_tail_chk}:",
        "    test rcx, rcx",
        f"    jz {lbl_done}",
        f"{lbl_tail}:",
        "    vcvtsi2sd xmm0, xmm0, qword ptr [rsi]",
        *(
            (
                (
                    "    vmovsd xmm1, qword ptr [r9]",
                    "    vfmadd231sd xmm1, xmm0, xmm4",
                    "    vmovsd qword ptr [rdi], xmm1",
                    "    add r9, 8",
                )
                if use_fma
                else (
                    "    vmulsd xmm0, xmm0, xmm4",
                    "    vaddsd xmm1, xmm0, qword ptr [r9]",
                    "    vmovsd qword ptr [rdi], xmm1",
                    "    add r9, 8",
                )
            )
            if is_add
            else (
                "    vmulsd xmm0, xmm0, xmm4",
                "    vmovsd qword ptr [rdi], xmm0",
            )
        ),
        "    add rsi, 8",
        "    add rdi, 8",
        "    dec rcx",
        f"    jnz {lbl_tail}",
        f"{lbl_done}:",
    ))
    lines.extend(_emit_epilogue_and_gfail(emitter, layout, spec.iv_reg, live_xmms, xmm_bytes, exit_mangled, scalar_fallback_mangled, lbl_gfail))
    lines.extend(slow_cvt)
    return lines


# =============================================================================
# 6. 4-Wide Branchless i64 -> f64 ReLU^2 Gate
# =============================================================================


@dataclass(frozen=True, slots=True)
class I64Relu2GateKernelSpec:
    iv_reg: int
    bound_reg: int
    sg_reg: int
    su_reg: int
    g_ref_reg: int
    g_len_reg: int
    g_base_reg: int | None
    u_ref_reg: int
    u_len_reg: int
    u_base_reg: int | None
    o_ref_reg: int
    o_len_reg: int
    o_base_reg: int | None
    g_bounds_proven: bool
    u_bounds_proven: bool
    o_bounds_proven: bool


def match_rotated_i64_relu2_gate_loop(
    emitter,
    function: AssemblyFunction,
    cmp_ins: AssemblyInstruction,
    body_blk: AssemblyBlock,
) -> I64Relu2GateKernelSpec | None:
    """Match: gv=f64_max(to_f64(g[i])*sg, 0.0); uv=to_f64(u[i])*su; out[i]=gv*gv*uv."""
    pre = _check_rotated_loop_preconditions(emitter, function, cmp_ins)
    if pre is None:
        return None
    iv_reg, bound_reg = pre
    insns = body_blk.instructions[:-1]
    if len(insns) < 11 or len(insns) > 20:
        return None
    defs: dict[int, AssemblyInstruction] = {}
    written: set[int] = set()
    stores: list[AssemblyInstruction] = []
    for ins in insns:
        if ins.opcode in {AssemblyOpcode.TSTORE, AssemblyOpcode.TREFSTORE}:
            return None
        if ins.opcode is AssemblyOpcode.TSSTORE:
            stores.append(ins)
            continue
        if ins.opcode is AssemblyOpcode.TCALL and ins.callee != "f64_max":
            return None
        if ins.registers:
            defs[ins.registers[0]] = ins
            written.add(ins.registers[0])
    if len(stores) != 1:
        return None
    st_ins = stores[0]
    if st_ins.reference_target is not AssemblyType.F64 or len(st_ins.registers) != 4:
        return None
    o_ref, o_len, o_idx, st_val = st_ins.registers
    iv_pair = _match_iv_inc_by_1(iv_reg, defs)
    if iv_pair is None:
        return None
    iv_ins, c1_ins = iv_pair

    # out = (gv * gv) * uv
    m_out = defs.get(st_val)
    if m_out is None or m_out.opcode is not AssemblyOpcode.TMUL or len(m_out.registers) != 3:
        return None
    p1, p2 = m_out.registers[1], m_out.registers[2]
    dp1, dp2 = defs.get(p1), defs.get(p2)
    if dp1 is not None and dp1.opcode is AssemblyOpcode.TMUL and dp1.registers[1] == dp1.registers[2]:
        m_sq, m_u = dp1, dp2
    elif dp2 is not None and dp2.opcode is AssemblyOpcode.TMUL and dp2.registers[1] == dp2.registers[2]:
        m_sq, m_u = dp2, dp1
    else:
        return None
    if m_u is None or m_u.opcode is not AssemblyOpcode.TMUL or len(m_u.registers) != 3:
        return None

    gv_reg = m_sq.registers[1]
    max_ins = defs.get(gv_reg)
    if max_ins is None or max_ins.opcode is not AssemblyOpcode.TCALL or max_ins.callee != "f64_max":
        return None
    c0 = defs.get(max_ins.registers[2])
    if c0 is not None and c0.opcode is AssemblyOpcode.TCONST and c0.immediate == 0.0:
        m_g = defs.get(max_ins.registers[1])
    else:
        c0 = defs.get(max_ins.registers[1])
        if c0 is None or c0.opcode is not AssemblyOpcode.TCONST or c0.immediate != 0.0:
            return None
        m_g = defs.get(max_ins.registers[2])
    if m_g is None or m_g.opcode is not AssemblyOpcode.TMUL or len(m_g.registers) != 3:
        return None

    def _unpack_scaled_i64_load(mul_i: AssemblyInstruction):
        a, b = mul_i.registers[1], mul_i.registers[2]
        da, db = defs.get(a), defs.get(b)
        if da is not None and da.opcode is AssemblyOpcode.TCVT and b not in written:
            cvt, sc = da, b
        elif db is not None and db.opcode is AssemblyOpcode.TCVT and a not in written:
            cvt, sc = db, a
        else:
            return None
        if function.type_of(sc) is not AssemblyType.F64:
            return None
        ld = defs.get(cvt.registers[1])
        if ld is None or ld.opcode is not AssemblyOpcode.TSLOAD or ld.reference_target is not AssemblyType.I64:
            return None
        return cvt, ld, sc

    g_part = _unpack_scaled_i64_load(m_g)
    u_part = _unpack_scaled_i64_load(m_u)
    if g_part is None or u_part is None:
        return None
    g_cvt, g_load, sg_reg = g_part
    u_cvt, u_load, su_reg = u_part

    _, g_ref, g_len, g_idx = g_load.registers
    _, u_ref, u_len, u_idx = u_load.registers
    ok_g, g_base = _match_affine_idx(g_idx, iv_reg, defs, written, function)
    ok_u, u_base = _match_affine_idx(u_idx, iv_reg, defs, written, function)
    ok_o, o_base = _match_affine_idx(o_idx, iv_reg, defs, written, function)
    if not (ok_g and ok_u and ok_o):
        return None

    allowed = {
        id(st_ins), id(iv_ins), id(c1_ins), id(m_out), id(m_sq), id(max_ins),
        id(c0), id(m_g), id(g_cvt), id(g_load), id(m_u), id(u_cvt), id(u_load),
    }
    for idx_r in (g_idx, u_idx, o_idx):
        if idx_r != iv_reg and idx_r in defs and defs[idx_r].opcode is AssemblyOpcode.TADD:
            allowed.add(id(defs[idx_r]))
    if any(id(ins) not in allowed for ins in insns):
        return None
    for req in (sg_reg, su_reg, g_ref, g_len, u_ref, u_len, o_ref, o_len):
        if req in written or req in emitter._initialization_tracking_registers:
            return None
    for opt in (g_base, u_base, o_base):
        if opt is not None and (opt in written or opt in emitter._initialization_tracking_registers):
            return None
    return I64Relu2GateKernelSpec(
        iv_reg=iv_reg, bound_reg=bound_reg, sg_reg=sg_reg, su_reg=su_reg,
        g_ref_reg=g_ref, g_len_reg=g_len, g_base_reg=g_base,
        u_ref_reg=u_ref, u_len_reg=u_len, u_base_reg=u_base,
        o_ref_reg=o_ref, o_len_reg=o_len, o_base_reg=o_base,
        g_bounds_proven=bool(g_load.bounds_proven),
        u_bounds_proven=bool(u_load.bounds_proven),
        o_bounds_proven=bool(st_ins.bounds_proven),
    )


def emit_i64_relu2_gate_kernel(
    emitter,
    layout: FrameLayout,
    spec: I64Relu2GateKernelSpec,
    *,
    exit_mangled: str,
    scalar_fallback_mangled: str,
) -> list[str]:
    seq = getattr(emitter, "_ternary_simd_seq", 0)
    emitter._ternary_simd_seq = seq + 1
    p = f".L__s3_i64relu2_{seq}"

    live_xmms = _live_xmms_to_preserve(emitter, 7)
    xmm_bytes = 16 * len(live_xmms)
    lbl_gfail = f"{p}_gfail"
    lbl_v4 = f"{p}_v4"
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
    lines.extend((
        f"    mov rdx, {op_iv}",
        "    test rdx, rdx",
        f"    js {lbl_gfail}",
        f"    mov rcx, {op_bnd}",
        "    cmp rcx, rdx",
        f"    jle {lbl_gfail}",
        *_emit_bounds_and_ptr(
            emitter, layout, spec.g_ref_reg, spec.g_len_reg, spec.g_base_reg, spec.g_bounds_proven,
            ptr_gpr="rsi", elem_shift=3, lbl_gfail=lbl_gfail, xmm_bytes=xmm_bytes, scratch_idx_gpr="r8",
        ),
        *_emit_bounds_and_ptr(
            emitter, layout, spec.u_ref_reg, spec.u_len_reg, spec.u_base_reg, spec.u_bounds_proven,
            ptr_gpr="r9", elem_shift=3, lbl_gfail=lbl_gfail, xmm_bytes=xmm_bytes, scratch_idx_gpr="r8",
        ),
        *_emit_bounds_and_ptr(
            emitter, layout, spec.o_ref_reg, spec.o_len_reg, spec.o_base_reg, spec.o_bounds_proven,
            ptr_gpr="rdi", elem_shift=3, lbl_gfail=lbl_gfail, xmm_bytes=xmm_bytes, scratch_idx_gpr="r8",
        ),
        "    mov rbx, rcx",
        "    sub rcx, rdx",
        f"    jo {lbl_gfail}",
        "    mov r8, rcx",
        "    shl r8, 3",
        *_emit_non_overlap_guard("rdi", "rsi", "r8", f"{p}_no_og", lbl_gfail, allow_equal=False),
        *_emit_non_overlap_guard("rdi", "r9", "r8", f"{p}_no_ou", lbl_gfail, allow_equal=False),
        _emit_load_f64_reg(emitter, layout, spec.sg_reg, "xmm5", live_xmms),
        "    vbroadcastsd ymm5, xmm5",
        _emit_load_f64_reg(emitter, layout, spec.su_reg, "xmm6", live_xmms),
        "    vbroadcastsd ymm6, xmm6",
        "    vxorpd ymm7, ymm7, ymm7",
        "    cmp rcx, 4",
        f"    jb {lbl_tail_chk}",
        "    .p2align 4, 0x90",
        f"{lbl_v4}:",
    ))
    g_fast, g_slow = _emit_4xi64_to_f64_checked("rsi", "ymm0", "xmm1", "xmm2", f"{p}_gslow4", f"{p}_gcont4")
    u_fast, u_slow = _emit_4xi64_to_f64_checked("r9", "ymm3", "xmm1", "xmm2", f"{p}_uslow4", f"{p}_ucont4")
    lines.extend(g_fast)
    lines.extend((
        "    vmulpd ymm0, ymm0, ymm5",
        "    vmaxpd ymm0, ymm0, ymm7",
        "    vmulpd ymm0, ymm0, ymm0",
    ))
    lines.extend(u_fast)
    lines.extend((
        "    vmulpd ymm3, ymm3, ymm6",
        "    vmulpd ymm0, ymm0, ymm3",
        "    vmovupd ymmword ptr [rdi], ymm0",
        "    add rsi, 32",
        "    add r9, 32",
        "    add rdi, 32",
        "    sub rcx, 4",
        "    cmp rcx, 4",
        f"    jae {lbl_v4}",
        f"{lbl_tail_chk}:",
        "    test rcx, rcx",
        f"    jz {lbl_done}",
        f"{lbl_tail}:",
        "    vcvtsi2sd xmm0, xmm0, qword ptr [rsi]",
        "    vmulsd xmm0, xmm0, xmm5",
        "    vmaxsd xmm0, xmm0, xmm7",
        "    vmulsd xmm0, xmm0, xmm0",
        "    vcvtsi2sd xmm3, xmm3, qword ptr [r9]",
        "    vmulsd xmm3, xmm3, xmm6",
        "    vmulsd xmm0, xmm0, xmm3",
        "    vmovsd qword ptr [rdi], xmm0",
        "    add rsi, 8",
        "    add r9, 8",
        "    add rdi, 8",
        "    dec rcx",
        f"    jnz {lbl_tail}",
        f"{lbl_done}:",
    ))
    lines.extend(_emit_epilogue_and_gfail(emitter, layout, spec.iv_reg, live_xmms, xmm_bytes, exit_mangled, scalar_fallback_mangled, lbl_gfail))
    lines.extend(g_slow)
    lines.extend(u_slow)
    return lines


def render_v170_simd_rodata(flags: set[str]) -> list[str]:
    if "f64_v170" not in flags:
        return []
    return [
        ".p2align 5",
        "__s3_f64_abs_mask:",
        "    .quad 0x7FFFFFFFFFFFFFFF, 0x7FFFFFFFFFFFFFFF, 0x7FFFFFFFFFFFFFFF, 0x7FFFFFFFFFFFFFFF",
        ".p2align 5",
        "__s3_f64_sign_mask:",
        "    .quad 0x8000000000000000, 0x8000000000000000, 0x8000000000000000, 0x8000000000000000",
        ".p2align 5",
        "__s3_f64_half:",
        "    .double 0.5, 0.5, 0.5, 0.5",
        ".p2align 5",
        "__s3_f64_neg364:",
        "    .double -364.0, -364.0, -364.0, -364.0",
        ".p2align 5",
        "__s3_f64_pos364:",
        "    .double 364.0, 364.0, 364.0, 364.0",
    ]
