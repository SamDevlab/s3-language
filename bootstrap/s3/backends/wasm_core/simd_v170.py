"""S3 v1.7.0 structural W3C WebAssembly SIMD (v128) kernels.

Mirrors the x86-64 v1.7.0 vector kernels with exact S3 instruction-fuel accounting,
slice bounds, overlap guards, NaN/Inf trap parity, and 100% scalar fallback:
  1. 2D 4-row register-blocked f64x2 MatVec (lm_head_tied_off)
  2. 4-wide f64x2 AbsMax reduction (f64_abs + f64_max)
  3. 4-wide branchless f64 -> tryte quantization (i32x4.trunc_sat_f64x2_s_zero + i16x8.narrow_i32x4_s)
  4. 4-wide f64x2 RMSNorm scale-mul (out = x * s * g)
  5. 2-wide i64 -> f64x2 scale-store & scale-add (exact i32 fast-path + 64-bit fallback)
  6. 2-wide branchless i64 -> f64x2 ReLU^2 gate (exact i32 fast-path + 64-bit fallback)
"""

from __future__ import annotations

import struct

from ...assembly import AssemblyInstruction, AssemblyOpcode as Op, AssemblyType as Ty


_SIGN_MASK_F64X2 = struct.pack("<2Q", 0x8000000000000000, 0x8000000000000000)
_HALF_F64X2 = struct.pack("<2d", 0.5, 0.5)
_NEG364_F64X2 = struct.pack("<2d", -364.0, -364.0)
_POS364_F64X2 = struct.pack("<2d", 364.0, 364.0)
_ZERO_F64X2 = struct.pack("<2d", 0.0, 0.0)
_SHUF_LO32_FROM_2XI64 = bytes((0, 1, 2, 3, 8, 9, 10, 11, 0, 1, 2, 3, 8, 9, 10, 11))
_SHUF_HI32_FROM_2XI64 = bytes((4, 5, 6, 7, 12, 13, 14, 15, 4, 5, 6, 7, 12, 13, 14, 15))
_SHUF_PAIR_2XI32 = bytes((0, 1, 2, 3, 4, 5, 6, 7, 16, 17, 18, 19, 20, 21, 22, 23))


def _loop_children(loop_node, plan) -> list:
    return [n for n in plan.loops_by_header.values() if n.parent == loop_node.header]


def _analyze_simple_1block_loop(emitter, loop_node, plan):
    """Parse common 1-block while (m_i < bound) with m_i += 1; return dict or None."""
    if _loop_children(loop_node, plan) or len(loop_node.members) != 2:
        return None
    hdr = emitter.blocks[loop_node.header]
    body_lbls = [m for m in loop_node.members if m != loop_node.header]
    if len(body_lbls) != 1:
        return None
    body = emitter.blocks[body_lbls[0]]
    if len(hdr.instructions) != 4:
        return None
    h0, h1, h2, h3 = hdr.instructions
    if not (
        h0.opcode is Op.TCONST
        and h0.immediate == 0
        and h1.opcode is Op.TLOAD
        and h1.memory is not None
        and h2.opcode is Op.TREL
        and h2.immediate == 2
        and h2.registers[1] == h1.registers[0]
        and h3.opcode is Op.TBR3
        and h3.labels[0] == body.label
    ):
        return None
    m_i = h1.memory
    bound_reg = h2.registers[2]
    if m_i not in emitter.ctx.memory_values or m_i in emitter.ctx.memory_flags:
        return None
    if bound_reg not in emitter.ctx.registers or bound_reg in emitter.ctx.register_flags:
        return None

    exit_tramp_cost = 1 if h3.labels[1] in loop_node.exit_trampolines else 0
    if not body.instructions or body.instructions[-1].opcode is not Op.TJMP:
        return None
    if body.instructions[-1].labels[0] != loop_node.header:
        return None

    insns = body.instructions[:-1]
    b_loads: dict[int, int] = {}
    b_consts: dict[int, object] = {}
    b_tadd: dict[int, tuple[int, int]] = {}
    b_defs: dict[int, AssemblyInstruction] = {}
    loop_defs: set[int] = set()
    mem_stores: list[tuple[int, int]] = []
    slice_stores: list[AssemblyInstruction] = []

    for ins in insns:
        if ins.opcode is Op.TLOAD and ins.memory is not None:
            b_loads[ins.registers[0]] = ins.memory
        elif ins.opcode is Op.TCONST:
            b_consts[ins.registers[0]] = ins.immediate
        elif ins.opcode is Op.TADD and len(ins.registers) == 3:
            b_tadd[ins.registers[0]] = (ins.registers[1], ins.registers[2])
        elif ins.opcode is Op.TSTORE and ins.memory is not None:
            mem_stores.append((ins.memory, ins.registers[1]))
        elif ins.opcode is Op.TSSTORE:
            slice_stores.append(ins)
        if ins.opcode not in {Op.TSTORE, Op.TSSTORE, Op.TJMP, Op.TBR3} and ins.registers:
            b_defs[ins.registers[0]] = ins
            loop_defs.add(ins.registers[0])

    if bound_reg in loop_defs:
        return None

    # Verify exactly one m_i store: m_i = m_i + 1
    i_stores = [val for mem, val in mem_stores if mem == m_i]
    if len(i_stores) != 1:
        return None
    i_inc_reg = i_stores[0]
    if i_inc_reg not in b_tadd:
        return None
    ia, ib = b_tadd[i_inc_reg]
    if not (
        (b_loads.get(ia) == m_i and b_consts.get(ib) == 1)
        or (b_loads.get(ib) == m_i and b_consts.get(ia) == 1)
    ):
        return None

    return {
        "hdr": hdr,
        "body": body,
        "insns": insns,
        "m_i": m_i,
        "bound_reg": bound_reg,
        "b_loads": b_loads,
        "b_consts": b_consts,
        "b_tadd": b_tadd,
        "b_defs": b_defs,
        "loop_defs": loop_defs,
        "mem_stores": mem_stores,
        "slice_stores": slice_stores,
        "w_iter": len(hdr.instructions) + len(body.instructions),
        "w_exit": len(hdr.instructions) + exit_tramp_cost,
    }


def _resolve_affine_slice_idx(emitter, s_idx: int, m_i: int, info: dict, forbid_mems: set[int]):
    """Resolve slice index as m_i or (base_reg/base_mem + m_i); returns (ok, base_reg, base_mem)."""
    b_loads = info["b_loads"]
    b_tadd = info["b_tadd"]
    loop_defs = info["loop_defs"]
    if b_loads.get(s_idx) == m_i:
        return True, None, None
    if s_idx in b_tadd:
        x1, x2 = b_tadd[s_idx]
        if b_loads.get(x1) == m_i:
            other = x2
        elif b_loads.get(x2) == m_i:
            other = x1
        else:
            return False, None, None
        if other in b_loads:
            bm = b_loads[other]
            if bm in forbid_mems or bm not in emitter.ctx.memory_values or bm in emitter.ctx.memory_flags:
                return False, None, None
            return True, None, bm
        if other in emitter.ctx.registers and other not in emitter.ctx.register_flags and other not in loop_defs:
            return True, other, None
    return False, None, None


def _resolve_invariant_f64(emitter, reg: int, info: dict, forbid_mems: set[int]):
    """Return (ok, reg_or_None, mem_or_None) for a loop-invariant f64 value."""
    b_loads = info["b_loads"]
    if reg in b_loads:
        m = b_loads[reg]
        if m in forbid_mems or m not in emitter.ctx.memory_values or m in emitter.ctx.memory_flags:
            return False, None, None
        return True, None, m
    if reg in info["loop_defs"]:
        return False, None, None
    if reg not in emitter.ctx.registers or reg in emitter.ctx.register_flags:
        return False, None, None
    if emitter.ctx.function.type_of(reg) is not Ty.F64:
        return False, None, None
    return True, reg, None


def _emit_load_invariant_f64(emitter, reg: int | None, mem: int | None) -> None:
    """Push loop-invariant f64 onto WASM value stack."""
    loc = emitter.ctx.memory_values[mem] if mem is not None else emitter.ctx.registers[reg]
    emitter.code.local_get(loc)
    emitter.code.op(0xBF)  # f64.reinterpret_i64


def _emit_slice_bounds_and_ptr(
    emitter,
    ref_loc: int,
    len_loc: int,
    base_reg: int | None,
    base_mem: int | None,
    i_loc: int,
    bnd_loc: int,
    base_tmp_i64: int,
    ptr_out_i32: int,
    elem_shift: int,
    skip_lbl: str,
) -> None:
    """Check 0 <= base <= len, bound <= len - base, and compute ptr_out_i32 = ref + ((base + i) << elem_shift)."""
    c = emitter.code
    if base_reg is not None or base_mem is not None:
        b_loc = emitter.ctx.memory_values[base_mem] if base_mem is not None else emitter.ctx.registers[base_reg]
        c.local_get(b_loc)
        c.local_tee(base_tmp_i64)
        c.op(0x42); c.i64(0); c.op(0x53); c.branch_if(skip_lbl)  # base < 0
        c.local_get(base_tmp_i64); c.local_get(len_loc); c.op(0x55); c.branch_if(skip_lbl)  # base > len
        c.local_get(bnd_loc)
        c.local_get(len_loc); c.local_get(base_tmp_i64); c.op(0x7D)  # len - base
        c.op(0x55); c.branch_if(skip_lbl)  # bound > len - base
        c.local_get(ref_loc); c.op(0xA7)  # i32.wrap_i64
        c.local_get(base_tmp_i64); c.local_get(i_loc); c.op(0x7C); c.op(0xA7)
        if elem_shift > 0:
            c.op(0x41); c.i32(elem_shift); c.op(0x74)
        c.op(0x6A)
        c.local_set(ptr_out_i32)
    else:
        c.local_get(bnd_loc); c.local_get(len_loc); c.op(0x55); c.branch_if(skip_lbl)  # bound > len
        c.local_get(ref_loc); c.op(0xA7)
        c.local_get(i_loc); c.op(0xA7)
        if elem_shift > 0:
            c.op(0x41); c.i32(elem_shift); c.op(0x74)
        c.op(0x6A)
        c.local_set(ptr_out_i32)


def _emit_non_overlap_i32(
    emitter,
    dst_ptr: int,
    src_ptr: int,
    dst_bytes_i32: int,
    src_bytes_i32: int,
    skip_lbl: str,
    *,
    allow_equal: bool,
) -> None:
    """Jump to skip_lbl if [dst, dst+dst_bytes) overlaps [src, src+src_bytes) (unless allow_equal and dst == src)."""
    c = emitter.code
    # overlap iff (dst < src + src_bytes) & (src < dst + dst_bytes) [& (dst != src if allow_equal)]
    c.local_get(dst_ptr)
    c.local_get(src_ptr); c.local_get(src_bytes_i32); c.op(0x6A)
    c.op(0x49)  # i32.lt_u
    c.local_get(src_ptr)
    c.local_get(dst_ptr); c.local_get(dst_bytes_i32); c.op(0x6A)
    c.op(0x49)  # i32.lt_u
    c.op(0x71)  # i32.and
    if allow_equal:
        c.local_get(dst_ptr); c.local_get(src_ptr); c.op(0x47)  # i32.ne
        c.op(0x71)
    c.branch_if(skip_lbl)


def _emit_fuel_check_and_deduct(
    emitter,
    n_i64: int,
    w_iter: int,
    w_exit: int,
    saved_cost: int,
    skip_lbl: str,
) -> None:
    """Check fuel >= n * w_iter + w_exit and deduct exact fuel; jump to skip_lbl if insufficient."""
    c = emitter.code
    c.local_get(n_i64)
    c.op(0x42); c.i64(w_iter); c.op(0x7E)
    c.op(0x42); c.i64(w_exit); c.op(0x7C)
    c.local_tee(saved_cost)
    c.local_get(emitter.ctx.fuel_local)
    c.op(0x55)  # i64.gt_s: cost > fuel -> skip to scalar (exact exhaustion trap)
    c.branch_if(skip_lbl)
    c.local_get(emitter.ctx.fuel_local)
    c.local_get(saved_cost)
    c.op(0x7D)
    c.local_set(emitter.ctx.fuel_local)


def _emit_common_1d_bounds_preamble(emitter, i_loc: int, bnd_loc: int, n_i64: int, rem_i32: int, skip_lbl: str) -> None:
    """Require 0 <= i < bound and n <= 2**26; set n_i64 = bound - i and rem_i32 = wrap(n)."""
    c = emitter.code
    c.local_get(i_loc); c.op(0x42); c.i64(0); c.op(0x53); c.branch_if(skip_lbl)  # i < 0
    c.local_get(bnd_loc); c.local_get(i_loc); c.op(0x57); c.branch_if(skip_lbl)  # bound <= i
    c.local_get(bnd_loc); c.local_get(i_loc); c.op(0x7D); c.local_tee(n_i64)
    c.op(0x42); c.i64(1 << 26); c.op(0x55); c.branch_if(skip_lbl)  # n > 2**26
    c.local_get(n_i64); c.op(0xA7); c.local_set(rem_i32)


def _emit_2xi64_to_f64x2_direct(emitter, src_ptr_i32: int, byte_off: int) -> None:
    """Push f64x2 converted directly from 2 i64s at [src_ptr_i32 + byte_off] (branchless, exact for all i64)."""
    c = emitter.code
    c.local_get(src_ptr_i32); c.op(0x29); c.op(3); c.u32(byte_off); c.op(0xB9)  # i64.load + f64.convert_i64_s
    c.f64x2_splat()
    c.local_get(src_ptr_i32); c.op(0x29); c.op(3); c.u32(byte_off + 8); c.op(0xB9)
    c.f64x2_replace_lane(1)


# =============================================================================
# 1. 2D 4-Row Register-Blocked f64x2 MatVec (lm_head_tied_off)
# =============================================================================


def match_wasm_f64_matvec(emitter, outer_node, plan) -> dict[str, object] | None:
    children = _loop_children(outer_node, plan)
    if len(children) != 1:
        return None
    inner_node = children[0]
    inner_spec = emitter._match_fast_wasm_f64_dot_loop(inner_node, plan)
    if inner_spec is None:
        return None

    r_hdr = emitter.blocks[outer_node.header]
    if len(r_hdr.instructions) != 4:
        return None
    h0, h1, h2, h3 = r_hdr.instructions
    if not (
        h0.opcode is Op.TCONST and h0.immediate == 0
        and h1.opcode is Op.TLOAD and h1.memory is not None
        and h2.opcode is Op.TREL and h2.immediate == 2
        and h2.registers[1] == h1.registers[0]
        and h3.opcode is Op.TBR3
    ):
        return None
    m_r = h1.memory
    rows_reg = h2.registers[2]
    if m_r not in emitter.ctx.memory_values or m_r in emitter.ctx.memory_flags:
        return None
    if rows_reg not in emitter.ctx.registers or rows_reg in emitter.ctx.register_flags:
        return None

    r_body_lbl = h3.labels[0]
    r_body = emitter.blocks[r_body_lbl]
    if not r_body.instructions or r_body.instructions[-1].opcode is not Op.TJMP:
        return None
    if r_body.instructions[-1].labels[0] != inner_node.header:
        return None

    # Outer body computes eb = [w_off +] r * cols, sets m_acc = 0.0, m_k = 0
    cols_reg = int(inner_spec["bound_reg"])
    m_acc = int(inner_spec["m_acc"])
    m_k = int(inner_spec["m_i"])
    rb_loads: dict[int, int] = {}
    rb_consts: dict[int, object] = {}
    eb_reg: int | None = None
    w_off_reg: int | None = None
    mul_regs: set[int] = set()
    acc_zeroed = False
    k_zeroed = False
    for ins in r_body.instructions[:-1]:
        if ins.opcode is Op.TCONST:
            rb_consts[ins.registers[0]] = ins.immediate
        elif ins.opcode is Op.TLOAD and ins.memory is not None:
            rb_loads[ins.registers[0]] = ins.memory
        elif ins.opcode is Op.TMUL and len(ins.registers) == 3:
            dst, a, b = ins.registers
            if (rb_loads.get(a) == m_r and b == cols_reg) or (rb_loads.get(b) == m_r and a == cols_reg):
                mul_regs.add(dst)
                eb_reg = dst
            else:
                return None
        elif ins.opcode is Op.TADD and len(ins.registers) == 3:
            dst, a, b = ins.registers
            if a in mul_regs:
                eb_reg, w_off_reg = dst, b
            elif b in mul_regs:
                eb_reg, w_off_reg = dst, a
            else:
                return None
        elif ins.opcode is Op.TMOV and len(ins.registers) == 2:
            if ins.registers[1] == eb_reg:
                eb_reg = ins.registers[0]
            else:
                return None
        elif ins.opcode is Op.TSTORE and ins.memory is not None:
            val = ins.registers[1]
            if ins.memory == m_acc and rb_consts.get(val) == 0.0:
                acc_zeroed = True
            elif ins.memory == m_k and rb_consts.get(val) == 0:
                k_zeroed = True
            else:
                return None
        else:
            return None
    if eb_reg is None or not (acc_zeroed and k_zeroed):
        return None
    if w_off_reg is not None and (w_off_reg not in emitter.ctx.registers or w_off_reg in emitter.ctx.register_flags):
        return None

    # Identify which operand of inner_spec uses eb_reg (matrix row) vs invariant x
    if inner_spec["b_base_reg"] == eb_reg and inner_spec["a_base_reg"] != eb_reg:
        x_ref, x_len, x_off_reg, x_off_mem = inner_spec["a_ref"], inner_spec["a_len"], inner_spec["a_base_reg"], inner_spec["a_base_mem"]
        w_ref, w_len = inner_spec["b_ref"], inner_spec["b_len"]
    elif inner_spec["a_base_reg"] == eb_reg and inner_spec["b_base_reg"] != eb_reg:
        x_ref, x_len, x_off_reg, x_off_mem = inner_spec["b_ref"], inner_spec["b_len"], inner_spec["b_base_reg"], inner_spec["b_base_mem"]
        w_ref, w_len = inner_spec["a_ref"], inner_spec["a_len"]
    else:
        return None

    # Latch block after inner exit: y[[y_off+]r] = m_acc; m_r = m_r + 1; jmp r_hdr
    latch_lbl = inner_node.exit_join
    if latch_lbl not in outer_node.members or latch_lbl == outer_node.header:
        return None
    latch = emitter.blocks[latch_lbl]
    if not latch.instructions or latch.instructions[-1].opcode is not Op.TJMP:
        return None
    if latch.instructions[-1].labels[0] != outer_node.header:
        return None
    expected_members = {outer_node.header, r_body_lbl, latch_lbl} | set(inner_node.members) | set(inner_node.exit_trampolines)
    if set(outer_node.members) != expected_members:
        return None

    l_loads: dict[int, int] = {}
    l_consts: dict[int, object] = {}
    l_tadd: dict[int, tuple[int, int]] = {}
    st_ins: AssemblyInstruction | None = None
    r_inc_ok = False
    for ins in latch.instructions[:-1]:
        if ins.opcode is Op.TCONST:
            l_consts[ins.registers[0]] = ins.immediate
        elif ins.opcode is Op.TLOAD and ins.memory is not None:
            l_loads[ins.registers[0]] = ins.memory
        elif ins.opcode is Op.TADD and len(ins.registers) == 3:
            l_tadd[ins.registers[0]] = (ins.registers[1], ins.registers[2])
        elif ins.opcode is Op.TSSTORE:
            if st_ins is not None or ins.reference_target is not Ty.F64:
                return None
            st_ins = ins
        elif ins.opcode is Op.TSTORE and ins.memory == m_r:
            val = ins.registers[1]
            if val in l_tadd:
                a, b = l_tadd[val]
                if (l_loads.get(a) == m_r and l_consts.get(b) == 1) or (l_loads.get(b) == m_r and l_consts.get(a) == 1):
                    r_inc_ok = True
                else:
                    return None
            else:
                return None
        else:
            return None
    if st_ins is None or not r_inc_ok:
        return None
    y_ref, y_len, y_idx, y_val = st_ins.registers
    if l_loads.get(y_val) != m_acc:
        return None
    if y_ref not in emitter.ctx.registers or y_ref in emitter.ctx.register_flags:
        return None
    if y_len not in emitter.ctx.registers or y_len in emitter.ctx.register_flags:
        return None
    y_off_reg: int | None = None
    if l_loads.get(y_idx) == m_r:
        pass
    elif y_idx in l_tadd:
        a, b = l_tadd[y_idx]
        other = b if l_loads.get(a) == m_r else (a if l_loads.get(b) == m_r else None)
        if other is None or other not in emitter.ctx.registers or other in emitter.ctx.register_flags:
            return None
        y_off_reg = other
    else:
        return None

    outer_exit_tramp = 1 if h3.labels[1] in outer_node.exit_trampolines else 0
    w_row_fixed = len(r_hdr.instructions) + len(r_body.instructions) + int(inner_spec["w_exit"]) + len(latch.instructions)
    return {
        "m_r": m_r,
        "rows_reg": rows_reg,
        "cols_reg": cols_reg,
        "x_ref": x_ref, "x_len": x_len, "x_off_reg": x_off_reg, "x_off_mem": x_off_mem,
        "w_ref": w_ref, "w_len": w_len, "w_off_reg": w_off_reg,
        "y_ref": y_ref, "y_len": y_len, "y_off_reg": y_off_reg,
        "w_inner": int(inner_spec["w_iter"]),
        "w_row_fixed": w_row_fixed,
        "w_outer_exit": len(r_hdr.instructions) + outer_exit_tramp,
    }


def emit_wasm_f64_matvec(emitter, spec: dict[str, object], exit_lbl: str) -> None:
    """Emit 2D 4-row register-blocked WASM SIMD f64x2 MatVec with exact fuel and scalar fallback."""
    c = emitter.code
    r_loc = emitter.ctx.memory_values[int(spec["m_r"])]
    rows_loc = emitter.ctx.registers[int(spec["rows_reg"])]
    cols_loc = emitter.ctx.registers[int(spec["cols_reg"])]
    xref_loc = emitter.ctx.registers[int(spec["x_ref"])]
    xlen_loc = emitter.ctx.registers[int(spec["x_len"])]
    wref_loc = emitter.ctx.registers[int(spec["w_ref"])]
    wlen_loc = emitter.ctx.registers[int(spec["w_len"])]
    yref_loc = emitter.ctx.registers[int(spec["y_ref"])]
    ylen_loc = emitter.ctx.registers[int(spec["y_len"])]

    x_base_i32 = emitter.ctx.fast_i32_base + 0
    w_row_i32 = emitter.ctx.fast_i32_base + 1
    y_ptr_i32 = emitter.ctx.fast_i32_base + 2
    stride_i32 = emitter.ctx.fast_i32_base + 3
    rem_rows = emitter.ctx.fast_i32_base + 4
    p1 = emitter.ctx.fast_i32_base + 5
    p2 = emitter.ctx.fast_i32_base + 6
    p3 = emitter.ctx.fast_i32_base + 7
    off_i32 = emitter.ctx.fast_i32_base + 8
    rem_k = emitter.ctx.fast_i32_base + 9

    n_rows_i64 = emitter.ctx.fast_i64_base + 0
    saved_cost = emitter.ctx.fast_i64_base + 1
    woff_i64 = emitter.ctx.fast_i64_base + 2
    yoff_i64 = emitter.ctx.fast_i64_base + 3
    tmp_i64 = emitter.ctx.fast_i64_base + 4

    v_a0 = emitter.ctx.simd_v128_base + 0
    v_a1 = emitter.ctx.simd_v128_base + 1
    v_a2 = emitter.ctx.simd_v128_base + 2
    v_a3 = emitter.ctx.simd_v128_base + 3
    v_x0 = emitter.ctx.simd_v128_base + 4
    v_x1 = emitter.ctx.simd_v128_base + 5

    skip_lbl = f"$f64mv_skip:{exit_lbl}"
    row4_lbl = f"$f64mv_r4:{exit_lbl}"
    k4_lbl = f"$f64mv_k4:{exit_lbl}"
    k4t_lbl = f"$f64mv_k4t:{exit_lbl}"
    row1_lbl = f"$f64mv_r1:{exit_lbl}"
    k1_lbl = f"$f64mv_k1:{exit_lbl}"
    k1t_lbl = f"$f64mv_k1t:{exit_lbl}"

    def _body() -> None:
        # 0 <= r < rows, 0 < cols <= 2**20, n_rows = rows - r <= 2**20
        c.local_get(r_loc); c.op(0x42); c.i64(0); c.op(0x53); c.branch_if(skip_lbl)
        c.local_get(rows_loc); c.local_get(r_loc); c.op(0x57); c.branch_if(skip_lbl)  # rows <= r
        c.local_get(cols_loc); c.op(0x42); c.i64(0); c.op(0x57); c.branch_if(skip_lbl)  # cols <= 0
        c.local_get(cols_loc); c.op(0x42); c.i64(1 << 20); c.op(0x55); c.branch_if(skip_lbl)  # cols > 2**20
        c.local_get(rows_loc); c.local_get(r_loc); c.op(0x7D); c.local_tee(n_rows_i64)
        c.op(0x42); c.i64(1 << 20); c.op(0x55); c.branch_if(skip_lbl)  # n_rows > 2**20
        # x bounds -> x_base_i32
        _emit_slice_bounds_and_ptr(
            emitter, xref_loc, xlen_loc, spec["x_off_reg"], spec["x_off_mem"],
            # i = 0; check x_off + cols <= x_len
            n_rows_i64, cols_loc, tmp_i64, x_base_i32, 3, skip_lbl,
        )
        # Fix x_base_i32 (don't add n_rows_i64! Recompute cleanly with 0)
        if spec["x_off_reg"] is not None or spec["x_off_mem"] is not None:
            c.local_get(xref_loc); c.op(0xA7)
            c.local_get(tmp_i64); c.op(0xA7); c.op(0x41); c.i32(3); c.op(0x74); c.op(0x6A)
            c.local_set(x_base_i32)
        else:
            c.local_get(xref_loc); c.op(0xA7); c.local_set(x_base_i32)
        # w bounds: w_off + rows * cols <= w_len
        if spec["w_off_reg"] is not None:
            c.local_get(emitter.ctx.registers[int(spec["w_off_reg"])]); c.local_tee(woff_i64)
            c.op(0x42); c.i64(0); c.op(0x53); c.branch_if(skip_lbl)
        else:
            c.op(0x42); c.i64(0); c.local_set(woff_i64)
        c.local_get(rows_loc); c.local_get(cols_loc); c.op(0x7E)
        c.local_get(woff_i64); c.op(0x7C)
        c.local_get(wlen_loc); c.op(0x55); c.branch_if(skip_lbl)  # w_off + rows*cols > w_len
        # y bounds: y_off + rows <= y_len
        if spec["y_off_reg"] is not None:
            c.local_get(emitter.ctx.registers[int(spec["y_off_reg"])]); c.local_tee(yoff_i64)
            c.op(0x42); c.i64(0); c.op(0x53); c.branch_if(skip_lbl)
        else:
            c.op(0x42); c.i64(0); c.local_set(yoff_i64)
        c.local_get(yoff_i64); c.local_get(rows_loc); c.op(0x7C)
        c.local_get(ylen_loc); c.op(0x55); c.branch_if(skip_lbl)  # y_off + rows > y_len

        # Compute pointers: w_row_i32, y_ptr_i32, stride_i32, rem_rows
        c.local_get(wref_loc); c.op(0xA7)
        c.local_get(woff_i64); c.local_get(r_loc); c.local_get(cols_loc); c.op(0x7E); c.op(0x7C)
        c.op(0xA7); c.op(0x41); c.i32(3); c.op(0x74); c.op(0x6A); c.local_set(w_row_i32)

        c.local_get(yref_loc); c.op(0xA7)
        c.local_get(yoff_i64); c.local_get(r_loc); c.op(0x7C)
        c.op(0xA7); c.op(0x41); c.i32(3); c.op(0x74); c.op(0x6A); c.local_set(y_ptr_i32)

        c.local_get(cols_loc); c.op(0xA7); c.op(0x41); c.i32(3); c.op(0x74); c.local_set(stride_i32)
        c.local_get(n_rows_i64); c.op(0xA7); c.local_set(rem_rows)

        # Overlap checks: y vs x, y vs w
        c.local_get(rem_rows); c.op(0x41); c.i32(3); c.op(0x74); c.local_set(p1)  # y_bytes
        _emit_non_overlap_i32(emitter, y_ptr_i32, x_base_i32, p1, stride_i32, skip_lbl, allow_equal=False)
        c.local_get(rem_rows); c.local_get(stride_i32); c.op(0x6C); c.local_set(p2)  # w_bytes
        _emit_non_overlap_i32(emitter, y_ptr_i32, w_row_i32, p1, p2, skip_lbl, allow_equal=False)

        # Exact fuel check & deduction
        c.local_get(cols_loc); c.op(0x42); c.i64(int(spec["w_inner"])); c.op(0x7E)
        c.op(0x42); c.i64(int(spec["w_row_fixed"])); c.op(0x7C)
        c.local_get(n_rows_i64); c.op(0x7E)
        c.op(0x42); c.i64(int(spec["w_outer_exit"])); c.op(0x7C)
        c.local_tee(saved_cost)
        c.local_get(emitter.ctx.fuel_local); c.op(0x55); c.branch_if(skip_lbl)  # cost > fuel
        c.local_get(emitter.ctx.fuel_local); c.local_get(saved_cost); c.op(0x7D); c.local_set(emitter.ctx.fuel_local)

        # 4-row loop
        c.local_get(rem_rows); c.op(0x41); c.i32(4); c.op(0x4F)  # >=u 4
        def _do_row4() -> None:
            def _r4_iter() -> None:
                c.local_get(w_row_i32); c.local_get(stride_i32); c.op(0x6A); c.local_set(p1)
                c.local_get(p1); c.local_get(stride_i32); c.op(0x6A); c.local_set(p2)
                c.local_get(p2); c.local_get(stride_i32); c.op(0x6A); c.local_set(p3)
                for va in (v_a0, v_a1, v_a2, v_a3):
                    c.v128_const(_ZERO_F64X2); c.local_set(va)
                c.op(0x41); c.i32(0); c.local_set(off_i32)
                c.local_get(cols_loc); c.op(0xA7); c.local_set(rem_k)

                c.local_get(rem_k); c.op(0x41); c.i32(4); c.op(0x4F)
                def _do_k4() -> None:
                    def _k4_iter() -> None:
                        c.local_get(x_base_i32); c.local_get(off_i32); c.op(0x6A); c.v128_load(3, 0); c.local_set(v_x0)
                        c.local_get(x_base_i32); c.local_get(off_i32); c.op(0x6A); c.v128_load(3, 16); c.local_set(v_x1)
                        for rp, va in ((w_row_i32, v_a0), (p1, v_a1), (p2, v_a2), (p3, v_a3)):
                            c.local_get(va)
                            c.local_get(v_x0); c.local_get(rp); c.local_get(off_i32); c.op(0x6A); c.v128_load(3, 0); c.f64x2_mul(); c.f64x2_add()
                            c.local_get(v_x1); c.local_get(rp); c.local_get(off_i32); c.op(0x6A); c.v128_load(3, 16); c.f64x2_mul(); c.f64x2_add()
                            c.local_set(va)
                        c.local_get(off_i32); c.op(0x41); c.i32(32); c.op(0x6A); c.local_set(off_i32)
                        c.local_get(rem_k); c.op(0x41); c.i32(4); c.op(0x6B); c.local_tee(rem_k)
                        c.op(0x41); c.i32(4); c.op(0x4F); c.branch_if(k4_lbl)
                    c.block("loop", k4_lbl, _k4_iter)
                c.if_else(_do_k4, lambda: None)

                # Store 4 row sums (+ scalar k tail if cols % 4 != 0)
                c.local_get(rem_k); c.op(0x41); c.i32(0); c.op(0x47)
                def _do_k4t() -> None:
                    def _k4t_iter() -> None:
                        c.local_get(x_base_i32); c.local_get(off_i32); c.op(0x6A); c.op(0x2B); c.op(3); c.u32(0); c.f64x2_splat(); c.local_set(v_x0)
                        for rp, va in ((w_row_i32, v_a0), (p1, v_a1), (p2, v_a2), (p3, v_a3)):
                            c.local_get(va)
                            c.local_get(va); c.f64x2_extract_lane(0)
                            c.local_get(v_x0); c.f64x2_extract_lane(0)
                            c.local_get(rp); c.local_get(off_i32); c.op(0x6A); c.op(0x2B); c.op(3); c.u32(0)
                            c.op(0xA2); c.op(0xA0)  # f64.mul, f64.add
                            c.f64x2_replace_lane(0); c.local_set(va)
                        c.local_get(off_i32); c.op(0x41); c.i32(8); c.op(0x6A); c.local_set(off_i32)
                        c.local_get(rem_k); c.op(0x41); c.i32(1); c.op(0x6B); c.local_tee(rem_k)
                        c.branch_if(k4t_lbl)
                    c.block("loop", k4t_lbl, _k4t_iter)
                c.if_else(_do_k4t, lambda: None)

                for idx, va in enumerate((v_a0, v_a1, v_a2, v_a3)):
                    c.local_get(y_ptr_i32)
                    c.local_get(va); c.f64x2_extract_lane(0)
                    c.local_get(va); c.f64x2_extract_lane(1)
                    c.op(0xA0)  # f64.add
                    c.op(0x39); c.op(3); c.u32(idx * 8)  # f64.store
                c.local_get(p3); c.local_get(stride_i32); c.op(0x6A); c.local_set(w_row_i32)
                c.local_get(y_ptr_i32); c.op(0x41); c.i32(32); c.op(0x6A); c.local_set(y_ptr_i32)
                c.local_get(rem_rows); c.op(0x41); c.i32(4); c.op(0x6B); c.local_tee(rem_rows)
                c.op(0x41); c.i32(4); c.op(0x4F); c.branch_if(row4_lbl)
            c.block("loop", row4_lbl, _r4_iter)
        c.if_else(_do_row4, lambda: None)

        # 1-row tail
        c.local_get(rem_rows)
        def _do_row1() -> None:
            def _r1_iter() -> None:
                c.v128_const(_ZERO_F64X2); c.local_set(v_a0)
                c.op(0x41); c.i32(0); c.local_set(off_i32)
                c.local_get(cols_loc); c.op(0xA7); c.local_set(rem_k)
                c.local_get(rem_k); c.op(0x41); c.i32(2); c.op(0x4F)
                def _do_k1() -> None:
                    def _k1_iter() -> None:
                        c.local_get(v_a0)
                        c.local_get(x_base_i32); c.local_get(off_i32); c.op(0x6A); c.v128_load(3, 0)
                        c.local_get(w_row_i32); c.local_get(off_i32); c.op(0x6A); c.v128_load(3, 0)
                        c.f64x2_mul(); c.f64x2_add(); c.local_set(v_a0)
                        c.local_get(off_i32); c.op(0x41); c.i32(16); c.op(0x6A); c.local_set(off_i32)
                        c.local_get(rem_k); c.op(0x41); c.i32(2); c.op(0x6B); c.local_tee(rem_k)
                        c.op(0x41); c.i32(2); c.op(0x4F); c.branch_if(k1_lbl)
                    c.block("loop", k1_lbl, _k1_iter)
                c.if_else(_do_k1, lambda: None)
                c.local_get(y_ptr_i32)
                c.local_get(v_a0); c.f64x2_extract_lane(0)
                c.local_get(v_a0); c.f64x2_extract_lane(1); c.op(0xA0)
                c.op(0x39); c.op(3); c.u32(0)
                c.local_get(rem_k)
                def _fix_odd() -> None:
                    c.local_get(y_ptr_i32)
                    c.local_get(y_ptr_i32); c.op(0x2B); c.op(3); c.u32(0)
                    c.local_get(x_base_i32); c.local_get(off_i32); c.op(0x6A); c.op(0x2B); c.op(3); c.u32(0)
                    c.local_get(w_row_i32); c.local_get(off_i32); c.op(0x6A); c.op(0x2B); c.op(3); c.u32(0)
                    c.op(0xA2); c.op(0xA0)
                    c.op(0x39); c.op(3); c.u32(0)
                c.if_else(_fix_odd, lambda: None)
                c.local_get(w_row_i32); c.local_get(stride_i32); c.op(0x6A); c.local_set(w_row_i32)
                c.local_get(y_ptr_i32); c.op(0x41); c.i32(8); c.op(0x6A); c.local_set(y_ptr_i32)
                c.local_get(rem_rows); c.op(0x41); c.i32(1); c.op(0x6B); c.local_tee(rem_rows)
                c.branch_if(row1_lbl)
            c.block("loop", row1_lbl, _r1_iter)
        c.if_else(_do_row1, lambda: None)

        c.local_get(rows_loc); c.local_set(r_loc)
        c.branch(exit_lbl)

    c.block("block", skip_lbl, _body)


# =============================================================================
# 2. 4-Wide f64x2 AbsMax Reduction
# =============================================================================


def match_wasm_f64_absmax(emitter, loop_node, plan) -> dict[str, object] | None:
    info = _analyze_simple_1block_loop(emitter, loop_node, plan)
    if info is None or info["slice_stores"]:
        return None
    m_i = info["m_i"]
    other_stores = [(m, v) for m, v in info["mem_stores"] if m != m_i]
    if len(other_stores) != 1:
        return None
    m_acc, acc_val_reg = other_stores[0]
    if m_acc not in emitter.ctx.memory_values or m_acc in emitter.ctx.memory_flags:
        return None
    b_defs = info["b_defs"]
    b_loads = info["b_loads"]
    max_ins = b_defs.get(acc_val_reg)
    if max_ins is None or max_ins.opcode is not Op.TCALL or max_ins.callee != "f64_max":
        return None
    _, lhs, rhs = max_ins.registers
    if b_loads.get(lhs) == m_acc:
        abs_reg = rhs
    elif b_loads.get(rhs) == m_acc:
        abs_reg = lhs
    else:
        return None
    abs_ins = b_defs.get(abs_reg)
    if abs_ins is None or abs_ins.opcode is not Op.TCALL or abs_ins.callee != "f64_abs":
        return None
    ld = b_defs.get(abs_ins.registers[1])
    if ld is None or ld.opcode is not Op.TSLOAD or ld.reference_target is not Ty.F64:
        return None
    _, x_ref, x_len, x_idx = ld.registers
    if x_ref not in emitter.ctx.registers or x_ref in emitter.ctx.register_flags or x_ref in info["loop_defs"]:
        return None
    if x_len not in emitter.ctx.registers or x_len in emitter.ctx.register_flags or x_len in info["loop_defs"]:
        return None
    ok_x, xb_reg, xb_mem = _resolve_affine_slice_idx(emitter, x_idx, m_i, info, {m_i, m_acc})
    if not ok_x:
        return None
    for ins in info["insns"]:
        if ins.opcode not in {Op.TCONST, Op.TLOAD, Op.TSTORE, Op.TADD, Op.TSLOAD, Op.TCALL, Op.TMOV}:
            return None
        if ins.opcode is Op.TCALL and ins.callee not in {"f64_abs", "f64_max"}:
            return None
    return {
        "m_i": m_i, "m_acc": m_acc, "bound_reg": info["bound_reg"],
        "x_ref": x_ref, "x_len": x_len, "x_base_reg": xb_reg, "x_base_mem": xb_mem,
        "w_iter": info["w_iter"], "w_exit": info["w_exit"],
    }


def emit_wasm_f64_absmax(emitter, spec: dict[str, object], exit_lbl: str) -> None:
    c = emitter.code
    i_loc = emitter.ctx.memory_values[int(spec["m_i"])]
    acc_loc = emitter.ctx.memory_values[int(spec["m_acc"])]
    bnd_loc = emitter.ctx.registers[int(spec["bound_reg"])]
    xref_loc = emitter.ctx.registers[int(spec["x_ref"])]
    xlen_loc = emitter.ctx.registers[int(spec["x_len"])]

    x_ptr = emitter.ctx.fast_i32_base + 0
    rem_i32 = emitter.ctx.fast_i32_base + 1
    saved_cost = emitter.ctx.fast_i64_base + 0
    base_tmp = emitter.ctx.fast_i64_base + 1
    n_i64 = emitter.ctx.fast_i64_base + 2
    v_m0 = emitter.ctx.simd_v128_base + 0
    v_m1 = emitter.ctx.simd_v128_base + 1

    skip_lbl = f"$absmax_skip:{exit_lbl}"
    v4_lbl = f"$absmax_v4:{exit_lbl}"
    tail_lbl = f"$absmax_t:{exit_lbl}"

    def _body() -> None:
        _emit_common_1d_bounds_preamble(emitter, i_loc, bnd_loc, n_i64, rem_i32, skip_lbl)
        _emit_slice_bounds_and_ptr(emitter, xref_loc, xlen_loc, spec["x_base_reg"], spec["x_base_mem"], i_loc, bnd_loc, base_tmp, x_ptr, 3, skip_lbl)
        _emit_fuel_check_and_deduct(emitter, n_i64, int(spec["w_iter"]), int(spec["w_exit"]), saved_cost, skip_lbl)

        c.local_get(acc_loc); c.op(0xBF); c.f64x2_splat(); c.local_tee(v_m0); c.local_set(v_m1)
        c.local_get(rem_i32); c.op(0x41); c.i32(4); c.op(0x4F)
        def _do_v4() -> None:
            def _v4() -> None:
                c.local_get(v_m0); c.local_get(x_ptr); c.v128_load(3, 0); c.f64x2_abs(); c.f64x2_max(); c.local_set(v_m0)
                c.local_get(v_m1); c.local_get(x_ptr); c.v128_load(3, 16); c.f64x2_abs(); c.f64x2_max(); c.local_set(v_m1)
                c.local_get(x_ptr); c.op(0x41); c.i32(32); c.op(0x6A); c.local_set(x_ptr)
                c.local_get(rem_i32); c.op(0x41); c.i32(4); c.op(0x6B); c.local_tee(rem_i32)
                c.op(0x41); c.i32(4); c.op(0x4F); c.branch_if(v4_lbl)
            c.block("loop", v4_lbl, _v4)
        c.if_else(_do_v4, lambda: None)

        c.local_get(v_m0); c.local_get(v_m1); c.f64x2_max(); c.local_set(v_m0)
        c.local_get(v_m0); c.f64x2_extract_lane(0)
        c.local_get(v_m0); c.f64x2_extract_lane(1)
        c.op(0xA5)  # f64.max
        c.op(0xBD); c.local_set(acc_loc)

        c.local_get(rem_i32)
        def _do_t() -> None:
            def _t() -> None:
                c.local_get(acc_loc); c.op(0xBF)
                c.local_get(x_ptr); c.op(0x2B); c.op(3); c.u32(0); c.op(0x99)  # f64.abs
                c.op(0xA5); c.op(0xBD); c.local_set(acc_loc)
                c.local_get(x_ptr); c.op(0x41); c.i32(8); c.op(0x6A); c.local_set(x_ptr)
                c.local_get(rem_i32); c.op(0x41); c.i32(1); c.op(0x6B); c.local_tee(rem_i32)
                c.branch_if(tail_lbl)
            c.block("loop", tail_lbl, _t)
        c.if_else(_do_t, lambda: None)

        c.local_get(bnd_loc); c.local_set(i_loc)
        c.branch(exit_lbl)

    c.block("block", skip_lbl, _body)


# =============================================================================
# 3. 4-Wide Branchless f64 -> tryte Quantization
# =============================================================================


def match_wasm_f64_quant_tryte(emitter, loop_node, plan) -> dict[str, object] | None:
    info = _analyze_simple_1block_loop(emitter, loop_node, plan)
    if info is None or len(info["slice_stores"]) != 1:
        return None
    m_i = info["m_i"]
    if any(m != m_i for m, _ in info["mem_stores"]):
        return None
    st = info["slice_stores"][0]
    if st.reference_target is not Ty.TRYTE or len(st.registers) != 4:
        return None
    q_ref, q_len, q_idx, q_val = st.registers
    b_defs = info["b_defs"]
    b_consts = info["b_consts"]

    def _unwrap_mov(r: int) -> int:
        seen: set[int] = set()
        while r in b_defs and b_defs[r].opcode is Op.TMOV and r not in seen:
            seen.add(r)
            r = b_defs[r].registers[1]
        return r

    cvt = b_defs.get(_unwrap_mov(q_val))
    if cvt is None or cvt.opcode is not Op.TCVT:
        return None
    trunc = b_defs.get(_unwrap_mov(cvt.registers[1]))
    if trunc is None or trunc.opcode is not Op.TCALL or trunc.callee != "f64_trunc_i64":
        return None
    min_i = b_defs.get(_unwrap_mov(trunc.registers[1]))
    if min_i is None or min_i.opcode is not Op.TCALL or min_i.callee != "f64_min":
        return None
    if b_consts.get(min_i.registers[2]) == 364.0:
        max_i = b_defs.get(_unwrap_mov(min_i.registers[1]))
    elif b_consts.get(min_i.registers[1]) == 364.0:
        max_i = b_defs.get(_unwrap_mov(min_i.registers[2]))
    else:
        return None
    if max_i is None or max_i.opcode is not Op.TCALL or max_i.callee != "f64_max":
        return None
    if b_consts.get(max_i.registers[2]) == -364.0:
        add_i = b_defs.get(_unwrap_mov(max_i.registers[1]))
    elif b_consts.get(max_i.registers[1]) == -364.0:
        add_i = b_defs.get(_unwrap_mov(max_i.registers[2]))
    else:
        return None
    if add_i is None or add_i.opcode is not Op.TADD:
        return None
    a1, a2 = _unwrap_mov(add_i.registers[1]), _unwrap_mov(add_i.registers[2])
    d1, d2 = b_defs.get(a1), b_defs.get(a2)
    if d2 is not None and d2.opcode is Op.TCALL and d2.callee == "f64_copysign":
        cs_i, s_reg = d2, a1
    elif d1 is not None and d1.opcode is Op.TCALL and d1.callee == "f64_copysign":
        cs_i, s_reg = d1, a2
    else:
        return None
    if b_consts.get(cs_i.registers[1]) != 0.5 or _unwrap_mov(cs_i.registers[2]) != s_reg:
        return None
    mul_i = b_defs.get(s_reg)
    if mul_i is None or mul_i.opcode is not Op.TMUL:
        return None
    m1, m2 = _unwrap_mov(mul_i.registers[1]), _unwrap_mov(mul_i.registers[2])
    dm1, dm2 = b_defs.get(m1), b_defs.get(m2)
    if dm1 is not None and dm1.opcode is Op.TSLOAD:
        x_ld, sc_raw = dm1, mul_i.registers[2]
    elif dm2 is not None and dm2.opcode is Op.TSLOAD:
        x_ld, sc_raw = dm2, mul_i.registers[1]
    else:
        return None
    if x_ld.reference_target is not Ty.F64:
        return None
    ok_sc, sc_reg, sc_mem = _resolve_invariant_f64(emitter, sc_raw, info, {m_i})
    if not ok_sc:
        return None
    _, x_ref, x_len, x_idx = x_ld.registers
    for r in (x_ref, x_len, q_ref, q_len):
        if r not in emitter.ctx.registers or r in emitter.ctx.register_flags or r in info["loop_defs"]:
            return None
    ok_x, xb_reg, xb_mem = _resolve_affine_slice_idx(emitter, x_idx, m_i, info, {m_i})
    ok_q, qb_reg, qb_mem = _resolve_affine_slice_idx(emitter, q_idx, m_i, info, {m_i})
    if not (ok_x and ok_q):
        return None
    for ins in info["insns"]:
        if ins.opcode is Op.TCALL and ins.callee not in {"f64_copysign", "f64_max", "f64_min", "f64_trunc_i64"}:
            return None
    return {
        "m_i": m_i, "bound_reg": info["bound_reg"], "sc_reg": sc_reg, "sc_mem": sc_mem,
        "x_ref": x_ref, "x_len": x_len, "x_base_reg": xb_reg, "x_base_mem": xb_mem,
        "q_ref": q_ref, "q_len": q_len, "q_base_reg": qb_reg, "q_base_mem": qb_mem,
        "w_iter": info["w_iter"], "w_exit": info["w_exit"],
    }


def emit_wasm_f64_quant_tryte(emitter, spec: dict[str, object], exit_lbl: str) -> None:
    c = emitter.code
    i_loc = emitter.ctx.memory_values[int(spec["m_i"])]
    bnd_loc = emitter.ctx.registers[int(spec["bound_reg"])]
    xref_loc = emitter.ctx.registers[int(spec["x_ref"])]
    xlen_loc = emitter.ctx.registers[int(spec["x_len"])]
    qref_loc = emitter.ctx.registers[int(spec["q_ref"])]
    qlen_loc = emitter.ctx.registers[int(spec["q_len"])]

    x_ptr = emitter.ctx.fast_i32_base + 0
    q_ptr = emitter.ctx.fast_i32_base + 1
    rem_i32 = emitter.ctx.fast_i32_base + 2
    chk_ptr = emitter.ctx.fast_i32_base + 3
    chk_rem = emitter.ctx.fast_i32_base + 4
    saved_cost = emitter.ctx.fast_i64_base + 0
    base_tmp = emitter.ctx.fast_i64_base + 1
    n_i64 = emitter.ctx.fast_i64_base + 2

    v_sc = emitter.ctx.simd_v128_base + 0
    v_sign = emitter.ctx.simd_v128_base + 1
    v_half = emitter.ctx.simd_v128_base + 2
    v_n364 = emitter.ctx.simd_v128_base + 3
    v_p364 = emitter.ctx.simd_v128_base + 4
    v_0 = emitter.ctx.simd_v128_base + 5
    v_1 = emitter.ctx.simd_v128_base + 6

    skip_lbl = f"$qtr_skip:{exit_lbl}"
    chk_lbl = f"$qtr_chk:{exit_lbl}"
    chk1_lbl = f"$qtr_chk1:{exit_lbl}"
    v4_lbl = f"$qtr_v4:{exit_lbl}"
    t_lbl = f"$qtr_t:{exit_lbl}"

    def _body() -> None:
        _emit_common_1d_bounds_preamble(emitter, i_loc, bnd_loc, n_i64, rem_i32, skip_lbl)
        _emit_slice_bounds_and_ptr(emitter, xref_loc, xlen_loc, spec["x_base_reg"], spec["x_base_mem"], i_loc, bnd_loc, base_tmp, x_ptr, 3, skip_lbl)
        _emit_slice_bounds_and_ptr(emitter, qref_loc, qlen_loc, spec["q_base_reg"], spec["q_base_mem"], i_loc, bnd_loc, base_tmp, q_ptr, 1, skip_lbl)
        # Overlap check q_out (n*2) vs x (n*8)
        c.local_get(rem_i32); c.op(0x41); c.i32(1); c.op(0x74); c.local_set(chk_ptr)
        c.local_get(rem_i32); c.op(0x41); c.i32(3); c.op(0x74); c.local_set(chk_rem)
        _emit_non_overlap_i32(emitter, q_ptr, x_ptr, chk_ptr, chk_rem, skip_lbl, allow_equal=False)

        # Load scale & check non-NaN
        _emit_load_invariant_f64(emitter, spec["sc_reg"], spec["sc_mem"])
        c.f64x2_splat(); c.local_set(v_sc)
        c.local_get(v_sc); c.local_get(v_sc); c.f64x2_eq(); c.i64x2_bitmask()
        c.op(0x41); c.i32(3); c.op(0x47); c.branch_if(skip_lbl)

        _emit_fuel_check_and_deduct(emitter, n_i64, int(spec["w_iter"]), int(spec["w_exit"]), saved_cost, skip_lbl)

        c.v128_const(_SIGN_MASK_F64X2); c.local_set(v_sign)
        c.v128_const(_HALF_F64X2); c.local_set(v_half)
        c.v128_const(_NEG364_F64X2); c.local_set(v_n364)
        c.v128_const(_POS364_F64X2); c.local_set(v_p364)
        v_ord = emitter.ctx.simd_v128_base + 7
        c.v128_const(bytes([0xFF] * 16)); c.local_set(v_ord)

        # Single-pass 4-wide branchless loop (tracks ordered mask v_ord -> zero extra memory pass!)
        c.local_get(rem_i32); c.op(0x41); c.i32(4); c.op(0x4F)
        def _do_v4() -> None:
            def _v4() -> None:
                for off_x, dst_v in ((0, v_0), (16, v_1)):
                    c.local_get(x_ptr); c.v128_load(3, off_x); c.local_get(v_sc); c.f64x2_mul(); c.local_tee(dst_v)
                    c.local_get(dst_v); c.f64x2_eq(); c.local_get(v_ord); c.v128_and(); c.local_set(v_ord)
                    c.local_get(dst_v)
                    c.local_get(dst_v); c.local_get(v_sign); c.v128_and(); c.local_get(v_half); c.v128_or()
                    c.f64x2_add()
                    c.local_get(v_n364); c.f64x2_pmax()
                    c.local_get(v_p364); c.f64x2_pmin()
                    c.i32x4_trunc_sat_f64x2_s_zero()
                    c.local_set(dst_v)
                c.local_get(q_ptr)
                c.local_get(v_0); c.local_get(v_1); c.i8x16_shuffle(_SHUF_PAIR_2XI32)
                c.local_get(v_0)
                c.i16x8_narrow_i32x4_s()
                c.v128_store64_lane(1, 0, 0)
                c.local_get(x_ptr); c.op(0x41); c.i32(32); c.op(0x6A); c.local_set(x_ptr)
                c.local_get(q_ptr); c.op(0x41); c.i32(8); c.op(0x6A); c.local_set(q_ptr)
                c.local_get(rem_i32); c.op(0x41); c.i32(4); c.op(0x6B); c.local_tee(rem_i32)
                c.op(0x41); c.i32(4); c.op(0x4F); c.branch_if(v4_lbl)
            c.block("loop", v4_lbl, _v4)
        c.if_else(_do_v4, lambda: None)

        # Scalar tail for remaining 0..3 elements
        c.local_get(rem_i32)
        def _do_t() -> None:
            def _t() -> None:
                c.local_get(q_ptr)
                c.local_get(x_ptr); c.op(0x2B); c.op(3); c.u32(0)
                c.local_get(v_sc); c.f64x2_extract_lane(0); c.op(0xA2)
                c.f64x2_splat(); c.local_tee(v_0)
                c.local_get(v_0); c.f64x2_eq(); c.local_get(v_ord); c.v128_and(); c.local_set(v_ord)
                c.local_get(v_0)
                c.local_get(v_0); c.local_get(v_sign); c.v128_and(); c.local_get(v_half); c.v128_or()
                c.f64x2_add()
                c.local_get(v_n364); c.f64x2_pmax()
                c.local_get(v_p364); c.f64x2_pmin()
                c.i32x4_trunc_sat_f64x2_s_zero()
                c.i32x4_extract_lane(0)
                c.op(0x3B); c.op(1); c.u32(0)
                c.local_get(x_ptr); c.op(0x41); c.i32(8); c.op(0x6A); c.local_set(x_ptr)
                c.local_get(q_ptr); c.op(0x41); c.i32(2); c.op(0x6A); c.local_set(q_ptr)
                c.local_get(rem_i32); c.op(0x41); c.i32(1); c.op(0x6B); c.local_tee(rem_i32)
                c.branch_if(t_lbl)
            c.block("loop", t_lbl, _t)
        c.if_else(_do_t, lambda: None)

        # If any lane produced NaN (including 0*Inf), trap identically to i64.trunc_f64_s!
        c.local_get(v_ord); c.i64x2_bitmask(); c.op(0x41); c.i32(3); c.op(0x47)
        c.if_else(lambda: c.op(0x00), lambda: None)  # unreachable trap!

        c.local_get(bnd_loc); c.local_set(i_loc)
        c.branch(exit_lbl)

    c.block("block", skip_lbl, _body)


# =============================================================================
# 4. 4-Wide f64x2 RMSNorm Scale-Mul: out[o+j] = x[x+j] * s * g[g+j]
# =============================================================================


def match_wasm_f64_scale_mul(emitter, loop_node, plan) -> dict[str, object] | None:
    info = _analyze_simple_1block_loop(emitter, loop_node, plan)
    if info is None or len(info["slice_stores"]) != 1:
        return None
    m_i = info["m_i"]
    if any(m != m_i for m, _ in info["mem_stores"]):
        return None
    st = info["slice_stores"][0]
    if st.reference_target is not Ty.F64 or len(st.registers) != 4:
        return None
    o_ref, o_len, o_idx, st_val = st.registers
    b_defs = info["b_defs"]
    mul2 = b_defs.get(st_val)
    if mul2 is None or mul2.opcode is not Op.TMUL:
        return None
    a1, a2 = mul2.registers[1], mul2.registers[2]
    d1, d2 = b_defs.get(a1), b_defs.get(a2)
    if d1 is not None and d1.opcode is Op.TMUL and d2 is not None and d2.opcode is Op.TSLOAD:
        mul1, g_ld = d1, d2
    elif d2 is not None and d2.opcode is Op.TMUL and d1 is not None and d1.opcode is Op.TSLOAD:
        mul1, g_ld = d2, d1
    else:
        return None
    b1, b2 = mul1.registers[1], mul1.registers[2]
    db1, db2 = b_defs.get(b1), b_defs.get(b2)
    if db1 is not None and db1.opcode is Op.TSLOAD:
        x_ld, sc_raw = db1, b2
    elif db2 is not None and db2.opcode is Op.TSLOAD:
        x_ld, sc_raw = db2, b1
    else:
        return None
    if x_ld.reference_target is not Ty.F64 or g_ld.reference_target is not Ty.F64:
        return None
    ok_sc, sc_reg, sc_mem = _resolve_invariant_f64(emitter, sc_raw, info, {m_i})
    if not ok_sc:
        return None
    _, x_ref, x_len, x_idx = x_ld.registers
    _, g_ref, g_len, g_idx = g_ld.registers
    for r in (x_ref, x_len, g_ref, g_len, o_ref, o_len):
        if r not in emitter.ctx.registers or r in emitter.ctx.register_flags or r in info["loop_defs"]:
            return None
    ok_x, xb_reg, xb_mem = _resolve_affine_slice_idx(emitter, x_idx, m_i, info, {m_i})
    ok_g, gb_reg, gb_mem = _resolve_affine_slice_idx(emitter, g_idx, m_i, info, {m_i})
    ok_o, ob_reg, ob_mem = _resolve_affine_slice_idx(emitter, o_idx, m_i, info, {m_i})
    if not (ok_x and ok_g and ok_o):
        return None
    for ins in info["insns"]:
        if ins.opcode not in {Op.TCONST, Op.TLOAD, Op.TSTORE, Op.TADD, Op.TMUL, Op.TSLOAD, Op.TSSTORE, Op.TMOV}:
            return None
    return {
        "m_i": m_i, "bound_reg": info["bound_reg"], "sc_reg": sc_reg, "sc_mem": sc_mem,
        "x_ref": x_ref, "x_len": x_len, "x_base_reg": xb_reg, "x_base_mem": xb_mem,
        "g_ref": g_ref, "g_len": g_len, "g_base_reg": gb_reg, "g_base_mem": gb_mem,
        "o_ref": o_ref, "o_len": o_len, "o_base_reg": ob_reg, "o_base_mem": ob_mem,
        "w_iter": info["w_iter"], "w_exit": info["w_exit"],
    }


def emit_wasm_f64_scale_mul(emitter, spec: dict[str, object], exit_lbl: str) -> None:
    c = emitter.code
    i_loc = emitter.ctx.memory_values[int(spec["m_i"])]
    bnd_loc = emitter.ctx.registers[int(spec["bound_reg"])]
    xref_loc, xlen_loc = emitter.ctx.registers[int(spec["x_ref"])], emitter.ctx.registers[int(spec["x_len"])]
    gref_loc, glen_loc = emitter.ctx.registers[int(spec["g_ref"])], emitter.ctx.registers[int(spec["g_len"])]
    oref_loc, olen_loc = emitter.ctx.registers[int(spec["o_ref"])], emitter.ctx.registers[int(spec["o_len"])]

    x_ptr = emitter.ctx.fast_i32_base + 0
    g_ptr = emitter.ctx.fast_i32_base + 1
    o_ptr = emitter.ctx.fast_i32_base + 2
    rem_i32 = emitter.ctx.fast_i32_base + 3
    bytes_i32 = emitter.ctx.fast_i32_base + 4
    saved_cost = emitter.ctx.fast_i64_base + 0
    base_tmp = emitter.ctx.fast_i64_base + 1
    n_i64 = emitter.ctx.fast_i64_base + 2
    v_sc = emitter.ctx.simd_v128_base + 0

    skip_lbl = f"$smul_skip:{exit_lbl}"
    v4_lbl = f"$smul_v4:{exit_lbl}"
    t_lbl = f"$smul_t:{exit_lbl}"

    def _body() -> None:
        _emit_common_1d_bounds_preamble(emitter, i_loc, bnd_loc, n_i64, rem_i32, skip_lbl)
        _emit_slice_bounds_and_ptr(emitter, xref_loc, xlen_loc, spec["x_base_reg"], spec["x_base_mem"], i_loc, bnd_loc, base_tmp, x_ptr, 3, skip_lbl)
        _emit_slice_bounds_and_ptr(emitter, gref_loc, glen_loc, spec["g_base_reg"], spec["g_base_mem"], i_loc, bnd_loc, base_tmp, g_ptr, 3, skip_lbl)
        _emit_slice_bounds_and_ptr(emitter, oref_loc, olen_loc, spec["o_base_reg"], spec["o_base_mem"], i_loc, bnd_loc, base_tmp, o_ptr, 3, skip_lbl)
        c.local_get(rem_i32); c.op(0x41); c.i32(3); c.op(0x74); c.local_set(bytes_i32)
        _emit_non_overlap_i32(emitter, o_ptr, x_ptr, bytes_i32, bytes_i32, skip_lbl, allow_equal=True)
        _emit_non_overlap_i32(emitter, o_ptr, g_ptr, bytes_i32, bytes_i32, skip_lbl, allow_equal=True)
        _emit_fuel_check_and_deduct(emitter, n_i64, int(spec["w_iter"]), int(spec["w_exit"]), saved_cost, skip_lbl)

        _emit_load_invariant_f64(emitter, spec["sc_reg"], spec["sc_mem"])
        c.f64x2_splat(); c.local_set(v_sc)

        c.local_get(rem_i32); c.op(0x41); c.i32(4); c.op(0x4F)
        def _do_v4() -> None:
            def _v4() -> None:
                for off in (0, 16):
                    c.local_get(o_ptr)
                    c.local_get(x_ptr); c.v128_load(3, off); c.local_get(v_sc); c.f64x2_mul()
                    c.local_get(g_ptr); c.v128_load(3, off); c.f64x2_mul()
                    c.v128_store(3, off)
                c.local_get(x_ptr); c.op(0x41); c.i32(32); c.op(0x6A); c.local_set(x_ptr)
                c.local_get(g_ptr); c.op(0x41); c.i32(32); c.op(0x6A); c.local_set(g_ptr)
                c.local_get(o_ptr); c.op(0x41); c.i32(32); c.op(0x6A); c.local_set(o_ptr)
                c.local_get(rem_i32); c.op(0x41); c.i32(4); c.op(0x6B); c.local_tee(rem_i32)
                c.op(0x41); c.i32(4); c.op(0x4F); c.branch_if(v4_lbl)
            c.block("loop", v4_lbl, _v4)
        c.if_else(_do_v4, lambda: None)

        c.local_get(rem_i32)
        def _do_t() -> None:
            def _t() -> None:
                c.local_get(o_ptr)
                c.local_get(x_ptr); c.op(0x2B); c.op(3); c.u32(0)
                c.local_get(v_sc); c.f64x2_extract_lane(0); c.op(0xA2)
                c.local_get(g_ptr); c.op(0x2B); c.op(3); c.u32(0); c.op(0xA2)
                c.op(0x39); c.op(3); c.u32(0)
                c.local_get(x_ptr); c.op(0x41); c.i32(8); c.op(0x6A); c.local_set(x_ptr)
                c.local_get(g_ptr); c.op(0x41); c.i32(8); c.op(0x6A); c.local_set(g_ptr)
                c.local_get(o_ptr); c.op(0x41); c.i32(8); c.op(0x6A); c.local_set(o_ptr)
                c.local_get(rem_i32); c.op(0x41); c.i32(1); c.op(0x6B); c.local_tee(rem_i32)
                c.branch_if(t_lbl)
            c.block("loop", t_lbl, _t)
        c.if_else(_do_t, lambda: None)

        c.local_get(bnd_loc); c.local_set(i_loc)
        c.branch(exit_lbl)

    c.block("block", skip_lbl, _body)


# =============================================================================
# 5. 2-Wide i64 -> f64x2 Scale-Store & Scale-Add
# =============================================================================


def match_wasm_i64_scale_linear(emitter, loop_node, plan) -> dict[str, object] | None:
    info = _analyze_simple_1block_loop(emitter, loop_node, plan)
    if info is None or len(info["slice_stores"]) != 1:
        return None
    m_i = info["m_i"]
    if any(m != m_i for m, _ in info["mem_stores"]):
        return None
    st = info["slice_stores"][0]
    if st.reference_target is not Ty.F64 or len(st.registers) != 4:
        return None
    o_ref, o_len, o_idx, st_val = st.registers
    b_defs = info["b_defs"]
    top = b_defs.get(st_val)
    if top is None:
        return None
    s_ld = None
    if top.opcode is Op.TADD:
        a1, a2 = top.registers[1], top.registers[2]
        d1, d2 = b_defs.get(a1), b_defs.get(a2)
        if d1 is not None and d1.opcode is Op.TSLOAD and d2 is not None and d2.opcode is Op.TMUL:
            s_ld, mul_i = d1, d2
        elif d2 is not None and d2.opcode is Op.TSLOAD and d1 is not None and d1.opcode is Op.TMUL:
            s_ld, mul_i = d2, d1
        else:
            return None
        if s_ld.reference_target is not Ty.F64:
            return None
    elif top.opcode is Op.TMUL:
        mul_i = top
    else:
        return None

    m1, m2 = mul_i.registers[1], mul_i.registers[2]
    dm1, dm2 = b_defs.get(m1), b_defs.get(m2)
    if dm1 is not None and dm1.opcode is Op.TCVT:
        cvt, sc_raw = dm1, m2
    elif dm2 is not None and dm2.opcode is Op.TCVT:
        cvt, sc_raw = dm2, m1
    else:
        return None
    a_ld = b_defs.get(cvt.registers[1])
    if a_ld is None or a_ld.opcode is not Op.TSLOAD or a_ld.reference_target is not Ty.I64:
        return None
    ok_sc, sc_reg, sc_mem = _resolve_invariant_f64(emitter, sc_raw, info, {m_i})
    if not ok_sc:
        return None
    _, a_ref, a_len, a_idx = a_ld.registers
    reqs = [a_ref, a_len, o_ref, o_len]
    s_ref = s_len = sb_reg = sb_mem = None
    if s_ld is not None:
        _, s_ref, s_len, s_idx = s_ld.registers
        reqs.extend((s_ref, s_len))
        ok_s, sb_reg, sb_mem = _resolve_affine_slice_idx(emitter, s_idx, m_i, info, {m_i})
        if not ok_s:
            return None
    for r in reqs:
        if r not in emitter.ctx.registers or r in emitter.ctx.register_flags or r in info["loop_defs"]:
            return None
    ok_a, ab_reg, ab_mem = _resolve_affine_slice_idx(emitter, a_idx, m_i, info, {m_i})
    ok_o, ob_reg, ob_mem = _resolve_affine_slice_idx(emitter, o_idx, m_i, info, {m_i})
    if not (ok_a and ok_o):
        return None
    for ins in info["insns"]:
        if ins.opcode not in {Op.TCONST, Op.TLOAD, Op.TSTORE, Op.TADD, Op.TMUL, Op.TCVT, Op.TSLOAD, Op.TSSTORE, Op.TMOV}:
            return None
    return {
        "m_i": m_i, "bound_reg": info["bound_reg"], "sc_reg": sc_reg, "sc_mem": sc_mem,
        "a_ref": a_ref, "a_len": a_len, "a_base_reg": ab_reg, "a_base_mem": ab_mem,
        "o_ref": o_ref, "o_len": o_len, "o_base_reg": ob_reg, "o_base_mem": ob_mem,
        "s_ref": s_ref, "s_len": s_len, "s_base_reg": sb_reg, "s_base_mem": sb_mem,
        "w_iter": info["w_iter"], "w_exit": info["w_exit"],
    }


def emit_wasm_i64_scale_linear(emitter, spec: dict[str, object], exit_lbl: str) -> None:
    c = emitter.code
    is_add = spec["s_ref"] is not None
    i_loc = emitter.ctx.memory_values[int(spec["m_i"])]
    bnd_loc = emitter.ctx.registers[int(spec["bound_reg"])]
    aref_loc, alen_loc = emitter.ctx.registers[int(spec["a_ref"])], emitter.ctx.registers[int(spec["a_len"])]
    oref_loc, olen_loc = emitter.ctx.registers[int(spec["o_ref"])], emitter.ctx.registers[int(spec["o_len"])]

    a_ptr = emitter.ctx.fast_i32_base + 0
    o_ptr = emitter.ctx.fast_i32_base + 1
    s_ptr = emitter.ctx.fast_i32_base + 2
    rem_i32 = emitter.ctx.fast_i32_base + 3
    bytes_i32 = emitter.ctx.fast_i32_base + 4
    saved_cost = emitter.ctx.fast_i64_base + 0
    base_tmp = emitter.ctx.fast_i64_base + 1
    n_i64 = emitter.ctx.fast_i64_base + 2

    v_sc = emitter.ctx.simd_v128_base + 0
    v_t0 = emitter.ctx.simd_v128_base + 1
    v_t1 = emitter.ctx.simd_v128_base + 2
    v_f = emitter.ctx.simd_v128_base + 3

    skip_lbl = f"$slin_skip:{exit_lbl}"
    v2_lbl = f"$slin_v2:{exit_lbl}"

    def _body() -> None:
        _emit_common_1d_bounds_preamble(emitter, i_loc, bnd_loc, n_i64, rem_i32, skip_lbl)
        _emit_slice_bounds_and_ptr(emitter, aref_loc, alen_loc, spec["a_base_reg"], spec["a_base_mem"], i_loc, bnd_loc, base_tmp, a_ptr, 3, skip_lbl)
        _emit_slice_bounds_and_ptr(emitter, oref_loc, olen_loc, spec["o_base_reg"], spec["o_base_mem"], i_loc, bnd_loc, base_tmp, o_ptr, 3, skip_lbl)
        c.local_get(rem_i32); c.op(0x41); c.i32(3); c.op(0x74); c.local_set(bytes_i32)
        _emit_non_overlap_i32(emitter, o_ptr, a_ptr, bytes_i32, bytes_i32, skip_lbl, allow_equal=False)
        if is_add:
            sref_loc, slen_loc = emitter.ctx.registers[int(spec["s_ref"])], emitter.ctx.registers[int(spec["s_len"])]
            _emit_slice_bounds_and_ptr(emitter, sref_loc, slen_loc, spec["s_base_reg"], spec["s_base_mem"], i_loc, bnd_loc, base_tmp, s_ptr, 3, skip_lbl)
            _emit_non_overlap_i32(emitter, o_ptr, s_ptr, bytes_i32, bytes_i32, skip_lbl, allow_equal=True)
        _emit_fuel_check_and_deduct(emitter, n_i64, int(spec["w_iter"]), int(spec["w_exit"]), saved_cost, skip_lbl)

        _emit_load_invariant_f64(emitter, spec["sc_reg"], spec["sc_mem"])
        c.f64x2_splat(); c.local_set(v_sc)

        c.local_get(rem_i32); c.op(0x41); c.i32(4); c.op(0x4F)
        def _do_v4() -> None:
            def _v4() -> None:
                for off in (0, 16):
                    c.local_get(o_ptr)
                    if is_add:
                        c.local_get(s_ptr); c.v128_load(3, off)
                    _emit_2xi64_to_f64x2_direct(emitter, a_ptr, off)
                    c.local_get(v_sc); c.f64x2_mul()
                    if is_add:
                        c.f64x2_add()
                    c.v128_store(3, off)
                if is_add:
                    c.local_get(s_ptr); c.op(0x41); c.i32(32); c.op(0x6A); c.local_set(s_ptr)
                c.local_get(a_ptr); c.op(0x41); c.i32(32); c.op(0x6A); c.local_set(a_ptr)
                c.local_get(o_ptr); c.op(0x41); c.i32(32); c.op(0x6A); c.local_set(o_ptr)
                c.local_get(rem_i32); c.op(0x41); c.i32(4); c.op(0x6B); c.local_tee(rem_i32)
                c.op(0x41); c.i32(4); c.op(0x4F); c.branch_if(v2_lbl)
            c.block("loop", v2_lbl, _v4)
        c.if_else(_do_v4, lambda: None)

        t_lbl = f"$slin_t:{exit_lbl}"
        c.local_get(rem_i32)
        def _do_odd() -> None:
            def _t() -> None:
                c.local_get(o_ptr)
                if is_add:
                    c.local_get(s_ptr); c.op(0x2B); c.op(3); c.u32(0)
                c.local_get(a_ptr); c.op(0x29); c.op(3); c.u32(0); c.op(0xB9)
                c.local_get(v_sc); c.f64x2_extract_lane(0); c.op(0xA2)
                if is_add:
                    c.op(0xA0)
                    c.local_get(s_ptr); c.op(0x41); c.i32(8); c.op(0x6A); c.local_set(s_ptr)
                c.op(0x39); c.op(3); c.u32(0)
                c.local_get(a_ptr); c.op(0x41); c.i32(8); c.op(0x6A); c.local_set(a_ptr)
                c.local_get(o_ptr); c.op(0x41); c.i32(8); c.op(0x6A); c.local_set(o_ptr)
                c.local_get(rem_i32); c.op(0x41); c.i32(1); c.op(0x6B); c.local_tee(rem_i32)
                c.branch_if(t_lbl)
            c.block("loop", t_lbl, _t)
        c.if_else(_do_odd, lambda: None)

        c.local_get(bnd_loc); c.local_set(i_loc)
        c.branch(exit_lbl)

    c.block("block", skip_lbl, _body)


# =============================================================================
# 6. 2-Wide Branchless i64 -> f64x2 ReLU^2 Gate
# =============================================================================


def match_wasm_i64_relu2_gate(emitter, loop_node, plan) -> dict[str, object] | None:
    info = _analyze_simple_1block_loop(emitter, loop_node, plan)
    if info is None or len(info["slice_stores"]) != 1:
        return None
    m_i = info["m_i"]
    if any(m != m_i for m, _ in info["mem_stores"]):
        return None
    st = info["slice_stores"][0]
    if st.reference_target is not Ty.F64 or len(st.registers) != 4:
        return None
    o_ref, o_len, o_idx, st_val = st.registers
    b_defs = info["b_defs"]
    b_consts = info["b_consts"]

    def _um(r: int) -> int:
        seen: set[int] = set()
        while r in b_defs and b_defs[r].opcode is Op.TMOV and r not in seen:
            seen.add(r)
            r = b_defs[r].registers[1]
        return r

    m_out = b_defs.get(_um(st_val))
    if m_out is None or m_out.opcode is not Op.TMUL:
        return None
    p1, p2 = _um(m_out.registers[1]), _um(m_out.registers[2])
    dp1, dp2 = b_defs.get(p1), b_defs.get(p2)
    if dp1 is not None and dp1.opcode is Op.TMUL and _um(dp1.registers[1]) == _um(dp1.registers[2]):
        m_sq, m_u = dp1, dp2
    elif dp2 is not None and dp2.opcode is Op.TMUL and _um(dp2.registers[1]) == _um(dp2.registers[2]):
        m_sq, m_u = dp2, dp1
    else:
        return None
    if m_u is None or m_u.opcode is not Op.TMUL:
        return None
    max_i = b_defs.get(_um(m_sq.registers[1]))
    if max_i is None or max_i.opcode is not Op.TCALL or max_i.callee != "f64_max":
        return None
    if b_consts.get(max_i.registers[2]) == 0.0:
        m_g = b_defs.get(_um(max_i.registers[1]))
    elif b_consts.get(max_i.registers[1]) == 0.0:
        m_g = b_defs.get(_um(max_i.registers[2]))
    else:
        return None
    if m_g is None or m_g.opcode is not Op.TMUL:
        return None

    def _unpack_scaled_i64(mi):
        a, b = _um(mi.registers[1]), _um(mi.registers[2])
        da, db = b_defs.get(a), b_defs.get(b)
        if da is not None and da.opcode is Op.TCVT:
            cvt, sc_raw = da, mi.registers[2]
        elif db is not None and db.opcode is Op.TCVT:
            cvt, sc_raw = db, mi.registers[1]
        else:
            return None
        ld = b_defs.get(_um(cvt.registers[1]))
        if ld is None or ld.opcode is not Op.TSLOAD or ld.reference_target is not Ty.I64:
            return None
        ok_sc, sc_reg, sc_mem = _resolve_invariant_f64(emitter, sc_raw, info, {m_i})
        if not ok_sc:
            return None
        return ld, sc_reg, sc_mem

    gp = _unpack_scaled_i64(m_g)
    up = _unpack_scaled_i64(m_u)
    if gp is None or up is None:
        return None
    g_ld, sg_reg, sg_mem = gp
    u_ld, su_reg, su_mem = up
    _, g_ref, g_len, g_idx = g_ld.registers
    _, u_ref, u_len, u_idx = u_ld.registers
    for r in (g_ref, g_len, u_ref, u_len, o_ref, o_len):
        if r not in emitter.ctx.registers or r in emitter.ctx.register_flags or r in info["loop_defs"]:
            return None
    ok_g, gb_reg, gb_mem = _resolve_affine_slice_idx(emitter, g_idx, m_i, info, {m_i})
    ok_u, ub_reg, ub_mem = _resolve_affine_slice_idx(emitter, u_idx, m_i, info, {m_i})
    ok_o, ob_reg, ob_mem = _resolve_affine_slice_idx(emitter, o_idx, m_i, info, {m_i})
    if not (ok_g and ok_u and ok_o):
        return None
    for ins in info["insns"]:
        if ins.opcode is Op.TCALL and ins.callee != "f64_max":
            return None
    return {
        "m_i": m_i, "bound_reg": info["bound_reg"],
        "sg_reg": sg_reg, "sg_mem": sg_mem, "su_reg": su_reg, "su_mem": su_mem,
        "g_ref": g_ref, "g_len": g_len, "g_base_reg": gb_reg, "g_base_mem": gb_mem,
        "u_ref": u_ref, "u_len": u_len, "u_base_reg": ub_reg, "u_base_mem": ub_mem,
        "o_ref": o_ref, "o_len": o_len, "o_base_reg": ob_reg, "o_base_mem": ob_mem,
        "w_iter": info["w_iter"], "w_exit": info["w_exit"],
    }


def emit_wasm_i64_relu2_gate(emitter, spec: dict[str, object], exit_lbl: str) -> None:
    c = emitter.code
    i_loc = emitter.ctx.memory_values[int(spec["m_i"])]
    bnd_loc = emitter.ctx.registers[int(spec["bound_reg"])]
    gref_loc, glen_loc = emitter.ctx.registers[int(spec["g_ref"])], emitter.ctx.registers[int(spec["g_len"])]
    uref_loc, ulen_loc = emitter.ctx.registers[int(spec["u_ref"])], emitter.ctx.registers[int(spec["u_len"])]
    oref_loc, olen_loc = emitter.ctx.registers[int(spec["o_ref"])], emitter.ctx.registers[int(spec["o_len"])]

    g_ptr = emitter.ctx.fast_i32_base + 0
    u_ptr = emitter.ctx.fast_i32_base + 1
    o_ptr = emitter.ctx.fast_i32_base + 2
    rem_i32 = emitter.ctx.fast_i32_base + 3
    bytes_i32 = emitter.ctx.fast_i32_base + 4
    saved_cost = emitter.ctx.fast_i64_base + 0
    base_tmp = emitter.ctx.fast_i64_base + 1
    n_i64 = emitter.ctx.fast_i64_base + 2

    v_sg = emitter.ctx.simd_v128_base + 0
    v_su = emitter.ctx.simd_v128_base + 1
    v_z = emitter.ctx.simd_v128_base + 2
    v_t0 = emitter.ctx.simd_v128_base + 3
    v_t1 = emitter.ctx.simd_v128_base + 4
    v_g = emitter.ctx.simd_v128_base + 5
    v_u = emitter.ctx.simd_v128_base + 6

    skip_lbl = f"$relu2_skip:{exit_lbl}"
    v2_lbl = f"$relu2_v2:{exit_lbl}"

    def _body() -> None:
        _emit_common_1d_bounds_preamble(emitter, i_loc, bnd_loc, n_i64, rem_i32, skip_lbl)
        _emit_slice_bounds_and_ptr(emitter, gref_loc, glen_loc, spec["g_base_reg"], spec["g_base_mem"], i_loc, bnd_loc, base_tmp, g_ptr, 3, skip_lbl)
        _emit_slice_bounds_and_ptr(emitter, uref_loc, ulen_loc, spec["u_base_reg"], spec["u_base_mem"], i_loc, bnd_loc, base_tmp, u_ptr, 3, skip_lbl)
        _emit_slice_bounds_and_ptr(emitter, oref_loc, olen_loc, spec["o_base_reg"], spec["o_base_mem"], i_loc, bnd_loc, base_tmp, o_ptr, 3, skip_lbl)
        c.local_get(rem_i32); c.op(0x41); c.i32(3); c.op(0x74); c.local_set(bytes_i32)
        _emit_non_overlap_i32(emitter, o_ptr, g_ptr, bytes_i32, bytes_i32, skip_lbl, allow_equal=False)
        _emit_non_overlap_i32(emitter, o_ptr, u_ptr, bytes_i32, bytes_i32, skip_lbl, allow_equal=False)
        _emit_fuel_check_and_deduct(emitter, n_i64, int(spec["w_iter"]), int(spec["w_exit"]), saved_cost, skip_lbl)

        _emit_load_invariant_f64(emitter, spec["sg_reg"], spec["sg_mem"]); c.f64x2_splat(); c.local_set(v_sg)
        _emit_load_invariant_f64(emitter, spec["su_reg"], spec["su_mem"]); c.f64x2_splat(); c.local_set(v_su)
        c.v128_const(_ZERO_F64X2); c.local_set(v_z)

        c.local_get(rem_i32); c.op(0x41); c.i32(4); c.op(0x4F)
        def _do_v4() -> None:
            def _v4() -> None:
                for off in (0, 16):
                    c.local_get(o_ptr)
                    _emit_2xi64_to_f64x2_direct(emitter, g_ptr, off)
                    c.local_get(v_sg); c.f64x2_mul(); c.local_get(v_z); c.f64x2_pmax(); c.local_tee(v_g)
                    c.local_get(v_g); c.f64x2_mul()
                    _emit_2xi64_to_f64x2_direct(emitter, u_ptr, off)
                    c.local_get(v_su); c.f64x2_mul()
                    c.f64x2_mul()
                    c.v128_store(3, off)
                c.local_get(g_ptr); c.op(0x41); c.i32(32); c.op(0x6A); c.local_set(g_ptr)
                c.local_get(u_ptr); c.op(0x41); c.i32(32); c.op(0x6A); c.local_set(u_ptr)
                c.local_get(o_ptr); c.op(0x41); c.i32(32); c.op(0x6A); c.local_set(o_ptr)
                c.local_get(rem_i32); c.op(0x41); c.i32(4); c.op(0x6B); c.local_tee(rem_i32)
                c.op(0x41); c.i32(4); c.op(0x4F); c.branch_if(v2_lbl)
            c.block("loop", v2_lbl, _v4)
        c.if_else(_do_v4, lambda: None)

        t_lbl = f"$relu2_t:{exit_lbl}"
        c.local_get(rem_i32)
        def _do_odd() -> None:
            def _t() -> None:
                c.local_get(o_ptr)
                c.local_get(g_ptr); c.op(0x29); c.op(3); c.u32(0); c.op(0xB9)
                c.local_get(v_sg); c.f64x2_extract_lane(0); c.op(0xA2)
                c.op(0x44); c.data.extend(struct.pack("<d", 0.0)); c.op(0xA5)
                c.f64x2_splat(); c.local_tee(v_g); c.f64x2_extract_lane(0)
                c.local_get(v_g); c.f64x2_extract_lane(0); c.op(0xA2)
                c.local_get(u_ptr); c.op(0x29); c.op(3); c.u32(0); c.op(0xB9)
                c.local_get(v_su); c.f64x2_extract_lane(0); c.op(0xA2)
                c.op(0xA2)
                c.op(0x39); c.op(3); c.u32(0)
                c.local_get(g_ptr); c.op(0x41); c.i32(8); c.op(0x6A); c.local_set(g_ptr)
                c.local_get(u_ptr); c.op(0x41); c.i32(8); c.op(0x6A); c.local_set(u_ptr)
                c.local_get(o_ptr); c.op(0x41); c.i32(8); c.op(0x6A); c.local_set(o_ptr)
                c.local_get(rem_i32); c.op(0x41); c.i32(1); c.op(0x6B); c.local_tee(rem_i32)
                c.branch_if(t_lbl)
            c.block("loop", t_lbl, _t)
        c.if_else(_do_odd, lambda: None)

        c.local_get(bnd_loc); c.local_set(i_loc)
        c.branch(exit_lbl)

    c.block("block", skip_lbl, _body)
