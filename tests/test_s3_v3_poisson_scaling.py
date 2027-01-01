"""AV3-008: Post-HP Assembly peephole optimization and Poisson 2D scaling up to 96x96."""

from __future__ import annotations

import ctypes
import json
import subprocess
import sys
from pathlib import Path

from bootstrap.s3.assembly import (
    AssemblyBlock,
    AssemblyFunction,
    AssemblyInstruction,
    AssemblyMemoryObject,
    AssemblyOpcode,
    AssemblyType,
)
from bootstrap.s3.backends.x86_64.backend import SCIENTIFIC_MAX_INSTRUCTIONS, X8664Backend
from bootstrap.s3.backends.x86_64.peephole import optimize_post_hp_function
from bootstrap.s3.ffi_image import private_ffi_image
from bootstrap.s3.optimizer import OptimizationLevel
from bootstrap.s3.pipeline import compile_sources
from tools.numerics_oracle_v4_7 import GCC_CSR_JACOBI_C, build_poisson2d

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_post_hp_peephole_forwards_local_scalar_loads_coalesces_and_eliminates_dead() -> None:
    fn = AssemblyFunction(
        name="local_cse_and_dce",
        return_type=AssemblyType.I64,
        parameters=(),
        register_types=(
            (0, AssemblyType.I64),
            (1, AssemblyType.I64),
            (2, AssemblyType.I64),
            (3, AssemblyType.I64),
            (4, AssemblyType.I64),
            (5, AssemblyType.I64),
            (6, AssemblyType.I64),
            (7, AssemblyType.I64),
        ),
        blocks=(
            AssemblyBlock(
                "entry",
                (
                    AssemblyInstruction(AssemblyOpcode.TCONST, (0,), immediate=0),
                    AssemblyInstruction(AssemblyOpcode.TCONST, (1,), immediate=5),
                    AssemblyInstruction(AssemblyOpcode.TSTORE, (0, 1), memory=0),
                    AssemblyInstruction(AssemblyOpcode.TCONST, (2,), immediate=0),  # dead after CSE
                    AssemblyInstruction(AssemblyOpcode.TLOAD, (3, 2), memory=0),
                    AssemblyInstruction(AssemblyOpcode.TMOV, (4, 3)),
                    AssemblyInstruction(AssemblyOpcode.TADD, (5, 4, 3)),
                    AssemblyInstruction(AssemblyOpcode.TMOV, (6, 5)),
                    AssemblyInstruction(AssemblyOpcode.TCONST, (7,), immediate=99),  # dead pure
                    AssemblyInstruction(AssemblyOpcode.TRET, (6,)),
                ),
            ),
        ),
        memory_objects=(
            AssemblyMemoryObject(0, AssemblyType.I64, length=1, mutable=True),
        ),
    )
    opt = optimize_post_hp_function(fn)
    insns = opt.blocks[0].instructions
    opcodes = [ins.opcode for ins in insns]
    assert AssemblyOpcode.TLOAD not in opcodes
    assert all(ins.registers[0] != 7 for ins in insns if ins.registers)
    assert len(insns) <= 6


def test_post_hp_peephole_respects_taddr_escape_non_comm_rhs_and_i64_traps() -> None:
    fn = AssemblyFunction(
        name="safety_guards",
        return_type=AssemblyType.I64,
        parameters=(),
        register_types=(
            (0, AssemblyType.I64),
            (1, AssemblyType.I64),
            (2, AssemblyType.I64),
            (3, AssemblyType.I64),
            (4, AssemblyType.REFERENCE),
        ),
        blocks=(
            AssemblyBlock(
                "entry",
                (
                    AssemblyInstruction(AssemblyOpcode.TCONST, (0,), immediate=0),
                    AssemblyInstruction(AssemblyOpcode.TADDR, (4, 0), memory=0),
                    AssemblyInstruction(AssemblyOpcode.TLOAD, (1, 0), memory=0),
                    AssemblyInstruction(AssemblyOpcode.TLOAD, (2, 0), memory=0),
                    AssemblyInstruction(AssemblyOpcode.TDIV, (3, 1, 2)),  # i64 TDIV traps on 0, must remain
                    AssemblyInstruction(AssemblyOpcode.TNDIFF, (3, 1, 2)),  # tmp=3
                    AssemblyInstruction(AssemblyOpcode.TMOV, (2, 3)),  # dst==rhs of TNDIFF: keep separate
                    AssemblyInstruction(AssemblyOpcode.TRET, (2,)),
                ),
            ),
        ),
        memory_objects=(
            AssemblyMemoryObject(0, AssemblyType.I64, length=1, mutable=True),
        ),
    )
    opt = optimize_post_hp_function(fn)
    insns = opt.blocks[0].instructions
    opcodes = [ins.opcode for ins in insns]
    assert opcodes.count(AssemblyOpcode.TLOAD) == 2
    assert AssemblyOpcode.TDIV in opcodes
    assert any(ins.opcode is AssemblyOpcode.TNDIFF and ins.registers[0] != ins.registers[2] for ins in insns)


def test_poisson_csr_budget_density_and_real_budget_scaling_up_to_96x96(tmp_path: Path) -> None:
    core_src = (REPO_ROOT / "examples/horizons_v3/s3_sci_core.s3").read_text(encoding="utf-8")
    app_src = (REPO_ROOT / "examples/horizons_v4/s3_sci_numerics_v5.s3").read_text(encoding="utf-8")
    comp = compile_sources(
        {"s3_sci_core.s3": core_src, "s3_sci_numerics_v5.s3": app_src},
        entry_module="s3_sci_numerics_v5",
        optimization=OptimizationLevel.O1,
    )
    _, asm_prog = comp.require_ordinary_artifacts()
    backend = X8664Backend.scientific(max_instructions=SCIENTIFIC_MAX_INSTRUCTIONS)
    hp_prog, _ = backend._apply_hp_passes(asm_prog)

    fn_mv = next(f for f in hp_prog.functions if f.name.endswith("csr_matvec_f64"))
    cond16 = next(b for b in fn_mv.blocks if b.label == "while_condition_16__fast_while_condition_7")
    body17 = next(b for b in fn_mv.blocks if b.label == "while_body_17__fast_while_condition_7")
    assert len(cond16.instructions) <= 3
    assert len(body17.instructions) <= 10

    fn_cg = next(f for f in hp_prog.functions if f.name.endswith("cg_solve_csr_jacobi"))
    body71 = next(b for b in fn_cg.blocks if b.label == "while_body_71")
    assert len(body71.instructions) <= 28

    asm_text = backend._generate_ffi(asm_prog)
    s_path = tmp_path / "numerics_v5.s"
    so_path = tmp_path / "libnumerics_v5.so"
    c_path = tmp_path / "gcc_csr.c"
    gcc_so = tmp_path / "libgcc_csr.so"
    s_path.write_text(asm_text, encoding="utf-8")
    c_path.write_text(GCC_CSR_JACOBI_C, encoding="utf-8")
    subprocess.run(["gcc", "-shared", "-fPIC", "-O2", str(s_path), "-o", str(so_path)], check=True)
    subprocess.run(["gcc", "-O3", "-shared", "-fPIC", str(c_path), "-o", str(gcc_so)], check=True)

    glib = ctypes.CDLL(str(gcc_so))
    I_PTR = ctypes.POINTER(ctypes.c_int64)
    D_PTR = ctypes.POINTER(ctypes.c_double)
    s3_argtypes = [I_PTR, ctypes.c_int64] * 2 + [D_PTR, ctypes.c_int64] * 8 + [ctypes.c_int64, ctypes.c_double, ctypes.c_int64, D_PTR, ctypes.c_int64]

    # The S3 instruction budget lasts for a loaded image, so every full solve
    # and every chunk runs in its own private image with its own budget.
    def call_s3(symbol: str, *args: object) -> int:
        with private_ffi_image(so_path) as lib:
            fn = getattr(lib, f"__s3mod_s3_sci_numerics_v5__{symbol}")
            fn.argtypes = s3_argtypes
            fn.restype = ctypes.c_int64
            return int(fn(*args))

    gfn = glib.gcc_cg_solve_csr_jacobi
    gfn.argtypes = [I_PTR, I_PTR] + [D_PTR] * 8 + [ctypes.c_int64, ctypes.c_double, ctypes.c_int64, D_PTR]
    gfn.restype = ctypes.c_int64

    for grid, chunk_step, test_full in [(48, 50, True), (64, 50, False), (80, 25, False), (96, 25, False)]:
        n = grid * grid
        rp_l, ci_l, vl_l, b_l, _ = build_poisson2d(grid)
        rp = (ctypes.c_int64 * len(rp_l))(*rp_l)
        ci = (ctypes.c_int64 * len(ci_l))(*ci_l)
        vl = (ctypes.c_double * len(vl_l))(*vl_l)
        dg = (ctypes.c_double * n)(*([4.0] * n))
        b = (ctypes.c_double * n)(*b_l)
        gx, gr, gz, gp, gap = [(ctypes.c_double * n)() for _ in range(5)]
        gout = (ctypes.c_double * 1)()
        giters = gfn(rp, ci, vl, dg, b, gx, gr, gz, gp, gap, n, 1e-10, 5000, gout)

        if test_full:
            fx, fr, fz, fp, fap = [(ctypes.c_double * n)() for _ in range(5)]
            fout = (ctypes.c_double * 1)()
            fiters = call_s3("cg_solve_csr_jacobi", rp, len(rp_l), ci, len(ci_l), vl, len(vl_l), dg, n, b, n, fx, n, fr, n, fz, n, fp, n, fap, n, n, 1e-20, 5000, fout, 1)
            assert fiters == giters
            assert max(abs(fx[i] - gx[i]) for i in range(n)) < 1e-10

        x, r, z, p, ap = [(ctypes.c_double * n)() for _ in range(5)]
        state = (ctypes.c_double * 4)(0.0, 0.0, 0.0, 0.0)
        iters = 0
        while iters < 5000 and state[3] < 0.5:
            step = min(chunk_step, 5000 - iters)
            rc = call_s3("cg_solve_csr_jacobi_chunk", rp, len(rp_l), ci, len(ci_l), vl, len(vl_l), dg, n, b, n, x, n, r, n, z, n, p, n, ap, n, n, 1e-20, step, state, 4)
            assert rc >= 0
            iters += rc
        assert iters == giters
        assert max(abs(x[i] - gx[i]) for i in range(n)) < 1e-10


def test_workbench_poisson2d_grid64x64_and_grid80x80_cli(tmp_path: Path) -> None:
    script = REPO_ROOT / "tools" / "s3_science.py"
    cache_dir = tmp_path / "cache"
    for preset, expected_n in [("grid64x64", 4096), ("grid80x80", 6400)]:
        out_dir = tmp_path / preset
        res = subprocess.run(
            [
                sys.executable,
                str(script),
                "run",
                "poisson2d",
                "--preset",
                preset,
                "--out-dir",
                str(out_dir),
                "--cache-dir",
                str(cache_dir),
            ],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            check=True,
        )
        payload = json.loads(res.stdout)
        assert payload["validation"] == "verified_analytical_parity"
        assert payload["metrics"]["n_unknowns"] == expected_n
        assert payload["metrics"]["max_abs_error"] < 1e-10
        val = json.loads((out_dir / "validation.json").read_text(encoding="utf-8"))
        assert val["NUMERICAL_VALIDITY"] == "VALID"

