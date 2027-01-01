#!/usr/bin/env python3
"""S3 Performance Inspector CLI (inspect, compare, report)."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
BOOTSTRAP_ROOT = REPO_ROOT / "bootstrap"
if str(BOOTSTRAP_ROOT) not in sys.path:
    sys.path.insert(0, str(BOOTSTRAP_ROOT))

from bootstrap.s3.assembly import AssemblyOpcode
from bootstrap.s3.backends.x86_64 import InstructionBudgetMode, X8664Backend
from bootstrap.s3.ir import IROpcode
from bootstrap.s3.pipeline import OptimizationLevel, compile_source


def inspect_source(
    source_path: Path,
    *,
    optimization: str = "O1",
    budget_mode: str = "per-instruction",
    regalloc: bool | None = None,
    max_instructions: int = 200_000_000,
) -> dict[str, Any]:
    src = source_path.read_text(encoding="utf-8")
    opt = OptimizationLevel.parse(optimization)
    mode = InstructionBudgetMode(budget_mode)
    use_regalloc = (opt is OptimizationLevel.O1) if regalloc is None else regalloc

    t0 = time.perf_counter()
    comp = compile_source(src, opt)
    compile_s = time.perf_counter() - t0
    ir_prog, asm_prog = comp.require_ordinary_artifacts()

    ir_blocks = sum(len(fn.blocks) for fn in ir_prog.functions)
    ir_insns = sum(len(b.instructions) for fn in ir_prog.functions for b in fn.blocks)
    ir_loads = sum(
        1
        for fn in ir_prog.functions
        for b in fn.blocks
        for ins in b.instructions
        if ins.opcode in (IROpcode.LOAD, IROpcode.SLICE_LOAD, IROpcode.REFERENCE_LOAD)
    )
    ir_stores = sum(
        1
        for fn in ir_prog.functions
        for b in fn.blocks
        for ins in b.instructions
        if ins.opcode in (IROpcode.STORE, IROpcode.SLICE_STORE, IROpcode.REFERENCE_STORE)
    )
    ir_slice_ops = sum(
        1
        for fn in ir_prog.functions
        for b in fn.blocks
        for ins in b.instructions
        if ins.opcode in (IROpcode.SLICE_LOAD, IROpcode.SLICE_STORE)
    )
    ir_bounds_proven = sum(
        1
        for fn in ir_prog.functions
        for b in fn.blocks
        for ins in b.instructions
        if getattr(ins, "bounds_proven", False)
    )

    asm_blocks = sum(len(fn.blocks) for fn in asm_prog.functions)
    asm_insns = sum(len(b.instructions) for fn in asm_prog.functions for b in fn.blocks)
    asm_branches = sum(
        1
        for fn in asm_prog.functions
        for b in fn.blocks
        for ins in b.instructions
        if ins.opcode in (AssemblyOpcode.TJMP, AssemblyOpcode.TBR3)
    )

    t_emit = time.perf_counter()
    asm_text = X8664Backend(
        max_instructions=max_instructions,
        register_allocation=use_regalloc,
        instruction_budget_mode=mode,
    )._generate_ffi(asm_prog)
    emit_s = time.perf_counter() - t_emit

    asm_lines = asm_text.splitlines()
    bounds_traps = sum(1 for line in asm_lines if "_fail_bounds" in line or "bounds" in line and "jmp" in line.lower())
    budget_checks = sum(
        1
        for line in asm_lines
        if "__s3_instruction_count" in line or "__s3_instruction_remaining" in line
    )

    text_bytes: int | None = None
    link_s: float | None = None
    with tempfile.TemporaryDirectory(prefix="s3_perf_") as td:
        s_path = Path(td) / "prog.s"
        so_path = Path(td) / "prog.so"
        s_path.write_text(asm_text, encoding="utf-8")
        t_link = time.perf_counter()
        proc = subprocess.run(
            ["gcc", "-shared", "-nostdlib", "-Wl,--build-id=none", str(s_path), "-o", str(so_path)],
            capture_output=True,
            text=True,
        )
        if proc.returncode == 0:
            link_s = time.perf_counter() - t_link
            sz = subprocess.run(["size", str(so_path)], capture_output=True, text=True)
            if sz.returncode == 0 and len(sz.stdout.splitlines()) > 1:
                text_bytes = int(sz.stdout.splitlines()[1].split()[0])

    return {
        "source": str(source_path),
        "optimization": opt.value,
        "budget_mode": mode.value,
        "regalloc": use_regalloc,
        "compile_s": round(compile_s, 6),
        "emit_s": round(emit_s, 6),
        "link_s": round(link_s, 6) if link_s is not None else None,
        "text_bytes": text_bytes,
        "ir": {
            "functions": len(ir_prog.functions),
            "blocks": ir_blocks,
            "instructions": ir_insns,
            "loads": ir_loads,
            "stores": ir_stores,
            "slice_ops": ir_slice_ops,
            "bounds_proven": ir_bounds_proven,
        },
        "asm": {
            "blocks": asm_blocks,
            "instructions": asm_insns,
            "branches": asm_branches,
            "x86_lines": len(asm_lines),
            "bounds_trap_refs": bounds_traps,
            "budget_instr_refs": budget_checks,
        },
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="s3_perf", description="S3 Performance Inspector")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_insp = sub.add_parser("inspect")
    p_insp.add_argument("source", type=Path)
    p_insp.add_argument("--opt", default="O1")
    p_insp.add_argument("--budget-mode", default="per-instruction")
    p_insp.add_argument("--out", type=Path, default=None)

    p_cmp = sub.add_parser("compare")
    p_cmp.add_argument("baseline", type=Path)
    p_cmp.add_argument("candidate", type=Path)

    p_rep = sub.add_parser("report")
    p_rep.add_argument("source", type=Path)
    p_rep.add_argument("--out", type=Path, default=None)

    args = parser.parse_args(argv)
    if args.cmd == "inspect":
        data = inspect_source(args.source, optimization=args.opt, budget_mode=args.budget_mode)
        out_str = json.dumps(data, indent=2)
        if args.out:
            args.out.write_text(out_str + "\n", encoding="utf-8")
        print(out_str)
        return 0

    if args.cmd == "compare":
        base = json.loads(args.baseline.read_text(encoding="utf-8"))
        cand = json.loads(args.candidate.read_text(encoding="utf-8"))
        diff = {
            "baseline_opt": base.get("optimization"),
            "candidate_opt": cand.get("optimization"),
            "text_bytes_before": base.get("text_bytes"),
            "text_bytes_after": cand.get("text_bytes"),
            "ir_insns_delta": cand["ir"]["instructions"] - base["ir"]["instructions"],
            "ir_loads_delta": cand["ir"]["loads"] - base["ir"]["loads"],
            "ir_stores_delta": cand["ir"]["stores"] - base["ir"]["stores"],
            "asm_x86_lines_delta": cand["asm"]["x86_lines"] - base["asm"]["x86_lines"],
            "budget_refs_delta": cand["asm"]["budget_instr_refs"] - base["asm"]["budget_instr_refs"],
        }
        print(json.dumps(diff, indent=2))
        return 0

    if args.cmd == "report":
        o0 = inspect_source(args.source, optimization="O0")
        o1 = inspect_source(args.source, optimization="O1")
        rep = {"O0": o0, "O1": o1}
        out_str = json.dumps(rep, indent=2)
        if args.out:
            args.out.write_text(out_str + "\n", encoding="utf-8")
        print(out_str)
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
