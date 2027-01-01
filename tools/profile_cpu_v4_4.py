"""Profile IR instructions, spills, bounds checks, and inner-loop assembly for S3 CPU kernels."""

from __future__ import annotations

import json
import sys
from pathlib import Path

S3_ROOT = Path(__file__).resolve().parents[1]
if str(S3_ROOT) not in sys.path:
    sys.path.insert(0, str(S3_ROOT))

from bootstrap.s3.backends.x86_64 import X8664Backend
from bootstrap.s3.backends.x86_64.allocation import analyze_allocation
from bootstrap.s3.backends.x86_64.cost_model import evaluate_function_cost_model
from bootstrap.s3.backends.x86_64.instruction_budget import natural_loop_block_labels
from bootstrap.s3.pipeline import OptimizationLevel, compile_source


def main() -> int:
    src = (S3_ROOT / "examples/horizons_v4/s3_sci_numerics_v5.s3").read_text(encoding="utf-8")
    _, ap = compile_source(src, OptimizationLevel.O1).require_ordinary_artifacts()
    be = X8664Backend(register_allocation=True, selective_hp_cost_model=True)
    asm = be._generate_ffi(ap)

    report: dict[str, object] = {}
    for fname in ("simpson_integrate", "cg_solve_dense", "cg_solve_csr"):
        fn = [f for f in ap.functions if f.name == fname][0]
        insns = [i for b in fn.blocks for i in b.instructions]
        ops: dict[str, int] = {}
        for i in insns:
            opname = str(getattr(i, "opcode", getattr(i, "op", type(i).__name__)))
            ops[opname] = ops.get(opname, 0) + 1
        cm = evaluate_function_cost_model(fn)
        plan = analyze_allocation(fn)
        loops = natural_loop_block_labels(fn)
        loop_uses: dict[int, int] = {}
        for b in fn.blocks:
            w = 10 if b.label in loops else 1
            for ins in b.instructions:
                for r in ins.registers:
                    loop_uses[r] = loop_uses.get(r, 0) + w
        spilled_hot = sum(1 for r in plan.stack_resident_registers if loop_uses.get(r, 0) >= 10)
        alloc_cold = sum(1 for r, c in plan.allocations.items() if c is not None and loop_uses.get(r, 0) < 10)
        # Extract function assembly slice
        marker = f"{fname}:"
        lines = asm.splitlines()
        start = next((idx for idx, l in enumerate(lines) if l.strip().startswith(marker)), -1)
        fn_asm: list[str] = []
        if start >= 0:
            for l in lines[start:]:
                fn_asm.append(l)
                if l.strip().startswith(".size") and fname in l:
                    break
        report[fname] = {
            "blocks": len(fn.blocks),
            "ir_insns": len(insns),
            "cost_model": cm.__dict__,
            "tsload_count": ops.get("TSLOAD", 0),
            "tsstore_count": ops.get("TSSTORE", 0),
            "top_ops": sorted(ops.items(), key=lambda x: -x[1])[:8],
            "asm_lines": len(fn_asm),
            "spilled_hot_in_loop": spilled_hot,
            "alloc_cold_outside_loop": alloc_cold,
            "asm_sample_first_45": fn_asm[:45],
        }
    out_path = S3_ROOT / "cpu_profile_v4_4.json"
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    for k, v in report.items():
        print(k, {kk: vv for kk, vv in v.items() if kk != "asm_sample_first_45"})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
