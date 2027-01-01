"""Optional real Z3 proof runner; absence is never treated as a proof."""

from __future__ import annotations

import importlib.util
import shutil
import subprocess
from dataclasses import dataclass


@dataclass(frozen=True)
class Solver:
    kind: str
    executable: str | None
    version: str


def detect_solver() -> tuple[Solver | None, dict[str, object]]:
    """Detect either the z3 Python binding or an actual z3 executable."""

    if importlib.util.find_spec("z3") is not None:
        try:
            import z3  # type: ignore[import-not-found]

            version = z3.get_version_string()
        except Exception as error:  # a broken optional install is not usable
            return None, {"status": "SOLVER_UNAVAILABLE", "reason": f"z3 Python binding could not initialize: {error}"}
        return Solver("python", None, version), {"status": "AVAILABLE", "kind": "python", "version": version}

    executable = shutil.which("z3")
    if executable:
        try:
            completed = subprocess.run([executable, "-version"], text=True, capture_output=True, timeout=3, check=False)
        except (OSError, subprocess.TimeoutExpired) as error:
            return None, {"status": "SOLVER_UNAVAILABLE", "reason": f"z3 executable could not be queried: {error}"}
        version = (completed.stdout or completed.stderr).strip().splitlines()
        if completed.returncode == 0 and version:
            return Solver("cli", executable, version[0]), {"status": "AVAILABLE", "kind": "cli", "version": version[0]}
    return None, {"status": "SOLVER_UNAVAILABLE", "reason": "Neither the z3 Python binding nor a usable z3 executable is installed"}


def _smtlib_problems() -> dict[str, str]:
    declarations: list[str] = []
    bounds: list[str] = []
    min_equal: list[str] = []
    max_equal: list[str] = []
    for index in range(6):
        for side in ("a", "b"):
            name = f"{side}{index}"
            declarations.append(f"(declare-const {name} Int)")
            bounds.append(f"(and (<= -1 {name}) (<= {name} 1))")
        min_equal.append(f"(= (ite (<= a{index} b{index}) a{index} b{index}) (ite (<= b{index} a{index}) b{index} a{index}))")
        max_equal.append(f"(= (ite (>= a{index} b{index}) a{index} b{index}) (ite (>= b{index} a{index}) b{index} a{index}))")
    base = "\n".join(declarations + [f"(assert {bound})" for bound in bounds])

    def query(name: str, negated_property: str) -> tuple[str, str]:
        return name, f"(set-logic QF_LIA)\n{base}\n(assert (not {negated_property}))\n(check-sat)\n"

    result = dict([
        query("smt.tritwise_min_commutative", f"(and {' '.join(min_equal)})"),
        query("smt.tritwise_max_commutative", f"(and {' '.join(max_equal)})"),
        query("smt.tritwise_min_idempotent", "(and " + " ".join(f"(= (ite (<= a{i} a{i}) a{i} a{i}) a{i})" for i in range(6)) + ")"),
        query("smt.tritwise_max_idempotent", "(and " + " ".join(f"(= (ite (>= a{i} a{i}) a{i} a{i}) a{i})" for i in range(6)) + ")"),
    ])
    # The first two are all-pairs coordinate laws.  The latter two also bind
    # a valid finite trit domain and ask Z3 to refute idempotence.
    return result


def run_solver_proofs(solver: Solver | None) -> dict[str, object]:
    if solver is None:
        return {"status": "SOLVER_UNAVAILABLE", "version": None, "proofs": []}
    proofs: list[dict[str, object]] = []
    for property_id, smtlib in _smtlib_problems().items():
        if solver.kind == "cli":
            try:
                completed = subprocess.run([solver.executable, "-in"], input=smtlib, text=True, capture_output=True, timeout=10, check=False)
                output = (completed.stdout or "").strip().splitlines()
                answer = next((line.strip() for line in output if line.strip() in {"sat", "unsat", "unknown"}), None)
                reason = completed.stderr.strip() or None
            except subprocess.TimeoutExpired:
                answer, reason = None, "solver process exceeded 10 seconds"
        else:
            try:
                import z3  # type: ignore[import-not-found]

                parsed = z3.parse_smt2_string(smtlib)
                context = z3.Solver()
                context.add(parsed)
                answer = str(context.check())
                reason = str(context.reason_unknown()) if answer == "unknown" else None
            except Exception as error:
                answer, reason = None, f"solver execution failed: {error}"
        status = {"unsat": "PROVED", "sat": "COUNTEREXAMPLE_FOUND", "unknown": "UNKNOWN"}.get(answer, "ERROR")
        proofs.append({"property_id": property_id, "status": status, "solver_answer": answer, "reason": reason})
    overall = "PASS" if all(proof["status"] == "PROVED" for proof in proofs) else "INCOMPLETE"
    return {"status": overall, "version": solver.version, "proofs": proofs}
