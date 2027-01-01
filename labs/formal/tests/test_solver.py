from __future__ import annotations

import unittest

from formal_lab.solver import detect_solver, run_solver_proofs


class OptionalSolverTests(unittest.TestCase):
    def test_solver_classification_never_turns_missing_tool_into_proof(self) -> None:
        solver, detected = detect_solver()
        result = run_solver_proofs(solver)
        if solver is None:
            self.assertEqual(detected["status"], "SOLVER_UNAVAILABLE")
            self.assertEqual(result["status"], "SOLVER_UNAVAILABLE")
            self.assertEqual(result["proofs"], [])
        else:
            self.assertEqual(detected["status"], "AVAILABLE")
            self.assertTrue(result["proofs"])
            self.assertTrue(all(proof["status"] in {"PROVED", "COUNTEREXAMPLE_FOUND", "UNKNOWN", "ERROR"} for proof in result["proofs"]))


if __name__ == "__main__":
    unittest.main()
