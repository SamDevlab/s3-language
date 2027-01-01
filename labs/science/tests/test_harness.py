from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from labs._shared.compiler import compiler_root as current_s3_checkout, current_compiler_sha

from s3science.harness import (
    FIXTURE_SOURCE,
    KERNEL_SOURCE,
    MAX_MATRIX_CELLS,
    MAX_SAMPLES,
    HarnessError,
    run_suite,
    _render_program,
    _oracle,
    _run_cli,
    validate_dot_product_inputs,
    validate_covariance_inputs,
    validate_mean_input,
    validate_matrix_vector_inputs,
    validate_trapezoid_inputs,
)
from s3science.native import (
    _classify_build_output,
    _classify_doctor_output,
    _classify_environment,
    _is_x86_64_elf_machine,
    _render_native_program,
)


COMPILER_ROOT = current_s3_checkout()


class InputValidationTests(unittest.TestCase):
    def test_valid_inputs_are_normalized_to_binary64(self) -> None:
        self.assertEqual(
            validate_dot_product_inputs([1, -2.5], [3.0, 4]),
            ((1.0, -2.5), (3.0, 4.0)),
        )
        self.assertEqual(validate_mean_input((1, 2.5)), (1.0, 2.5))
        self.assertEqual(
            validate_trapezoid_inputs([0, 1], 0.5),
            ((0.0, 1.0), 0.5),
        )

    def test_dot_product_rejects_mismatched_lengths(self) -> None:
        with self.assertRaisesRegex(ValueError, "equal lengths"):
            validate_dot_product_inputs([1.0], [1.0, 2.0])

    def test_mean_rejects_empty_data_and_booleans(self) -> None:
        with self.assertRaisesRegex(ValueError, "at least one"):
            validate_mean_input([])
        with self.assertRaisesRegex(ValueError, "finite number"):
            validate_mean_input([True])

    def test_population_covariance_validates_paired_nonempty_vectors(self) -> None:
        self.assertEqual(
            validate_covariance_inputs([1, 2], [2.0, 4]),
            ((1.0, 2.0), (2.0, 4.0)),
        )
        with self.assertRaisesRegex(ValueError, "equal lengths"):
            validate_covariance_inputs([1.0], [1.0, 2.0])
        with self.assertRaisesRegex(ValueError, "at least one"):
            validate_covariance_inputs([], [])

    def test_population_covariance_oracle_matches_known_four_thirds(self) -> None:
        fixture = json.loads(FIXTURE_SOURCE.read_text(encoding="utf-8"))
        case = next(
            item for item in fixture["cases"] if item["id"] == "covariance_known_4_3"
        )
        self.assertAlmostEqual(_oracle(case), 4.0 / 3.0, places=15)

    def test_nonfinite_and_oversized_inputs_are_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "finite"):
            validate_mean_input([float("inf")])
        with self.assertRaisesRegex(ValueError, "harness limit"):
            validate_mean_input([0.0] * (MAX_SAMPLES + 1))
        with self.assertRaisesRegex(ValueError, "absolute input limit"):
            validate_mean_input([1e101])

    def test_trapezoid_rejects_invalid_domain(self) -> None:
        with self.assertRaisesRegex(ValueError, "at least two"):
            validate_trapezoid_inputs([1.0], 0.5)
        with self.assertRaisesRegex(ValueError, "positive"):
            validate_trapezoid_inputs([0.0, 1.0], 0.0)
        with self.assertRaisesRegex(ValueError, "finite"):
            validate_trapezoid_inputs([0.0, 1.0], float("nan"))

    def test_matrix_vector_validates_bounded_row_major_shape(self) -> None:
        self.assertEqual(
            validate_matrix_vector_inputs(
                [1, 2, 3, 4, 5, 6], [7, 8, 9]
            ),
            ((1.0, 2.0, 3.0, 4.0, 5.0, 6.0), (7.0, 8.0, 9.0)),
        )
        with self.assertRaisesRegex(ValueError, "at least one cell"):
            validate_matrix_vector_inputs([], [1.0])
        with self.assertRaisesRegex(ValueError, "nonempty"):
            validate_matrix_vector_inputs([1.0], [])
        with self.assertRaisesRegex(ValueError, "divisible"):
            validate_matrix_vector_inputs([1.0, 2.0, 3.0], [1.0, 2.0])
        with self.assertRaisesRegex(ValueError, "harness limit"):
            validate_matrix_vector_inputs(
                [0.0] * (MAX_MATRIX_CELLS + 1), [1.0]
            )

    def test_matrix_vector_oracle_uses_independent_row_major_sum(self) -> None:
        fixture = json.loads(FIXTURE_SOURCE.read_text(encoding="utf-8"))
        cases = {
            item["id"]: item
            for item in fixture["cases"]
            if item["kernel"] == "matrix_vector_product"
        }
        self.assertEqual(_oracle(cases["matvec_2x3_row0"]), 50.0)
        self.assertEqual(_oracle(cases["matvec_2x3_row1"]), 122.0)
        self.assertEqual(_oracle(cases["matvec_zero_row"]), 0.0)
        self.assertEqual(_oracle(cases["matvec_nonrectangular_status"]), 1)
        self.assertEqual(_oracle(cases["matvec_row_out_of_range_status"]), 1)


def _environment_without_git() -> dict[str, str]:
    return {key: value for key, value in os.environ.items() if not key.startswith("GIT_")}


class CompilerIntegrationTests(unittest.TestCase):
    def test_checkout_without_s3_sources_is_rejected(self) -> None:
        with mock.patch.dict(os.environ, _environment_without_git(), clear=True), tempfile.TemporaryDirectory() as directory:
            fake_repo = Path(directory)
            subprocess.run(
                ["git", "init", str(fake_repo)],
                check=True,
                capture_output=True,
            )
            subprocess.run(
                [
                    "git",
                    "-C",
                    str(fake_repo),
                    "config",
                    "user.email",
                    "test@example.invalid",
                ],
                check=True,
                capture_output=True,
            )
            subprocess.run(
                [
                    "git",
                    "-C",
                    str(fake_repo),
                    "config",
                    "user.name",
                    "S3 Science Test",
                ],
                check=True,
                capture_output=True,
            )
            (fake_repo / "README.md").write_text("probe\n", encoding="utf-8")
            subprocess.run(
                ["git", "-C", str(fake_repo), "add", "README.md"],
                check=True,
                capture_output=True,
            )
            subprocess.run(
                ["git", "-C", str(fake_repo), "commit", "-m", "test fixture"],
                check=True,
                capture_output=True,
            )
            with self.assertRaisesRegex(HarnessError, "S3 compiler sources were not found"):
                run_suite(fake_repo)

    def test_git_fixture_does_not_touch_the_repository_of_the_caller(self) -> None:
        # Git hooks and some agents run commands with GIT_DIR set; it overrides "git init <path>" and "git -C <path>".
        with tempfile.TemporaryDirectory() as directory:
            caller = Path(directory)
            subprocess.run(["git", "init", str(caller)], check=True, capture_output=True, env=_environment_without_git())
            (caller / "README.md").write_text("owner\n", encoding="utf-8")
            config = caller / ".git" / "config"
            before = config.read_bytes()
            with mock.patch.dict(os.environ, {"GIT_DIR": str(caller / ".git"), "GIT_WORK_TREE": str(caller)}):
                self.test_checkout_without_s3_sources_is_rejected()
            self.assertEqual(config.read_bytes(), before)
            self.assertFalse(list((caller / ".git" / "refs" / "heads").iterdir()), "a commit was created")

    def test_native_float_range_wrapper_rejects_out_of_tolerance_value(self) -> None:
        from s3science.native import _render_native_program

        fixture = json.loads(FIXTURE_SOURCE.read_text(encoding="utf-8"))
        case = next(item for item in fixture["cases"] if item["id"] == "dot_signed")
        kernel = KERNEL_SOURCE.read_text(encoding="utf-8")
        expected_codes = ((case["expected"], 0), (4.0, 1))
        for expected, expected_code in expected_codes:
            candidate = dict(case, expected=expected)
            native_source = _render_native_program(
                kernel, candidate, _render_program(kernel, candidate)
            )
            with tempfile.TemporaryDirectory() as directory:
                source = Path(directory) / "range-check.s3"
                source.write_text(native_source, encoding="utf-8")
                command = [sys.executable, "-B", "-m", "bootstrap.s3.cli", "-O", "0"]
                checked = subprocess.run(
                    command + ["check", str(source)],
                    cwd=COMPILER_ROOT,
                    capture_output=True,
                    text=True,
                )
                self.assertEqual(checked.returncode, 0, checked.stderr or checked.stdout)
                executed = subprocess.run(
                    command + ["run", str(source)],
                    cwd=COMPILER_ROOT,
                    capture_output=True,
                    text=True,
                )
            self.assertEqual(executed.returncode, 0, executed.stderr or executed.stdout)
            self.assertIn(f"program returned: {expected_code}", executed.stdout)


class NativeClassificationTests(unittest.TestCase):
    def test_complete_linux_tmpfs_toolchain_is_eligible(self) -> None:
        probe = {
            "system": "Linux",
            "machine": "x86_64",
            "tools": {name: f"/usr/bin/{name}" for name in ("gcc", "cc", "as", "ld", "readelf", "python3", "tar")},
            "tmp_mount": {"mountpoint": "/tmp", "filesystem": "tmpfs"},
            "tmp_available_bytes": 1024 * 1024 * 1024,
        }
        self.assertIsNone(_classify_environment(probe))

    def test_missing_tool_is_environment_blocked_not_backend_unsupported(self) -> None:
        probe = {
            "system": "Linux",
            "machine": "x86_64",
            "tools": {"gcc": "/usr/bin/gcc"},
            "tmp_mount": {"mountpoint": "/tmp", "filesystem": "tmpfs"},
            "tmp_available_bytes": 1024 * 1024 * 1024,
        }
        reason = _classify_environment(probe)
        self.assertIn("environment missing", reason)
        self.assertEqual(_classify_doctor_output(0, "available: no"), "BACKEND_UNSUPPORTED")

    def test_doctor_support_and_malformed_output_are_distinguished(self) -> None:
        self.assertEqual(_classify_doctor_output(0, "available: yes"), "SUPPORTED")
        self.assertEqual(_classify_doctor_output(1, "available: no"), "DOCTOR_FAILED")
        self.assertEqual(_classify_doctor_output(0, "native status unknown"), "DOCTOR_FAILED")

    def test_backend_diagnostics_are_not_confused_with_environment(self) -> None:
        self.assertEqual(
            _classify_build_output(1, "native backend cannot lower f64_vector_push"),
            "NATIVE_CAPABILITY_UNSUPPORTED",
        )
        self.assertEqual(
            _classify_build_output(
                1,
                "native entry function 'main' cannot return f64 until the standalone runtime provides decimal float output",
            ),
            "STANDALONE_OUTPUT_LIMITATION",
        )
        self.assertEqual(_classify_build_output(1, "assembler exited 1"), "NATIVE_BUILD_FAILED")
        self.assertEqual(_classify_build_output(0, ""), "SUPPORTED")
        self.assertEqual(_classify_doctor_output(0, "available: no"), "BACKEND_UNSUPPORTED")

    def test_elf_machine_normalization_accepts_readelf_spelling(self) -> None:
        self.assertTrue(_is_x86_64_elf_machine("Advanced Micro Devices X86-64"))
        self.assertTrue(_is_x86_64_elf_machine("ELF64 x86_64"))
        self.assertTrue(_is_x86_64_elf_machine("AMD64"))
        self.assertFalse(_is_x86_64_elf_machine("AArch64"))
        self.assertFalse(_is_x86_64_elf_machine("not-x86-64-compatible"))
        self.assertFalse(_is_x86_64_elf_machine("unrelated vendor X86-64"))

    def test_direct_f64_return_limit_is_not_a_missing_environment(self) -> None:
        self.assertEqual(
            _classify_build_output(
                1,
                "error: native entry function 'main' cannot return f64 until the standalone runtime provides decimal float output",
            ),
            "STANDALONE_OUTPUT_LIMITATION",
        )

    def test_native_numeric_probe_keeps_float_check_in_s3(self) -> None:
        kernel_source = "module test\nexport record ScientificResult:\n    status: i64\n    value: f64\n"
        canonical = kernel_source + "\nfn main() -> f64:\n    return 5.0\n"
        case = {"kernel": "mean", "result": "value", "expected": 5.0, "values": [5.0]}
        native_source = _render_native_program(kernel_source, case, canonical)
        self.assertIn("fn main() -> i64:", native_source)
        self.assertIn("mut lower: f64 = 4.999999999995", native_source)
        self.assertIn("mut upper: f64 = 5.000000000005", native_source)
        self.assertIn("match result.value < lower:", native_source)
        self.assertNotIn("to_i64(result.value)", native_source)

    def test_native_numeric_probe_supports_matrix_vector_component(self) -> None:
        kernel_source = KERNEL_SOURCE.read_text(encoding="utf-8")
        case = {
            "kernel": "matrix_vector_product",
            "result": "value",
            "matrix": [1.0, 2.0, 3.0, 4.0],
            "vector": [5.0, 6.0],
            "output_index": 0,
            "expected": 17.0,
        }
        canonical = _render_program(kernel_source, case)
        native_source = _render_native_program(kernel_source, case, canonical)
        self.assertIn(
            "matrix_vector_component(&matrix, &vector, 0)", native_source
        )
        self.assertIn("match result.value < lower:", native_source)

    def test_current_cli_compiles_and_runs_all_s3_kernels(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            report_path = Path(directory) / "report.json"
            report = run_suite(COMPILER_ROOT, report_path)
            loaded = json.loads(report_path.read_text(encoding="utf-8"))

        self.assertEqual(report["compiler"]["sha"], current_compiler_sha())
        self.assertIsInstance(report["compiler"]["checkout_clean"], bool)
        self.assertTrue(report["compiler"]["working_tree_unchanged"])
        self.assertEqual(report["mode"], "hosted-emulator")
        self.assertEqual(report["summary"]["status"], "PASS")
        fixture = json.loads(FIXTURE_SOURCE.read_text(encoding="utf-8"))
        self.assertEqual(report["summary"]["passed"], len(fixture["cases"]))
        self.assertEqual(report["summary"]["failed"], 0)
        self.assertEqual(report, loaded)
        self.assertEqual(report["input_validation"]["status"], "PASS")
        for result in report["results"]:
            self.assertTrue(result["passed"], result)
            self.assertEqual(len(result["source_sha256"]), 64)
            self.assertIsNone(result["error"])

    def test_current_cli_enforces_matrix_cell_limit(self) -> None:
        lines = [
            KERNEL_SOURCE.read_text(encoding="utf-8").rstrip(),
            "",
            "fn main() -> i64:",
        ]
        for name, values in (
            ("matrix", [1.0] * (MAX_MATRIX_CELLS + 1)),
            ("vector", [1.0]),
        ):
            lines.append(f"    mut {name}: f64_vector = f64_vector_new({len(values)})")
            lines.extend(
                f"    discard f64_vector_push(&mut {name}, {value!r})"
                for value in values
            )
        lines.extend(
            [
                "    mut result: ScientificResult = matrix_vector_component(",
                "        &matrix, &vector, 0",
                "    )",
                "    return result.status",
                "",
            ]
        )
        with tempfile.TemporaryDirectory() as directory:
            source_path = Path(directory) / "matvec-over-cell-limit.s3"
            source_path.write_text("\n".join(lines), encoding="utf-8")
            checked = _run_cli(COMPILER_ROOT, "check", source_path)
            self.assertEqual(checked.returncode, 0, checked.stderr or checked.stdout)
            executed = _run_cli(COMPILER_ROOT, "run", source_path)
        self.assertEqual(executed.returncode, 0, executed.stderr or executed.stdout)
        self.assertIn("program returned: 1", executed.stdout)


if __name__ == "__main__":
    unittest.main()
