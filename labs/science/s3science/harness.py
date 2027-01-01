from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any, Sequence

from labs._shared.compiler import compiler_root as current_s3_checkout


PROJECT_ROOT = Path(__file__).resolve().parents[1]
KERNEL_SOURCE = PROJECT_ROOT / "src" / "kernels.s3"
FIXTURE_SOURCE = PROJECT_ROOT / "fixtures" / "core.json"
MAX_SAMPLES = 128
MAX_MATRIX_CELLS = 128
MAX_ABS_INPUT = 1e100
ABS_TOLERANCE = 1e-12
REL_TOLERANCE = 1e-12
MAX_INSTRUCTIONS = 1_000_000
_CASE_ID = re.compile(r"^[a-z0-9][a-z0-9_-]{0,63}$")
_RETURN_VALUE = re.compile(
    r"^program returned:\s*"
    r"(-?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?)\s*$",
    re.MULTILINE,
)


class HarnessError(RuntimeError):
    """An invalid compiler checkout, fixture, or harness invocation."""


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _git(compiler_root: Path, *args: str) -> str:
    completed = subprocess.run(
        ["git", "-C", str(compiler_root), *args],
        check=True,
        capture_output=True,
        text=True,
        timeout=10,
    )
    return completed.stdout.strip()


def _ensure_external_report_path(compiler_root: Path, report_path: Path) -> Path:
    resolved = report_path.resolve()
    try:
        resolved.relative_to(compiler_root.resolve())
    except ValueError:
        return resolved
    raise HarnessError("raw JSON reports must be written outside the S3 checkout")


def _finite_vector(values: Sequence[object], name: str) -> tuple[float, ...]:
    if isinstance(values, (str, bytes)) or not isinstance(values, (list, tuple)):
        raise ValueError(f"{name} must be a one-dimensional list or tuple")
    if len(values) > MAX_SAMPLES:
        raise ValueError(f"{name} exceeds the {MAX_SAMPLES}-sample harness limit")
    normalized: list[float] = []
    for index, value in enumerate(values):
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(f"{name}[{index}] must be a finite number")
        number = float(value)
        if not math.isfinite(number):
            raise ValueError(f"{name}[{index}] must be finite")
        if abs(number) > MAX_ABS_INPUT:
            raise ValueError(
                f"{name}[{index}] exceeds the absolute input limit {MAX_ABS_INPUT:g}"
            )
        normalized.append(number)
    return tuple(normalized)


def validate_dot_product_inputs(
    left: Sequence[object], right: Sequence[object]
) -> tuple[tuple[float, ...], tuple[float, ...]]:
    normalized_left = _finite_vector(left, "left")
    normalized_right = _finite_vector(right, "right")
    if len(normalized_left) != len(normalized_right):
        raise ValueError("dot-product inputs must have equal lengths")
    return normalized_left, normalized_right


def validate_mean_input(values: Sequence[object]) -> tuple[float, ...]:
    normalized = _finite_vector(values, "values")
    if not normalized:
        raise ValueError("mean requires at least one sample")
    return normalized


def validate_covariance_inputs(
    left: Sequence[object], right: Sequence[object]
) -> tuple[tuple[float, ...], tuple[float, ...]]:
    normalized_left = _finite_vector(left, "left")
    normalized_right = _finite_vector(right, "right")
    if len(normalized_left) != len(normalized_right):
        raise ValueError("covariance inputs must have equal lengths")
    if not normalized_left:
        raise ValueError("population covariance requires at least one paired sample")
    return normalized_left, normalized_right


def validate_trapezoid_inputs(
    samples: Sequence[object], spacing: object
) -> tuple[tuple[float, ...], float]:
    normalized = _finite_vector(samples, "samples")
    if len(normalized) < 2:
        raise ValueError("trapezoidal integration requires at least two samples")
    if isinstance(spacing, bool) or not isinstance(spacing, (int, float)):
        raise ValueError("spacing must be a finite positive number")
    normalized_spacing = float(spacing)
    if not math.isfinite(normalized_spacing):
        raise ValueError("spacing must be finite")
    if normalized_spacing <= 0.0:
        raise ValueError("spacing must be positive")
    if normalized_spacing > MAX_ABS_INPUT:
        raise ValueError(f"spacing exceeds the absolute input limit {MAX_ABS_INPUT:g}")
    return normalized, normalized_spacing


def validate_matrix_vector_inputs(
    matrix: Sequence[object], vector: Sequence[object]
) -> tuple[tuple[float, ...], tuple[float, ...]]:
    normalized_matrix = _finite_vector(matrix, "matrix")
    normalized_vector = _finite_vector(vector, "vector")
    if not normalized_matrix:
        raise ValueError("matrix must contain at least one cell")
    if not normalized_vector:
        raise ValueError("matrix-vector input vector must be nonempty")
    if len(normalized_matrix) > MAX_MATRIX_CELLS:
        raise ValueError(
            f"matrix exceeds the {MAX_MATRIX_CELLS}-cell harness limit"
        )
    if len(normalized_matrix) % len(normalized_vector) != 0:
        raise ValueError(
            "matrix cell count must be divisible by the vector width"
        )
    return normalized_matrix, normalized_vector


def _validate_fixture_case(case: dict[str, Any]) -> None:
    case_id = case.get("id")
    if not isinstance(case_id, str) or not _CASE_ID.fullmatch(case_id):
        raise HarnessError(f"invalid fixture case id: {case_id!r}")
    kernel = case.get("kernel")
    if kernel not in {
        "dot_product",
        "mean",
        "population_covariance",
        "trapezoidal_integral",
        "matrix_vector_product",
    }:
        raise HarnessError(f"{case_id}: unsupported kernel {kernel!r}")
    result_kind = case.get("result")
    if result_kind not in {"value", "status"}:
        raise HarnessError(f"{case_id}: result must be 'value' or 'status'")

    if kernel in {"dot_product", "population_covariance"}:
        _finite_vector(case.get("left"), f"{case_id}.left")
        _finite_vector(case.get("right"), f"{case_id}.right")
    elif kernel == "mean":
        _finite_vector(case.get("values"), f"{case_id}.values")
    elif kernel == "matrix_vector_product":
        matrix = _finite_vector(case.get("matrix"), f"{case_id}.matrix")
        vector = _finite_vector(case.get("vector"), f"{case_id}.vector")
        row_index = case.get("output_index")
        if isinstance(row_index, bool) or not isinstance(row_index, int):
            raise HarnessError(f"{case_id}: output_index must be an integer")
        if result_kind == "value":
            try:
                validate_matrix_vector_inputs(matrix, vector)
            except ValueError as error:
                raise HarnessError(f"{case_id}: {error}") from error
            row_count = len(matrix) // len(vector)
            if not 0 <= row_index < row_count:
                raise HarnessError(
                    f"{case_id}: output_index must select an existing matrix row"
                )
    else:
        _finite_vector(case.get("samples"), f"{case_id}.samples")
        spacing = case.get("spacing")
        if isinstance(spacing, bool) or not isinstance(spacing, (int, float)):
            raise HarnessError(f"{case_id}: spacing must be numeric")
        if not math.isfinite(float(spacing)) or abs(float(spacing)) > MAX_ABS_INPUT:
            raise HarnessError(f"{case_id}: spacing must be finite and within bounds")

    expected = case.get("expected")
    if result_kind == "status":
        if isinstance(expected, bool) or not isinstance(expected, int):
            raise HarnessError(f"{case_id}: expected status must be an integer")
    elif (
        isinstance(expected, bool)
        or not isinstance(expected, (int, float))
        or not math.isfinite(float(expected))
        or (float(expected) == 0.0 and kernel != "matrix_vector_product")
    ):
        raise HarnessError(
            f"{case_id}: value fixtures require a finite expected value"
        )


def _oracle(case: dict[str, Any]) -> float | int:
    kernel = case["kernel"]
    if kernel == "dot_product":
        left = _finite_vector(case["left"], "left")
        right = _finite_vector(case["right"], "right")
        if len(left) != len(right):
            return 1
        return math.fsum(a * b for a, b in zip(left, right))
    if kernel == "population_covariance":
        left = _finite_vector(case["left"], "left")
        right = _finite_vector(case["right"], "right")
        if len(left) != len(right):
            return 1
        if not left:
            return 2
        left_mean = math.fsum(left) / len(left)
        right_mean = math.fsum(right) / len(right)
        return math.fsum(
            (x - left_mean) * (y - right_mean)
            for x, y in zip(left, right)
        ) / len(left)
    if kernel == "mean":
        values = _finite_vector(case["values"], "values")
        if not values:
            return 2
        return math.fsum(values) / len(values)
    if kernel == "matrix_vector_product":
        matrix = _finite_vector(case["matrix"], "matrix")
        vector = _finite_vector(case["vector"], "vector")
        row_index = case["output_index"]
        if (
            not matrix
            or not vector
            or len(matrix) > MAX_MATRIX_CELLS
            or len(matrix) % len(vector) != 0
        ):
            return 1
        row_count = len(matrix) // len(vector)
        if not 0 <= row_index < row_count:
            return 1
        row_start = row_index * len(vector)
        return math.fsum(
            matrix[row_start + column] * vector[column]
            for column in range(len(vector))
        )

    samples = _finite_vector(case["samples"], "samples")
    spacing = float(case["spacing"])
    if len(samples) < 2:
        return 2
    if spacing <= 0.0:
        return 3
    return math.fsum(
        ((samples[index] + samples[index + 1]) * spacing) / 2.0
        for index in range(len(samples) - 1)
    )


def _s3_number(value: object) -> str:
    return repr(float(value))


def _append_vector(lines: list[str], variable: str, values: Sequence[object]) -> None:
    normalized = _finite_vector(values, variable)
    lines.append(
        f"    mut {variable}: f64_vector = f64_vector_new({len(normalized)})"
    )
    for value in normalized:
        lines.append(
            f"    discard f64_vector_push(&mut {variable}, {_s3_number(value)})"
        )


def _case_setup_and_call(case: dict[str, Any]) -> tuple[list[str], str]:
    setup: list[str] = []
    kernel = case["kernel"]
    if kernel == "dot_product":
        _append_vector(setup, "left", case["left"])
        _append_vector(setup, "right", case["right"])
        call = "dot_product(&left, &right)"
    elif kernel == "population_covariance":
        _append_vector(setup, "left", case["left"])
        _append_vector(setup, "right", case["right"])
        call = "population_covariance(&left, &right)"
    elif kernel == "mean":
        _append_vector(setup, "values", case["values"])
        call = "mean(&values)"
    elif kernel == "matrix_vector_product":
        _append_vector(setup, "matrix", case["matrix"])
        _append_vector(setup, "vector", case["vector"])
        call = (
            "matrix_vector_component(&matrix, &vector, "
            f"{case['output_index']})"
        )
    else:
        _append_vector(setup, "samples", case["samples"])
        call = f"trapezoidal_integral(&samples, {_s3_number(case['spacing'])})"
    return setup, call


def _render_program(kernel_source: str, case: dict[str, Any]) -> str:
    setup, call = _case_setup_and_call(case)

    return_type = "i64" if case["result"] == "status" else "f64"
    field = "status" if case["result"] == "status" else "value"
    lines = [kernel_source.rstrip(), "", f"fn main() -> {return_type}:"]
    lines.extend(setup)
    lines.extend(
        [
            f"    mut result: ScientificResult = {call}",
            f"    return result.{field}",
            "",
        ]
    )
    return "\n".join(lines)


def _run_cli(
    compiler_root: Path, command: str, source_path: Path
) -> subprocess.CompletedProcess[str]:
    args = [
        sys.executable,
        "-m",
        "bootstrap.s3.cli",
        "-O",
        "0",
        command,
        str(source_path),
    ]
    if command == "run":
        args.extend(["--max-instructions", str(MAX_INSTRUCTIONS)])
    return subprocess.run(
        args,
        cwd=compiler_root,
        capture_output=True,
        text=True,
        timeout=45,
    )


def _numeric_error(actual: float, expected: float) -> tuple[float, float, float]:
    absolute_error = abs(actual - expected)
    tolerance = max(ABS_TOLERANCE, REL_TOLERANCE * abs(expected))
    relative_error = absolute_error / abs(expected) if expected != 0.0 else absolute_error
    return absolute_error, relative_error, tolerance


def _run_case(
    compiler_root: Path,
    kernel_source: str,
    case: dict[str, Any],
) -> dict[str, Any]:
    full_source = _render_program(kernel_source, case)
    source_sha = _sha256(full_source.encode("utf-8"))
    oracle_value = _oracle(case)
    fixture_expected = case["expected"]
    result: dict[str, Any] = {
        "id": case["id"],
        "kernel": case["kernel"],
        "result_kind": case["result"],
        "source_sha256": source_sha,
        "mode": "hosted-emulator",
        "expected": fixture_expected,
        "oracle_expected": oracle_value,
        "actual": None,
        "absolute_error": None,
        "relative_error": None,
        "tolerance": (
            "exact-integer"
            if case["result"] == "status"
            else {
                "absolute": ABS_TOLERANCE,
                "relative": REL_TOLERANCE,
            }
        ),
        "compile_exit_code": None,
        "execution_exit_code": None,
        "passed": False,
        "error": None,
    }

    if case["result"] == "status":
        oracle_matches = oracle_value == fixture_expected
    else:
        oracle_error, _, oracle_tolerance = _numeric_error(
            float(oracle_value), float(fixture_expected)
        )
        oracle_matches = oracle_error <= oracle_tolerance
    if not oracle_matches:
        result["error"] = "fixture expectation disagrees with the independent oracle"
        return result

    try:
        with tempfile.TemporaryDirectory(prefix="s3-science-case-") as directory:
            source_path = Path(directory) / f"{case['id']}.s3"
            with source_path.open("w", encoding="utf-8", newline="\n") as stream:
                stream.write(full_source)
            checked = _run_cli(compiler_root, "check", source_path)
            result["compile_exit_code"] = checked.returncode
            if checked.returncode != 0:
                result["error"] = (checked.stderr or checked.stdout).strip()
                return result
            executed = _run_cli(compiler_root, "run", source_path)
            result["execution_exit_code"] = executed.returncode
            if executed.returncode != 0:
                result["error"] = (executed.stderr or executed.stdout).strip()
                return result
            match = _RETURN_VALUE.search(executed.stdout)
            if match is None:
                result["error"] = (
                    "could not parse the hosted CLI return value: "
                    + executed.stdout.strip()
                )
                return result
            actual = float(match.group(1))
            result["actual"] = int(actual) if case["result"] == "status" else actual
            if case["result"] == "status":
                result["absolute_error"] = abs(actual - int(fixture_expected))
                result["relative_error"] = result["absolute_error"]
                result["passed"] = actual == int(fixture_expected)
            else:
                absolute_error, relative_error, tolerance = _numeric_error(
                    actual, float(fixture_expected)
                )
                result["absolute_error"] = absolute_error
                result["relative_error"] = relative_error
                result["tolerance"] = tolerance
                result["passed"] = absolute_error <= tolerance
            if not result["passed"]:
                result["error"] = (
                    f"actual {actual!r} did not satisfy expected "
                    f"{fixture_expected!r}"
                )
    except (OSError, subprocess.SubprocessError, ValueError) as error:
        result["error"] = f"{type(error).__name__}: {error}"
    return result


def _expect_rejection(name: str, action) -> dict[str, Any]:
    try:
        action()
    except ValueError as error:
        return {"id": name, "passed": True, "error": str(error)}
    return {"id": name, "passed": False, "error": "invalid input was accepted"}


def _input_validation_report() -> dict[str, Any]:
    checks = [
        {
            "id": "valid_dot_product",
            "passed": validate_dot_product_inputs([1.0, -2.0], [3.0, 4.0])
            == ((1.0, -2.0), (3.0, 4.0)),
            "error": None,
        },
        {
            "id": "valid_mean",
            "passed": validate_mean_input([1.0, 2.0]) == (1.0, 2.0),
            "error": None,
        },
        {
            "id": "valid_covariance",
            "passed": validate_covariance_inputs([1.0, 2.0], [2.0, 4.0])
            == ((1.0, 2.0), (2.0, 4.0)),
            "error": None,
        },
        {
            "id": "valid_trapezoid",
            "passed": validate_trapezoid_inputs([0.0, 1.0], 0.5)
            == ((0.0, 1.0), 0.5),
            "error": None,
        },
        {
            "id": "valid_matrix_vector",
            "passed": validate_matrix_vector_inputs(
                [1.0, 2.0, 3.0, 4.0], [2.0, 3.0]
            )
            == ((1.0, 2.0, 3.0, 4.0), (2.0, 3.0)),
            "error": None,
        },
        _expect_rejection(
            "dot_length_mismatch",
            lambda: validate_dot_product_inputs([1.0], [1.0, 2.0]),
        ),
        _expect_rejection(
            "covariance_length_mismatch",
            lambda: validate_covariance_inputs([1.0], [1.0, 2.0]),
        ),
        _expect_rejection(
            "empty_covariance",
            lambda: validate_covariance_inputs([], []),
        ),
        _expect_rejection("empty_mean", lambda: validate_mean_input([])),
        _expect_rejection(
            "too_few_trapezoid_samples",
            lambda: validate_trapezoid_inputs([1.0], 0.5),
        ),
        _expect_rejection(
            "empty_matrix",
            lambda: validate_matrix_vector_inputs([], [1.0]),
        ),
        _expect_rejection(
            "empty_matrix_vector_input",
            lambda: validate_matrix_vector_inputs([1.0], []),
        ),
        _expect_rejection(
            "nonrectangular_matrix",
            lambda: validate_matrix_vector_inputs([1.0, 2.0, 3.0], [1.0, 2.0]),
        ),
        _expect_rejection(
            "matrix_cell_limit",
            lambda: validate_matrix_vector_inputs([0.0] * (MAX_MATRIX_CELLS + 1), [1.0]),
        ),
        _expect_rejection(
            "nonpositive_spacing",
            lambda: validate_trapezoid_inputs([0.0, 1.0], 0.0),
        ),
        _expect_rejection("boolean_value", lambda: validate_mean_input([True])),
        _expect_rejection(
            "nonfinite_value",
            lambda: validate_mean_input([float("nan")]),
        ),
        _expect_rejection(
            "sample_limit",
            lambda: validate_mean_input([0.0] * (MAX_SAMPLES + 1)),
        ),
    ]
    return {
        "status": "PASS" if all(item["passed"] for item in checks) else "FAIL",
        "checks": checks,
    }


def _native_environment(compiler_root: Path) -> dict[str, Any]:
    try:
        doctor = subprocess.run(
            [sys.executable, "-m", "bootstrap.s3.cli", "doctor"],
            cwd=compiler_root,
            capture_output=True,
            text=True,
            timeout=20,
        )
    except (OSError, subprocess.SubprocessError) as error:
        return {
            "status": "NOT_PROBED",
            "reason": f"{type(error).__name__}: {error}",
        }
    output = doctor.stdout + doctor.stderr
    lines = [line.strip() for line in output.splitlines()]
    available = next((line for line in lines if line.startswith("available:")), None)
    reason = next((line for line in lines if line.startswith("reason:")), None)
    if doctor.returncode != 0:
        return {"status": "NOT_PROBED", "reason": output.strip()}
    if available == "available: no":
        return {
            "status": "ENVIRONMENT_BLOCKED",
            "reason": reason.removeprefix("reason:").strip()
            if reason
            else "native toolchain unavailable",
        }
    if available == "available: yes":
        return {
            "status": "AVAILABLE_NOT_RUN",
            "reason": "this report qualifies hosted mode only",
        }
    return {"status": "NOT_TESTED", "reason": "doctor did not report native status"}


def run_suite(
    compiler_root: Path | None = None,
    report_path: Path | None = None,
) -> dict[str, Any]:
    compiler_root = (compiler_root or current_s3_checkout()).resolve()
    if not (compiler_root / "bootstrap" / "s3" / "cli.py").is_file():
        raise HarnessError(f"S3 compiler sources were not found under {compiler_root}")
    head = _git(compiler_root, "rev-parse", "HEAD")
    status_before = _git(compiler_root, "status", "--porcelain=v1", "--untracked-files=all")

    kernel_bytes = KERNEL_SOURCE.read_bytes()
    fixture_bytes = FIXTURE_SOURCE.read_bytes()
    kernel_source = kernel_bytes.decode("utf-8")
    fixture_payload = json.loads(fixture_bytes)
    if fixture_payload.get("format_version") != 1:
        raise HarnessError("unsupported fixture format version")
    cases = fixture_payload.get("cases")
    if not isinstance(cases, list) or not cases:
        raise HarnessError("fixture file must contain a non-empty cases list")
    for case in cases:
        if not isinstance(case, dict):
            raise HarnessError("each fixture case must be a JSON object")
        _validate_fixture_case(case)

    results = [_run_case(compiler_root, kernel_source, case) for case in cases]
    head_after = _git(compiler_root, "rev-parse", "HEAD")
    status_after = _git(compiler_root, "status", "--porcelain=v1", "--untracked-files=all")
    working_tree_unchanged = head == head_after and status_before == status_after
    validation = _input_validation_report()
    failures = [
        {"id": result["id"], "error": result["error"]}
        for result in results
        if not result["passed"]
    ]
    failures.extend(
        {"id": item["id"], "error": item["error"]}
        for item in validation["checks"]
        if not item["passed"]
    )
    if not working_tree_unchanged:
        failures.append({"id": "compiler_checkout_stability", "error": "S3 checkout changed during the hosted run"})
    report: dict[str, Any] = {
        "schema_version": 1,
        "project": "S3-Science",
        "compiler": {
            "sha": head,
            "checkout_clean": not bool(status_before),
            "working_tree_unchanged": working_tree_unchanged,
        },
        "source_sha256": _sha256(kernel_bytes),
        "fixture_sha256": _sha256(fixture_bytes),
        "harness_sha256": _sha256(Path(__file__).read_bytes()),
        "mode": "hosted-emulator",
        "native_environment": _native_environment(compiler_root),
        "tolerance": {
            "absolute": ABS_TOLERANCE,
            "relative": REL_TOLERANCE,
            "comparison": "abs(error) <= max(absolute, relative * abs(expected))",
        },
        "input_validation": validation,
        "summary": {
            "status": "PASS" if not failures else "FAIL",
            "passed": sum(1 for result in results if result["passed"]),
            "failed": sum(1 for result in results if not result["passed"]),
            "total": len(results),
        },
        "results": results,
        "error": failures or None,
    }
    if report_path is not None:
        report_path = _ensure_external_report_path(compiler_root, report_path)
        report_path.parent.mkdir(parents=True, exist_ok=True)
        with report_path.open("w", encoding="utf-8", newline="\n") as stream:
            json.dump(report, stream, indent=2, sort_keys=True, allow_nan=False)
            stream.write("\n")
    return report


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run S3 scientific kernels against independent Python oracles"
    )
    parser.add_argument(
        "--report",
        type=Path,
        default=None,
        help="JSON report destination",
    )
    parser.add_argument(
        "--native-ssh-target",
        default=None,
        help="optionally qualify native ELF on a Linux x86-64 host reachable by SSH",
    )
    parser.add_argument(
        "--native-report",
        type=Path,
        default=None,
        help="optional native JSON report destination outside the S3 checkout",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    compiler_root = current_s3_checkout()
    report_path = args.report
    try:
        report = run_suite(compiler_root, report_path)
    except (HarnessError, OSError, subprocess.SubprocessError, ValueError) as error:
        print(f"error: {type(error).__name__}: {error}", file=sys.stderr)
        return 2
    print(json.dumps(report, indent=2, sort_keys=True, allow_nan=False))
    if report["summary"]["status"] != "PASS":
        return 1
    if args.native_ssh_target is None:
        return 0
    try:
        from .native import run_native_suite

        native_report = run_native_suite(
            compiler_root,
            args.native_ssh_target,
            args.native_report,
        )
    except (HarnessError, OSError, subprocess.SubprocessError, ValueError) as error:
        print(f"error: {type(error).__name__}: {error}", file=sys.stderr)
        return 2
    print(json.dumps({"native_qualification": native_report}, indent=2, sort_keys=True, allow_nan=False))
    return 0 if native_report["summary"]["status"] == "PASS" else 2


if __name__ == "__main__":
    raise SystemExit(main())
