"""Read-only conformance checks against the current public S3 ternary API."""

from __future__ import annotations

import hashlib
import importlib
import itertools
import sys
from pathlib import Path
from typing import Any, Callable

from labs._shared.compiler import compiler_root, current_compiler_sha

from . import MODEL_VERSION
from .counterexample import counterexample_record, minimize_inputs
from . import model

CONFORMANCE_PROPERTY_IDS = (
    "conformance.domain_constants",
    "conformance.decimal_to_trits",
    "conformance.trits_to_decimal",
    "conformance.invert",
    "conformance.validate_tryte",
    "conformance.compare",
    "conformance.add",
    "conformance.tritwise_min",
    "conformance.tritwise_max",
    "conformance.invalid_preconditions",
)


def _load_public_api(root: Path) -> Any:
    root_text = str(root)
    if root_text in sys.path:
        sys.path.remove(root_text)
    sys.path.insert(0, root_text)
    # Importing the compiler must not create __pycache__ under its checkout.
    previous_bytecode_setting = sys.dont_write_bytecode
    try:
        sys.dont_write_bytecode = True
        return importlib.import_module("bootstrap.s3.ternary")
    finally:
        sys.dont_write_bytecode = previous_bytecode_setting


def _observe(function: Callable[..., Any], *args: Any) -> dict[str, Any]:
    try:
        return {"kind": "value", "value": function(*args)}
    except Exception as error:  # a typed semantic outcome, not a crash in the harness
        return {"kind": "exception", "type": type(error).__name__}


def _api_callable(api: Any, property_id: str) -> Callable[..., Any]:
    width = api.TernaryWidth.TRYTE
    operations: dict[str, Callable[..., Any]] = {
        "conformance.decimal_to_trits": api.decimal_to_trits,
        "conformance.trits_to_decimal": api.trits_to_decimal,
        "conformance.invert": lambda value: api.invert(value, width),
        "conformance.compare": lambda left, right: api.compare(left, right, width),
        "conformance.tritwise_min": lambda left, right: api.tritwise_min(left, right, width),
        "conformance.tritwise_max": lambda left, right: api.tritwise_max(left, right, width),
        "conformance.add": lambda left, right: api.add(left, right, width),
        "conformance.validate_tryte": api.validate_tryte,
    }
    try:
        return operations[property_id]
    except KeyError as error:
        raise ValueError(f"unknown conformance property: {property_id}") from error


def evaluate_named(api: Any, property_id: str, inputs: tuple[int, ...]) -> tuple[Any, Any]:
    """Return (expected, actual) observations for deterministic reproduction."""

    function = _api_callable(api, property_id)
    if property_id == "conformance.decimal_to_trits":
        expected = {"kind": "value", "value": model.digits_of(inputs[0])}
    elif property_id == "conformance.trits_to_decimal":
        expected = {"kind": "value", "value": inputs[0]}
    elif property_id == "conformance.invert":
        expected = {"kind": "value", "value": model.invert(inputs[0])}
    elif property_id == "conformance.compare":
        expected = {"kind": "value", "value": model.compare(inputs[0], inputs[1])}
    elif property_id == "conformance.tritwise_min":
        expected = {"kind": "value", "value": model.tritwise_min(inputs[0], inputs[1])}
    elif property_id == "conformance.tritwise_max":
        expected = {"kind": "value", "value": model.tritwise_max(inputs[0], inputs[1])}
    elif property_id == "conformance.add":
        result = model.checked_add(inputs[0], inputs[1])
        expected = {"kind": "value", "value": result} if result is not None else {"kind": "exception", "type": "TernaryRangeError"}
    elif property_id == "conformance.validate_tryte":
        expected = {"kind": "value", "value": inputs[0]}
    else:
        raise ValueError(f"unsupported replay property: {property_id}")
    if property_id == "conformance.trits_to_decimal":
        actual = _observe(function, model.digits_of(inputs[0]))
    else:
        actual = _observe(function, *inputs)
    return expected, actual


def _check_api_property(
    api: Any,
    property_id: str,
    inputs: tuple[int, ...],
) -> tuple[bool, Any, Any]:
    expected, actual = evaluate_named(api, property_id, inputs)
    return expected == actual, expected, actual


def _check_invalid_inputs(api: Any, compiler_revision: str) -> dict[str, Any]:
    invalid_calls: tuple[tuple[str, Callable[[], Any]], ...] = (
        ("validate_trit_out_of_range", lambda: api.validate_trit(2)),
        ("validate_trit_bool", lambda: api.validate_trit(True)),
        ("validate_tryte_out_of_range", lambda: api.validate_tryte(365)),
        ("validate_tryte_bool", lambda: api.validate_tryte(False)),
        ("decimal_to_trits_below_min", lambda: api.decimal_to_trits(-365)),
        ("decimal_to_trits_above_max", lambda: api.decimal_to_trits(365)),
        ("trits_to_decimal_wrong_width", lambda: api.trits_to_decimal((0,) * 5)),
        ("trits_to_decimal_invalid_digit", lambda: api.trits_to_decimal((2, 0, 0, 0, 0, 0))),
        ("trits_to_decimal_bool_digit", lambda: api.trits_to_decimal((True, 0, 0, 0, 0, 0))),
        ("invert_invalid_tryte", lambda: api.invert(365, api.TernaryWidth.TRYTE)),
        ("add_invalid_operand", lambda: api.add(-365, 0, api.TernaryWidth.TRYTE)),
        ("compare_invalid_operand", lambda: api.compare(0, 365, api.TernaryWidth.TRYTE)),
        ("tritwise_min_invalid_operand", lambda: api.tritwise_min(0, 365, api.TernaryWidth.TRYTE)),
        ("tritwise_max_invalid_operand", lambda: api.tritwise_max(-365, 0, api.TernaryWidth.TRYTE)),
        ("add_tryte_overflow", lambda: api.add(364, 1, api.TernaryWidth.TRYTE)),
    )
    cases: list[dict[str, Any]] = []
    for name, call in invalid_calls:
        observed = _observe(call)
        passed = observed == {"kind": "exception", "type": "TernaryRangeError"}
        cases.append({"case_id": name, "status": "PASS" if passed else "COUNTEREXAMPLE_FOUND", "expected": {"kind": "exception", "type": "TernaryRangeError"}, "actual": observed})
    failed_case = next((case for case in cases if case["status"] != "PASS"), None)
    counterexample = None
    if failed_case is not None:
        counterexample = counterexample_record(
            property_id="conformance.invalid_preconditions",
            inputs=(),
            expected=failed_case["expected"],
            actual=failed_case["actual"],
            minimized_inputs=(),
            model_version=MODEL_VERSION,
            compiler_sha=compiler_revision,
            reproducer="python -m formal_lab run",
            classification="REFERENCE_PRECONDITION_MISMATCH_REQUIRES_REVIEW",
            minimization="NOT_APPLICABLE_FIXED_PRECONDITION_CASE",
        )
        counterexample["case_id"] = failed_case["case_id"]
    return {
        "property_id": "conformance.invalid_preconditions",
        "status": "PASS" if all(case["status"] == "PASS" for case in cases) else "COUNTEREXAMPLE_FOUND",
        "domain_size": len(cases),
        "checked_cases": len(cases),
        "precondition_excluded_cases": 0,
        "cases": cases,
        "counterexample": counterexample,
    }


def run_conformance() -> dict[str, Any]:
    root = compiler_root()
    ternary_file = root / "bootstrap" / "s3" / "ternary.py"
    if not ternary_file.is_file():
        return {"status": "COMPILER_UNAVAILABLE", "reference_scope": "current-s3-checkout", "reason": "bootstrap/s3/ternary.py was not found", "properties": []}
    revision_before = current_compiler_sha()
    file_hash = hashlib.sha256(ternary_file.read_bytes()).hexdigest()
    api = _load_public_api(root)
    width = api.TernaryWidth.TRYTE
    constant_checks = {
        "TRIT_MIN": (api.TRIT_MIN, -1),
        "TRIT_MAX": (api.TRIT_MAX, 1),
        "TRYTE_TRITS": (api.TRYTE_TRITS, 6),
        "TRYTE_MIN": (api.TRYTE_MIN, -364),
        "TRYTE_MAX": (api.TRYTE_MAX, 364),
        "width_minimum": (width.minimum, -364),
        "width_maximum": (width.maximum, 364),
    }
    failed_constants = {name: {"expected": expected, "actual": actual} for name, (actual, expected) in constant_checks.items() if actual != expected}
    properties: list[dict[str, Any]] = []
    properties.append({
        "property_id": "conformance.domain_constants",
        "status": "PASS" if not failed_constants else "COUNTEREXAMPLE_FOUND",
        "domain_size": len(constant_checks),
        "checked_cases": len(constant_checks),
        "precondition_excluded_cases": 0,
        "cases": [{"name": name, "expected": expected, "actual": actual} for name, (actual, expected) in constant_checks.items()],
        "counterexample": counterexample_record(
            property_id="conformance.domain_constants",
            inputs=(),
            expected={name: values["expected"] for name, values in failed_constants.items()},
            actual={name: values["actual"] for name, values in failed_constants.items()},
            minimized_inputs=(),
            model_version=MODEL_VERSION,
            compiler_sha=revision_before,
            reproducer="python -m formal_lab run",
            classification="REFERENCE_CONSTANT_MISMATCH_REQUIRES_REVIEW",
            minimization="NOT_APPLICABLE_CONTRACT_CONSTANTS",
        ) if failed_constants else None,
    })

    property_shapes = (
        ("conformance.decimal_to_trits", 1, len(model.TRYTE_DOMAIN)),
        ("conformance.trits_to_decimal", 1, len(model.TRYTE_DOMAIN)),
        ("conformance.invert", 1, len(model.TRYTE_DOMAIN)),
        ("conformance.validate_tryte", 1, len(model.TRYTE_DOMAIN)),
        ("conformance.compare", 2, len(model.TRYTE_DOMAIN) ** 2),
        ("conformance.add", 2, len(model.TRYTE_DOMAIN) ** 2),
        ("conformance.tritwise_min", 2, len(model.TRYTE_DOMAIN) ** 2),
        ("conformance.tritwise_max", 2, len(model.TRYTE_DOMAIN) ** 2),
    )
    for property_id, arity, domain_size in property_shapes:
        function = _api_callable(api, property_id)
        checked = 0
        counterexample = None
        overflow_cases = 0
        valid_result_cases = 0
        if arity == 1:
            cases = ((value,) for value in model.TRYTE_DOMAIN)
        else:
            cases = itertools.product(model.TRYTE_DOMAIN, repeat=2)
        for input_tuple in cases:
            inputs = tuple(input_tuple)
            if property_id == "conformance.trits_to_decimal":
                argument = model.digits_of(inputs[0])
                expected = {"kind": "value", "value": inputs[0]}
                actual = _observe(function, argument)
            elif property_id == "conformance.add":
                exact = inputs[0] + inputs[1]
                if model.TRYTE_MIN <= exact <= model.TRYTE_MAX:
                    expected = {"kind": "value", "value": exact}
                    valid_result_cases += 1
                else:
                    expected = {"kind": "exception", "type": "TernaryRangeError"}
                    overflow_cases += 1
                actual = _observe(function, *inputs)
            elif property_id == "conformance.decimal_to_trits":
                expected = {"kind": "value", "value": model.digits_of(inputs[0])}
                actual = _observe(function, *inputs)
            elif property_id == "conformance.invert":
                expected = {"kind": "value", "value": model.invert(inputs[0])}
                actual = _observe(function, *inputs)
            elif property_id == "conformance.compare":
                expected = {"kind": "value", "value": model.compare(*inputs)}
                actual = _observe(function, *inputs)
            elif property_id == "conformance.tritwise_min":
                expected = {"kind": "value", "value": model.tritwise_min(*inputs)}
                actual = _observe(function, *inputs)
            elif property_id == "conformance.tritwise_max":
                expected = {"kind": "value", "value": model.tritwise_max(*inputs)}
                actual = _observe(function, *inputs)
            elif property_id == "conformance.validate_tryte":
                expected = {"kind": "value", "value": inputs[0]}
                actual = _observe(function, *inputs)
            else:
                raise AssertionError(f"unhandled conformance property {property_id}")
            checked += 1
            if expected != actual:
                def still_differs(candidate: tuple[int, ...]) -> bool:
                    if property_id == "conformance.trits_to_decimal":
                        reduced_expected = {"kind": "value", "value": candidate[0]}
                        reduced_actual = _observe(function, model.digits_of(candidate[0]))
                        return reduced_expected != reduced_actual
                    reduced_expected, reduced_actual = evaluate_named(api, property_id, candidate)
                    return reduced_expected != reduced_actual

                minimized = minimize_inputs(inputs, still_differs)
                if property_id == "conformance.trits_to_decimal":
                    minimized_expected = {"kind": "value", "value": minimized[0]}
                    minimized_actual = _observe(function, model.digits_of(minimized[0]))
                else:
                    minimized_expected, minimized_actual = evaluate_named(api, property_id, minimized)
                reproducer = f"python -m formal_lab reproduce --property {property_id} --inputs {','.join(map(str, minimized))}"
                counterexample = counterexample_record(
                    property_id=property_id,
                    inputs=inputs,
                    expected=expected,
                    actual=actual,
                    minimized_inputs=minimized,
                    model_version=MODEL_VERSION,
                    compiler_sha=revision_before,
                    reproducer=reproducer,
                    classification="API_SEMANTIC_DIVERGENCE_REQUIRES_SPEC_REVIEW",
                )
                counterexample["minimized_expected"] = minimized_expected
                counterexample["minimized_actual"] = minimized_actual
                break
        properties.append({
            "property_id": property_id,
            "status": "COUNTEREXAMPLE_FOUND" if counterexample else "PASS",
            "domain_size": domain_size,
            "checked_cases": checked,
            "precondition_excluded_cases": 0,
            "overflow_cases": overflow_cases if property_id == "conformance.add" else None,
            "defined_result_cases": valid_result_cases if property_id == "conformance.add" else None,
            "counterexample": counterexample,
        })

    properties.append(_check_invalid_inputs(api, revision_before))
    revision_after = current_compiler_sha()
    source_hash_after = hashlib.sha256(ternary_file.read_bytes()).hexdigest()
    unchanged = revision_before == revision_after and file_hash == source_hash_after
    failed_properties = [item["property_id"] for item in properties if item["status"] != "PASS"]
    status = "PASS" if unchanged and not failed_properties else "COUNTEREXAMPLE_FOUND"
    return {
        "status": status,
        "reference_scope": "current-s3-checkout",
        "compiler_sha": revision_before,
        "source_file": "bootstrap/s3/ternary.py",
        "source_sha256": file_hash,
        "read_only_validation": "PASS" if unchanged else "FAIL",
        "failed_properties": failed_properties,
        "properties": properties,
    }
