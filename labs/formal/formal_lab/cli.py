"""Command-line entry point for the finite-domain formal lab."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Sequence

from labs._shared.compiler import compiler_root, current_compiler_sha

from .conformance import _load_public_api, evaluate_named, run_conformance
from .model import TRYTE_DOMAIN
from .properties import PROPERTY_BY_ID, evaluate_property, run_model_properties
from .report import build_report, serialize_report
from .solver import detect_solver, run_solver_proofs


def _parse_inputs(raw: str) -> tuple[int, ...]:
    try:
        return tuple(int(item.strip(), 10) for item in raw.split(","))
    except ValueError as error:
        raise argparse.ArgumentTypeError("inputs must be comma-separated decimal integers") from error


def _run(args: argparse.Namespace) -> int:
    model_results = run_model_properties()
    solver, solver_detection = detect_solver()
    solver_report = (
        run_solver_proofs(solver)
        if solver is not None
        else {"status": "SOLVER_UNAVAILABLE", "version": None, "proofs": [], "detection": solver_detection}
    )
    conformance_report = None if args.no_conformance else run_conformance()
    report = build_report(
        compiler_sha=current_compiler_sha(),
        model_properties=model_results,
        solver=solver_report,
        conformance=conformance_report,
    )
    serialized = serialize_report(report)
    if args.output:
        output = Path(args.output)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(serialized, encoding="utf-8", newline="\n")
        print(json.dumps({"report": str(output.resolve()), "report_sha256": report["report_sha256"], "summary": report["summary"]}, sort_keys=True))
    else:
        sys.stdout.write(serialized)
    has_failures = any(item["status"] != "PASS" for item in model_results)
    if conformance_report and conformance_report.get("status") != "PASS":
        has_failures = True
    return 1 if has_failures else 0


def _reproduce(args: argparse.Namespace) -> int:
    inputs = args.inputs
    if not inputs or any(value not in TRYTE_DOMAIN for value in inputs):
        print(json.dumps({"status": "INVALID_INPUT", "reason": "all replay inputs must be trytes in [-364, 364]"}))
        return 2
    if args.property.startswith("conformance."):
        api = _load_public_api(compiler_root())
        expected, actual = evaluate_named(api, args.property, inputs)
    else:
        spec = PROPERTY_BY_ID.get(args.property)
        if spec is None:
            print(json.dumps({"status": "UNKNOWN_PROPERTY", "property_id": args.property}))
            return 2
        outcome = evaluate_property(spec, inputs)
        if outcome is None:
            print(json.dumps({"status": "PRECONDITION_NOT_MET", "property_id": args.property, "inputs": inputs, "precondition": spec.precondition}))
            return 2
        passed, expected, actual = outcome
        if passed:
            expected, actual = {"kind": "property_holds", "expected": expected}, {"kind": "property_holds", "actual": actual}
        else:
            expected, actual = {"kind": "property_expected", "value": expected}, {"kind": "property_actual", "value": actual}
    passed = expected == actual
    print(json.dumps({"property_id": args.property, "inputs": inputs, "expected": expected, "actual": actual, "reproduces_divergence": not passed}, ensure_ascii=False, sort_keys=True))
    return 1 if not passed else 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="s3-formal", description="Independent tryte model and current S3 API conformance")
    commands = parser.add_subparsers(dest="command", required=True)

    run = commands.add_parser("run", help="run finite model properties, optional Z3 proofs, and current S3 API conformance")
    run.add_argument("--no-conformance", action="store_true", help="run only the independent mathematical model")
    run.add_argument("--output", type=Path, help="write a JSON report to the supplied path")
    run.set_defaults(handler=_run)

    replay = commands.add_parser("reproduce", help="re-run one property at explicit tryte inputs")
    replay.add_argument("--property", required=True)
    replay.add_argument("--inputs", required=True, type=_parse_inputs)
    replay.set_defaults(handler=_reproduce)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return args.handler(args)
