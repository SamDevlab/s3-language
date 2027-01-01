from __future__ import annotations

import gzip
import hashlib
import json
import os
from pathlib import Path
import re
import shlex
import shutil
import subprocess
import sys
from typing import Any

from .harness import (
    ABS_TOLERANCE,
    FIXTURE_SOURCE,
    KERNEL_SOURCE,
    PROJECT_ROOT,
    REL_TOLERANCE,
    HarnessError,
    _ensure_external_report_path,
    _git,
    _case_setup_and_call,
    _numeric_error,
    _oracle,
    _render_program,
    _sha256,
    _validate_fixture_case,
)


LAB_CONTRACT = PROJECT_ROOT / "contracts" / "s3-science-lab-contract.v1.json"
LAB_CONTRACT_SHA256 = (
    "50e6e4ae041507d1905bb9eb7f1b3613d6bbaef550d4b361999855d68d07b7e6"
)
MIN_TMPFS_BYTES = 512 * 1024 * 1024
_TARGET = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.@:-]*$")
_REMOTE_ROOT = re.compile(r"^/tmp/s3-science-v2\.[A-Za-z0-9]+$")


class NativeQualificationError(RuntimeError):
    """The optional native qualification could not produce trustworthy evidence."""


_REMOTE_PROBE = r'''import json, os, platform, shutil, subprocess, sys
mount = None
try:
    for line in open("/proc/self/mountinfo", encoding="utf-8"):
        left, right = line.rstrip().split(" - ", 1)
        fields = left.split()
        point = fields[4].replace("\\040", " ")
        if "/tmp" == point or "/tmp".startswith(point.rstrip("/") + "/"):
            candidate = (len(point), {"mountpoint": point, "filesystem": right.split()[0]})
            if mount is None or candidate[0] > mount[0]: mount = candidate
except (OSError, ValueError, IndexError):
    pass
tools = {name: shutil.which(name) for name in ("gcc", "cc", "as", "ld", "readelf", "python3", "tar")}
available = os.statvfs("/tmp").f_bavail * os.statvfs("/tmp").f_frsize
memory = None
try:
    for line in open("/proc/meminfo", encoding="ascii"):
        if line.startswith("MemAvailable:"):
            memory = int(line.split()[1]) * 1024
            break
except (OSError, ValueError, IndexError):
    pass
gcc_version = None
if tools["gcc"]:
    p = subprocess.run([tools["gcc"], "--version"], capture_output=True, text=True, timeout=10)
    gcc_version = (p.stdout or p.stderr).splitlines()[0] if (p.stdout or p.stderr) else None
print(json.dumps({"system": platform.system(), "machine": platform.machine(),
    "kernel": platform.release(), "python": platform.python_version(),
    "tools": tools, "gcc_version": gcc_version, "tmp_mount": mount[1] if mount else None,
    "tmp_available_bytes": available, "memory_available_bytes": memory}, sort_keys=True))
'''


_REMOTE_DRIVER = r'''import hashlib, json, os, pathlib, platform, re, subprocess, sys, tempfile
PAYLOAD = json.loads(__PAYLOAD__)
compiler = pathlib.Path(PAYLOAD["compiler_root"])
temp_root = pathlib.Path(PAYLOAD["temp_root"])
results = []
env = dict(os.environ)
env["TMPDIR"] = str(temp_root)
env["PYTHONDONTWRITEBYTECODE"] = "1"
doctor = subprocess.run([sys.executable, "-m", "bootstrap.s3.cli", "doctor"],
    cwd=compiler, env=env, capture_output=True, text=True, timeout=30)
doctor_text = (doctor.stdout + doctor.stderr).strip()
available = next((line.strip() for line in doctor_text.splitlines()
    if line.strip().startswith("available:")), None)
if doctor.returncode != 0 or available not in ("available: yes", "available: no"):
    print(json.dumps({"status": "FAIL", "reason": "current compiler doctor failed or omitted native status",
        "doctor_exit_code": doctor.returncode, "doctor_output": doctor_text, "results": []}, sort_keys=True))
    raise SystemExit(0)
if available == "available: no":
    print(json.dumps({"status": "BACKEND_UNSUPPORTED", "reason": "host prerequisites passed, but current compiler doctor reports native support unavailable",
        "doctor_exit_code": doctor.returncode, "doctor_output": doctor_text, "results": [],
        "summary": {"status": "BACKEND_UNSUPPORTED", "passed": 0, "failed": 0,
            "unsupported": len(PAYLOAD["programs"]), "total": len(PAYLOAD["programs"])}}, sort_keys=True))
    raise SystemExit(0)

number = re.compile(r"^program returned:\s*(-?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?)\s*$", re.MULTILINE)
output_probe = {"status": "NOT_RUN", "check_exit_code": None, "build_exit_code": None,
    "execution_exit_code": None, "diagnostic": None, "actual": None}
with tempfile.TemporaryDirectory(prefix="f64-output-probe-", dir=temp_root) as probe_dir:
    probe_dir = pathlib.Path(probe_dir)
    probe_source = probe_dir / "probe.s3"
    probe_binary = probe_dir / "probe"
    probe_source.write_text(PAYLOAD["f64_output_probe"], encoding="utf-8", newline="\n")
    checked = subprocess.run([sys.executable, "-B", "-m", "bootstrap.s3.cli", "-O", "0", "check", str(probe_source)],
        cwd=compiler, env=env, capture_output=True, text=True, timeout=60)
    output_probe["check_exit_code"] = checked.returncode
    if checked.returncode != 0:
        output_probe["status"] = "S3_SOURCE_REJECTED"
        output_probe["diagnostic"] = (checked.stderr or checked.stdout).strip()
    else:
        built = subprocess.run([sys.executable, "-B", "-m", "bootstrap.s3.cli", "-O", "0", "-o", str(probe_binary),
            "--native-policy", "baseline", "build", str(probe_source)], cwd=compiler, env=env,
            capture_output=True, text=True, timeout=90)
        output_probe["build_exit_code"] = built.returncode
        if built.returncode != 0:
            output_probe["diagnostic"] = (built.stderr or built.stdout).strip()
            diagnostic = output_probe["diagnostic"].lower()
            if "cannot return f64" in diagnostic and "decimal float output" in diagnostic:
                output_probe["status"] = "STANDALONE_OUTPUT_LIMITATION"
            elif any(token in diagnostic for token in ("unsupported native", "native backend does not support", "cannot lower", "no native lowering")):
                output_probe["status"] = "BACKEND_UNSUPPORTED"
            else:
                output_probe["status"] = "NATIVE_BUILD_FAILED"
        elif probe_binary.is_file():
            executed = subprocess.run([str(probe_binary)], cwd=probe_dir, env=env,
                capture_output=True, text=True, timeout=30)
            output_probe["execution_exit_code"] = executed.returncode
            match = number.search(executed.stdout)
            if executed.returncode == 0 and match is not None:
                output_probe["status"] = "DIRECT_F64_OUTPUT_AVAILABLE"
                output_probe["actual"] = float(match.group(1))
            else:
                output_probe["status"] = "DIRECT_F64_OUTPUT_UNAVAILABLE"
                output_probe["diagnostic"] = (executed.stderr or executed.stdout).strip()
        else:
            output_probe["status"] = "NATIVE_BUILD_FAILED"
            output_probe["diagnostic"] = "build succeeded without creating an executable"

for item in PAYLOAD["programs"]:
    case = item["case"]
    result = {"id": case["id"], "kernel": case["kernel"], "result_kind": case["result"],
        "source_sha256": hashlib.sha256(item["source"].encode("utf-8")).hexdigest(),
        "native_probe_source_sha256": hashlib.sha256(item["native_source"].encode("utf-8")).hexdigest(),
        "expected": case["expected"], "oracle_expected": item["oracle_expected"],
        "compile_exit_code": None, "build_exit_code": None, "execution_exit_code": None,
        "elf_machine": None, "elf_type": None, "binary_bytes": None, "binary_sha256": None,
        "actual": None, "absolute_error": None, "relative_error": None, "passed": False,
        "classification": "NOT_RUN", "error": None}
    result["evidence_kind"] = "native-raw-integer-status" if case["result"] == "status" else "native-in-S3-tolerance-assertion"
    result["capability_status"] = "SUPPORTED_RAW_INTEGER" if case["result"] == "status" else "SUPPORTED_WITH_SELF_CHECK"
    with tempfile.TemporaryDirectory(prefix="case-", dir=temp_root) as case_dir:
        case_dir = pathlib.Path(case_dir)
        source = case_dir / (case["id"] + ".s3")
        executable = case_dir / "program"
        source.write_text(item["native_source"], encoding="utf-8", newline="\n")
        checked = subprocess.run([sys.executable, "-m", "bootstrap.s3.cli", "-O", "0", "check", str(source)],
            cwd=compiler, env=env, capture_output=True, text=True, timeout=60)
        result["compile_exit_code"] = checked.returncode
        if checked.returncode != 0:
            diagnostic = (checked.stderr or checked.stdout).strip()
            unsupported_markers = ("unsupported", "not supported", "not implemented", "no native lowering")
            if case["result"] == "value" and any(marker in diagnostic.lower() for marker in unsupported_markers):
                result["classification"] = "NATIVE_CAPABILITY_UNSUPPORTED"
                result["capability_status"] = "UNSUPPORTED_BY_PIN"
            else:
                result["classification"] = "S3_COMPILE_FAILED"
            result["error"] = diagnostic
            results.append(result)
            continue
        built = subprocess.run([sys.executable, "-m", "bootstrap.s3.cli", "-O", "0", "-o", str(executable),
            "--native-policy", "baseline", "build", str(source)], cwd=compiler, env=env,
            capture_output=True, text=True, timeout=90)
        result["build_exit_code"] = built.returncode
        if built.returncode != 0:
            diagnostic = (built.stderr or built.stdout).strip()
            lowered = diagnostic.lower()
            unsupported_markers = ("unsupported native", "native backend does not support", "not supported by the native backend", "cannot lower", "no native lowering")
            if case["result"] == "value" and "cannot return f64" in lowered:
                result["classification"] = "NATIVE_CAPABILITY_UNSUPPORTED"
                result["capability_status"] = "UNSUPPORTED_BY_PIN"
            elif any(marker in lowered for marker in unsupported_markers):
                result["classification"] = "NATIVE_CAPABILITY_UNSUPPORTED"
                result["capability_status"] = "UNSUPPORTED_BY_PIN"
            else:
                result["classification"] = "NATIVE_BUILD_FAILED"
            result["error"] = diagnostic
            results.append(result)
            continue
        if not executable.is_file():
            result["error"] = "native build succeeded but did not create the requested executable"
            results.append(result)
            continue
        result["binary_bytes"] = executable.stat().st_size
        result["binary_sha256"] = hashlib.sha256(executable.read_bytes()).hexdigest()
        header = subprocess.run(["readelf", "-h", str(executable)], capture_output=True, text=True, timeout=15)
        result["readelf_exit_code"] = header.returncode
        if header.returncode != 0:
            result["classification"] = "ELF_INSPECTION_FAILED"
            result["error"] = (header.stderr or header.stdout).strip() or "readelf rejected native output"
            results.append(result)
            continue
        for line in header.stdout.splitlines():
            if line.strip().startswith("Type:"):
                result["elf_type"] = line.split(":", 1)[1].strip()
            if line.strip().startswith("Machine:"):
                result["elf_machine"] = line.split(":", 1)[1].strip()
        machine_tokens = " ".join(re.findall(r"[a-z0-9]+", (result["elf_machine"] or "").casefold()))
        if machine_tokens not in {"x86 64", "amd64", "advanced micro devices x86 64", "elf64 x86 64"}:
            result["classification"] = "INVALID_ELF"
            result["error"] = "native output is not an ELF x86-64 executable"
            results.append(result)
            continue
        executed = subprocess.run([str(executable)], cwd=case_dir, env=env,
            capture_output=True, text=True, timeout=30)
        result["execution_exit_code"] = executed.returncode
        result["raw_native_output"] = executed.stdout.strip()
        if executed.returncode != 0:
            result["classification"] = "EXECUTION_FAILED"
            result["error"] = (executed.stderr or executed.stdout).strip() or "native executable returned non-zero"
            results.append(result)
            continue
        match = number.search(executed.stdout)
        if match is None:
            result["classification"] = "OUTPUT_UNPARSEABLE"
            result["error"] = "could not parse native program return value: " + executed.stdout.strip()
            results.append(result)
            continue
        actual = float(match.group(1))
        if case["result"] == "status":
            result["actual"] = int(actual)
            result["absolute_error"] = abs(actual - int(case["expected"]))
            result["relative_error"] = result["absolute_error"]
            result["passed"] = actual == int(case["expected"])
        else:
            result["actual"] = None
            result["native_range_check_code"] = int(actual)
            result["actual_transport"] = "native S3 range assertion; standalone runtime cannot serialize f64"
            result["tolerance"] = {"absolute": 1e-12, "relative": 1e-12}
            result["passed"] = actual == 0
        if not result["passed"]:
            result["classification"] = "CORRECTNESS_FAILED"
            result["error"] = "native result did not satisfy the fixture expectation"
        else:
            result["classification"] = "PASS"
        results.append(result)
failed = [x for x in results if not x["passed"]]
capability_unsupported = [x for x in results if x.get("classification") == "NATIVE_CAPABILITY_UNSUPPORTED"]
hard_failures = [x for x in failed if x not in capability_unsupported]
status = "FAIL" if hard_failures else ("PARTIAL_UNSUPPORTED" if capability_unsupported else "PASS")
print(json.dumps({"status": status, "doctor_exit_code": doctor.returncode,
    "doctor_output": doctor_text, "results": results,
    "output_probe": output_probe,
    "summary": {"status": status, "passed": sum(bool(x["passed"]) for x in results),
        "failed": len(hard_failures), "unsupported": len(capability_unsupported),
        "total": len(results)}}, sort_keys=True, allow_nan=False))
'''


def _ssh(target: str, command: str, *, input_bytes: bytes | None = None, timeout: int = 30) -> subprocess.CompletedProcess[bytes]:
    ssh = shutil.which("ssh")
    if ssh is None:
        raise NativeQualificationError("ssh executable is unavailable on the harness host")
    try:
        completed = subprocess.run(
            [ssh, "-T", target, command],
            input=input_bytes,
            capture_output=True,
            timeout=timeout,
            check=False,
        )
    except (OSError, subprocess.SubprocessError) as error:
        raise NativeQualificationError(f"SSH command failed: {type(error).__name__}: {error}") from error
    if completed.returncode != 0:
        stderr = completed.stderr.decode("utf-8", errors="replace").strip()
        stdout = completed.stdout.decode("utf-8", errors="replace").strip()
        raise NativeQualificationError(
            f"SSH command exited {completed.returncode}: {stderr or stdout or 'no diagnostic'}"
        )
    return completed


def _classify_environment(probe: dict[str, Any]) -> str | None:
    if probe.get("system") != "Linux":
        return "native qualification requires Linux"
    if str(probe.get("machine", "")).lower() not in {"x86_64", "amd64"}:
        return f"native target requires x86_64, detected {probe.get('machine')!r}"
    tools = probe.get("tools")
    required = ("gcc", "cc", "as", "ld", "readelf", "python3", "tar")
    if not isinstance(tools, dict) or any(not tools.get(tool) for tool in required):
        missing = [tool for tool in required if not isinstance(tools, dict) or not tools.get(tool)]
        return "Linux native toolchain/environment missing: " + ", ".join(missing)
    mount = probe.get("tmp_mount")
    if not isinstance(mount, dict) or mount.get("filesystem") != "tmpfs":
        return "temporary artifacts are restricted to /tmp on tmpfs; detected mount is not tmpfs"
    if int(probe.get("tmp_available_bytes") or 0) < MIN_TMPFS_BYTES:
        return "/tmp tmpfs has less than 512 MiB available for the current compiler and executables"
    return None


def _classify_doctor_output(returncode: int, output: str) -> str:
    if returncode != 0:
        return "DOCTOR_FAILED"
    available = next(
        (line.strip() for line in output.splitlines() if line.strip().startswith("available:")),
        None,
    )
    if available == "available: yes":
        return "SUPPORTED"
    if available == "available: no":
        return "BACKEND_UNSUPPORTED"
    return "DOCTOR_FAILED"


def _is_x86_64_elf_machine(machine: str | None) -> bool:
    tokens = " ".join(re.findall(r"[a-z0-9]+", (machine or "").casefold()))
    return tokens in {
        "x86 64",
        "amd64",
        "advanced micro devices x86 64",
        "elf64 x86 64",
    }


def _classify_build_output(returncode: int, output: str) -> str:
    """Separate known runtime output limits, backend gaps, and build failures."""
    if returncode == 0:
        return "SUPPORTED"
    diagnostic = output.lower()
    if "cannot return f64" in diagnostic and "decimal float output" in diagnostic:
        return "STANDALONE_OUTPUT_LIMITATION"
    if any(
        marker in diagnostic
        for marker in (
            "unsupported native",
            "native backend does not support",
            "not supported by the native backend",
            "cannot lower",
            "no native lowering",
        )
    ):
        return "NATIVE_CAPABILITY_UNSUPPORTED"
    return "NATIVE_BUILD_FAILED"


def _render_native_program(
    kernel_source: str, case: dict[str, Any], canonical_source: str
) -> str:
    if case["result"] == "status":
        return canonical_source
    # The source commit's standalone runtime could not print an f64 return
    # value. Preserve that probe shape until native f64 output is requalified.
    # Assert the fixture interval inside S3 and return an integer pass/fail code.
    tolerance = max(ABS_TOLERANCE, REL_TOLERANCE * abs(float(case["expected"])))
    lower = float(case["expected"]) - tolerance
    upper = float(case["expected"]) + tolerance
    lines = [
        kernel_source.rstrip(),
        "",
        "fn main() -> i64:",
    ]
    setup, call = _case_setup_and_call(case)
    lines.extend(setup)
    lines.extend(
        [
            f"    mut result: ScientificResult = {call}",
            f"    mut lower: f64 = {repr(lower)}",
            f"    mut upper: f64 = {repr(upper)}",
            "    match result.value < lower:",
            "        -1:",
            "            return 1",
            "        0:",
            "            match result.value > upper:",
            "                -1:",
            "                    return 1",
            "                0:",
            "                    return 0",
            "                1:",
            "                    return 1",
            "        1:",
            "            return 1",
            "",
        ]
    )
    return "\n".join(lines)


def _decode_json_output(output: bytes, label: str) -> dict[str, Any]:
    try:
        value = json.loads(output.decode("utf-8"))
    except (UnicodeError, json.JSONDecodeError) as error:
        raise NativeQualificationError(f"{label} did not return valid JSON: {error}") from error
    if not isinstance(value, dict):
        raise NativeQualificationError(f"{label} returned a non-object JSON value")
    return value


def _write_report(path: Path, report: dict[str, Any]) -> None:
    path = path.resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as stream:
        json.dump(report, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")


def run_native_suite(
    compiler_root: Path,
    target: str,
    report_path: Path | None = None,
) -> dict[str, Any]:
    """Build and execute each fixture natively on an SSH Linux host.

    The current committed S3 compiler tree and all generated sources/binaries
    are staged only beneath a unique /tmp directory on the remote host, and that
    directory is removed in a finally block. The compiler checkout is read-only.
    """
    if not _TARGET.fullmatch(target):
        raise HarnessError("native SSH target must be a simple host alias or user@host")
    compiler_root = compiler_root.resolve()
    if not (compiler_root / "bootstrap" / "s3" / "cli.py").is_file():
        raise HarnessError(f"S3 compiler sources were not found under {compiler_root}")
    head = _git(compiler_root, "rev-parse", "HEAD")
    dirty = _git(compiler_root, "status", "--porcelain=v1", "--untracked-files=all")
    dirty_compiler_paths = [
        line[3:].strip('"')
        for line in dirty.splitlines()
        if line[3:].strip('"').replace("\\", "/").startswith("bootstrap/s3/")
    ]
    if dirty_compiler_paths:
        raise HarnessError("S3 compiler sources are modified; the native archive contains committed HEAD only")
    tree_sha = _git(compiler_root, "rev-parse", f"{head}^{{tree}}")
    lab_commit = _git(PROJECT_ROOT, "rev-parse", "HEAD")
    lab_dirty_paths = set(
        _git(PROJECT_ROOT, "diff", "--name-only", "HEAD").splitlines()
        + _git(PROJECT_ROOT, "ls-files", "--others", "--exclude-standard").splitlines()
    )
    report_destination = report_path.resolve() if report_path is not None else None
    try:
        report_relative_path = (
            report_destination.relative_to(PROJECT_ROOT.resolve()).as_posix()
            if report_destination is not None
            else None
        )
    except ValueError:
        report_relative_path = None
    if report_relative_path is not None:
        lab_dirty_paths.discard(report_relative_path)
    if report_path is not None:
        report_path = _ensure_external_report_path(compiler_root, report_path)

    contract_bytes = LAB_CONTRACT.read_bytes()
    contract_sha = _sha256(contract_bytes)
    if contract_sha != LAB_CONTRACT_SHA256:
        raise HarnessError(f"shared lab contract SHA mismatch: expected {LAB_CONTRACT_SHA256}, found {contract_sha}")
    kernel_bytes = KERNEL_SOURCE.read_bytes()
    fixture_bytes = FIXTURE_SOURCE.read_bytes()
    kernel_source = kernel_bytes.decode("utf-8")
    fixture_payload = json.loads(fixture_bytes)
    cases = fixture_payload.get("cases") if fixture_payload.get("format_version") == 1 else None
    if not isinstance(cases, list) or not cases:
        raise HarnessError("fixture file must contain a non-empty format_version 1 cases list")
    programs: list[dict[str, Any]] = []
    for case in cases:
        if not isinstance(case, dict):
            raise HarnessError("each fixture case must be a JSON object")
        _validate_fixture_case(case)
        oracle = _oracle(case)
        if case["result"] == "status":
            oracle_matches = oracle == case["expected"]
        else:
            oracle_error, _, oracle_tolerance = _numeric_error(float(oracle), float(case["expected"]))
            oracle_matches = oracle_error <= oracle_tolerance
        if not oracle_matches:
            raise HarnessError(f"{case['id']}: fixture expectation disagrees with independent oracle")
        canonical_source = _render_program(kernel_source, case)
        programs.append({
            "case": case,
            "source": canonical_source,
            "native_source": _render_native_program(kernel_source, case, canonical_source),
            "oracle_expected": oracle,
        })

    base: dict[str, Any] = {
        "schema_version": 1,
        "project": "S3-Science",
        "mode": "linux-x86_64-native-elf",
        "target": target,
        "compiler": {
            "sha": head,
            "tree_sha": tree_sha,
            "checkout_clean": not bool(dirty),
            "checkout_provenance": "current committed S3 HEAD exported with git archive",
        },
        "lab": {
            "commit": lab_commit,
            "checkout_clean_excluding_report_destination": not lab_dirty_paths,
            "report_destination_relative": report_relative_path,
            "harness_sha256": _sha256((PROJECT_ROOT / "s3science" / "harness.py").read_bytes()),
            "native_harness_sha256": _sha256(Path(__file__).read_bytes()),
        },
        "lab_contract_sha256": contract_sha,
        "source_sha256": _sha256(kernel_bytes),
        "fixture_sha256": _sha256(fixture_bytes),
        "harness_sha256": _sha256((PROJECT_ROOT / "s3science" / "harness.py").read_bytes()),
        "native_runner_sha256": _sha256(Path(__file__).read_bytes()),
        "tolerance": {"absolute": ABS_TOLERANCE, "relative": REL_TOLERANCE,
            "comparison": "abs(error) <= max(absolute, relative * abs(expected))"},
        "temporary_storage_policy": "compiler archive, generated sources, and executables only under /tmp tmpfs; unique staging directory removed after run",
        "native_value_observability": "value kernels are compared against the independent fixture and tolerance inside S3; the ELF returns an integer range-check code because the standalone runtime cannot print f64 main results",
        "capabilities": {
            "native_elf_backend": "NOT_TESTED",
            "native_kernel_operations": "NOT_TESTED",
            "raw_f64_standalone_output": "NOT_TESTED",
            "f64_kernel_execution": "NOT_TESTED",
            "integer_status_output": "NOT_TESTED",
        },
        "environment": None,
        "doctor": None,
        "summary": {"status": "NOT_RUN", "passed": 0, "failed": 0, "total": len(programs)},
        "results": [],
        "cleanup": {"status": "NOT_REQUIRED", "remote_tmp_root": None},
    }
    root: str | None = None
    cleanup_error: str | None = None
    try:
        probe_result = _ssh(target, "python3 -c " + shlex.quote(_REMOTE_PROBE), timeout=30)
        probe = _decode_json_output(probe_result.stdout, "remote environment probe")
        base["environment"] = probe
        blocked = _classify_environment(probe)
        if blocked:
            base["summary"] = {"status": "ENVIRONMENT_BLOCKED", "reason": blocked,
                "passed": 0, "failed": 0, "total": len(programs)}
            if report_path is not None:
                _write_report(report_path, base)
            return base

        archive = subprocess.run(
            ["git", "-C", str(compiler_root), "archive", "--format=tar", head],
            capture_output=True,
            check=False,
        )
        if archive.returncode != 0:
            raise NativeQualificationError("git archive failed: " + archive.stderr.decode("utf-8", errors="replace").strip())
        compressed = gzip.compress(archive.stdout, compresslevel=6, mtime=0)
        base["compiler_archive"] = {"format": "git-archive+gzip", "uncompressed_bytes": len(archive.stdout),
            "uploaded_bytes": len(compressed), "sha256": hashlib.sha256(archive.stdout).hexdigest()}
        del archive

        root_result = _ssh(target, "mktemp -d /tmp/s3-science-v2.XXXXXXXX", timeout=20)
        root = root_result.stdout.decode("utf-8").strip()
        if not _REMOTE_ROOT.fullmatch(root):
            root = None
            raise NativeQualificationError("remote mktemp did not return a safe /tmp staging path")
        base["cleanup"]["remote_tmp_root"] = root
        compiler_dir = root + "/compiler"
        _ssh(target, "mkdir " + shlex.quote(compiler_dir), timeout=20)
        _ssh(target, "tar -xzf - -C " + shlex.quote(compiler_dir), input_bytes=compressed, timeout=300)
        del compressed

        payload = {
            "compiler_root": compiler_dir,
            "temp_root": root,
            "programs": programs,
            "f64_output_probe": next(
                item["source"] for item in programs if item["case"]["result"] == "value"
            ),
        }
        driver = _REMOTE_DRIVER.replace("__PAYLOAD__", repr(json.dumps(payload, separators=(",", ":"))))
        native_result = _ssh(target, "python3 -", input_bytes=driver.encode("utf-8"), timeout=900)
        native = _decode_json_output(native_result.stdout, "remote native runner")
        base["doctor"] = {"exit_code": native.get("doctor_exit_code"), "output": native.get("doctor_output")}
        base["f64_output_probe"] = native.get("output_probe")
        base["results"] = native.get("results", [])
        status = native.get("status", "FAIL")
        doctor_class = _classify_doctor_output(
            int(native.get("doctor_exit_code") if native.get("doctor_exit_code") is not None else -1),
            str(native.get("doctor_output") or ""),
        )
        expected_hashes = {
            item["case"]["id"]: _sha256(item["source"].encode("utf-8"))
            for item in programs
        }
        expected_native_hashes = {
            item["case"]["id"]: _sha256(item["native_source"].encode("utf-8"))
            for item in programs
        }
        observed_hashes = {item.get("id"): item.get("source_sha256") for item in base["results"]}
        observed_native_hashes = {
            item.get("id"): item.get("native_probe_source_sha256") for item in base["results"]
        }
        integrity_ok = (
            observed_hashes == expected_hashes
            and observed_native_hashes == expected_native_hashes
        )
        if doctor_class == "DOCTOR_FAILED":
            status = "FAIL"
            native["reason"] = "native runner status disagrees with the current compiler doctor output"
        elif doctor_class == "BACKEND_UNSUPPORTED":
            if status != "BACKEND_UNSUPPORTED" or base["results"]:
                status = "FAIL"
                native["reason"] = "compiler-doctor unsupported status is inconsistent with native case results"
        elif status == "ENVIRONMENT_BLOCKED":
            status = "FAIL"
            native["reason"] = "native runner reported an environment block after host prerequisites passed"
        elif status == "BACKEND_UNSUPPORTED" and not any(
            item.get("classification") == "BACKEND_UNSUPPORTED" for item in base["results"]
        ):
            status = "FAIL"
            native["reason"] = "backend-unsupported status lacks a per-case unsupported diagnostic"
        if status in ("PASS", "PARTIAL_UNSUPPORTED", "BACKEND_UNSUPPORTED") and doctor_class == "SUPPORTED" and (
            not integrity_ok
            or len(base["results"]) != len(programs)
            or any(
                not item.get("passed")
                and item.get("classification") not in (
                    "NATIVE_CAPABILITY_UNSUPPORTED",
                    "BACKEND_UNSUPPORTED",
                )
                for item in base["results"]
            )
        ):
            status = "FAIL"
            native["reason"] = "native results failed source-hash, completeness, doctor, or parity validation"
        base["summary"] = native.get("summary") or {"status": status, "reason": native.get("reason"),
            "passed": sum(bool(item.get("passed")) for item in base["results"]),
            "failed": sum(
                not item.get("passed", False)
                and item.get("classification") != "NATIVE_CAPABILITY_UNSUPPORTED"
                for item in base["results"]
            ),
            "unsupported": sum(
                item.get("classification") == "NATIVE_CAPABILITY_UNSUPPORTED"
                for item in base["results"]
            ),
            "total": len(programs)}
        base["summary"]["status"] = status
        if status != "PASS" and native.get("reason"):
            base["summary"]["reason"] = native["reason"]
        if doctor_class == "BACKEND_UNSUPPORTED":
            base["capabilities"]["native_elf_backend"] = "UNSUPPORTED_BY_PIN"
        elif doctor_class == "SUPPORTED":
            base["capabilities"]["native_elf_backend"] = "SUPPORTED"
            output_probe = base.get("f64_output_probe") or {}
            if output_probe.get("status") in (
                "STANDALONE_OUTPUT_LIMITATION",
                "DIRECT_F64_OUTPUT_UNAVAILABLE",
            ):
                base["capabilities"]["raw_f64_standalone_output"] = "UNSUPPORTED_BY_PIN"
            elif output_probe.get("status") == "DIRECT_F64_OUTPUT_AVAILABLE":
                base["capabilities"]["raw_f64_standalone_output"] = "SUPPORTED"
            numeric_results = [
                item for item in base["results"] if item.get("result_kind") == "value"
            ]
            if any(
                item.get("classification")
                in ("NATIVE_CAPABILITY_UNSUPPORTED", "BACKEND_UNSUPPORTED")
                for item in base["results"]
            ):
                base["capabilities"]["native_kernel_operations"] = (
                    "PARTIALLY_UNSUPPORTED_BY_PIN"
                )
            elif all(item.get("passed") for item in base["results"]):
                base["capabilities"]["native_kernel_operations"] = "SUPPORTED"
            if numeric_results and all(item.get("passed") for item in numeric_results):
                base["capabilities"]["f64_kernel_execution"] = (
                    "SUPPORTED_WITH_IN_S3_TOLERANCE_ASSERTION"
                )
            elif any(
                item.get("classification") == "NATIVE_CAPABILITY_UNSUPPORTED"
                for item in numeric_results
            ):
                base["capabilities"]["f64_kernel_execution"] = "PARTIALLY_UNSUPPORTED_BY_PIN"
            status_results = [
                item for item in base["results"] if item.get("result_kind") == "status"
            ]
            if status_results and all(item.get("passed") for item in status_results):
                base["capabilities"]["integer_status_output"] = "SUPPORTED_RAW_INTEGER"
    except NativeQualificationError as error:
        base["summary"] = {"status": "ENVIRONMENT_BLOCKED", "reason": str(error),
            "passed": 0, "failed": 0, "total": len(programs)}
    finally:
        if root is not None:
            try:
                cleanup_code = "import pathlib, shutil; p=pathlib.Path(" + repr(root) + "); assert p.parent == pathlib.Path('/tmp') and p.name.startswith('s3-science-v2.'); shutil.rmtree(p)"
                _ssh(target, "python3 -c " + shlex.quote(cleanup_code), timeout=30)
                base["cleanup"]["status"] = "REMOVED"
            except NativeQualificationError as error:
                cleanup_error = str(error)
                base["cleanup"]["status"] = "FAILED"
                base["cleanup"]["error"] = cleanup_error
        if cleanup_error:
            base["summary"] = {"status": "FAIL", "reason": "remote temporary directory cleanup failed: " + cleanup_error,
                "passed": sum(bool(item.get("passed")) for item in base["results"]),
                "failed": sum(not item.get("passed", False) for item in base["results"]), "total": len(programs)}

    if report_path is not None:
        _write_report(report_path, base)
    return base
