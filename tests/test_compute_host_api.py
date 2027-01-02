from __future__ import annotations

from array import array
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tarfile
from pathlib import Path, PurePosixPath

import pytest

from examples.compute.cellular_automata_toolkit import create_cellular_toolkit
from labs.tooling.standalone import build_native_package

ROOT = Path(__file__).resolve().parents[1]
PACKAGE_ARCHIVES = ROOT / "examples" / "compute" / "packages" / "linux-x86_64"
KERNELS = ("conway", "highlife", "rule30", "rule110", "cyclic_ternary")


def _compile(command: list[str]) -> None:
    result = subprocess.run(command, check=False, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr or result.stdout


@pytest.fixture(scope="module")
def host_artifacts(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, Path, Path]:
    output = tmp_path_factory.mktemp("s3-host-api")
    library = output / "libs3compute_host.so"
    _compile(
        [
            sys.executable,
            str(ROOT / "tools" / "build_compute_host_api.py"),
            "--output",
            str(library),
        ]
    )
    demo = output / "host-demo"
    _compile(
        [
            "gcc",
            "-std=c11",
            "-O2",
            "-D_FORTIFY_SOURCE=2",
            "-fstack-protector-strong",
            "-Wall",
            "-Wextra",
            "-Werror",
            f"-I{ROOT / 'bootstrap' / 's3'}",
            str(ROOT / "examples" / "compute" / "native_host_demo.c"),
            f"-L{output}",
            "-ls3compute_host",
            "-Wl,-rpath,$ORIGIN",
            "-Wl,-z,relro,-z,now",
            "-o",
            str(demo),
        ]
    )
    contract = output / "host-contract"
    _compile(
        [
            "gcc",
            "-std=c11",
            "-O2",
            "-D_FORTIFY_SOURCE=2",
            "-fstack-protector-strong",
            "-Wall",
            "-Wextra",
            "-Werror",
            f"-I{ROOT / 'bootstrap' / 's3'}",
            str(ROOT / "tests" / "native_compute_host_contract.c"),
            f"-L{output}",
            "-ls3compute_host",
            "-Wl,-rpath,$ORIGIN",
            "-Wl,-z,relro,-z,now",
            "-o",
            str(contract),
        ]
    )
    return output, demo, contract


def _extract_package(kernel: str, destination: Path) -> Path:
    archive_path = PACKAGE_ARCHIVES / f"{kernel}.tar.gz"
    package_dir = destination / kernel
    package_dir.mkdir(parents=True)
    with tarfile.open(archive_path, "r:gz") as archive:
        for member in archive.getmembers():
            path_parts = PurePosixPath(member.name).parts
            if len(path_parts) != 2 or path_parts[0] != kernel or not member.isfile():
                raise AssertionError(f"unexpected package archive entry: {member.name}")
            target = package_dir.joinpath(*path_parts[1:])
            source = archive.extractfile(member)
            assert source is not None
            target.write_bytes(source.read())
            target.chmod(member.mode)
    return package_dir


def _extract_built_archive(archive_path: Path, destination: Path) -> Path:
    package_name = archive_path.name.removesuffix(".tar.gz")
    package_dir = destination / package_name
    package_dir.mkdir(parents=True)
    with tarfile.open(archive_path, "r:gz") as archive:
        for member in archive.getmembers():
            parts = PurePosixPath(member.name).parts
            if len(parts) != 2 or parts[0] != package_name or not member.isfile():
                raise AssertionError(f"unexpected package archive entry: {member.name}")
            output = package_dir / parts[1]
            source = archive.extractfile(member)
            assert source is not None
            output.write_bytes(source.read())
            output.chmod(member.mode)
    return package_dir


def _extract_built_archive(archive_path: Path, destination: Path) -> Path:
    package_name = archive_path.name.removesuffix(".tar.gz")
    package_dir = destination / package_name
    package_dir.mkdir(parents=True)
    with tarfile.open(archive_path, "r:gz") as archive:
        for member in archive.getmembers():
            parts = PurePosixPath(member.name).parts
            if len(parts) != 2 or parts[0] != package_name or not member.isfile():
                raise AssertionError(f"unexpected package archive entry: {member.name}")
            output = package_dir / parts[1]
            source = archive.extractfile(member)
            assert source is not None
            output.write_bytes(source.read())
            output.chmod(member.mode)
    return package_dir


def _seed(kernel: str, phase: int, width: int, height: int) -> list[int]:
    count = width * height
    if kernel == "cyclic_ternary":
        multiplier = 5 if phase == 0 else 2
        return [(index * multiplier + phase + 1) % 3 for index in range(count)]
    if kernel in {"rule30", "rule110"}:
        if phase == 0:
            return [int(index == width // 2) for index in range(count)]
        return [int((index + phase) % 4 == 0) for index in range(count)]
    if phase == 0:
        return [int((index * 7 + 3) % 11 < 4) for index in range(count)]
    return [int((index * 5 + phase) % 13 < 3) for index in range(count)]


def _cyclic_reference_step(state: list[int], width: int, height: int) -> list[int]:
    result = [0] * (width * height)
    for row in range(height):
        for column in range(width):
            index = row * width + column
            current = state[index]
            target = (current + 1) % 3
            found = any(
                state[neighbor_row * width + neighbor_column] == target
                for neighbor_row in range(max(0, row - 1), min(height, row + 2))
                for neighbor_column in range(max(0, column - 1), min(width, column + 2))
                if neighbor_row != row or neighbor_column != column
            )
            result[index] = target if found else current
    return result


def _cyclic_reference_run(
    state: list[int], width: int, height: int, generations: int
) -> list[int]:
    current = state
    for _ in range(generations):
        current = _cyclic_reference_step(current, width, height)
    return current


def _parse_state(output: str, label: str) -> list[int]:
    line = next(line for line in output.splitlines() if line.startswith(label + "="))
    values = line.split("=", 1)[1]
    return [int(value) for value in values.split(",")] if values else []


def _run_demo(demo: Path, package: Path, kernel: str, width: int, height: int):
    empty_path = demo.parent / "no-tools"
    empty_path.mkdir(exist_ok=True)
    environment = {"PATH": os.fspath(empty_path), "LANG": "C", "LC_ALL": "C"}
    return subprocess.run(
        [os.fspath(demo), os.fspath(package), kernel, str(width), str(height)],
        cwd=demo.parent,
        env=environment,
        check=False,
        capture_output=True,
        text=True,
        timeout=20,
    )


def test_external_host_data_matches_toolkit_for_all_v3_kernels(
    host_artifacts: tuple[Path, Path, Path], tmp_path: Path
) -> None:
    output_dir, demo, _contract = host_artifacts
    package_root = tmp_path / "packages"
    package_root.mkdir()
    toolkit = create_cellular_toolkit(backend="native")
    try:
        for kernel in KERNELS:
            package = _extract_package(kernel, package_root)
            width, height = (32, 1) if kernel in {"rule30", "rule110"} else (12, 8)
            result = _run_demo(demo, package, kernel, width, height)
            assert result.returncode == 0, result.stderr
            expected_states = []
            prepared = toolkit.prepare(kernel, width, height, _seed(kernel, 0, width, height))
            expected_states.append(list(prepared.run(10)))
            prepared.reset(_seed(kernel, 1, width, height))
            expected_states.append(list(prepared.run(10)))
            assert _parse_state(result.stdout, "STATE1") == expected_states[0]
            assert _parse_state(result.stdout, "STATE2") == expected_states[1]
            assert "generations=20" in result.stdout
            assert "run_calls=2" in result.stdout
            metrics_line = next(line for line in result.stdout.splitlines()
                                if line.startswith("HOST_METRICS "))
            metrics = dict(item.split("=", 1) for item in metrics_line.split()[1:])
            assert int(metrics["library_load_ns"]) > 0
            assert metrics["reset_calls"] == "2"
            assert metrics["copy_calls"] == "2"
            assert metrics["last_run_generations"] == "10"
            assert metrics["input_bytes"] == str(width * height * 8 * 2)
            assert metrics["output_bytes"] == str(width * height * 8 * 2)
    finally:
        toolkit.close()
    assert (output_dir / "libs3compute_host.so").is_file()


@pytest.mark.skipif(
    sys.platform != "linux" or os.uname().machine != "x86_64",
    reason="S3 Compute native host API requires Linux x86-64",
)
def test_loop_hybrid_package_runs_through_c_host_api_against_python_oracle(
    host_artifacts: tuple[Path, Path, Path], tmp_path: Path
) -> None:
    _output_dir, demo, _contract = host_artifacts
    build_root = tmp_path / "hybrid-build"
    build = subprocess.run(
        [
            sys.executable,
            str(ROOT / "tools" / "build_compute_packages.py"),
            "--output",
            str(build_root),
            "--kernels",
            "cyclic_ternary",
            "--instruction-budget-mode",
            "loop-hybrid",
        ],
        check=False,
        capture_output=True,
        text=True,
        timeout=90,
    )
    assert build.returncode == 0, build.stderr or build.stdout
    build_result = json.loads(build.stdout)["packages"][0]
    installed = _extract_built_archive(
        Path(build_result["archive"]), tmp_path / "target"
    )

    manifest = dict(
        line.split("=", 1)
        for line in (installed / "manifest.s3")
        .read_text(encoding="ascii")
        .splitlines()
    )
    source = (ROOT / "examples" / "compute" / "cyclic_ternary.s3")
    source_hash = hashlib.sha256(
        source.read_text(encoding="utf-8").encode("utf-8")
    ).hexdigest()
    assert manifest["format"] == "s3-native-package/2"
    assert manifest["instruction_budget_mode"] == "loop-hybrid"
    assert manifest["selective_hp_cost_model"] == "0"
    assert manifest["optimization"] == "O1"
    assert manifest["source_sha256"] == source_hash
    assert manifest["library_sha256"] == hashlib.sha256(
        (installed / "kernel.so").read_bytes()
    ).hexdigest()
    assert build_result["instruction_budget_mode"] == "loop-hybrid"

    width, height, generations = 64, 40, 10
    expected_first = _cyclic_reference_run(
        _seed("cyclic_ternary", 0, width, height), width, height, generations
    )
    no_tools = tmp_path / "no-tools"
    no_tools.mkdir()
    loader = subprocess.run(
        [
            os.fspath(installed / "s3-loader"),
            os.fspath(installed),
            str(width),
            str(height),
            str(generations),
        ],
        cwd=installed,
        env={"PATH": os.fspath(no_tools), "LANG": "C", "LC_ALL": "C"},
        check=False,
        capture_output=True,
        text=True,
        timeout=20,
    )
    assert loader.returncode == 0, loader.stderr
    loader_line = next(
        line for line in loader.stdout.splitlines() if line.startswith("S3_RESULT ")
    )
    loader_fields = dict(item.split("=", 1) for item in loader_line.split()[1:])
    assert loader_fields["kernel"] == "cyclic_ternary"
    assert loader_fields["state_sha256"] == hashlib.sha256(
        array("q", expected_first).tobytes()
    ).hexdigest()

    run = _run_demo(demo, installed, "cyclic_ternary", width, height)
    assert run.returncode == 0, run.stderr
    assert _parse_state(run.stdout, "STATE1") == expected_first
    assert _parse_state(run.stdout, "STATE2") == _cyclic_reference_run(
        _seed("cyclic_ternary", 1, width, height), width, height, generations
    )
    assert "generations=20" in run.stdout
    assert "run_calls=2" in run.stdout
    metrics_line = next(
        line for line in run.stdout.splitlines() if line.startswith("HOST_METRICS ")
    )
    metrics = dict(item.split("=", 1) for item in metrics_line.split()[1:])
    assert metrics["reset_calls"] == "2"
    assert metrics["copy_calls"] == "2"
    assert metrics["last_run_generations"] == "10"

    invalid_mode = tmp_path / "invalid-mode"
    shutil.copytree(installed, invalid_mode)
    manifest_path = invalid_mode / "manifest.s3"
    manifest_path.chmod(0o644)
    manifest_path.write_text(
        manifest_path.read_text(encoding="ascii").replace(
            "instruction_budget_mode=loop-hybrid",
            "instruction_budget_mode=unsupported",
        ),
        encoding="ascii",
    )
    rejected_loader = subprocess.run(
        [
            os.fspath(invalid_mode / "s3-loader"),
            os.fspath(invalid_mode),
            str(width),
            str(height),
            str(generations),
        ],
        cwd=invalid_mode,
        env={"PATH": os.fspath(no_tools), "LANG": "C", "LC_ALL": "C"},
        check=False,
        capture_output=True,
        text=True,
        timeout=20,
    )
    assert rejected_loader.returncode == 3
    rejected_host = _run_demo(demo, invalid_mode, "cyclic_ternary", width, height)
    assert rejected_host.returncode == 3


def test_host_api_buffer_contract_and_repeated_session_lifecycle(
    host_artifacts: tuple[Path, Path, Path], tmp_path: Path
) -> None:
    _output_dir, _demo, contract = host_artifacts
    conway = _extract_package("conway", tmp_path)
    highlife = _extract_package("highlife", tmp_path)
    cyclic = _extract_package("cyclic_ternary", tmp_path)
    trap = build_native_package(
        kernel="conway",
        source="""export fn trap_step(current: &[i64], width: i64, height: i64, next: &mut [i64]) -> i64:
    mut count: i64 = len(current)
    mut invalid: i64 = current[count]
    return invalid

fn main() -> i64:
    return 0
""",
        symbol="trap_step",
        destination=tmp_path / "trap-package",
    )
    result = subprocess.run(
        [os.fspath(contract), os.fspath(conway), os.fspath(highlife),
         os.fspath(trap.package_dir), os.fspath(cyclic)],
        check=False,
        capture_output=True,
        text=True,
        timeout=20,
    )
    assert result.returncode == 0, result.stderr
    assert "HOST_API_CONTRACT=PASS sessions=64 generations=14 traps=2" in result.stdout


def test_host_api_rejects_tampering_architecture_and_shape(
    host_artifacts: tuple[Path, Path, Path], tmp_path: Path
) -> None:
    _output_dir, demo, _contract = host_artifacts
    package = _extract_package("conway", tmp_path)
    library = package / "kernel.so"
    library.chmod(0o644)
    with library.open("ab") as stream:
        stream.write(b"tampered")
    result = _run_demo(demo, package, "conway", 12, 8)
    assert result.returncode == 5
    assert "integrity check failed" in result.stderr

    incompatible = _extract_package("rule110", tmp_path)
    manifest = incompatible / "manifest.s3"
    manifest.chmod(0o644)
    manifest.write_text(
        manifest.read_text(encoding="ascii").replace(
            "arch=x86_64-linux-gnu", "arch=aarch64-linux-gnu"
        ),
        encoding="ascii",
    )
    result = _run_demo(demo, incompatible, "rule110", 32, 1)
    assert result.returncode == 4
    assert "architecture is incompatible" in result.stderr

    incompatible_abi_root = tmp_path / "incompatible-abi"
    incompatible_abi_root.mkdir()
    incompatible_abi = _extract_package("conway", incompatible_abi_root)
    manifest = incompatible_abi / "manifest.s3"
    manifest.chmod(0o644)
    manifest.write_text(
        manifest.read_text(encoding="ascii").replace(
            "wrapper_abi=s3-compute-grid-i64/1",
            "wrapper_abi=s3-compute-grid-i64/2",
        ),
        encoding="ascii",
    )
    result = _run_demo(demo, incompatible_abi, "conway", 12, 8)
    assert result.returncode == 6
    assert "ABI version is incompatible" in result.stderr

    result = _run_demo(demo, incompatible, "rule110", 32, 2)
    assert result.returncode == 4

    shape_root = tmp_path / "shape"
    shape_root.mkdir()
    wrong_shape = _extract_package("rule110", shape_root)
    result = _run_demo(demo, wrong_shape, "rule110", 32, 2)
    assert result.returncode == 3
    assert "shape or halo" in result.stderr


def test_host_api_and_demo_have_small_runtime_dependency_set(
    host_artifacts: tuple[Path, Path, Path]
) -> None:
    output_dir, demo, _contract = host_artifacts
    readelf = shutil.which("readelf")
    assert readelf is not None
    for binary in (output_dir / "libs3compute_host.so", demo):
        dynamic = subprocess.run(
            [readelf, "--dynamic", os.fspath(binary)],
            check=True,
            capture_output=True,
            text=True,
        ).stdout
        assert "libpython" not in dynamic
        assert "libgcc_s" not in dynamic


def test_host_demo_runs_in_minimal_rootfs_without_build_tools(
    host_artifacts: tuple[Path, Path, Path], tmp_path: Path
) -> None:
    bwrap = shutil.which("bwrap")
    if bwrap is None:
        pytest.skip("bubblewrap is unavailable in this environment")
    output_dir, demo, _contract = host_artifacts
    root = tmp_path / "rootfs"
    for directory in ("app", "lib", "lib64", "proc", "dev"):
        (root / directory).mkdir(parents=True, exist_ok=True)
    shutil.copy2(demo, root / "app" / "host-demo")
    shutil.copy2(output_dir / "libs3compute_host.so",
                 root / "app" / "libs3compute_host.so")
    packages = root / "app" / "packages"
    packages.mkdir()
    for kernel in KERNELS:
        _extract_package(kernel, packages)

    for binary in (root / "app" / "host-demo", root / "app" / "libs3compute_host.so"):
        dependencies = subprocess.run(
            ["ldd", os.fspath(binary)], check=True, capture_output=True, text=True
        ).stdout
        for line in dependencies.splitlines():
            dependency: Path | None = None
            if "=>" in line:
                path = line.split("=>", 1)[1].strip().split()[0]
                if path.startswith("/"):
                    dependency = Path(path)
            elif line.strip().startswith("/"):
                dependency = Path(line.strip().split()[0])
            if dependency is None:
                continue
            target = root / os.fspath(dependency).lstrip("/")
            target.parent.mkdir(parents=True, exist_ok=True)
            if not target.exists():
                shutil.copy2(dependency.resolve(), target)

    # Minimal rootfs must contain no tools/compilers/headers; on usrmerge distros
    # (e.g. Ubuntu 26.04), ldd paths may resolve under /usr/lib* for libc only.
    assert not (root / "usr" / "bin").exists()
    assert not (root / "usr" / "include").exists()
    assert not (root / "opt").exists()
    if (root / "usr").exists():
        usr_files = [p for p in (root / "usr").rglob("*") if p.is_file()]
        assert all(
            p.relative_to(root / "usr").parts[0].startswith("lib") and ".so" in p.name
            for p in usr_files
        ), usr_files
    toolkit = create_cellular_toolkit(backend="native")
    try:
        for kernel in KERNELS:
            width, height = (32, 1) if kernel in {"rule30", "rule110"} else (12, 8)
            command = [
                bwrap,
                "--ro-bind", os.fspath(root), "/",
                "--proc", "/proc",
                "--dev", "/dev",
                "--chdir", "/app",
                "--clearenv",
                "--setenv", "PATH", "/no-tools",
                "--", "/app/host-demo", f"/app/packages/{kernel}", kernel,
                str(width), str(height),
            ]
            result = subprocess.run(
                command, check=False, capture_output=True, text=True, timeout=20
            )
            assert result.returncode == 0, result.stderr
            prepared = toolkit.prepare(kernel, width, height,
                                      _seed(kernel, 0, width, height))
            expected_one = list(prepared.run(10))
            prepared.reset(_seed(kernel, 1, width, height))
            expected_two = list(prepared.run(10))
            assert _parse_state(result.stdout, "STATE1") == expected_one
            assert _parse_state(result.stdout, "STATE2") == expected_two
            assert "generations=20" in result.stdout
    finally:
        toolkit.close()
