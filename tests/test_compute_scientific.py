from __future__ import annotations

import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys
from array import array
from pathlib import Path

import pytest

from bootstrap.s3 import (
    KernelDefinition,
    S3ComputeRuntime,
    S3ComputeToolkit,
    ValueDomain,
)
from bootstrap.s3.lexer import SyntaxMode
from labs.tooling.standalone import build_native_package
from examples.compute.scientific_kernel_toolkit import create_scientific_toolkit

ROOT = Path(__file__).resolve().parents[1]
SOURCE_PATH = ROOT / "examples" / "compute" / "stencil5point.s3"
IS_NATIVE_HOST = platform.system() == "Linux" and platform.machine().lower() in {
    "x86_64", "amd64"
}


def _source() -> str:
    return SOURCE_PATH.read_text(encoding="utf-8")


def _seed(width: int, height: int, pattern: int = 0) -> list[int]:
    count = width * height
    if pattern == 0:
        return [(index * 37 + 11) % 256 for index in range(count)]
    return [255 - ((index * 19 + 3) % 256) for index in range(count)]


def _reference_step(state: list[int], width: int, height: int) -> list[int]:
    output = [0] * (width * height)
    for row in range(height):
        for column in range(width):
            index = row * width + column
            total = state[index]
            if row > 0:
                total += state[index - width]
            if row + 1 < height:
                total += state[index + width]
            if column > 0:
                total += state[index - 1]
            if column + 1 < width:
                total += state[index + 1]
            output[index] = (total + 2) // 5
    return output


def _reference_run(state: list[int], width: int, height: int, generations: int) -> list[int]:
    current = state
    for _ in range(generations):
        current = _reference_step(current, width, height)
    return current


def _toolkit_states(toolkit, width: int, height: int, generations: int) -> list[list[int]]:
    kernel = toolkit.prepare("stencil5point", width, height, _seed(width, height, 0))
    first = list(kernel.run(generations))
    kernel.reset(_seed(width, height, 1))
    second = list(kernel.run(generations))
    return [first, second]


def _decode_i64(data: bytes) -> list[int]:
    values = array("q")
    values.frombytes(data)
    return list(values)


@pytest.fixture(scope="module")
def native_artifacts(tmp_path_factory):
    if not IS_NATIVE_HOST:
        pytest.skip("scientific native integration requires Linux x86-64")
    root = tmp_path_factory.mktemp("s3-scientific-native")
    package = build_native_package(
        kernel="stencil5point",
        source=_source(),
        symbol="stencil5point_step",
        destination=root / "package" / "stencil5point",
    )
    api_library = root / "libs3compute_host.so"
    subprocess.run(
        [sys.executable, os.fspath(ROOT / "tools/build_compute_host_api.py"),
         "--output", os.fspath(api_library)],
        check=True,
        capture_output=True,
        text=True,
        timeout=60,
    )
    demo = root / "scientific-host-demo"
    subprocess.run(
        [
            shutil.which("gcc") or "gcc", "-std=c11", "-O2", "-Wall", "-Wextra", "-Werror",
            "-I", os.fspath(ROOT / "bootstrap/s3"),
            "-I", os.fspath(ROOT / "examples/compute"),
            os.fspath(ROOT / "examples/compute/scientific_host_demo.c"),
            os.fspath(ROOT / "examples/compute/scientific_stencil_reference.c"),
            "-L", os.fspath(root), "-ls3compute_host",
            "-Wl,-z,relro,-z,now", "-Wl,-rpath,$ORIGIN", "-o", os.fspath(demo),
        ],
        check=True,
        capture_output=True,
        text=True,
        timeout=60,
    )
    contract = root / "scientific-host-contract"
    subprocess.run(
        [
            shutil.which("gcc") or "gcc", "-std=c11", "-O2", "-Wall", "-Wextra", "-Werror",
            "-I", os.fspath(ROOT / "bootstrap/s3"),
            os.fspath(ROOT / "tests/scientific_host_contract.c"),
            "-L", os.fspath(root), "-ls3compute_host",
            "-Wl,-z,relro,-z,now", "-Wl,-rpath,$ORIGIN", "-o", os.fspath(contract),
        ],
        check=True,
        capture_output=True,
        text=True,
        timeout=60,
    )
    return root, package, api_library, demo, contract


def test_domain_descriptor_and_legacy_state_contract() -> None:
    assert ValueDomain(0, 255).minimum == 0
    assert ValueDomain(0, 255).maximum == 255
    with pytest.raises(ValueError, match="minimum"):
        ValueDomain(255, 0)
    with pytest.raises(ValueError, match="either valid_states or value_domain"):
        KernelDefinition(
            name="ambiguous",
            source=_source(),
            symbol="stencil5point_step",
            valid_states=(0, 1, 2),
            value_domain=ValueDomain(0, 255),
        )


def test_kernel_definition_preserves_legacy_positional_field_order() -> None:
    definition = KernelDefinition(
        "legacy_kernel",
        _source(),
        "stencil5point_step",
        (0, 1),
        None,
        0,
        SyntaxMode.V0_6,
    )
    assert definition.valid_states == (0, 1)
    assert definition.required_height is None
    assert definition.halo_cells == 0
    assert definition.mode is SyntaxMode.V0_6
    assert definition.value_domain is None
    assert definition.halo_rows == 0


@pytest.mark.parametrize("backend", ("native", "hosted"))
def test_stencil_matches_independent_reference_and_defines_edges(backend) -> None:
    width, height = 7, 5
    initial = _seed(width, height)
    expected = initial
    with create_scientific_toolkit(backend=backend) as toolkit:
        prepared = toolkit.prepare("stencil5point", width, height, initial)
        assert prepared.physical_width == width + 2
        assert prepared.physical_height == height + 2
        for _ in range(6):
            prepared.step()
            expected = _reference_step(expected, width, height)
            assert list(prepared.snapshot()) == expected
        assert list(prepared.run(4)) == _reference_run(expected, width, height, 4)
        assert prepared.metrics.calls == 10


@pytest.mark.skipif(not IS_NATIVE_HOST, reason="native S3 Compute requires Linux x86-64")
def test_direct_runtime_and_toolkit_reuse_the_same_s3_source() -> None:
    width, height = 5, 4
    source = _source()
    logical = _seed(width, height)
    physical_width = width + 2
    physical_height = height + 2
    physical = array("q", [0]) * (physical_width * physical_height)
    for row in range(height):
        start = (row + 1) * physical_width + 1
        physical[start : start + width] = array("q", logical[row * width : (row + 1) * width])
    output = array("q", [0]) * len(physical)
    runtime = S3ComputeRuntime(backend="native")
    try:
        handle = runtime.prepare_kernel(source, "stencil5point_step")
        for _ in range(5):
            handle.execute(physical, physical_width, physical_height, output)
            physical, output = output, physical
        direct = [
            physical[(row + 1) * physical_width + column + 1]
            for row in range(height)
            for column in range(width)
        ]
    finally:
        runtime.close()
    with create_scientific_toolkit(backend="native") as toolkit:
        prepared = toolkit.prepare("stencil5point", width, height, logical)
        expected = list(prepared.run(5))
        assert direct == expected
        assert direct == _reference_run(logical, width, height, 5)


def test_toolkit_validates_numeric_domain_dimensions_reset_resize_and_reuse() -> None:
    with create_scientific_toolkit(backend="native" if IS_NATIVE_HOST else "hosted") as toolkit:
        with pytest.raises(ValueError, match="inclusive integer domain"):
            toolkit.prepare("stencil5point", 2, 2, [0, 1, 2, 256])
        with pytest.raises(ValueError, match="length"):
            toolkit.prepare("stencil5point", 2, 2, [0, 1, 2])
        with pytest.raises(TypeError, match="integers"):
            toolkit.prepare("stencil5point", 2, 2, [0, True, 2, 3])
        prepared = toolkit.prepare("stencil5point", 3, 2, [0, 1, 2, 3, 4, 5])
        handle = prepared.handle
        cache = toolkit.runtime.compilation_cache_info
        prepared.run(20)
        assert toolkit.prepare("stencil5point", 3, 2) is prepared
        assert prepared.handle is handle
        assert toolkit.runtime.compilation_cache_info.misses == cache.misses
        prepared.reset([255, 254, 253, 252, 251, 250])
        assert prepared.generation == 0
        prepared.resize(4, 3, _seed(4, 3))
        assert prepared.generation == 0
        assert len(prepared.snapshot()) == 12
        assert prepared.buffer_bytes == (4 + 2) * (3 + 2) * 2 * 8


def test_standalone_package_runs_with_numeric_manifest_and_no_tools(native_artifacts, tmp_path) -> None:
    _root, package_build, _api, _demo, _contract = native_artifacts
    width, height, generations = 11, 8, 5
    expected_state = _reference_run(_seed(width, height), width, height, generations)
    expected_hash = hashlib.sha256(array("q", expected_state).tobytes()).hexdigest()
    empty_path = tmp_path / "empty-path"
    empty_path.mkdir()
    result = subprocess.run(
        [os.fspath(package_build.package_dir / "s3-loader"),
         os.fspath(package_build.package_dir), str(width), str(height), str(generations)],
        env={"PATH": os.fspath(empty_path), "LANG": "C", "LC_ALL": "C"},
        check=False,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert result.returncode == 0, result.stderr
    assert f"state_sha256={expected_hash}" in result.stdout
    manifest = dict(
        line.split("=", 1)
        for line in (package_build.package_dir / "manifest.s3").read_text(encoding="ascii").splitlines()
    )
    assert manifest["domain_min"] == "0"
    assert manifest["domain_max"] == "255"
    assert manifest["halo_rows"] == "1"
    assert manifest["halo_cells"] == "1"


@pytest.mark.skipif(not IS_NATIVE_HOST, reason="native S3 Compute requires Linux x86-64")
def test_inline_stencil_package_matches_c_oracle_in_supported_budget_modes(
    native_artifacts, tmp_path
) -> None:
    root, _baseline_package, _api, demo, _contract = native_artifacts
    source = ROOT / "examples/compute/stencil5point_inline.s3"
    source_hash = hashlib.sha256(source.read_text(encoding="utf-8").encode("utf-8")).hexdigest()
    width, height = 64, 40
    no_tools = root / "no-tools"
    no_tools.mkdir(exist_ok=True)
    count = width * height
    expected = [
        _reference_run(_seed(width, height, pattern), width, height, 10)
        for pattern in range(2)
    ]
    for mode in ("per-instruction", "loop-hybrid"):
        build_root = tmp_path / f"inline-stencil-build-{mode}"
        command = [
            sys.executable,
            os.fspath(ROOT / "tools/build_compute_packages.py"),
            "--output",
            os.fspath(build_root),
            "--kernels",
            "stencil5point",
        ]
        if mode == "loop-hybrid":
            command.extend(["--instruction-budget-mode", mode])
        command.append("--inline-stencil-helper")
        build = subprocess.run(
            command,
            check=False,
            capture_output=True,
            text=True,
            timeout=90,
        )
        assert build.returncode == 0, build.stderr or build.stdout
        build_result = json.loads(build.stdout)["packages"][0]
        package = Path(build_result["package_dir"])
        manifest = dict(
            line.split("=", 1)
            for line in (package / "manifest.s3").read_text(encoding="ascii").splitlines()
        )
        assert build_result["source_file"] == source.name
        assert build_result["inline_stencil_helper"] is True
        assert build_result["instruction_budget_mode"] == mode
        assert manifest["instruction_budget_mode"] == mode
        assert manifest["max_cells"] == "1483524"
        assert manifest["source_sha256"] == source_hash

        output_path = tmp_path / f"inline-stencil-output-{mode}.i64"
        result = subprocess.run(
            [os.fspath(demo), os.fspath(package), str(width), str(height), os.fspath(output_path)],
            cwd=demo.parent,
            env={"PATH": os.fspath(no_tools), "LANG": "C", "LC_ALL": "C"},
            check=False,
            capture_output=True,
            text=True,
            timeout=30,
        )
        assert result.returncode == 0, result.stderr
        assert "reference_parity=PASS" in result.stdout
        payload = output_path.read_bytes()
        assert len(payload) == count * 8 * 2
        actual = [
            _decode_i64(payload[offset * count * 8 : (offset + 1) * count * 8])
            for offset in range(2)
        ]
        assert actual == expected

        qualified_output = tmp_path / f"inline-stencil-qualified-1216-{mode}.i64"
        qualified = subprocess.run(
            [os.fspath(demo), os.fspath(package), "1216", "1216", os.fspath(qualified_output)],
            cwd=demo.parent,
            env={"PATH": os.fspath(no_tools), "LANG": "C", "LC_ALL": "C"},
            check=False,
            capture_output=True,
            text=True,
            timeout=60,
        )
        assert qualified.returncode == 0, qualified.stderr
        assert "reference_parity=PASS" in qualified.stdout

        # Exercise the exact physical-cell cap with a highly rectangular grid.
        qualified_rect_output = tmp_path / f"inline-stencil-qualified-rect-{mode}.i64"
        qualified_rect = subprocess.run(
            [os.fspath(demo), os.fspath(package), "16", "82416", os.fspath(qualified_rect_output)],
            cwd=demo.parent,
            env={"PATH": os.fspath(no_tools), "LANG": "C", "LC_ALL": "C"},
            check=False,
            capture_output=True,
            text=True,
            timeout=60,
        )
        assert qualified_rect.returncode == 0, qualified_rect.stderr
        assert "reference_parity=PASS" in qualified_rect.stdout

        oversized_output = tmp_path / f"inline-stencil-over-limit-1248-{mode}.i64"
        oversized = subprocess.run(
            [os.fspath(demo), os.fspath(package), "1248", "1248", os.fspath(oversized_output)],
            cwd=demo.parent,
            env={"PATH": os.fspath(no_tools), "LANG": "C", "LC_ALL": "C"},
            check=False,
            capture_output=True,
            text=True,
            timeout=30,
        )
        assert oversized.returncode != 0
        assert "grid exceeds the package cell limit" in oversized.stderr
        assert "kernel execution failed" not in oversized.stderr
        assert not oversized_output.exists()

    unqualified_combinations = (
        (
            "inline-stencil-exact-segment",
            ["--kernels", "stencil5point", "--instruction-budget-mode", "exact-segment"],
        ),
        ("inline-stencil-other-kernel", ["--kernels", "conway"]),
        (
            "inline-stencil-selective-hp",
            ["--kernels", "stencil5point", "--selective-hp-cost-model"],
        ),
    )
    for output_name, options in unqualified_combinations:
        output = tmp_path / output_name
        unqualified = subprocess.run(
            [
                sys.executable,
                os.fspath(ROOT / "tools/build_compute_packages.py"),
                "--output",
                os.fspath(output),
                *options,
                "--inline-stencil-helper",
            ],
            check=False,
            capture_output=True,
            text=True,
            timeout=30,
        )
        assert unqualified.returncode == 2
        assert "requires" in unqualified.stderr
        assert not output.exists()


def test_native_host_api_runs_external_states_and_matches_toolkit(native_artifacts, tmp_path) -> None:
    _root, package_build, _api, demo, _contract = native_artifacts
    width, height = 9, 7
    output_path = tmp_path / "external-states.i64"
    result = subprocess.run(
        [os.fspath(demo), os.fspath(package_build.package_dir), str(width), str(height), os.fspath(output_path)],
        check=False,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert result.returncode == 0, result.stderr
    assert "reference_parity=PASS" in result.stdout
    assert "generations=20 resets=2 runs=2" in result.stdout
    count = width * height
    payload = output_path.read_bytes()
    assert len(payload) == count * 8 * 2
    actual = [
        _decode_i64(payload[offset * count * 8 : (offset + 1) * count * 8])
        for offset in range(2)
    ]
    with create_scientific_toolkit(backend="native") as toolkit:
        assert actual == _toolkit_states(toolkit, width, height, 10)


def test_native_host_api_enforces_buffer_and_numeric_domain_contract(native_artifacts) -> None:
    _root, package_build, _api, _demo, contract = native_artifacts
    result = subprocess.run(
        [os.fspath(contract), os.fspath(package_build.package_dir)],
        check=False,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert result.returncode == 0, result.stderr
    assert "SCIENTIFIC_HOST_CONTRACT=PASS" in result.stdout


def test_scientific_host_demo_runs_without_python_or_compiler(native_artifacts, tmp_path) -> None:
    bwrap = shutil.which("bwrap")
    if bwrap is None:
        pytest.skip("bubblewrap is unavailable")
    root, package_build, api_library, demo, _contract = native_artifacts
    fs = tmp_path / "minimal-root"
    for directory in ("app", "lib", "lib64", "proc", "dev", "tmp"):
        (fs / directory).mkdir(parents=True, exist_ok=True)
    shutil.copy2(demo, fs / "app/host-demo")
    shutil.copy2(api_library, fs / "app/libs3compute_host.so")
    package_root = fs / "app/package"
    shutil.copytree(package_build.package_dir, package_root)
    binaries = (fs / "app/host-demo", fs / "app/libs3compute_host.so")
    for binary in binaries:
        dependencies = subprocess.run(
            ["ldd", os.fspath(binary)], check=True, capture_output=True, text=True
        ).stdout
        for line in dependencies.splitlines():
            if "=>" in line:
                item = line.split("=>", 1)[1].strip().split()[0]
            elif line.strip().startswith("/"):
                item = line.strip().split()[0]
            else:
                continue
            dependency = Path(item)
            target = fs / os.fspath(dependency).lstrip("/")
            target.parent.mkdir(parents=True, exist_ok=True)
            if not target.exists():
                shutil.copy2(dependency.resolve(), target)
    # Minimal rootfs must contain no tools/compilers/headers; on usrmerge distros
    # (e.g. Ubuntu 26.04), ldd paths may resolve under /usr/lib* for libc only.
    assert not (fs / "usr" / "bin").exists()
    assert not (fs / "usr" / "include").exists()
    assert not (fs / "opt").exists()
    if (fs / "usr").exists():
        usr_files = [p for p in (fs / "usr").rglob("*") if p.is_file()]
        assert all(
            p.relative_to(fs / "usr").parts[0].startswith("lib") and ".so" in p.name
            for p in usr_files
        ), usr_files
    try:
        result = subprocess.run(
            [
                bwrap, "--ro-bind", os.fspath(fs), "/", "--proc", "/proc", "--dev", "/dev",
                "--tmpfs", "/tmp", "--chdir", "/app", "--clearenv",
                "--setenv", "PATH", "/no-tools", "--",
                "/app/host-demo", "/app/package", "9", "7", "/tmp/output.i64",
            ],
            check=False,
            capture_output=True,
            text=True,
            timeout=30,
        )
    except subprocess.CalledProcessError as error:
        pytest.skip(f"bubblewrap namespace unavailable: {error}")
    if result.returncode != 0 and "Operation not permitted" in result.stderr:
        pytest.skip("bubblewrap namespace is not permitted in this Cloud environment")
    assert result.returncode == 0, result.stderr
    assert "reference_parity=PASS" in result.stdout
