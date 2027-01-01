from __future__ import annotations

import hashlib
import os
import shutil
import subprocess
import sys
import tarfile
from pathlib import Path, PurePosixPath

import pytest

from bootstrap.s3 import S3ComputeRuntime
from labs.tooling.standalone import build_native_package
from examples.compute.cellular_automata_toolkit import create_cellular_toolkit

ROOT = Path(__file__).resolve().parents[1]
KERNELS = {
    "conway": ("conway.s3", "conway_step", 12, 8, 4),
    "highlife": ("conway.s3", "highlife_step", 12, 8, 4),
    "rule30": ("rule30_110.s3", "rule30_step", 32, 1, 8),
    "rule110": ("rule30_110.s3", "rule110_step", 32, 1, 8),
    "cyclic_ternary": ("cyclic_ternary.s3", "cyclic_ternary_step", 12, 8, 4),
}


def _build(tmp_path: Path, name: str, *, source: str | None = None, symbol: str | None = None):
    filename, default_symbol, _width, _height, _generations = KERNELS[name]
    kernel_source = source or (ROOT / "examples" / "compute" / filename).read_text(
        encoding="utf-8"
    )
    return build_native_package(
        kernel=name,
        source=kernel_source,
        symbol=symbol or default_symbol,
        destination=tmp_path / "build" / name,
    )


def _extract_archive(archive_path: Path, destination: Path) -> Path:
    destination.mkdir(parents=True)
    with tarfile.open(archive_path, "r:gz") as archive:
        for member in archive.getmembers():
            parts = PurePosixPath(member.name).parts
            assert len(parts) == 2
            assert parts[0] == archive_path.name.removesuffix(".tar.gz")
            assert member.isfile()
            output = destination.joinpath(*parts)
            output.parent.mkdir(parents=True, exist_ok=True)
            source = archive.extractfile(member)
            assert source is not None
            output.write_bytes(source.read())
            output.chmod(member.mode)
    return destination / archive_path.name.removesuffix(".tar.gz")


def _run_loader(package_dir: Path, width: int, height: int, generations: int):
    empty_path = package_dir.parent / "empty-path"
    empty_path.mkdir(exist_ok=True)
    env = {"PATH": os.fspath(empty_path), "LANG": "C", "LC_ALL": "C"}
    return subprocess.run(
        [os.fspath(package_dir / "s3-loader"), os.fspath(package_dir), str(width), str(height), str(generations)],
        cwd=package_dir,
        env=env,
        check=False,
        capture_output=True,
        text=True,
        timeout=20,
    )


def _seed(name: str, width: int, height: int) -> list[int]:
    count = width * height
    if name in {"conway", "highlife"}:
        return [int((i * 7 + 3) % 11 < 4) for i in range(count)]
    if name in {"rule30", "rule110"}:
        return [int(i == width // 2) for i in range(width)]
    return [(i * 5 + 1) % 3 for i in range(count)]


def _result_fields(stdout: str) -> dict[str, str]:
    line = next(line for line in stdout.splitlines() if line.startswith("S3_RESULT "))
    return dict(item.split("=", 1) for item in line.split()[1:])


def test_five_native_packages_match_toolkit_without_build_tools(tmp_path: Path) -> None:
    assert sys.byteorder == "little"
    runtime = S3ComputeRuntime(backend="native")
    try:
        builds = {}
        for name, (filename, symbol, _width, _height, _generations) in KERNELS.items():
            source = (ROOT / "examples" / "compute" / filename).read_text(encoding="utf-8")
            builds[name] = build_native_package(
                kernel=name,
                source=source,
                symbol=symbol,
                destination=tmp_path / "build" / name,
                runtime=runtime,
            )
    finally:
        runtime.close()

    assert builds["highlife"].compilation_cache_hit
    assert builds["rule110"].compilation_cache_hit
    assert all(build.archive_path.is_file() for build in builds.values())
    for build in builds.values():
        manifest = dict(
            line.split("=", 1)
            for line in (build.package_dir / "manifest.s3")
            .read_text(encoding="ascii")
            .splitlines()
        )
        assert manifest["format"] == "s3-native-package/2"
        assert manifest["instruction_budget_mode"] == "per-instruction"
        assert manifest["selective_hp_cost_model"] == "0"
        assert manifest["optimization"] == "O1"

    toolkit = create_cellular_toolkit(backend="native")
    try:
        for name, (_filename, _symbol, width, height, generations) in KERNELS.items():
            installed = _extract_archive(
                builds[name].archive_path, tmp_path / "target" / name
            )
            state = _seed(name, width, height)
            expected = toolkit.prepare(name, width, height, state).run(generations)
            expected_hash = hashlib.sha256(expected.tobytes()).hexdigest()
            run = _run_loader(installed, width, height, generations)
            assert run.returncode == 0, run.stderr
            fields = _result_fields(run.stdout)
            assert fields["kernel"] == name
            assert fields["state_sha256"] == expected_hash
            assert int(fields["ns_per_generation"]) >= 0
            assert int(fields["resident_bytes"]) > 0
    finally:
        toolkit.close()


@pytest.mark.skipif(
    not (sys.platform == "linux" and os.uname().machine == "x86_64"),
    reason="standalone native packages require Linux x86-64",
)
def test_new_loader_accepts_legacy_v1_manifest_without_mode_claims(
    tmp_path: Path,
) -> None:
    build = _build(tmp_path, "cyclic_ternary")
    legacy = tmp_path / "legacy-v1"
    shutil.copytree(build.package_dir, legacy)
    manifest_path = legacy / "manifest.s3"
    manifest_path.chmod(0o644)
    lines = [
        line
        for line in manifest_path.read_text(encoding="ascii").splitlines()
        if not line.startswith((
            "instruction_budget_mode=",
            "selective_hp_cost_model=",
            "optimization=",
        ))
    ]
    manifest_path.write_text(
        "\n".join(
            "format=s3-native-package/1"
            if line == "format=s3-native-package/2"
            else line
            for line in lines
        ) + "\n",
        encoding="ascii",
    )
    result = _run_loader(legacy, 12, 8, 3)
    assert result.returncode == 0, result.stderr
    assert "kernel=cyclic_ternary" in result.stdout


def test_package_rejects_tampering_architecture_and_invalid_bounds(tmp_path: Path) -> None:
    build = _build(tmp_path, "conway")
    tampered = tmp_path / "tampered"
    shutil.copytree(build.package_dir, tampered)
    library = tampered / "kernel.so"
    library.chmod(0o644)
    with library.open("ab") as stream:
        stream.write(b"changed")
    run = _run_loader(tampered, 12, 8, 1)
    assert run.returncode == 5
    assert "integrity check failed" in run.stderr

    incompatible = tmp_path / "incompatible"
    shutil.copytree(build.package_dir, incompatible)
    manifest = incompatible / "manifest.s3"
    manifest.chmod(0o644)
    manifest.write_text(
        manifest.read_text(encoding="ascii").replace(
            "arch=x86_64-linux-gnu", "arch=aarch64-linux-gnu"
        ),
        encoding="ascii",
    )
    run = _run_loader(incompatible, 12, 8, 1)
    assert run.returncode == 4
    assert "architecture is incompatible" in run.stderr

    incompatible_abi = tmp_path / "incompatible-abi"
    shutil.copytree(build.package_dir, incompatible_abi)
    manifest = incompatible_abi / "manifest.s3"
    manifest.chmod(0o644)
    manifest.write_text(
        manifest.read_text(encoding="ascii").replace(
            "wrapper_abi=s3-compute-grid-i64/1",
            "wrapper_abi=s3-compute-grid-i64/2",
        ),
        encoding="ascii",
    )
    run = _run_loader(incompatible_abi, 12, 8, 1)
    assert run.returncode == 6
    assert "ABI version is incompatible" in run.stderr

    run = _run_loader(build.package_dir, 0, 8, 1)
    assert run.returncode == 2
    run = _run_loader(build.package_dir, 12, 8, 1_000_001)
    assert run.returncode == 2
    run = _run_loader(build.package_dir, 16_777_217, 1, 1)
    assert run.returncode == 7
    assert "cell limit" in run.stderr


def test_checked_s3_trap_returns_controlled_loader_error(tmp_path: Path) -> None:
    source = """export fn trap_step(current: &[i64], width: i64, height: i64, next: &mut [i64]) -> i64:
    mut count: i64 = len(current)
    mut invalid: i64 = current[count]
    return invalid

fn main() -> i64:
    return 0
"""
    build = _build(tmp_path, "conway", source=source, symbol="trap_step")
    run = _run_loader(build.package_dir, 12, 8, 3)
    assert run.returncode == 9
    assert "checked S3 runtime trap at generation 0" in run.stderr


def test_native_kernel_library_has_no_external_shared_dependencies(tmp_path: Path) -> None:
    build = _build(tmp_path, "rule110")
    readelf = shutil.which("readelf")
    assert readelf is not None
    result = subprocess.run(
        [readelf, "--dynamic", str(build.package_dir / "kernel.so")],
        check=True,
        capture_output=True,
        text=True,
    )
    assert "(NEEDED)" not in result.stdout
    manifest = dict(
        line.split("=", 1)
        for line in (build.package_dir / "manifest.s3").read_text(encoding="ascii").splitlines()
    )
    assert manifest["library_sha256"] == hashlib.sha256(
        (build.package_dir / "kernel.so").read_bytes()
    ).hexdigest()
