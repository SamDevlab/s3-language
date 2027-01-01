from __future__ import annotations

import os
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

import pytest


REPO_ROOT = Path(__file__).resolve().parents[1]


def _materialize_installed_package(dest_site: Path) -> None:
    """Build and unpack the distribution declared by pyproject.toml into dest_site.

    Uses setuptools.build_meta.build_wheel when `wheel` is installed; otherwise
    falls back to setuptools' pyproject.toml `build_py` (the exact same package
    discovery and package-data copy step that feeds bdist_wheel, 100% offline).
    """
    setuptools = pytest.importorskip("setuptools")
    dest_site.mkdir(parents=True, exist_ok=True)

    try:
        import wheel  # noqa: F401
        from setuptools import build_meta
    except ImportError:
        from setuptools.config.pyprojecttoml import apply_configuration

        dist = setuptools.Distribution({"script_name": "pyproject.toml"})
        old_cwd = Path.cwd()
        try:
            os.chdir(REPO_ROOT)
            apply_configuration(dist, REPO_ROOT / "pyproject.toml")
            cmd = dist.get_command_obj("build_py")
            cmd.build_lib = str(dest_site)
            cmd.ensure_finalized()
            cmd.run()
        finally:
            os.chdir(old_cwd)
        return

    wheel_dir = dest_site.parent / "wheels"
    wheel_dir.mkdir(parents=True, exist_ok=True)
    old_cwd = Path.cwd()
    try:
        os.chdir(REPO_ROOT)
        wheel_name = build_meta.build_wheel(str(wheel_dir))
    finally:
        os.chdir(old_cwd)
    with zipfile.ZipFile(wheel_dir / wheel_name) as archive:
        archive.extractall(dest_site)


@pytest.mark.s3_native
def test_installed_wheel_loads_stdlib_and_compiles_native_host_api(
    tmp_path: Path,
) -> None:
    if sys.platform != "linux":
        pytest.skip("Linux x86-64 native host ABI compilation test")
    gcc = shutil.which("gcc")
    if gcc is None:
        pytest.skip("gcc not available")

    site_dir = tmp_path / "installed_site"
    _materialize_installed_package(site_dir)

    # 1. Verify stdlib (including s3.v1.science) loads purely from installed_site
    #    with cwd outside the repository checkout.
    env = os.environ.copy()
    env["PYTHONPATH"] = str(site_dir)
    probe = subprocess.run(
        [
            sys.executable,
            "-I",
            "-c",
            (
                "import sys; sys.path.insert(0, sys.argv[1]); "
                "from pathlib import Path; "
                "import bootstrap.s3 as pkg; "
                "from bootstrap.s3.pipeline import compile_sources; "
                "from bootstrap.s3.ir_emulator import execute_ir; "
                "stdlib_root = Path(sys.argv[1]) / 'stdlib' / 's3' / 'v1'; "
                "module_files = tuple(sorted(p for p in stdlib_root.glob('*.s3') if p.name != '__init__.s3')); "
                "assert (stdlib_root / 'science.s3').is_file() and len(module_files) == 8, f'expected 8 packaged S3 modules under {stdlib_root}, found {[p.name for p in module_files]}'; "
                "sources = {f's3/v1/{p.name}': p.read_text(encoding='utf-8') for p in module_files}; "
                "sources['main.s3'] = 'module main\\nfrom s3.v1.core import clamp_tryte\\nfn main() -> tryte:\\n    return clamp_tryte(8, 0, 4)\\n'; "
                "assert execute_ir(compile_sources(sources).ir) == 4, 'packaged standard-library sources did not compile and execute'; "
                "print(Path(pkg.__file__).resolve().parent)"
            ),
            str(site_dir),
        ],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        check=False,
        timeout=60,
    )
    assert probe.returncode == 0, probe.stderr or probe.stdout
    installed_bootstrap_s3 = Path(probe.stdout.strip())
    assert installed_bootstrap_s3.is_relative_to(site_dir)

    # 2. Compile libs3compute_host.so directly from installed_site/bootstrap/s3
    #    (fails if standalone_loader.c, compute_host.h, or compute_host_api.inc is missing).
    dist_dir = tmp_path / "dist"
    dist_dir.mkdir(parents=True, exist_ok=True)
    host_lib = dist_dir / "libs3compute_host.so"
    compile_lib = subprocess.run(
        [
            gcc,
            "-std=c11",
            "-O2",
            "-D_FORTIFY_SOURCE=2",
            "-DS3_COMPUTE_HOST_API_LIBRARY",
            "-fstack-protector-strong",
            "-fPIC",
            "-fvisibility=hidden",
            "-shared",
            "-Wall",
            "-Wextra",
            "-Werror",
            str(installed_bootstrap_s3 / "standalone_loader.c"),
            "-ldl",
            "-o",
            str(host_lib),
        ],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=False,
        timeout=60,
    )
    assert compile_lib.returncode == 0, compile_lib.stderr or compile_lib.stdout
    assert host_lib.is_file()

    # 3. Build stencil5point with repository tooling, then run it against the
    #    host API library built from the installed wheel.
    pkg_parent = dist_dir / "packages"
    pkg_parent.mkdir(parents=True, exist_ok=True)
    build_pkg = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "tools" / "build_compute_packages.py"),
            "--kernels",
            "stencil5point",
            "--output",
            str(pkg_parent),
        ],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        check=False,
        timeout=120,
    )
    assert build_pkg.returncode == 0, build_pkg.stderr or build_pkg.stdout
    pkg_dest = pkg_parent / "stencil5point"

    demo_bin = dist_dir / "scientific_host_demo"
    compile_demo = subprocess.run(
        [
            gcc,
            "-O2",
            f"-I{installed_bootstrap_s3}",
            f"-I{REPO_ROOT / 'examples' / 'compute'}",
            str(REPO_ROOT / "examples" / "compute" / "scientific_host_demo.c"),
            str(REPO_ROOT / "examples" / "compute" / "scientific_stencil_reference.c"),
            f"-L{dist_dir}",
            "-ls3compute_host",
            "-Wl,-rpath,$ORIGIN",
            "-o",
            str(demo_bin),
        ],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=False,
        timeout=60,
    )
    assert compile_demo.returncode == 0, compile_demo.stderr or compile_demo.stdout

    run_demo = subprocess.run(
        [str(demo_bin), str(pkg_dest), "16", "16", str(dist_dir / "output.i64")],
        cwd=dist_dir,
        capture_output=True,
        text=True,
        check=False,
        timeout=60,
    )
    assert run_demo.returncode == 0, run_demo.stderr or run_demo.stdout
    assert "reference_parity=PASS" in run_demo.stdout
