"""Build self-contained native packages for the S3 Compute grid ABI."""

from __future__ import annotations

import gzip
import hashlib
import os
import re
import shutil
import stat
import subprocess
import tarfile
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path

from bootstrap.s3.compute import (
    COMPUTE_ABI_VERSION,
    DEFAULT_COMPUTE_MAX_INSTRUCTIONS,
    DEFAULT_MAX_CELLS,
    ComputeBackend,
    NativeKernelArtifact,
    S3ComputeRuntime,
)
from bootstrap.s3.backends.x86_64 import NativeToolchain


STANDALONE_PACKAGE_FORMAT = "s3-native-package/2"
STANDALONE_WRAPPER_ABI = "s3-compute-grid-i64/1"
STANDALONE_ARCH = "x86_64-linux-gnu"


@dataclass(frozen=True, slots=True)
class _KernelPackageContract:
    halo_columns: int
    halo_rows: int
    domain_minimum: int
    domain_maximum: int
    required_height: int | None = None


_KERNEL_PACKAGE_CONTRACTS = {
    "conway": _KernelPackageContract(0, 0, 0, 1),
    "highlife": _KernelPackageContract(0, 0, 0, 1),
    "rule30": _KernelPackageContract(1, 0, 0, 1, 1),
    "rule110": _KernelPackageContract(1, 0, 0, 1, 1),
    "cyclic_ternary": _KernelPackageContract(0, 0, 0, 2),
    "stencil5point": _KernelPackageContract(1, 1, 0, 255),
}
_PACKAGE_NAME = re.compile(r"^[a-z][a-z0-9_-]{0,31}$")
_SYMBOL_NAME = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_LOADER_SOURCE = (
    Path(__file__).resolve().parents[2]
    / "bootstrap"
    / "s3"
    / "standalone_loader.c"
)


class StandalonePackageError(RuntimeError):
    """Raised when a native S3 package cannot be built safely."""


@dataclass(frozen=True, slots=True)
class NativePackageBuild:
    kernel: str
    package_dir: Path
    archive_path: Path
    kernel_symbol: str
    entry_symbol: str
    source_sha256: str
    library_sha256: str
    loader_sha256: str
    library_bytes: int
    loader_bytes: int
    package_bytes: int
    archive_bytes: int
    build_ns: int
    compilation_cache_hit: bool
    instruction_budget_mode: str
    selective_hp_cost_model: bool
    optimization: str


def build_native_package(
    *,
    kernel: str,
    source: str,
    symbol: str,
    destination: Path,
    runtime: S3ComputeRuntime | None = None,
) -> NativePackageBuild:
    """Compile one trusted S3 grid kernel and package its native loader."""

    if not isinstance(kernel, str) or _PACKAGE_NAME.fullmatch(kernel) is None:
        raise ValueError("kernel name must be a lowercase package identifier")
    contract = _KERNEL_PACKAGE_CONTRACTS.get(kernel)
    if contract is None:
        raise ValueError(f"unsupported standalone kernel {kernel!r}")
    if not isinstance(source, str):
        raise TypeError("source must be S3 text")
    if not isinstance(symbol, str) or _SYMBOL_NAME.fullmatch(symbol) is None:
        raise ValueError("kernel symbol must be a C-compatible identifier")

    package_dir = Path(destination)
    archive_path = package_dir.with_name(package_dir.name + ".tar.gz")
    if package_dir.exists() or archive_path.exists():
        raise FileExistsError(
            f"package output already exists: {package_dir} or {archive_path}"
        )
    package_dir.parent.mkdir(parents=True, exist_ok=True)

    owns_runtime = runtime is None
    selected_runtime = runtime or S3ComputeRuntime(
        backend=ComputeBackend.NATIVE,
        optimization="O1",
        max_cells=DEFAULT_MAX_CELLS,
        max_instructions=DEFAULT_COMPUTE_MAX_INSTRUCTIONS,
    )
    if selected_runtime.backend is not ComputeBackend.NATIVE:
        raise ValueError("standalone packages require the native runtime")
    if selected_runtime.max_cells > DEFAULT_MAX_CELLS:
        raise ValueError("standalone packages cannot raise the V1 cell limit")
    if selected_runtime.max_instructions > DEFAULT_COMPUTE_MAX_INSTRUCTIONS:
        raise ValueError("standalone packages cannot raise the V1 instruction limit")
    instruction_budget_mode = _instruction_budget_label(
        selected_runtime.instruction_budget_mode
    )
    selective_hp_cost_model = selected_runtime.selective_hp_cost_model
    optimization = selected_runtime.optimization.value

    staging = Path(
        tempfile.mkdtemp(prefix=f".{kernel}-s3pkg-", dir=package_dir.parent)
    )
    started = time.perf_counter_ns()
    handle = None
    installed = False
    try:
        cache_before = selected_runtime.compilation_cache_info
        handle = selected_runtime.prepare_kernel(source, symbol)
        cache_hit = selected_runtime.compilation_cache_info.hits > cache_before.hits
        artifact = handle.export_native_artifact(staging / "kernel.so")
        handle.close()
        handle = None

        toolchain = NativeToolchain.detect()
        loader = staging / "s3-loader"
        _build_loader(toolchain.compiler, loader)
        library = staging / "kernel.so"
        _verify_no_shared_dependencies(library)

        library_sha256 = _sha256_file(library)
        loader_sha256 = _sha256_file(loader)
        source_sha256 = artifact.source_sha256
        manifest = _manifest_text(
            kernel=kernel,
            artifact=artifact,
            source_sha256=source_sha256,
            library_sha256=library_sha256,
            loader_sha256=loader_sha256,
            max_instructions=selected_runtime.max_instructions,
            instruction_budget_mode=instruction_budget_mode,
            selective_hp_cost_model=selective_hp_cost_model,
            optimization=optimization,
            max_cells=selected_runtime.max_cells,
            halo_cells=contract.halo_columns,
            halo_rows=contract.halo_rows,
            domain_minimum=contract.domain_minimum,
            domain_maximum=contract.domain_maximum,
        )
        (staging / "manifest.s3").write_text(
            manifest, encoding="ascii", newline="\n"
        )
        (staging / "README.txt").write_text(
            _package_readme(kernel, symbol, selected_runtime.max_instructions,
                            selected_runtime.max_cells,
                            contract.domain_minimum, contract.domain_maximum,
                            instruction_budget_mode, selective_hp_cost_model,
                            optimization),
            encoding="utf-8",
            newline="\n",
        )
        os.chmod(library, 0o444)
        os.chmod(loader, 0o755)
        os.chmod(staging / "manifest.s3", 0o444)
        os.chmod(staging / "README.txt", 0o444)

        os.replace(staging, package_dir)
        installed = True
        _write_reproducible_archive(package_dir, archive_path)
        elapsed = time.perf_counter_ns() - started
        library = package_dir / "kernel.so"
        loader = package_dir / "s3-loader"
        library_bytes = library.stat().st_size
        loader_bytes = loader.stat().st_size
        package_bytes = sum(item.stat().st_size for item in package_dir.iterdir())
        return NativePackageBuild(
            kernel=kernel,
            package_dir=package_dir,
            archive_path=archive_path,
            kernel_symbol=symbol,
            entry_symbol=artifact.entry_symbol,
            source_sha256=source_sha256,
            library_sha256=library_sha256,
            loader_sha256=loader_sha256,
            library_bytes=library_bytes,
            loader_bytes=loader_bytes,
            package_bytes=package_bytes,
            archive_bytes=archive_path.stat().st_size,
            build_ns=elapsed,
            compilation_cache_hit=cache_hit,
            instruction_budget_mode=instruction_budget_mode,
            selective_hp_cost_model=selective_hp_cost_model,
            optimization=optimization,
        )
    except BaseException:
        if staging.exists():
            shutil.rmtree(staging)
        if installed:
            shutil.rmtree(package_dir)
        raise
    finally:
        if handle is not None:
            handle.close()
        if owns_runtime:
            selected_runtime.close()


def _build_loader(compiler: str, output: Path) -> None:
    if not _LOADER_SOURCE.is_file():
        raise StandalonePackageError(f"loader source is missing: {_LOADER_SOURCE}")
    command = [
        compiler,
        "-std=c11",
        "-O2",
        "-D_FORTIFY_SOURCE=2",
        "-fstack-protector-strong",
        "-fPIE",
        "-pie",
        "-Wall",
        "-Wextra",
        "-Werror",
        os.fspath(_LOADER_SOURCE),
        "-Wl,-z,relro,-z,now",
        "-Wl,--build-id=none",
        "-ldl",
        "-o",
        os.fspath(output),
    ]
    try:
        completed = subprocess.run(
            command,
            capture_output=True,
            text=True,
            check=False,
            timeout=60,
        )
    except (OSError, subprocess.TimeoutExpired) as error:
        raise StandalonePackageError(f"native loader build failed: {error}") from error
    if completed.returncode != 0:
        details = completed.stderr.strip() or completed.stdout.strip()
        raise StandalonePackageError(
            f"native loader compiler exited {completed.returncode}: {details}"
        )


def _verify_no_shared_dependencies(library: Path) -> None:
    readelf = shutil.which("readelf")
    if readelf is None:
        raise StandalonePackageError(
            "readelf is required to verify the kernel has no DT_NEEDED libraries"
        )
    try:
        completed = subprocess.run(
            [readelf, "--dynamic", os.fspath(library)],
            capture_output=True,
            text=True,
            check=False,
            timeout=10,
        )
    except (OSError, subprocess.TimeoutExpired) as error:
        raise StandalonePackageError(f"kernel dependency check failed: {error}") from error
    if completed.returncode != 0:
        details = completed.stderr.strip() or completed.stdout.strip()
        raise StandalonePackageError(f"readelf failed: {details}")
    if "(NEEDED)" in completed.stdout:
        raise StandalonePackageError(
            "generated S3 kernel depends on an external shared library"
        )


def _manifest_text(
    *,
    kernel: str,
    artifact: NativeKernelArtifact,
    source_sha256: str,
    library_sha256: str,
    loader_sha256: str,
    max_instructions: int,
    instruction_budget_mode: str,
    selective_hp_cost_model: bool,
    optimization: str,
    max_cells: int,
    halo_cells: int,
    halo_rows: int,
    domain_minimum: int,
    domain_maximum: int,
) -> str:
    lines = (
        ("format", STANDALONE_PACKAGE_FORMAT),
        ("abi", artifact.abi_version),
        ("wrapper_abi", STANDALONE_WRAPPER_ABI),
        ("arch", STANDALONE_ARCH),
        ("kernel", kernel),
        ("kernel_symbol", artifact.kernel_symbol),
        ("entry_symbol", artifact.entry_symbol),
        ("instruction_limit", str(max_instructions)),
        ("instruction_budget_mode", instruction_budget_mode),
        ("selective_hp_cost_model", "1" if selective_hp_cost_model else "0"),
        ("optimization", optimization),
        ("max_cells", str(max_cells)),
        ("halo_cells", str(halo_cells)),
        ("halo_rows", str(halo_rows)),
        ("domain_min", str(domain_minimum)),
        ("domain_max", str(domain_maximum)),
        ("source_sha256", source_sha256),
        ("library", "kernel.so"),
        ("library_sha256", library_sha256),
        ("loader", "s3-loader"),
        ("loader_sha256", loader_sha256),
    )
    if any("\n" in value or "\r" in value for _, value in lines):
        raise StandalonePackageError("manifest values cannot contain newlines")
    return "".join(f"{key}={value}\n" for key, value in lines)


def _instruction_budget_label(value: object) -> str:
    normalized = getattr(value, "value", value)
    if normalized is None:
        return "per-instruction"
    if normalized not in {"per-instruction", "exact-segment", "loop-hybrid"}:
        raise ValueError("unsupported instruction budget mode for standalone package")
    return str(normalized)


def _package_readme(
    kernel: str,
    symbol: str,
    max_instructions: int,
    max_cells: int,
    domain_minimum: int,
    domain_maximum: int,
    instruction_budget_mode: str,
    selective_hp_cost_model: bool,
    optimization: str,
) -> str:
    seed = (
        "the center cell is alive and all other cells are dead"
        if kernel in {"rule30", "rule110"}
        else "cell i is (i * 7 + 3) % 11 < 4"
        if kernel in {"conway", "highlife"}
        else "cell i is (i * 5 + 1) % 3"
        if kernel == "cyclic_ternary"
        else "cell i is (i * 37 + 11) % 256"
    )
    halo = (
        "One zero-valued cell is added at each line edge; the loader strips "
        "those halo cells from the returned state."
        if kernel in {"rule30", "rule110"}
        else "A one-cell zero halo surrounds the matrix; only the logical interior is returned."
        if kernel == "stencil5point"
        else "No halo is used."
    )
    stencil_note = (
        "The stencil replaces missing edge neighbors with zero and rounds the five-value integer mean to nearest, with ties up.\n\n"
        if kernel == "stencil5point"
        else "\n"
    )
    return (
        "S3 standalone native package v2\n"
        f"Kernel: {kernel}\n"
        f"S3 symbol: {symbol}\n"
        f"ABI: {COMPUTE_ABI_VERSION} / {STANDALONE_WRAPPER_ABI}\n"
        f"Architecture: {STANDALONE_ARCH}\n"
        f"Optimization: {optimization}\n"
        f"Instruction budget mode: {instruction_budget_mode}\n"
        f"Selective HP cost model: {'enabled' if selective_hp_cost_model else 'disabled'}\n"
        f"Seed: {seed}.\n"
        f"{halo}\n\n"
        f"Input values must be in [{domain_minimum}, {domain_maximum}].\n"
        f"{stencil_note}"
        "Run from this directory:\n"
        "  ./s3-loader . WIDTH HEIGHT GENERATIONS\n\n"
        f"Limits: {max_cells} cells and {max_instructions} S3 instructions "
        "per generation. Rule 30 and Rule 110 require HEIGHT=1.\n"
        "The target needs Linux x86-64, glibc, the system dynamic loader, and "
        "/proc/self/exe. It does not need Python, GCC, an assembler, or a linker.\n\n"
        "Trust boundary: use only packages built from trusted S3 source. SHA-256 "
        "checks detect file changes relative to this manifest but do not authenticate "
        "the publisher. This loader is not a sandbox for untrusted native code.\n"
    )


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _write_reproducible_archive(package_dir: Path, archive_path: Path) -> None:
    if archive_path.exists():
        raise FileExistsError(archive_path)
    entries = sorted(package_dir.iterdir(), key=lambda path: path.name)
    try:
        with archive_path.open("xb") as raw_file:
            with gzip.GzipFile(
                filename="",
                mode="wb",
                fileobj=raw_file,
                mtime=0,
            ) as gzip_file:
                with tarfile.open(fileobj=gzip_file, mode="w") as archive:
                    for path in entries:
                        if not path.is_file() or path.is_symlink():
                            raise StandalonePackageError(
                                f"package entry must be a regular file: {path.name}"
                            )
                        metadata = path.stat()
                        info = tarfile.TarInfo(
                            f"{package_dir.name}/{path.name}"
                        )
                        info.size = metadata.st_size
                        info.mode = stat.S_IMODE(metadata.st_mode)
                        info.uid = 0
                        info.gid = 0
                        info.uname = ""
                        info.gname = ""
                        info.mtime = 0
                        with path.open("rb") as stream:
                            archive.addfile(info, stream)
    except BaseException:
        try:
            archive_path.unlink()
        except FileNotFoundError:
            pass
        raise
