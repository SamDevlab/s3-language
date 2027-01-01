"""Linux x86-64 assembler/linker discovery and subprocess execution."""

from __future__ import annotations

import hashlib
import os
import platform
import shutil
import subprocess
import tempfile
import uuid
from collections import OrderedDict
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from threading import Lock

from ...diagnostics import DiagnosticCode
from .diagnostics import NativePlatformError, NativeToolchainError

FFI_L3_CACHE_VERSION = "ffi_l3_v2"
_COMPILER_ROOT = Path(__file__).resolve().parents[2]
_ASSEMBLY_DIGEST_LOCK = Lock()
_ASSEMBLY_DIGEST_CACHE: OrderedDict[int, tuple[object, str]] = OrderedDict()


def _cache_disabled() -> bool:
    return os.environ.get("S3_NATIVE_CACHE", "1").strip().lower() in {"0", "false", "no", "off"}


def _elf_cache_dir() -> Path | None:
    if _cache_disabled():
        return None
    override = os.environ.get("S3_NATIVE_CACHE_DIR", "").strip()
    if override:
        return Path(override)
    return Path.home() / ".cache" / "s3" / "native_elf_l3"


def _ffi_cache_dir() -> Path | None:
    if _cache_disabled():
        return None
    override = os.environ.get("S3_NATIVE_CACHE_DIR", "").strip()
    if override:
        return Path(override) / "native_ffi_l3"
    return Path.home() / ".cache" / "s3" / "native_ffi_l3"


@lru_cache(maxsize=1)
def _compiler_source_digest() -> str:
    hasher = hashlib.sha256()
    if _COMPILER_ROOT.is_dir():
        for path in sorted(_COMPILER_ROOT.rglob("*.py")):
            rel = path.relative_to(_COMPILER_ROOT).as_posix()
            hasher.update(rel.encode("utf-8"))
            hasher.update(b"\0")
            try:
                hasher.update(path.read_bytes())
            except OSError:
                continue
            hasher.update(b"\0")
    return hasher.hexdigest()


def compiler_fingerprint() -> str:
    """Return a stable digest covering S3 compiler sources and target host mode."""
    hasher = hashlib.sha256()
    hasher.update(FFI_L3_CACHE_VERSION.encode("utf-8"))
    hasher.update(b"\0")
    hasher.update(_compiler_source_digest().encode("utf-8"))
    hasher.update(
        f"\0{platform.system()}\0{platform.machine()}\0"
        f"{os.environ.get('S3_HP_EXACT_SEGMENT_MODE', '')}\0"
        f"{os.environ.get('S3_HP_BACKEND_VERSION', '')}".encode("utf-8")
    )
    return hasher.hexdigest()


def assembly_program_digest(program: object) -> str:
    """Return a canonical SHA-256 digest of an AssemblyProgram, memoized by identity."""
    program_id = id(program)
    with _ASSEMBLY_DIGEST_LOCK:
        cached = _ASSEMBLY_DIGEST_CACHE.get(program_id)
        if cached is not None and cached[0] is program:
            _ASSEMBLY_DIGEST_CACHE.move_to_end(program_id)
            return cached[1]
    hasher = hashlib.sha256()
    hasher.update(f"{getattr(program, 'version', '')}\0".encode("utf-8"))
    for static in getattr(program, "static_strings", ()):
        hasher.update(f"{static.string_id}:{static.value!r}\0".encode("utf-8"))
    for fn in getattr(program, "functions", ()):
        hasher.update(fn.render().encode("utf-8"))
        hasher.update(
            f"\0{fn.return_type.value}\0{int(fn.external)}\0{int(fn.exported)}\0"
            f"{fn.reference_targets!r}\0{fn.reference_storage_sizes!r}\0{fn.slice_registers!r}\0".encode("utf-8")
        )
    digest = hasher.hexdigest()
    with _ASSEMBLY_DIGEST_LOCK:
        _ASSEMBLY_DIGEST_CACHE[program_id] = (program, digest)
        _ASSEMBLY_DIGEST_CACHE.move_to_end(program_id)
        while len(_ASSEMBLY_DIGEST_CACHE) > 64:
            _ASSEMBLY_DIGEST_CACHE.popitem(last=False)
    return digest


def _store_cached_elf(cache_path: Path, produced: Path, *, mode: int | None = None) -> None:
    try:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = cache_path.with_name(f".{cache_path.name}.{os.getpid()}.{uuid.uuid4().hex}.tmp")
        shutil.copy2(produced, tmp_path)
        if mode is not None:
            tmp_path.chmod(mode)
        os.replace(tmp_path, cache_path)
    except OSError:
        pass


def _store_cached_text(cache_path: Path, content: str) -> None:
    try:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = cache_path.with_name(f".{cache_path.name}.{os.getpid()}.{uuid.uuid4().hex}.tmp")
        tmp_path.write_text(content, encoding="utf-8", newline="\n")
        os.replace(tmp_path, cache_path)
    except OSError:
        pass


def load_cached_ffi_artifact(
    cache_key: str,
    output: Path,
    *,
    keep_assembly: Path | None = None,
) -> bool:
    """Copy a cached FFI shared library (and optional assembly) to target paths."""
    cache_dir = _ffi_cache_dir()
    if cache_dir is None:
        return False
    resolved_output = output.resolve()
    resolved_assembly = keep_assembly.resolve() if keep_assembly is not None else None
    if resolved_assembly is not None and resolved_assembly == resolved_output:
        raise NativeToolchainError("assembly and executable outputs must be different paths")
    cached_so = cache_dir / f"{cache_key}.so"
    cached_asm = cache_dir / f"{cache_key}.s"
    if not cached_so.is_file():
        return False
    if resolved_assembly is not None and not cached_asm.is_file():
        return False
    try:
        resolved_output.parent.mkdir(parents=True, exist_ok=True)
        if resolved_assembly is not None:
            resolved_assembly.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(cached_asm, resolved_assembly)
        shutil.copy2(cached_so, resolved_output)
        return resolved_output.is_file()
    except OSError:
        return False


def store_cached_ffi_artifact(cache_key: str, output: Path, assembly: str) -> None:
    """Store a built FFI shared library and its GNU assembly under the L3 cache."""
    cache_dir = _ffi_cache_dir()
    if cache_dir is None or not output.is_file():
        return
    # Store assembly text before the .so marker so keep_assembly hits never see partial entries.
    _store_cached_text(cache_dir / f"{cache_key}.s", assembly)
    _store_cached_elf(cache_dir / f"{cache_key}.so", output)


def alias_cached_ffi_artifact(source_key: str, target_key: str) -> None:
    """Mirror an existing cached FFI entry under an additional cache key."""
    cache_dir = _ffi_cache_dir()
    if cache_dir is None or source_key == target_key:
        return
    src_so = cache_dir / f"{source_key}.so"
    src_asm = cache_dir / f"{source_key}.s"
    if not src_so.is_file() or not src_asm.is_file():
        return
    try:
        _store_cached_elf(cache_dir / f"{target_key}.s", src_asm)
        _store_cached_elf(cache_dir / f"{target_key}.so", src_so)
    except OSError:
        pass


@dataclass(frozen=True, slots=True)
class NativeToolchain:
    compiler: str
    assembler: str | None
    linker: str | None

    @classmethod
    def detect(cls) -> NativeToolchain:
        system = platform.system()
        machine = platform.machine().lower()
        if system != "Linux" or machine not in {"x86_64", "amd64"}:
            raise NativePlatformError(
                "native build requires a Linux x86-64 host; "
                f"detected {system} {platform.machine()}"
            )
        compiler = next(
            (
                path
                for command in ("cc", "gcc", "clang")
                if (path := shutil.which(command)) is not None
            ),
            None,
        )
        if compiler is None:
            raise NativeToolchainError(
                "no GNU assembly driver found; install cc, gcc, or clang",
                diagnostic_code=DiagnosticCode.TOOLCHAIN_NOT_FOUND,
            )
        return cls(compiler, shutil.which("as"), shutil.which("ld"))

    def build(
        self,
        assembly: str,
        output: Path,
        *,
        keep_assembly: Path | None = None,
    ) -> Path:
        output = output.resolve()
        output.parent.mkdir(parents=True, exist_ok=True)
        cache_dir = _elf_cache_dir()
        cache_path: Path | None = None
        if cache_dir is not None:
            key = hashlib.sha256(
                f"exe_v2\0{self.compiler}\0".encode("utf-8") + assembly.encode("utf-8")
            ).hexdigest()
            cache_path = cache_dir / f"{key}.elf"
            if cache_path.is_file():
                try:
                    if keep_assembly is not None:
                        source_path = keep_assembly.resolve()
                        if source_path == output:
                            raise NativeToolchainError(
                                "assembly and executable outputs must be different paths"
                            )
                        source_path.parent.mkdir(parents=True, exist_ok=True)
                        source_path.write_text(assembly, encoding="utf-8", newline="\n")
                    shutil.copy2(cache_path, output)
                    output.chmod(output.stat().st_mode | 0o111)
                    return output
                except OSError:
                    pass
        if keep_assembly is not None:
            source_path = keep_assembly.resolve()
            if source_path == output:
                raise NativeToolchainError(
                    "assembly and executable outputs must be different paths"
                )
            source_path.parent.mkdir(parents=True, exist_ok=True)
            source_path.write_text(assembly, encoding="utf-8", newline="\n")
            self._invoke(source_path, output)
        else:
            with tempfile.TemporaryDirectory(prefix="s3-native-") as temporary:
                source_path = Path(temporary) / "program.s"
                source_path.write_text(assembly, encoding="utf-8", newline="\n")
                self._invoke(source_path, output)
        if cache_path is not None:
            _store_cached_elf(cache_path, output, mode=output.stat().st_mode | 0o111)
        return output

    def build_shared(
        self,
        assembly: str,
        output: Path,
        *,
        extra_objects: tuple[Path, ...] = (),
        keep_assembly: Path | None = None,
    ) -> Path:
        """Assemble and link a real Linux shared object for FFI clients."""

        output = output.resolve()
        output.parent.mkdir(parents=True, exist_ok=True)
        cache_dir = _elf_cache_dir()
        cache_path: Path | None = None
        if cache_dir is not None:
            hasher = hashlib.sha256()
            hasher.update(f"shared_v2\0{self.compiler}\0".encode("utf-8"))
            hasher.update(assembly.encode("utf-8"))
            try:
                for extra in extra_objects:
                    hasher.update(b"\0extra:")
                    hasher.update(extra.resolve().read_bytes())
                cache_path = cache_dir / f"{hasher.hexdigest()}.so"
                if cache_path.is_file():
                    shutil.copy2(cache_path, output)
                    if keep_assembly is not None:
                        keep_assembly.parent.mkdir(parents=True, exist_ok=True)
                        keep_assembly.write_text(assembly, encoding="utf-8", newline="\n")
                    if output.is_file():
                        return output
            except OSError:
                cache_path = None
        with tempfile.TemporaryDirectory(prefix="s3-ffi-") as temporary:
            source_path = Path(temporary) / "program.s"
            source_path.write_text(assembly, encoding="utf-8", newline="\n")
            object_path = Path(temporary) / "program.o"
            self._compile_assembly(source_path, object_path)
            command = [
                self.compiler,
                "-shared",
                "-nostdlib",
                "-Wl,--build-id=none",
                "-Wl,-z,noseparate-code",
                "-Wl,-z,norelro",
                "-Wl,--strip-all",
                str(object_path),
            ]
            command.extend(str(path.resolve()) for path in extra_objects)
            command.extend(("-o", str(output)))
            self._run_command(command, cwd=Path(temporary))
        if keep_assembly is not None:
            keep_assembly.parent.mkdir(parents=True, exist_ok=True)
            keep_assembly.write_text(assembly, encoding="utf-8", newline="\n")
        if not output.is_file():
            raise NativeToolchainError("shared linker reported success without an output file")
        if cache_path is not None:
            _store_cached_elf(cache_path, output)
        return output

    def _compile_assembly(self, source: Path, object_path: Path) -> None:
        self._run_command(
            [self.compiler, "-x", "assembler", "-c", str(source), "-o", str(object_path)],
            cwd=source.parent,
        )

    def _run_command(self, command: list[str], *, cwd: Path) -> None:
        try:
            completed = subprocess.run(command, cwd=str(cwd), check=False, capture_output=True, text=True, shell=False, timeout=30.0)
        except (OSError, subprocess.TimeoutExpired) as error:
            raise NativeToolchainError(f"native toolchain command failed: {error}") from error
        if completed.returncode != 0:
            details = completed.stderr.strip() or completed.stdout.strip()
            raise NativeToolchainError(f"native toolchain failed with status {completed.returncode}: {details}")

    def _invoke(self, source: Path, output: Path, *, timeout: float = 30.0) -> None:
        obj_name = source.with_suffix(".o").name
        
        compile_command = [
            self.compiler,
            "-x",
            "assembler",
            "-c",
            source.name,
            "-o",
            obj_name,
        ]
        
        link_command = [
            self.compiler,
            "-nostdlib",
            "-no-pie",
            "-Wl,--build-id=none",
            "-Wl,-z,noseparate-code",
            "-Wl,-z,norelro",
            obj_name,
            "-o",
            str(output),
        ]
        
        for command in (compile_command, link_command):
            try:
                completed = subprocess.run(
                    command,
                    cwd=str(source.parent),
                    check=False,
                    capture_output=True,
                    text=True,
                    shell=False,
                    timeout=timeout,
                )
            except subprocess.TimeoutExpired as error:
                raise NativeToolchainError(
                    f"native toolchain '{self.compiler}' timed out after {timeout}s"
                ) from error
            except OSError as error:
                raise NativeToolchainError(
                    f"could not start native toolchain '{self.compiler}': {error}"
                ) from error
            if completed.returncode != 0:
                details = completed.stderr.strip() or completed.stdout.strip()
                raise NativeToolchainError(
                    f"native assembler/linker failed with status "
                    f"{completed.returncode}: {details}",
                    diagnostic_context={
                        "exit_code": completed.returncode,
                        "notes": (details,) if details else (),
                    },
                )

        if not output.is_file():
            raise NativeToolchainError(
                "native assembler/linker reported success without an output file"
            )
        output.chmod(output.stat().st_mode | 0o111)

    def run(
        self,
        executable: Path,
        *,
        check: bool = False,
        timeout: float = 30.0,
    ) -> subprocess.CompletedProcess[str]:
        executable = executable.resolve()
        if not executable.is_file():
            raise NativeToolchainError(
                f"native executable does not exist: {executable}"
            )
        try:
            completed = subprocess.run(
                [os.fspath(executable)],
                check=False,
                capture_output=True,
                text=True,
                shell=False,
                timeout=timeout,
            )
        except subprocess.TimeoutExpired as error:
            raise NativeToolchainError(
                f"native executable timed out after {timeout}s: '{executable}'"
            ) from error
        except OSError as error:
            raise NativeToolchainError(
                f"could not execute native program '{executable}': {error}"
            ) from error
        if check and completed.returncode != 0:
            details = completed.stderr.strip() or completed.stdout.strip()
            raise NativeToolchainError(
                f"native program exited with status {completed.returncode}: "
                f"{details}",
                diagnostic_context={
                    "exit_code": completed.returncode,
                    "notes": (details,) if details else (),
                },
            )
        return completed

