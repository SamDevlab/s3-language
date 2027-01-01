from __future__ import annotations

import ctypes
import platform
import time
from array import array
from pathlib import Path

import pytest

import bootstrap.s3.backends.x86_64.toolchain as toolchain_mod
from bootstrap.s3.compute import S3ComputeRuntime
from bootstrap.s3.ffi import build_shared_library, build_shared_library_from_compilation
from bootstrap.s3.pipeline import compile_source

IS_NATIVE_HOST = platform.system() == "Linux" and platform.machine().lower() in {
    "x86_64",
    "amd64",
}

_FFI_SOURCE = """\
export fn add_scaled(a: i64, b: i64) -> i64:
    return a * 3 + b

fn main() -> i64:
    return 0
"""

_COMPUTE_SOURCE = """\
export fn fill_step(grid: &[i64], width: i64, height: i64, out: &mut [i64]) -> i64:
    mut i: i64 = 0
    while i < width * height:
        out[i] = grid[i] + 1
        i = i + 1
    return 0

fn main() -> i64:
    return 0
"""


@pytest.mark.skipif(not IS_NATIVE_HOST, reason="requires Linux x86-64 native toolchain")
def test_ffi_l3_cache_warm_hit_and_invalidation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cache_dir = tmp_path / "cache"
    monkeypatch.setenv("S3_NATIVE_CACHE", "1")
    monkeypatch.setenv("S3_NATIVE_CACHE_DIR", str(cache_dir))

    compilation = compile_source(_FFI_SOURCE, optimization="O1")
    out1 = tmp_path / "lib1.so"
    asm1 = tmp_path / "lib1.s"
    built1 = build_shared_library_from_compilation(compilation, out1, keep_assembly=asm1)
    assert built1.is_file()
    assert asm1.is_file()
    cached_so = list((cache_dir / "native_ffi_l3").glob("*.so"))
    cached_asm = list((cache_dir / "native_ffi_l3").glob("*.s"))
    assert len(cached_so) == 1
    assert len(cached_asm) == 1

    # Warm hit: must bypass generate_ffi_assembly / build_shared and run fast.
    out2 = tmp_path / "lib2.so"
    asm2 = tmp_path / "lib2.s"
    t0 = time.perf_counter()
    built2 = build_shared_library_from_compilation(compilation, out2, keep_assembly=asm2)
    warm_ms = (time.perf_counter() - t0) * 1000.0
    assert built2.is_file()
    assert asm2.read_text(encoding="utf-8") == asm1.read_text(encoding="utf-8")
    assert warm_ms < 50.0

    # Verify loaded shared library works end-to-end.
    lib = ctypes.CDLL(str(built2))
    fn = lib.add_scaled
    fn.argtypes = [ctypes.c_int64, ctypes.c_int64]
    fn.restype = ctypes.c_int64
    assert fn(4, 5) == 17

    # Warm hit via build_shared_library(source, ...) as well.
    out3 = tmp_path / "lib3.so"
    build_shared_library(_FFI_SOURCE, out3, optimization="O1")
    assert len(list((cache_dir / "native_ffi_l3").glob("*.so"))) == 2
    out4 = tmp_path / "lib4.so"
    build_shared_library(_FFI_SOURCE, out4, optimization="O1")
    assert out4.is_file()
    assert len(list((cache_dir / "native_ffi_l3").glob("*.so"))) == 2

    # Invalidation on max_instructions change, native_policy change, and compiler fingerprint bump.
    build_shared_library_from_compilation(
        compilation, tmp_path / "lib5.so", max_instructions=999_999
    )
    assert len(list((cache_dir / "native_ffi_l3").glob("*.so"))) == 3

    build_shared_library_from_compilation(
        compilation, tmp_path / "lib6.so", native_policy="compact-ea"
    )
    assert len(list((cache_dir / "native_ffi_l3").glob("*.so"))) == 4

    monkeypatch.setattr(toolchain_mod, "FFI_L3_CACHE_VERSION", "ffi_l3_test_bump")
    build_shared_library_from_compilation(compilation, tmp_path / "lib7.so")
    assert len(list((cache_dir / "native_ffi_l3").glob("*.so"))) == 5

    # Opt-out via S3_NATIVE_CACHE=0 writes no additional cache entries.
    monkeypatch.setenv("S3_NATIVE_CACHE", "0")
    build_shared_library_from_compilation(
        compilation, tmp_path / "lib8.so", max_instructions=777_777
    )
    assert len(list((cache_dir / "native_ffi_l3").glob("*.so"))) == 5


@pytest.mark.skipif(not IS_NATIVE_HOST, reason="requires Linux x86-64 native toolchain")
def test_compute_runtime_prepare_kernel_uses_ffi_l3_cache(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cache_dir = tmp_path / "compute_cache"
    monkeypatch.setenv("S3_NATIVE_CACHE", "1")
    monkeypatch.setenv("S3_NATIVE_CACHE_DIR", str(cache_dir))

    runtime = S3ComputeRuntime(backend="native")
    try:
        h1 = runtime.prepare_kernel(_COMPUTE_SOURCE, "fill_step")
        assert h1.preparation.native_codegen_ns > 0
        t0 = time.perf_counter()
        h2 = runtime.prepare_kernel(_COMPUTE_SOURCE, "fill_step")
        warm_ms = (time.perf_counter() - t0) * 1000.0
        assert h2.preparation.compilation_cache_hit is True
        assert h2.preparation.native_codegen_ns == 0
        assert h1._native_library is not h2._native_library
        assert warm_ms < 50.0

        inp = array("q", [1, 2, 3, 4])
        out = array("q", [0, 0, 0, 0])
        res = h2.execute(inp, 2, 2, out)
        assert res.status == 0
        assert list(out) == [2, 3, 4, 5]
    finally:
        runtime.close()
