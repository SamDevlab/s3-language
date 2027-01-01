"""Genuine S3-language compiled native GF(2)[x]/(x^W - 1) circulant CA runtime (V4)."""

from __future__ import annotations

import ctypes
import hashlib
import subprocess
import tempfile
import time
from array import array
from pathlib import Path
from typing import Sequence

from bootstrap.s3.backends.x86_64 import NativeToolchain, X8664Backend
from bootstrap.s3.backends.x86_64.backend import SCIENTIFIC_MAX_INSTRUCTIONS
from bootstrap.s3.pipeline import OptimizationLevel, compile_source
from labs.predictive.predictive_compute import PredictiveCertificate, PredictiveExecutionResult
from bootstrap.s3.predictive_verifier import CorrectnessClass

_S3_GF2_SOURCE_PATH = Path(__file__).resolve().parents[2] / "examples" / "horizons_v4" / "s3_gf2_circulant.s3"


def _to_signed_i64(u: int) -> int:
    u &= 0xFFFFFFFFFFFFFFFF
    return u - 0x10000000000000000 if (u & 0x8000000000000000) else u


def _from_signed_i64(s: int) -> int:
    return s & 0xFFFFFFFFFFFFFFFF


class S3CompiledGF2Library:
    """Compiles and caches S3-language GF(2) circulant & conventional kernels natively."""

    def __init__(self, source_path: Path | None = None, cache_dir: Path | None = None) -> None:
        self.source_path = source_path or _S3_GF2_SOURCE_PATH
        self.cache_dir = cache_dir or (Path(tempfile.gettempdir()) / "s3_gf2_s3_cache")
        self._lib: ctypes.CDLL | None = None
        self._so_path: Path | None = None
        self._last_compile_metrics: dict[str, object] = {}

    def ensure_compiled(self, *, force_recompile: bool = False) -> dict[str, object]:
        if self._lib is not None and not force_recompile:
            return dict(self._last_compile_metrics, memory_cache_hit=True)

        source_text = self.source_path.read_text(encoding="utf-8")
        digest = hashlib.sha256(
            f"{source_text}|budget={SCIENTIFIC_MAX_INSTRUCTIONS}|O1".encode("utf-8")
        ).hexdigest()[:16]
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        so_path = self.cache_dir / f"libs3_gf2_circulant_{digest}.so"
        s_path = self.cache_dir / f"s3_gf2_circulant_{digest}.s"

        if so_path.exists() and not force_recompile:
            t0 = time.perf_counter_ns()
            lib = ctypes.CDLL(str(so_path))
            self._configure_signatures(lib)
            self._lib = lib
            self._so_path = so_path
            metrics = {
                "memory_cache_hit": False,
                "disk_cache_hit": True,
                "s3_compile_ms": 0.0,
                "gcc_link_ms": 0.0,
                "dlopen_ms": (time.perf_counter_ns() - t0) / 1e6,
                "so_path": str(so_path),
            }
            self._last_compile_metrics = metrics
            return dict(metrics)

        NativeToolchain.detect()
        t_comp0 = time.perf_counter_ns()
        comp = compile_source(source_text, optimization=OptimizationLevel.O1)
        _, asm_prog = comp.require_ordinary_artifacts()
        asm_text = X8664Backend.scientific(max_instructions=SCIENTIFIC_MAX_INSTRUCTIONS)._generate_ffi(asm_prog)
        t_comp1 = time.perf_counter_ns()

        s_path.write_text(asm_text, encoding="utf-8")
        t_gcc0 = time.perf_counter_ns()
        subprocess.run(
            ["gcc", "-shared", "-fPIC", "-O2", str(s_path), "-o", str(so_path)],
            check=True,
        )
        t_gcc1 = time.perf_counter_ns()

        t_dl0 = time.perf_counter_ns()
        lib = ctypes.CDLL(str(so_path))
        self._configure_signatures(lib)
        t_dl1 = time.perf_counter_ns()

        self._lib = lib
        self._so_path = so_path
        metrics = {
            "memory_cache_hit": False,
            "disk_cache_hit": False,
            "s3_compile_ms": (t_comp1 - t_comp0) / 1e6,
            "gcc_link_ms": (t_gcc1 - t_gcc0) / 1e6,
            "dlopen_ms": (t_dl1 - t_dl0) / 1e6,
            "so_path": str(so_path),
        }
        self._last_compile_metrics = metrics
        return dict(metrics)

    @staticmethod
    def _configure_signatures(lib: ctypes.CDLL) -> None:
        i64_ptr = ctypes.POINTER(ctypes.c_int64)
        sig = [
            i64_ptr, ctypes.c_int64,
            ctypes.c_int64, ctypes.c_int64, ctypes.c_int64,
            i64_ptr, ctypes.c_int64,
            i64_ptr, ctypes.c_int64,
        ]
        lib.gf2_circulant_fast_forward_s3.argtypes = sig
        lib.gf2_circulant_fast_forward_s3.restype = ctypes.c_int64
        lib.gf2_conventional_ca_s3.argtypes = sig
        lib.gf2_conventional_ca_s3.restype = ctypes.c_int64

    def run_gf2_circulant_fast_forward(
        self,
        initial_state: Sequence[int] | array,
        rule: int,
        steps: int,
    ) -> PredictiveExecutionResult:
        t0 = time.perf_counter_ns()
        width = len(initial_state)
        if width <= 0 or width > 256:
            raise ValueError(f"width must be in 1..256 (got {width})")
        if steps < 0:
            raise ValueError("steps must be non-negative")

        compile_metrics = self.ensure_compiled()
        assert self._lib is not None

        nwords = (width + 63) // 64
        words_u = [0] * nwords
        for idx, val in enumerate(initial_state):
            if val & 1:
                words_u[idx >> 6] |= 1 << (idx & 63)

        in_arr = (ctypes.c_int64 * nwords)(*(_to_signed_i64(u) for u in words_u))
        out_arr = (ctypes.c_int64 * nwords)()
        work_arr = (ctypes.c_int64 * 24)()

        t_exec0 = time.perf_counter_ns()
        rc = self._lib.gf2_circulant_fast_forward_s3(
            in_arr, nwords, width, rule, steps, out_arr, nwords, work_arr, 24
        )
        t_exec1 = time.perf_counter_ns()
        if rc != 0:
            raise RuntimeError(f"S3 gf2_circulant_fast_forward_s3 failed with rc={rc}")

        out_u = [_from_signed_i64(out_arr[i]) for i in range(nwords)]
        out_state = array("q", [((out_u[i >> 6] >> (i & 63)) & 1) for i in range(width)])
        t_end = time.perf_counter_ns()

        return PredictiveExecutionResult(
            final_state=out_state,
            steps_requested=steps,
            steps_executed_conventionally=0,
            accelerated=steps > 0,
            certificate=PredictiveCertificate(
                method_used="s3_compiled_gf2_circulant",
                known_literature_basis="Genuine S3-language bit-packed GF(2)[x]/(x^W - 1) circulant exponentiation compiled to native x86-64",
                soundness_class=CorrectnessClass.MATHEMATICAL_PROOF_WITH_ASSUMPTIONS,
                details={
                    "rule": rule,
                    "width": width,
                    "steps": steps,
                    "kernel_ns": t_exec1 - t_exec0,
                    "compile_metrics": compile_metrics,
                    "assumptions": [
                        "Periodic 1D CA rule is isomorphic to P_rule(x)^T S(x) in GF(2)[x]/(x^W - 1)",
                        "Executed via native x86-64 shared library compiled from S3 source with runtime bounds & budget checks",
                    ],
                },
            ),
            discovery_ns=0,
            verification_ns=0,
            execution_ns=t_exec1 - t_exec0,
            total_ns=t_end - t0,
            fallback_reason=None,
        )

    def run_gf2_conventional_ca(
        self,
        initial_state: Sequence[int] | array,
        rule: int,
        steps: int,
    ) -> PredictiveExecutionResult:
        t0 = time.perf_counter_ns()
        width = len(initial_state)
        if width <= 0 or width > 256:
            raise ValueError(f"width must be in 1..256 (got {width})")
        if steps < 0:
            raise ValueError("steps must be non-negative")

        compile_metrics = self.ensure_compiled()
        assert self._lib is not None

        nwords = (width + 63) // 64
        words_u = [0] * nwords
        for idx, val in enumerate(initial_state):
            if val & 1:
                words_u[idx >> 6] |= 1 << (idx & 63)

        in_arr = (ctypes.c_int64 * nwords)(*(_to_signed_i64(u) for u in words_u))
        out_arr = (ctypes.c_int64 * nwords)()
        scratch_arr = (ctypes.c_int64 * 8)()

        t_exec0 = time.perf_counter_ns()
        rc = self._lib.gf2_conventional_ca_s3(
            in_arr, nwords, width, rule, steps, out_arr, nwords, scratch_arr, 8
        )
        t_exec1 = time.perf_counter_ns()
        if rc != 0:
            raise RuntimeError(f"S3 gf2_conventional_ca_s3 failed with rc={rc}")

        out_u = [_from_signed_i64(out_arr[i]) for i in range(nwords)]
        out_state = array("q", [((out_u[i >> 6] >> (i & 63)) & 1) for i in range(width)])
        t_end = time.perf_counter_ns()

        return PredictiveExecutionResult(
            final_state=out_state,
            steps_requested=steps,
            steps_executed_conventionally=steps,
            accelerated=False,
            certificate=PredictiveCertificate(
                method_used="s3_compiled_gf2_conventional",
                known_literature_basis="Genuine S3-language bit-packed periodic 1D CA conventional simulator",
                soundness_class="CONVENTIONAL_FALLBACK",
                details={
                    "rule": rule,
                    "width": width,
                    "steps": steps,
                    "kernel_ns": t_exec1 - t_exec0,
                    "compile_metrics": compile_metrics,
                },
            ),
            discovery_ns=0,
            verification_ns=0,
            execution_ns=t_exec1 - t_exec0,
            total_ns=t_end - t0,
            fallback_reason="EXPLICIT_CONVENTIONAL_BACKEND",
        )


_SINGLETON: S3CompiledGF2Library | None = None


def get_s3_gf2_library() -> S3CompiledGF2Library:
    global _SINGLETON
    if _SINGLETON is None:
        _SINGLETON = S3CompiledGF2Library()
    return _SINGLETON

