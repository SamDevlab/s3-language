"""CPU feature detection (SSE2/SSE4/AVX/AVX2/FMA) and controlled SSE2 F64 SIMD prototype with scalar fallback (V4.8)."""

from __future__ import annotations

import ctypes
import os
import platform
import subprocess
import tempfile
from pathlib import Path
from typing import Any


def detect_cpu_features() -> dict[str, bool]:
    """Detect x86_64 SIMD capabilities safely without emitting unsupported instructions."""
    features = {
        "sse2": False,
        "sse4_1": False,
        "sse4_2": False,
        "avx": False,
        "avx2": False,
        "fma": False,
    }
    cpuinfo = Path("/proc/cpuinfo")
    if cpuinfo.exists():
        text = cpuinfo.read_text(encoding="utf-8", errors="ignore").lower()
        for line in text.splitlines():
            if line.startswith("flags"):
                flags = set(line.split(":", 1)[1].split())
                features["sse2"] = "sse2" in flags
                features["sse4_1"] = "sse4_1" in flags
                features["sse4_2"] = "sse4_2" in flags
                features["avx"] = "avx" in flags
                features["avx2"] = "avx2" in flags
                features["fma"] = "fma" in flags
                return features
    if os.name == "nt":
        try:
            k32 = ctypes.windll.kernel32
            features["sse2"] = bool(k32.IsProcessorFeaturePresent(10))  # PF_XMMI64_INSTRUCTIONS_AVAILABLE
            features["avx"] = bool(k32.IsProcessorFeaturePresent(39))   # PF_AVX_INSTRUCTIONS_AVAILABLE
            features["avx2"] = bool(k32.IsProcessorFeaturePresent(40))  # PF_AVX2_INSTRUCTIONS_AVAILABLE
        except Exception:
            pass
    if not any(features.values()) and platform.machine().lower() in ("x86_64", "amd64"):
        features["sse2"] = True  # Baseline x86-64 architectural guarantee
    return features


# SysV AMD64 ABI assembly kernels:
#   double s3_simd_dot_f64(const double *a, const double *b, int64_t n) -> rdi=a, rsi=b, rdx=n, xmm0=sum
#   void   s3_simd_axpy_f64(double alpha, const double *x, double *y, int64_t n) -> xmm0=alpha, rdi=x, rsi=y, rdx=n
SSE2_DOT_AXPY_ASM = r""".intel_syntax noprefix
.text
.globl s3_simd_dot_f64
.type s3_simd_dot_f64, @function
s3_simd_dot_f64:
    xorpd xmm0, xmm0
    test rdx, rdx
    jle .Ldot_done
    xor rcx, rcx
    mov rax, rdx
    and rax, -2
    cmp rcx, rax
    jge .Ldot_tail
.Ldot_vec:
    movupd xmm1, xmmword ptr [rdi + rcx*8]
    movupd xmm2, xmmword ptr [rsi + rcx*8]
    mulpd xmm1, xmm2
    addpd xmm0, xmm1
    add rcx, 2
    cmp rcx, rax
    jl .Ldot_vec
    movapd xmm1, xmm0
    unpckhpd xmm1, xmm1
    addsd xmm0, xmm1
.Ldot_tail:
    cmp rcx, rdx
    jge .Ldot_done
.Ldot_scalar:
    movsd xmm1, qword ptr [rdi + rcx*8]
    mulsd xmm1, qword ptr [rsi + rcx*8]
    addsd xmm0, xmm1
    inc rcx
    cmp rcx, rdx
    jl .Ldot_scalar
.Ldot_done:
    ret

.globl s3_simd_axpy_f64
.type s3_simd_axpy_f64, @function
s3_simd_axpy_f64:
    test rdx, rdx
    jle .Laxpy_done
    xor rcx, rcx
    unpcklpd xmm0, xmm0
    mov rax, rdx
    and rax, -2
    cmp rcx, rax
    jge .Laxpy_tail
.Laxpy_vec:
    movupd xmm1, xmmword ptr [rdi + rcx*8]
    movupd xmm2, xmmword ptr [rsi + rcx*8]
    mulpd xmm1, xmm0
    addpd xmm2, xmm1
    movupd xmmword ptr [rsi + rcx*8], xmm2
    add rcx, 2
    cmp rcx, rax
    jl .Laxpy_vec
.Laxpy_tail:
    cmp rcx, rdx
    jge .Laxpy_done
.Laxpy_scalar:
    movsd xmm1, qword ptr [rdi + rcx*8]
    mulsd xmm1, xmm0
    addsd xmm1, qword ptr [rsi + rcx*8]
    movsd qword ptr [rsi + rcx*8], xmm1
    inc rcx
    cmp rcx, rdx
    jl .Laxpy_scalar
.Laxpy_done:
    ret
"""

AVX2_FMA_DOT_AXPY_ASM = r""".intel_syntax noprefix
.text
.globl s3_simd_dot_f64
.type s3_simd_dot_f64, @function
s3_simd_dot_f64:
    vxorpd ymm0, ymm0, ymm0
    vxorpd ymm3, ymm3, ymm3
    test rdx, rdx
    jle .Lavx2_dot_ret
    xor rcx, rcx
    mov rax, rdx
    and rax, -8
    cmp rcx, rax
    jge .Lavx2_dot_rem4
.Lavx2_dot_vec8:
    vmovupd ymm1, ymmword ptr [rdi + rcx*8]
    vmovupd ymm2, ymmword ptr [rsi + rcx*8]
    vfmadd231pd ymm0, ymm1, ymm2
    vmovupd ymm4, ymmword ptr [rdi + rcx*8 + 32]
    vmovupd ymm5, ymmword ptr [rsi + rcx*8 + 32]
    vfmadd231pd ymm3, ymm4, ymm5
    add rcx, 8
    cmp rcx, rax
    jl .Lavx2_dot_vec8
    vaddpd ymm0, ymm0, ymm3
.Lavx2_dot_rem4:
    mov rax, rdx
    and rax, -4
    cmp rcx, rax
    jge .Lavx2_dot_hsum
.Lavx2_dot_vec4:
    vmovupd ymm1, ymmword ptr [rdi + rcx*8]
    vmovupd ymm2, ymmword ptr [rsi + rcx*8]
    vfmadd231pd ymm0, ymm1, ymm2
    add rcx, 4
    cmp rcx, rax
    jl .Lavx2_dot_vec4
.Lavx2_dot_hsum:
    vextractf128 xmm1, ymm0, 1
    vaddpd xmm0, xmm0, xmm1
    vunpckhpd xmm1, xmm0, xmm0
    vaddsd xmm0, xmm0, xmm1
.Lavx2_dot_tail:
    cmp rcx, rdx
    jge .Lavx2_dot_done
.Lavx2_dot_scalar:
    vmovsd xmm1, qword ptr [rdi + rcx*8]
    vmovsd xmm2, qword ptr [rsi + rcx*8]
    vfmadd231sd xmm0, xmm1, xmm2
    inc rcx
    cmp rcx, rdx
    jl .Lavx2_dot_scalar
.Lavx2_dot_done:
    vzeroupper
.Lavx2_dot_ret:
    ret

.globl s3_simd_axpy_f64
.type s3_simd_axpy_f64, @function
s3_simd_axpy_f64:
    test rdx, rdx
    jle .Lavx2_axpy_ret
    vbroadcastsd ymm0, xmm0
    xor rcx, rcx
    mov rax, rdx
    and rax, -4
    cmp rcx, rax
    jge .Lavx2_axpy_tail
.Lavx2_axpy_vec4:
    vmovupd ymm1, ymmword ptr [rdi + rcx*8]
    vmovupd ymm2, ymmword ptr [rsi + rcx*8]
    vfmadd231pd ymm2, ymm1, ymm0
    vmovupd ymmword ptr [rsi + rcx*8], ymm2
    add rcx, 4
    cmp rcx, rax
    jl .Lavx2_axpy_vec4
.Lavx2_axpy_tail:
    cmp rcx, rdx
    jge .Lavx2_axpy_done
.Lavx2_axpy_scalar:
    vmovsd xmm1, qword ptr [rdi + rcx*8]
    vmovsd xmm2, qword ptr [rsi + rcx*8]
    vfmadd231sd xmm2, xmm1, xmm0
    vmovsd qword ptr [rsi + rcx*8], xmm2
    inc rcx
    cmp rcx, rdx
    jl .Lavx2_axpy_scalar
.Lavx2_axpy_done:
    vzeroupper
.Lavx2_axpy_ret:
    ret
.section .note.GNU-stack,"",@progbits
"""


def scalar_dot_f64(a: list[float], b: list[float]) -> float:
    return sum(x * y for x, y in zip(a, b))


def scalar_axpy_f64(alpha: float, x: list[float], y: list[float]) -> list[float]:
    return [y[i] + alpha * x[i] for i in range(len(x))]


def compile_sse2_simd_lib(out_so: Path | None = None) -> tuple[Path, dict[str, bool]]:
    """Compile SSE2 x86_64 kernels when SSE2 is supported; otherwise raise RuntimeError for scalar fallback."""
    feats = detect_cpu_features()
    if not feats.get("sse2"):
        raise RuntimeError("SSE2 not supported on this CPU; use scalar fallback")
    if out_so is None:
        tmp = Path(tempfile.mkdtemp(prefix="s3_simd_"))
        out_so = tmp / "s3_simd.so"
    asm_path = out_so.with_suffix(".s")
    asm_path.write_text(SSE2_DOT_AXPY_ASM, encoding="utf-8")
    subprocess.run(["gcc", "-shared", "-fPIC", str(asm_path), "-o", str(out_so)], check=True)
    return out_so, feats


def compile_simd_lib(
    out_so: Path | None = None,
    *,
    prefer_avx2: bool = True,
) -> tuple[Path, dict[str, bool], str]:
    """Compile the strongest verified SIMD kernel library (AVX2+FMA -> SSE2) gated by CPU features."""
    feats = detect_cpu_features()
    if prefer_avx2 and feats.get("avx2") and feats.get("fma"):
        isa = "AVX2_FMA"
        asm_text = AVX2_FMA_DOT_AXPY_ASM
    elif feats.get("sse2"):
        isa = "SSE2"
        asm_text = SSE2_DOT_AXPY_ASM
    else:
        raise RuntimeError("No supported x86_64 SIMD ISA (SSE2/AVX2+FMA) detected; use scalar fallback")
    if out_so is None:
        tmp = Path(tempfile.mkdtemp(prefix="s3_simd_"))
        out_so = tmp / f"s3_simd_{isa.lower()}.so"
    asm_path = out_so.with_suffix(".s")
    asm_path.write_text(asm_text, encoding="utf-8")
    subprocess.run(["gcc", "-shared", "-fPIC", str(asm_path), "-o", str(out_so)], check=True)
    return out_so, feats, isa

