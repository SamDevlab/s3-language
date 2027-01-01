"""Python wrapper for compiling and running the S3 BitNet b1.58 Transformer FFN block.

Works after ``pip install s3-bootstrap``:
- ``pack_ternary_2bit(weights)`` packs {-1, 0, +1} matrices into 2-bit words (32 trits/i64).
- ``compile_bitnet_block_wasm(out_path)`` compiles ``bitnet_transformer_block.s3`` to a
  standalone WebAssembly SIMD (v128) module (no native toolchain needed).
- ``BitNetFFNBlockNative`` compiles and runs the Linux x86-64 AVX2 ``.so`` via ``ctypes``.
"""

from __future__ import annotations

import ctypes
import subprocess
import sys
from pathlib import Path
from typing import Sequence

from bootstrap.s3.backends.wasm_core.backend import compile_source_to_wasm
from bootstrap.s3.optimizer import OptimizationLevel

BLOCK_SOURCE_PATH = Path(__file__).resolve().parent / "bitnet_transformer_block.s3"


def pack_ternary_2bit(matrix: Sequence[Sequence[int]]) -> list[int]:
    """Pack a 2D matrix of trits in {-1, 0, +1} (cols % 32 == 0) into signed i64 words."""
    packed: list[int] = []
    for row in matrix:
        if len(row) % 32 != 0:
            raise ValueError(f"row length {len(row)} must be a multiple of 32")
        for k in range(0, len(row), 32):
            word = 0
            for b in range(32):
                trit = int(row[k + b])
                if trit not in (-1, 0, 1):
                    raise ValueError(f"weight {trit} is not a balanced trit in {{-1, 0, +1}}")
                word |= (trit + 1) << (2 * b)
            if word >= (1 << 63):
                word -= 1 << 64
            packed.append(word)
    return packed


def compile_bitnet_block_wasm(
    output_path: Path,
    *,
    enable_simd: bool = True,
    instruction_limit: int = 10_000_000_000,
) -> Path:
    """Compile bitnet_transformer_block.s3 into a standalone .wasm binary."""
    source = BLOCK_SOURCE_PATH.read_text(encoding="utf-8")
    artifact = compile_source_to_wasm(
        source,
        OptimizationLevel.O1,
        instruction_limit=instruction_limit,
        allow_packed_slices=True,
        enable_simd=enable_simd,
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_bytes(artifact.module_bytes)
    return output_path


class BitNetFFNBlockNative:
    """Linux x86-64 AVX2 shared-library runner for bitnet_transformer_block.s3."""

    def __init__(self, so_path: Path, *, max_instructions: int = 10_000_000_000) -> None:
        if not so_path.exists():
            so_path.parent.mkdir(parents=True, exist_ok=True)
            subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "bootstrap.s3.cli",
                    "ffi-build",
                    str(BLOCK_SOURCE_PATH),
                    "-O1",
                    "--max-instructions",
                    str(max_instructions),
                    "--instruction-budget-mode",
                    "loop-hybrid",
                    "--selective-hp",
                    "-o",
                    str(so_path),
                ],
                check=True,
            )
        self._lib = ctypes.CDLL(str(so_path))
        self._lib.bitnet_ffn_block.argtypes = [
            ctypes.POINTER(ctypes.c_double), ctypes.c_int64,
            ctypes.POINTER(ctypes.c_double), ctypes.c_int64,
            ctypes.POINTER(ctypes.c_int64), ctypes.c_int64,
            ctypes.POINTER(ctypes.c_int64), ctypes.c_int64,
            ctypes.POINTER(ctypes.c_int64), ctypes.c_int64,
            ctypes.POINTER(ctypes.c_double), ctypes.c_int64,
            ctypes.POINTER(ctypes.c_double), ctypes.c_int64,
            ctypes.POINTER(ctypes.c_int16), ctypes.c_int64,
            ctypes.POINTER(ctypes.c_int64), ctypes.c_int64,
            ctypes.POINTER(ctypes.c_int64), ctypes.c_int64,
            ctypes.c_int64, ctypes.c_int64,
            ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double,
        ]
        self._lib.bitnet_ffn_block.restype = ctypes.c_int64

    def forward(
        self,
        x: Sequence[float],
        gamma: Sequence[float],
        w_gate_2b: Sequence[int],
        w_up_2b: Sequence[int],
        w_down_2b: Sequence[int],
        *,
        d_model: int,
        d_ff: int,
        eps: float = 1e-6,
        alpha_gate: float = 1.0,
        alpha_up: float = 1.0,
        alpha_down: float = 1.0,
    ) -> list[float]:
        max_d = max(d_model, d_ff)
        c_x = (ctypes.c_double * d_model)(*x)
        c_g = (ctypes.c_double * d_model)(*gamma)
        c_wg = (ctypes.c_int64 * len(w_gate_2b))(*w_gate_2b)
        c_wu = (ctypes.c_int64 * len(w_up_2b))(*w_up_2b)
        c_wd = (ctypes.c_int64 * len(w_down_2b))(*w_down_2b)
        c_out = (ctypes.c_double * d_model)()
        c_sf = (ctypes.c_double * max_d)()
        c_sq = (ctypes.c_int16 * max_d)()
        c_ga = (ctypes.c_int64 * d_ff)()
        c_ua = (ctypes.c_int64 * d_ff)()
        rc = self._lib.bitnet_ffn_block(
            c_x, d_model, c_g, d_model,
            c_wg, len(w_gate_2b), c_wu, len(w_up_2b), c_wd, len(w_down_2b),
            c_out, d_model, c_sf, max_d, c_sq, max_d, c_ga, d_ff, c_ua, d_ff,
            d_model, d_ff, eps, alpha_gate, alpha_up, alpha_down,
        )
        if rc != 0:
            raise RuntimeError(f"bitnet_ffn_block returned non-zero status {rc}")
        return [float(c_out[i]) for i in range(d_model)]
