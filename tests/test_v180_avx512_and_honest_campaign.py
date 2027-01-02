"""Tests for S3 v1.8.0: AVX-512BW/VNNI BitNet dispatch with AVX2 fallback,
GNU as movsxd fix, WASM unroll fuel parity, strong C reference, and campaign artifacts."""

from __future__ import annotations

import ctypes
import platform
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from bootstrap.s3.backends.wasm_core.backend import compile_source_to_wasm
from bootstrap.s3.backends.x86_64 import generate_ffi_assembly
from bootstrap.s3.optimizer import OptimizationLevel
from bootstrap.s3.pipeline import compile_source
from labs.ternary_inference.bitnet_block_py import pack_ternary_2bit

ROOT = Path(__file__).resolve().parents[1]
LAB_DIR = ROOT / "labs" / "ternary_inference"
MATVEC_SOURCE = LAB_DIR / "ternary_matvec_packed.s3"
PLAYGROUND_DIR = ROOT / "tools" / "playground"


def _node_bin() -> str | None:
    return shutil.which("node")


@pytest.mark.s3_fast
def test_v180_movsxd_and_avx512_dispatch_in_assembly() -> None:
    src = MATVEC_SOURCE.read_text(encoding="utf-8")
    compiled = compile_source(src, optimization=OptimizationLevel.O1)
    assert compiled.assembly is not None
    asm = generate_ffi_assembly(
        compiled.assembly,
        instruction_budget_mode="loop-hybrid",
        selective_hp_cost_model=True,
    )
    assert "movsx rax, eax" not in asm
    assert "vpdpbusd" in asm
    assert "vmovdqu64" in asm
    assert "__s3_cpu_cap_avx512" in asm
    assert "test ebx, 0x80000000" in asm  # AVX512VL guard for EVEX 256-bit reduction
    assert "vpmaddubsw" in asm  # AVX2 fallback remains


@pytest.mark.s3_fast
def test_v180_wasm_unroll_fuel_and_parity(tmp_path: Path) -> None:
    src = MATVEC_SOURCE.read_text(encoding="utf-8")
    art_sc = compile_source_to_wasm(src, OptimizationLevel.O1, allow_packed_slices=True, enable_simd=False)
    art_si = compile_source_to_wasm(src, OptimizationLevel.O1, allow_packed_slices=True, enable_simd=True)
    node = _node_bin()
    if node is None:
        pytest.skip("node not installed")
    sc_path = tmp_path / "sc.wasm"
    si_path = tmp_path / "si.wasm"
    sc_path.write_bytes(art_sc.module_bytes)
    si_path.write_bytes(art_si.module_bytes)
    js = r"""
    import fs from "fs";
    const sc = (await WebAssembly.instantiate(fs.readFileSync(process.argv[2]))).instance;
    const si = (await WebAssembly.instantiate(fs.readFileSync(process.argv[3]))).instance;
    function ensure(inst, n) {
      if (n > inst.exports.memory.buffer.byteLength) inst.exports.memory.grow(Math.ceil((n - inst.exports.memory.buffer.byteLength) / 65536));
    }
    for (const [rows, cols] of [[4, 32], [5, 96], [8, 128], [9, 256], [7, 512]]) {
      const words = cols >> 5;
      const w = new BigInt64Array(rows * words);
      const x = new Int16Array(cols);
      let st = 180;
      for (let r = 0; r < rows; r++) for (let k = 0; k < words; k++) {
        let word = 0n;
        for (let b = 0; b < 32; b++) { st = (Math.imul(st, 1664525) + 1013904223) >>> 0; word |= BigInt(st % 3) << BigInt(b << 1); }
        w[r * words + k] = BigInt.asIntN(64, word);
      }
      for (let c = 0; c < cols; c++) { st = (Math.imul(st, 1664525) + 1013904223) >>> 0; x[c] = (st % 729) - 364; }
      const run = (inst) => {
        const base = (Number(inst.exports.s3_heap_base.value) + 63) & ~63;
        const wOff = base, xOff = base + w.byteLength + 64, yOff = xOff + x.byteLength + 64;
        ensure(inst, yOff + rows * 8 + 64);
        new BigInt64Array(inst.exports.memory.buffer, wOff, w.length).set(w);
        new Int16Array(inst.exports.memory.buffer, xOff, x.length).set(x);
        inst.exports.s3_set_fuel(100000000n);
        const rc = inst.exports.ternary_matvec_bitnet2b(BigInt(wOff), BigInt(w.length), BigInt(xOff), BigInt(x.length), BigInt(yOff), BigInt(rows), BigInt(rows), BigInt(cols));
        if (rc !== 0n) throw new Error("rc");
        return { y: new BigInt64Array(inst.exports.memory.buffer, yOff, rows).slice(), fuel: inst.exports.s3_remaining_fuel() };
      };
      const a = run(sc), b = run(si);
      if (a.fuel !== b.fuel) throw new Error(`fuel ${rows}x${cols}`);
      for (let i = 0; i < rows; i++) if (a.y[i] !== b.y[i]) throw new Error(`y ${rows}x${cols} ${i}`);
    }
    console.log("OK");
    """
    mjs = tmp_path / "check_v180_wasm.mjs"
    mjs.write_text(js, encoding="utf-8")
    out = subprocess.check_output([node, str(mjs), str(sc_path), str(si_path)], text=True).strip()
    assert out == "OK"


@pytest.mark.s3_native
def test_v180_native_avx512_or_avx2_parity_and_code3(tmp_path: Path) -> None:
    if platform.system() != "Linux" or platform.machine() != "x86_64":
        pytest.skip("Linux x86-64 native test")
    so = tmp_path / "libv180.so"
    subprocess.run(
        [
            sys.executable, "-m", "bootstrap.s3.cli", "ffi-build", str(MATVEC_SOURCE), "-O1",
            "--max-instructions", "1000000000000", "--instruction-budget-mode", "loop-hybrid",
            "--selective-hp", "-o", str(so),
        ],
        cwd=ROOT, check=True,
    )
    lib = ctypes.CDLL(str(so))
    lib.ternary_matvec_bitnet2b.argtypes = [
        ctypes.POINTER(ctypes.c_int64), ctypes.c_int64,
        ctypes.POINTER(ctypes.c_int16), ctypes.c_int64,
        ctypes.POINTER(ctypes.c_int64), ctypes.c_int64,
        ctypes.c_int64, ctypes.c_int64,
    ]
    lib.ternary_matvec_bitnet2b.restype = ctypes.c_int64
    for max_abs in (127, 364):
        for rows, cols in ((4, 128), (5, 256), (8, 512), (9, 1024), (3, 256)):
            mat = [[((r * 17 + c * 11 + max_abs) % 3) - 1 for c in range(cols)] for r in range(rows)]
            xq = [((c * 41 + 19) % (2 * max_abs + 1)) - max_abs for c in range(cols)]
            packed = pack_ternary_2bit(mat)
            if rows > 1 and cols >= 64:
                raw = packed[cols // 32 + 1]
                if raw < 0:
                    raw += 1 << 64
                raw = (raw & ~(3 << 46)) | (3 << 46)
                packed[cols // 32 + 1] = raw - (1 << 64) if raw >= (1 << 63) else raw
                mat[1][32 + 23] = 2
            cw = (ctypes.c_int64 * len(packed))(*packed)
            cx = (ctypes.c_int16 * cols)(*xq)
            cy = (ctypes.c_int64 * rows)(*([0] * rows))
            assert lib.ternary_matvec_bitnet2b(cw, len(packed), cx, cols, cy, rows, rows, cols) == 0
            for r in range(rows):
                want = sum(mat[r][c] * xq[c] for c in range(cols))
                assert cy[r] == want


@pytest.mark.s3_fast
def test_v180_campaign_scripts_strong_c_and_report_exist() -> None:
    assert (LAB_DIR / "campaign_v180.py").is_file()
    assert (LAB_DIR / "campaign_v170.py").is_file()
    assert (LAB_DIR / "bitnet_block_ref_opt.c").is_file()
    assert (LAB_DIR / "bench_wasm_v180.mjs").is_file()
    rel = (LAB_DIR / "RELATORIO_V180.md").read_text(encoding="utf-8")
    assert "v1.7.0" in rel
    assert "AVX-512" in rel
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    assert "v1.8.0" in readme
    docs = (PLAYGROUND_DIR / "docs.html").read_text(encoding="utf-8")
    assert "S3 v1.8.0" in docs
