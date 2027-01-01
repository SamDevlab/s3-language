"""Deterministic investigation of MatMul V3 128x128 numerical discrepancy (W3-MATMUL-01)."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

S3_ROOT = Path(__file__).resolve().parents[1]
if str(S3_ROOT) not in sys.path:
    sys.path.insert(0, str(S3_ROOT))

from labs.gpu import (
    CompiledGpuKernel,
    GpuBindingSpec,
    GpuRuntime,
    GpuUniformField,
    build_matmul_v3_kernel,
    build_tiled_matmul_kernel,
    compile_s3_to_wgsl,
)


def _build_v3_no_fma(tile_size: int = 16) -> CompiledGpuKernel:
    v3 = build_matmul_v3_kernel(tile_size)
    wgsl = v3.wgsl_source.replace(
        "acc = fma(tileA[row_base + k], tileB[k * PAD + col_off], acc);",
        "acc = acc + tileA[row_base + k] * tileB[k * PAD + col_off];",
    ).replace(
        "acc = fma(tileA[row_base + k + 1u], tileB[(k + 1u) * PAD + col_off], acc);",
        "acc = acc + tileA[row_base + k + 1u] * tileB[(k + 1u) * PAD + col_off];",
    ).replace(
        "acc = fma(tileA[row_base + k + 2u], tileB[(k + 2u) * PAD + col_off], acc);",
        "acc = acc + tileA[row_base + k + 2u] * tileB[(k + 2u) * PAD + col_off];",
    ).replace(
        "acc = fma(tileA[row_base + k + 3u], tileB[(k + 3u) * PAD + col_off], acc);",
        "acc = acc + tileA[row_base + k + 3u] * tileB[(k + 3u) * PAD + col_off];",
    )
    return CompiledGpuKernel(
        function_name="matmul_v3_nofma",
        wgsl_source=wgsl,
        s3_source_hash=v3.s3_source_hash,
        gpu_kernel_hash=v3.gpu_kernel_hash + "_nofma",
        bindings=v3.bindings,
        uniform_fields=v3.uniform_fields,
        workgroup_size=v3.workgroup_size,
        narrowing_contract="f32_explicit_tiled_v3_nofma",
    )


def _cpu_seq_f32(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    # Exact left-to-right f32 accumulation matching V2/V3 loop order
    m, k_dim = a.shape
    _, n = b.shape
    acc = np.zeros((m, n), dtype=np.float32)
    for k in range(k_dim):
        acc = acc + (a[:, k : k + 1] * b[k : k + 1, :]).astype(np.float32)
    return acc


def _matrices_128() -> dict[str, tuple[np.ndarray, np.ndarray]]:
    rng = np.random.default_rng(7)
    n = 128
    eye = np.eye(n, dtype=np.float32)
    diag = np.diag(np.arange(1, n + 1, dtype=np.float32) * 0.1)
    const = np.full((n, n), 0.25, dtype=np.float32)
    seq_a = (np.arange(n * n, dtype=np.float32).reshape(n, n) % 17) * 0.1
    seq_b = (np.arange(n * n, dtype=np.float32).reshape(n, n) % 13) * 0.1
    sparse_a = np.zeros((n, n), dtype=np.float32)
    sparse_b = np.zeros((n, n), dtype=np.float32)
    sparse_a[np.arange(n), (np.arange(n) * 7) % n] = 2.5
    sparse_b[(np.arange(n) * 3) % n, np.arange(n)] = -1.5
    cancel_a = np.tile(np.array([1000.0, -1000.0, 0.001, -0.001], dtype=np.float32), (n, n // 4))
    cancel_b = np.ones((n, n), dtype=np.float32)
    rand_a = rng.standard_normal((n, n), dtype=np.float32)
    rand_b = rng.standard_normal((n, n), dtype=np.float32)
    return {
        "identity": (eye, rand_a),
        "diagonal": (diag, rand_b),
        "constant": (const, const),
        "sequential": (seq_a, seq_b),
        "sparse": (sparse_a, sparse_b),
        "cancellation": (cancel_a, cancel_b),
        "random_rng7": (rand_a, rand_b),
    }


def main() -> int:
    rt = GpuRuntime(require_physical=True)
    ex_dir = S3_ROOT / "examples" / "gpu_v3"
    mm1 = compile_s3_to_wgsl((ex_dir / "matmul_gpu.s3").read_text(encoding="utf-8"), "matmul_gpu", allow_narrowing=True, workgroup_size=(8, 8, 1))
    mm2 = build_tiled_matmul_kernel(16)
    mm3 = build_matmul_v3_kernel(16)
    mm3_nofma = _build_v3_no_fma(16)

    kernels = {"V1_naive": mm1, "V2_tiled": mm2, "V3_padded_fma": mm3, "V3_padded_nofma": mm3_nofma}
    n = 128
    report: dict[str, Any] = {"device": rt.device_info.name, "backend": rt.device_info.backend, "cases": {}}

    for case_name, (a, b) in _matrices_128().items():
        ref_f64 = a.astype(np.float64) @ b.astype(np.float64)
        ref_f32 = a @ b
        ref_seq = _cpu_seq_f32(a, b)
        case_out: dict[str, Any] = {
            "f32_vs_f64_max_abs": float(np.max(np.abs(ref_f32.astype(np.float64) - ref_f64))),
            "seqf32_vs_f64_max_abs": float(np.max(np.abs(ref_seq.astype(np.float64) - ref_f64))),
            "kernels": {},
        }
        for kname, kern in kernels.items():
            wg = (n // 8, n // 8, 1) if kname == "V1_naive" else (n // 16, n // 16, 1)
            res = rt.execute(
                kern,
                {"a": a.ravel(), "b": b.ravel(), "c": np.zeros(n * n, dtype=np.float32)},
                {"m": n, "n": n, "k_dim": n},
                workgroups=wg,
            )
            c_gpu = np.frombuffer(res.outputs["c"], dtype=np.float32).reshape(n, n)
            diff_f32 = np.abs(c_gpu - ref_f32)
            diff_seq = np.abs(c_gpu - ref_seq)
            idx_max = int(np.argmax(diff_f32))
            bad_1e3 = np.flatnonzero(diff_f32.ravel() > 1e-3)
            case_out["kernels"][kname] = {
                "max_abs_vs_f32": round(float(np.max(diff_f32)), 7),
                "max_abs_vs_seqf32": round(float(np.max(diff_seq)), 7),
                "argmax_flat": idx_max,
                "argmax_mod4": idx_max % 4,
                "count_gt_1e3": int(bad_1e3.size),
                "first_5_bad_indices": [int(x) for x in bad_1e3[:5]],
            }
        report["cases"][case_name] = case_out

    out_path = S3_ROOT / "matmul_v3_investigation_v4_4.json"
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

